# 05 — Answer Generator: From Retrieved Evidence to a Grounded Answer

> **The AnswerGenerator is the generation stage of my RAG.** It takes a question and the original source references returned by the Searcher, reads their text using character offsets, assembles a token-limited prompt, and asks **Qwen3-0.6B** to produce one answer.

> [!NOTE]
> **Implementation, not theory.** This page describes what my current [`src/answer_generator.py`](../../src/answer_generator.py) actually does. For the concepts behind augmentation, context windows, and hallucinations, see [Augment and generate with Qwen](../Study_RAG/understand_RAG/08-augment-and-generate.md).

## At a glance

| | My implementation |
|---|---|
| **Source file** | `src/answer_generator.py` |
| **Main class** | `AnswerGenerator` |
| **Default model** | `Qwen/Qwen3-0.6B` |
| **Frameworks** | Hugging Face Transformers and PyTorch |
| **Input** | `query: str` and `sources: list[MinimalSource]` |
| **Output** | One answer string |
| **Default maximum input** | `4096` tokens |
| **Default maximum generation** | `256` new tokens |
| **Decoding** | Greedy/deterministic selection (`do_sample=False`) |
| **Qwen thinking mode** | Disabled in the chat template (`enable_thinking=False`) |
| **Model device** | CUDA if available, otherwise CPU |

---

## 1. Its place in my RAG pipeline

The Searcher returns **references to evidence**, not the text itself. The AnswerGenerator turns those references back into text, creates a prompt, and runs an LLM.

```mermaid
flowchart TD
    A[User question] --> B[Searcher]
    C[(Saved BM25 index)] --> B
    B --> D[Ranked MinimalSource references]
    D --> E[AnswerGenerator]
    A --> E
    E --> F[Read original source files]
    F --> G[Slice text by character offsets]
    G --> H[Build chat prompt and count input tokens]
    H --> I{Fits 4096-token budget?}
    I -- Yes --> J[Keep source in context]
    I -- No --> K[Skip source]
    J --> L[Qwen3-0.6B generates answer]
    K --> L
    L --> M[Decode newly generated tokens]
    M --> N[Answer string]
```

In practice, the model runs **only if at least one source is accepted**. The diagram summarizes the flow; the implementation tests sources one by one before performing a single generation.

**Separation of responsibilities:**

- **Chunker:** creates source spans tied to original files.
- **Indexer:** builds and saves BM25 search structures.
- **Searcher:** retrieves ranked `MinimalSource` objects.
- **AnswerGenerator:** reconstructs source content and generates an answer.
- **CLI:** joins those stages and handles user-visible commands.

My generator does **not** create embeddings, retrieve documents, rerank BM25 results, fine-tune the model, or evaluate Recall@K.

---

## 2. Initializing the generator

The constructor stores the model identifier and two independent token limits:

```python
class AnswerGenerator:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        max_new_tokens: int = 256,
        max_input_tokens: int = 4096
    ) -> None:
        self.model_name: str = model_name
        self.max_new_tokens: int = max_new_tokens
        self.max_input_tokens: int = max_input_tokens
        self.model: PreTrainedModel | None = None
        self.tokenizer: PreTrainedTokenizerBase | None = None
```

The full constructor also defines `self.system_prompt` (explained in [Section 5](#5-my-grounding-instructions)).

| Setting | What it controls | What it does **not** control |
|---|---|---|
| `model_name` | Which Hugging Face checkpoint is loaded | Which sources BM25 retrieves |
| `max_input_tokens` | Maximum token count of an assembled **input prompt** | Output length |
| `max_new_tokens` | Maximum **new tokens** the LLM may generate | Context selection |

**Important distinction:** neither limit is measured in characters. The original source offsets are character positions, while the Qwen budget uses tokenizer tokens.

### Two-stage lifecycle

```mermaid
stateDiagram-v2
    [*] --> Created: AnswerGenerator(...)
    Created --> Ready: load_model()
    Ready --> Ready: generate_answer(...)
    Created --> Error: generate_answer before loading
    Error --> [*]
```

Creating the class **does not download or load** the model immediately. The CLI loads it only after confirming that retrieval has returned sources. This avoids unnecessary model startup for queries without matching evidence.

---

## 3. Loading Qwen with Transformers and PyTorch

The actual `load_model()` method is short:

```python
def load_model(self) -> None:
    self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    load = AutoModelForCausalLM.from_pretrained
    model = load(self.model_name)
    model = model.to(device)  # type: ignore[arg-type]
    model.eval()
    self.model = model
```

**What happens, in order:**

1. `AutoTokenizer.from_pretrained(...)` loads the tokenizer appropriate for Qwen.
2. PyTorch checks CUDA availability and chooses `"cuda"` or `"cpu"`.
3. `AutoModelForCausalLM.from_pretrained(...)` loads the causal language model.
4. `.to(device)` places the model on the chosen device.
5. `.eval()` switches it to evaluation mode.
6. The model and tokenizer are saved as instance attributes for reuse.

```mermaid
flowchart LR
    A[Hugging Face model name] --> B[Tokenizer]
    A --> C[Causal language model]
    D{CUDA available?} -->|Yes| E[GPU]
    D -->|No| F[CPU]
    C --> D
    E --> G[model.eval]
    F --> G
    B --> H[Ready to tokenize chat]
    G --> I[Ready to generate]
```

> [!TIP]
> **Defense explanation:** `eval()` is for inference behavior, while `torch.inference_mode()` (used later) avoids tracking gradients. They are complementary, not interchangeable.

The code does not currently request quantization, a custom `torch_dtype`, or automatic device mapping. CPU generation is supported as a fallback but may be slower. The time and memory requirements of model loading have **not** been established by the retrieval-only Moulinette results.

---

## 4. Recovering the original source text

BM25 retrieval gives the AnswerGenerator a `MinimalSource` such as:

```json
{
  "file_path": "data/raw/vllm-0.10.1/example.py",
  "first_character_index": 120,
  "last_character_index": 350
}
```

*The example path and offsets above are illustrative, not a quoted result from the dataset.*

Instead of passing indexed tokens or `index_text` to the LLM, my implementation reopens the **original file**:

```python
with open(source.file_path, "r", encoding="utf-8", newline="") as file:
    content = file.read()

start = source.first_character_index
end = source.last_character_index
text = content[start:end]

context_parts.append(f"Source: {source.file_path}\n{text}")
```

### Why `newline=""` matters

The Chunker and index refer to **character positions in the original file**. With the default text-file newline handling, Python may convert Windows `\r\n` line endings into `\n` during reading. That could shift offsets and extract the wrong characters.

Using `newline=""` preserves the original line endings while reading in text mode, keeping those character positions consistent with the indexed data.

```text
Original file:   abc\r\ndef
Offsets:         01234567
Slice [5:8]:         def
```

The interval convention is Python's **half-open slice**: the first index is included; the last is excluded.

### What happens if a source cannot be read?

`_extract_context()` catches `UnicodeDecodeError` and `OSError`, logs a warning, and **skips** that source. It also skips invalid spans when:

- `start >= end`;
- `end > len(content)`.

`MinimalSource` already validates nonnegative, ordered indices and a maximum 2,000-character span. But the model **cannot verify file existence or actual file length** during Pydantic construction; those checks happen when the source is read.

**The generator is read-only.** It extracts evidence from original files; it does not edit the corpus.

---

## 5. My grounding instructions

The `system_prompt` describes the assistant as a technical assistant for Python and software engineering. Its most important rules are:

- Answer **using only** the provided code and documentation.
- Read all supplied context and combine relevant sources.
- Give clear, concise, technically accurate answers.
- Do not invent functions, classes, or behavior.
- State when the provided context is insufficient.
- Do not use outside knowledge to fill gaps.
- Mention supporting file paths when relevant.

Why this matters: retrieval is intended to give the model verifiable evidence. A system prompt makes that expectation explicit, even though **prompt instructions cannot guarantee** that every generated statement is correct.

The retrieved excerpt is also prefixed by a path:

```text
Source: data/raw/vllm-0.10.1/example.py
<exact source excerpt>
```

This path can help the model identify which file supports its explanation; it is **not** a structured citation system, and the code does not mechanically verify the accuracy of generated references.

---

## 6. Building a token-limited prompt

`generate_answer(query, sources)` validates its inputs first:

```python
if not query.strip():
    raise ValueError("No query was provided.")
if self.max_new_tokens <= 0:
    raise ValueError("max_new_tokens must be greater than zero.")
if self.max_input_tokens <= 0:
    raise ValueError("max_input_tokens must be greater than zero.")
if not sources:
    raise ValueError("No sources were provided.")
if self.model is None or self.tokenizer is None:
    raise RuntimeError("Model and tokenizer must be loaded first.")
```

It then tries each source **in the order supplied by the Searcher**. For each readable source, it temporarily adds that source to the currently accepted context, builds the full chat prompt, and tokenizes it:

```python
candidate_parts = context_parts + [source_context]
candidate_context = "\n\n".join(candidate_parts)

messages = [
    {"role": "system", "content": self.system_prompt},
    {
        "role": "user",
        "content": f"Context:\n{candidate_context}\n\nQuestion:\n{query}"
    }
]
```

The candidate is measured with the model's **actual chat template**, not a rough characters-per-token estimate:

```python
candidate_inputs = cast(
    BatchEncoding[torch.Tensor],
    self.tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt"
    )
)

token_count = candidate_inputs["input_ids"].shape[1]
if token_count > self.max_input_tokens:
    continue

context_parts.append(source_context)
selected_inputs = candidate_inputs
```

### How source selection works

```mermaid
flowchart TD
    A[Next ranked source] --> B[Read original text and attach file path]
    B --> C{Readable and valid span?}
    C -- No --> H[Skip source]
    C -- Yes --> D[Current accepted sources + candidate]
    D --> E[Tokenize full system + user prompt]
    E --> F{Input tokens within budget?}
    F -- Yes --> G[Accept source and save tokenized inputs]
    F -- No --> H
    G --> I{More sources?}
    H --> I
    I -- Yes --> A
    I -- No --> J{At least one accepted?}
    J -- Yes --> K[Generate once]
    J -- No --> L[Raise ValueError]
```

**Key details of the current strategy:**

1. Sources are considered in their existing ranked order; no extra reranking is performed.
2. A source that does not fit is **skipped**, not truncated.
3. Skipping one large source does **not** prevent a later, smaller source from being accepted.
4. Every candidate requires tokenizing the **entire candidate prompt** again.
5. Generation happens **once**, after selection is complete, not once per source.
6. If all sources are unreadable, invalid, or too large, `ValueError("No sources fit within the token budget.")` is raised.

### Example of selection (illustrative)

Suppose the input budget is 100 tokens and the fixed system/question/chat formatting costs 30 tokens:

| Candidate | Extra tokens | Candidate total | Decision |
|---|---:|---:|---|
| Source A | 45 | 75 | Accept |
| Source B | 40 | 115 | Skip |
| Source C | 20 | 95 | Accept |

The resulting prompt contains **A and C**, preserving their order. The numbers are an example of the algorithm; they are not actual Qwen tokenizer measurements.

### Input tokens vs output tokens

```text
max_input_tokens = 4096  -> restricts encoded prompt length
max_new_tokens   = 256   -> restricts newly generated answer length
```

These are **separate limits**. The code checks that the input prompt fits `max_input_tokens`, but it does not explicitly check the **combined** prompt-plus-generation length against the selected model's total context-window capacity. That is a point to verify when changing models or budgets.

---

## 7. Why Qwen's thinking mode is disabled

The chat-template call includes:

```python
enable_thinking=False
```

This requests Qwen's non-thinking response format. It is suitable here because the goal is to deliver a focused technical answer from supplied evidence, rather than request an extended reasoning trace.

This setting belongs to **prompt formatting**. It does not change BM25 retrieval, the stored index, or the character offsets.

---

## 8. Running a single generation

After selecting one or more sources, the tokenized inputs are moved to the model's device:

```python
inputs = selected_inputs.to(self.model.device)

with torch.inference_mode():
    outputs = self.model.generate(  # type: ignore[operator]
        **inputs,
        max_new_tokens=self.max_new_tokens,
        do_sample=False
    )

if self.model.device.type == "cuda":
    torch.cuda.synchronize()
```

| Choice | Purpose |
|---|---|
| `.to(self.model.device)` | Avoid device mismatch between model and input tensors |
| `torch.inference_mode()` | Disable gradient tracking and reduce inference overhead |
| `do_sample=False` | Use non-sampling decoding rather than stochastic sampling |
| `max_new_tokens=...` | Bound the maximum answer length |
| `torch.cuda.synchronize()` | Wait for outstanding CUDA operations before proceeding |

**Deterministic decoding is not an absolute cross-device reproducibility guarantee:** hardware, library versions, and model behavior can still affect outputs.

### Returning only the answer, not the prompt

Causal language model output generally includes the supplied input tokens followed by generated tokens. My implementation slices off the prefix:

```python
prompt_size = inputs["input_ids"].shape[1]
generated_tokens = outputs[0][prompt_size:]

answer = self.tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
)
if not isinstance(answer, str):
    raise TypeError("Expected a single decoded answer.")
return answer
```

Thus the caller receives a **plain answer string**, without repeating the system prompt, the question, or the context.

The method does not currently add a post-generation citation validator or a separate check that the decoded string is nonempty.

---

## 9. Two CLI workflows that use this class

The `AnswerGenerator` is reusable, but the CLI decides **when** to retrieve and **when** to load the model.

### Answer one question

```bash
uv run python -m src answer \
  --query "How does vLLM handle request scheduling?" \
  --k 5
```

The exact file/question is an illustrative user query. The CLI flow is:

```mermaid
sequenceDiagram
    participant U as User
    participant C as CLI.answer
    participant S as Searcher
    participant G as AnswerGenerator
    participant Q as Qwen
    U->>C: answer(query, k)
    C->>S: load_index()
    C->>S: search(query, k)
    S-->>C: list[MinimalSource]
    alt No retrieved sources
        C-->>U: No relevant sources were found...
    else Sources exist
        C->>G: AnswerGenerator(model_name)
        C->>G: load_model()
        C->>G: generate_answer(query, sources)
        G->>Q: Encoded chat prompt
        Q-->>G: Generated tokens
        G-->>C: Answer string
        C-->>U: Answer string
    end
```

The `answer` command **does not load Qwen when retrieval returns an empty list**. It also reports total elapsed answer time for the successful generation path.

### Answer a prepared dataset

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/answers
```

`answer_dataset` takes **already-generated search results**; it does not call `Searcher` for every question. It:

1. Validates the input as `StudentSearchResults`.
2. Loads Qwen **once**, only if some entry has a nonblank question and at least one source.
3. Iterates through the results with `tqdm`.
4. Returns fallback text for blank questions or entries without sources.
5. Calls `generate_answer()` for other entries.
6. Saves `StudentSearchResultsAndAnswer` JSON.

> [!IMPORTANT]
> A retrieved source list is not proof that the original file still exists. For an otherwise valid question with sources, an unreadable or oversized context can still raise a `ValueError` rather than producing a fallback answer. See the review notes below.

---

## 10. Design decisions: what I chose and why

| Decision in my code | Benefit | Trade-off |
|---|---|---|
| Reopen original files using offsets | Answer uses original evidence rather than search-oriented index text | Depends on corpus files remaining at the same paths and unchanged |
| Preserve line endings when reading | Keeps offsets aligned with indexed text | Requires consistent character decoding and file versions |
| Prefix each excerpt with a file path | Helps contextualize technical explanations | Paths also occupy prompt tokens |
| Count tokens with Qwen's chat template | Uses the same tokenization approach as actual generation | Retokenizes the growing prompt for each candidate |
| Skip an oversized source | Keeps the prompt inside the configured input budget | A potentially important source may be omitted |
| Disable thinking mode | Produces a shorter, direct generation format | Does not guarantee answer quality |
| Use `do_sample=False` | Reduces randomness in output | Cannot guarantee identical outputs on every environment |
| Load Qwen explicitly and reuse it for datasets | Avoids needless loading and repeated startup cost | Model still occupies memory while loaded |

These are **descriptions of the current implementation**, not additional features beyond the code.

---

## 11. Edge cases and code-review notes

This section distinguishes **observed code behavior** from **improvements I could consider**. It is not a claim that the official answer-generation evaluation has failed.

| Situation | Current behavior | Suggested check |
|---|---|---|
| Blank question | Raises `ValueError` in `generate_answer()`; dataset CLI supplies fallback text | Test both entry points |
| Empty source list | Raises `ValueError`; single-question CLI returns a fallback before calling generator | Test the CLI guard |
| Model not loaded | Raises `RuntimeError` | Confirm controlled failure |
| Missing/unreadable file | Warns and skips that source | Test all-sources-missing scenario |
| Reversed, empty or out-of-range span | Skips span when extracting | Test offsets against actual corpus |
| All candidates exceed token budget | Raises `ValueError` | Verify error handling at CLI boundary |
| A source exceeds remaining budget | Skips it and checks later sources | Verify later smaller sources still work |
| Input prompt close to model's context limit | Checks only `max_input_tokens`, not prompt + output combined | Verify against model capacity |
| Generated text empty | May return an empty string | Consider optional validation if observed |

### Point worth testing: answer_dataset with stale source files

There is a **real robustness risk** in the control flow:

- `answer_dataset` loads Qwen once if a question has sources.
- `generate_answer()` skips unreadable source files.
- If no valid source can be accepted, it raises `ValueError`.
- The dataset command does not catch that exception **per question**, so one malformed/stale entry can interrupt the batch.

This does **not** affect Recall@5, and it is not evidence that your current dataset fails. It is worth testing with a deliberately missing source file and deciding whether the CLI should record a fallback answer and continue.

### Point worth testing: full input/output context capacity

The generator independently uses `max_input_tokens=4096` and `max_new_tokens=256`. The source-selection code never checks `input_tokens + max_new_tokens` against the loaded model's effective context limit. The current Qwen model may accommodate that configuration, but changing checkpoints or settings deserves an explicit check.

### Performance note: repeated full prompt tokenization

For each candidate, the full growing prompt is tokenized again. This is straightforward and ensures accurate token counting, but the work can grow with the number and length of retrieved sources. With the usual small `k`, this is unlikely to be the dominant cost compared with loading/generating on Qwen; actual measurements are needed before optimizing.

**I would not change the answer-generation strategy purely because of these observations.** First test it under realistic CLI and school-machine conditions; keep the already validated retrieval system stable.

---

## 12. Tests that explain the implementation

These are **proposed or illustrative tests**, not a guarantee that every check is already included in the repository.

### Test source-offset reconstruction without running Qwen

```python
from src.answer_generator import AnswerGenerator
from src.models import MinimalSource

# Given a temporary UTF-8 test file created by the test fixture:
source = MinimalSource(
    file_path=str(test_file),
    first_character_index=2,
    last_character_index=7,
)
context = AnswerGenerator()._extract_context([source])
assert context.endswith(original_text[2:7])
```

Here, `test_file` and `original_text` are values prepared by a test fixture; this is a **test sketch**, not a standalone runnable script.

### Test preconditions without loading model weights

```python
import pytest
from src.answer_generator import AnswerGenerator
from src.models import MinimalSource

source = MinimalSource(
    file_path="example.py",
    first_character_index=0,
    last_character_index=4,
)
generator = AnswerGenerator()

with pytest.raises(ValueError, match="No query"):
    generator.generate_answer("  ", [source])

with pytest.raises(RuntimeError, match="loaded first"):
    generator.generate_answer("What is this?", [source])
```

For prompt and token-budget tests, use a mocked tokenizer and model so that the test suite **does not download Qwen weights**. A dedicated integration test can then verify actual Qwen loading and generation when the environment has enough resources.

Other useful checks:

- Reading CRLF files preserves exact slices.
- Unreadable sources are skipped without changing the order of the others.
- A candidate larger than the token budget is rejected.
- A smaller source after an oversized source can still be accepted.
- Only newly generated tokens are decoded.
- The model is loaded once for a multi-question dataset.
- An answer with no retrieved evidence does not invent source-based details through the CLI.

---

## 13. Connections to the other implementation pages

| Module | Relationship with AnswerGenerator |
|---|---|
| [Overview](00-overview.md) | End-to-end RAG pipeline |
| [Models](01-models.md) | Defines `MinimalSource` and `MinimalAnswer` |
| [Chunking](02-chunking.md) | Defines the source spans and preserves offsets |
| [Indexer](03-indexer.md) | Creates the searchable corpus and associated metadata |
| [Searcher](04-searcher.md) | Supplies ranked evidence references to the generator |
| `evaluation.py` | Evaluates retrieval quality separately from text generation |
| `cli.py` | Orchestrates model loading, single questions and batch answers |

### What I should remember for the defense

> **My generator does not ask Qwen to answer from memory alone.** It receives ranked source references, reopens the original files with preserved character offsets, accepts as many complete excerpts as fit the tokenized chat prompt, and generates a single response with Qwen3-0.6B in non-thinking, non-sampling mode. If no source fits, it raises an error rather than silently answering without context.
