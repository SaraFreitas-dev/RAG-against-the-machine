# 07 — CLI: Connecting Every RAG Stage Through Six Commands

> **The CLI is the entry point to my RAG implementation.** It connects indexing, source retrieval, answer generation, and evaluation while keeping the underlying modules independent. Instead of implementing those algorithms inside the command-line layer, `src/cli.py` calls the classes responsible for each stage, validates file inputs, writes structured JSON when necessary, and prints useful execution information.

> [!NOTE]
> **Implementation, not theory.** This page describes my actual [`src/cli.py`](../../src/cli.py) and [`src/__main__.py`](../../src/__main__.py). For the concepts behind designing a command-line interface, see [A robust CLI](../Study_RAG/understand_RAG/10-robust-cli.md). The code examples below assume commands are run **from the repository root**.

## At a glance

| | My implementation |
|---|---|
| **Source files** | `src/cli.py`, `src/__main__.py` |
| **Main class** | `CLI` |
| **Framework** | Python Fire |
| **Commands** | `index`, `search`, `search_dataset`, `answer`, `answer_dataset`, `evaluate` |
| **Input validation** | Pydantic for dataset JSON; filesystem and value checks at module boundaries |
| **Progress indicators** | `tqdm` for dataset processing |
| **Timing** | `time.perf_counter()` with minutes/seconds output |
| **Output formats** | Human-readable terminal output or Pydantic-serialized JSON |
| **Handled failures** | Selected filesystem, validation, value, and runtime exceptions converted to `SystemExit(1)` |

---

## 1. Why I separated the CLI from the pipeline

The CLI coordinates the work. Each main stage still owns its implementation:

```mermaid
flowchart TD
    A[Terminal: uv run python -m src ...] --> B[__main__.py: fire.Fire CLI]
    B --> C{Selected command}

    C -->|index| D[Chunker + Indexer]
    C -->|search| E[Searcher]
    C -->|search_dataset| E
    C -->|answer| F[Searcher + AnswerGenerator]
    C -->|answer_dataset| G[AnswerGenerator]
    C -->|evaluate| H[Evaluator]

    D --> I[(Saved BM25 index)]
    I --> E
    I --> F
    E --> J[Printed source references]
    E --> K[StudentSearchResults JSON]
    F --> L[Printed generated answer]
    K --> G
    G --> M[StudentSearchResultsAndAnswer JSON]
    K --> H
    N[AnsweredQuestions JSON] --> H
    H --> O[Printed Recall@K]
```

This separation matters for three reasons:

1. **One responsibility per component.** The CLI does not need to understand AST boundaries, BM25 ranking mathematics, or the formula for IoU.
2. **The same implementation is reusable.** `Searcher.search()` is called by both interactive search and batch search; `AnswerGenerator.generate_answer()` is used by both answer commands.
3. **Errors are surfaced at the user boundary.** Many expected exceptions are caught and displayed as readable messages instead of full tracebacks.

A useful distinction: **the CLI orchestrates the stages, but it does not automatically run the entire pipeline whenever a command is called.** For example, `search_dataset` assumes a previously saved index exists, and `evaluate` assumes the search-results JSON already exists.

---

## 2. How `python -m src` becomes a command

The entry point is small:

```python
# src/__main__.py
from .cli import CLI
import fire

if __name__ == "__main__":
    fire.Fire(CLI)
```

Python runs `src/__main__.py` when I execute:

```bash
uv run python -m src --help
```

`fire.Fire(CLI)` exposes the public methods of `CLI` as command-line commands. For example:

```bash
uv run python -m src search "Where is request scheduling implemented?" --k 5
```

maps to the method:

```python
def search(self, query: str, k: int = 5,
           index_path: str = "data/processed") -> None:
    ...
```

Python Fire provides argument parsing; `uv run` runs the command within the project's managed environment. The `CLI` class does not manually parse `sys.argv`.

### The complete command map

| Command | Consumes | Produces | Loads Qwen? |
|---|---|---|---|
| `index` | Corpus files | Saved BM25 index and chunk metadata | No |
| `search` | Question + saved index | Source paths and offsets in the terminal | No |
| `search_dataset` | Unanswered questions JSON + index | `StudentSearchResults` JSON | No |
| `answer` | Question + saved index | Generated answer string | Yes, if sources exist |
| `answer_dataset` | `StudentSearchResults` JSON | `StudentSearchResultsAndAnswer` JSON | Only if some question has nonempty text and nonempty sources |
| `evaluate` | Student search results + answered dataset | Recall metrics in terminal | No |

---

## 3. Command 1 — Build the index

**Implementation:** `CLI.index(max_chunk_size=2000, root_path="data/raw", output_path="data/processed/")`

```bash
uv run python -m src index --max_chunk_size 2000
```

To customize paths:

```bash
uv run python -m src index \
  --max_chunk_size 2000 \
  --root_path data/raw \
  --output_path data/processed/
```

### What happens

```mermaid
flowchart LR
    A[CLI.index] --> B[Chunker max_size]
    B --> C[Indexer root_path / output_path]
    C --> D[build_index]
    D --> E[Saved BM25 files]
    D --> F[Print chunk count + duration]
```

The CLI creates the `Chunker` first. Invalid chunk-size values raising `ValueError` lead to a printed error and exit status 1. It then builds the index through `Indexer.build_index()`.

The timing starts **immediately before** `build_index()` and stops when it returns:

```python
start = time.perf_counter()
indexer.build_index()
end = time.perf_counter()
minutes, seconds = divmod(end - start, 60)
```

It prints the total number of chunks, the elapsed indexing time, and the destination directory.

> [!IMPORTANT]
> **How to interpret this duration.** The built-in timing measures `build_index()`, not the complete time spent launching Python, importing modules, creating the `Chunker`, or creating the `Indexer`. A shell command such as `time uv run python -m src index ...` measures the wider end-to-end command. For a strict environment/performance comparison, state which measurement is being reported.

---

## 4. Command 2 — Search for one question

**Implementation:** `CLI.search(query, k=5, index_path="data/processed")`

```bash
uv run python -m src search \
  "Where is the model configuration defined?" \
  --k 5
```

The method creates a `Searcher`, loads its saved BM25 index, and calls `searcher.search(query, k=k)`. It prints each result as a path plus original character offsets:

```text
/path/to/source.py [120:840]
/path/to/another_source.md [50:730]
Total search time: 0 min 0.XX sec
```

*These lines are illustrative, not copied from an actual run.*

The printed interval is the source range required by the retrieval format. It is not a snippet of the source text itself.

**Important:** this command does **not** create a JSON file. For a dataset JSON compatible with the evaluator and Moulinette, use `search_dataset` instead.

The stopwatch includes **loading the index and executing the search**, because it starts before `searcher.load_index()`.

---

## 5. Command 3 — Search a whole dataset

**Implementation:** `CLI.search_dataset(dataset_path, k, save_directory, index_path="data/processed")`

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

To search the code questions, substitute `dataset_code_public.json`:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### The exact data flow

```mermaid
flowchart TD
    A[Input dataset path] --> B{File exists?}
    B -->|No| X[Print error / exit 1]
    B -->|Yes| C[Read UTF-8 JSON]
    C --> D[RagDataset.model_validate_json]
    D --> E[Load BM25 index once]
    E --> F[tqdm: loop over rag_questions]
    F --> G[Searcher.search question, k]
    G --> H[MinimalSearchResults per question]
    H --> I[StudentSearchResults search_results + k]
    I --> J[Create output directory]
    J --> K[Write JSON using Pydantic]
```

Crucially, the index is loaded **once before the loop**, not once for every question. This is one of the decisions that helps batch retrieval remain fast.

The file is saved under the original dataset filename, inside the chosen directory:

```text
data/output/search_results/UnansweredQuestions/
├── dataset_docs_public.json
└── dataset_code_public.json
```

Each question is represented by:

```json
{
  "question_id": "example-001",
  "question": "Where is the feature implemented?",
  "retrieved_sources": [
    {
      "file_path": "data/raw/example.py",
      "first_character_index": 100,
      "last_character_index": 320
    }
  ]
}
```

The full output wraps these entries inside `search_results` and includes `k`. *This JSON example is illustrative.*

### How the progress bar and timing differ

The progress indicator is created by:

```python
for question in tqdm(
    rag_dataset.rag_questions,
    desc="Searching in dataset",
    unit="question"
):
    sources = searcher.search(question.question, k)
    ...
```

The measured **total search time** begins **before reading/validating the dataset**, and ends **after writing the output JSON**. Therefore the printed number includes JSON I/O, index loading, retrieval, model validation of results, and serialization. It is not a pure BM25 retrieval-only benchmark.

---

## 6. Command 4 — Generate one grounded answer

**Implementation:** `CLI.answer(query, k=5, index_path="data/processed", model_name="Qwen/Qwen3-0.6B")`

```bash
uv run python -m src answer \
  "How does this project locate source code?" \
  --k 5
```

Optionally choose another compatible model:

```bash
uv run python -m src answer \
  "How does this project locate source code?" \
  --k 5 \
  --model_name Qwen/Qwen3-0.6B
```

The sequence is deliberate:

```mermaid
flowchart TD
    A[Load saved index] --> B[Searcher.search]
    B --> C{Any sources?}
    C -->|No| D[Return no-sources message]
    C -->|Yes| E[Import AnswerGenerator]
    E --> F[Load tokenizer + Qwen]
    F --> G[Extract source text / build context]
    G --> H[Generate answer]
    H --> I[Print duration / return answer]
```

**The model is loaded only after retrieval finds at least one source.** This avoids paying the model-loading cost for a search that returned no evidence. The `AnswerGenerator` itself is imported inside the method, rather than at the top of `cli.py`.

Because this command **returns a `str`**, Python Fire displays that returned answer in the terminal. The method also prints its own execution-time information when generation succeeds.

A subtle detail: the no-sources branch returns early, so it **does not print** the final `Total answer time` line in that case.

For prompt construction, token limits, source extraction, and Qwen configuration, see [05 — Answer Generator](05-answer-generator.md).

---

## 7. Command 5 — Generate answers for a dataset

**Implementation:** `CLI.answer_dataset(student_search_results_path, save_directory, model_name="Qwen/Qwen3-0.6B")`

```bash
uv run python -m src answer_dataset \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/answers
```

This command does **not** perform retrieval. Its input must be the JSON already produced by `search_dataset`.

It validates that JSON as `StudentSearchResults`, then creates `MinimalAnswer` objects containing:

- The original `question_id` and `question`.
- The retrieved `MinimalSource` references.
- The generated answer (or a fallback message).

These are serialized as `StudentSearchResultsAndAnswer`, preserving the original `k`.

### Avoiding unnecessary model loads

```python
if any(
    result.question.strip() and result.retrieved_sources
    for result in student_search.search_results
):
    generator.load_model()
```

A dataset containing **only empty questions or entries without sources** will not load Qwen. Within the loop, there are two explicit fallback messages:

```python
if not result.question.strip():
    answer = "No question was provided."
elif not result.retrieved_sources:
    answer = "No relevant sources were found for this query."
else:
    answer = generator.generate_answer(
        result.question,
        result.retrieved_sources
    )
```

The command writes a JSON file with **the same filename as its input**, under the selected output directory, and prints a `tqdm` progress bar plus an execution summary.

> [!WARNING]
> **A limitation of the current code:** the fallback covers *empty source lists*, but not sources that are present yet **all unreadable, invalid, or unable to fit the token budget**. In the latter situation, `generate_answer()` can raise `ValueError`. The CLI catches it and exits, so the batch may stop before saving its output. This is an edge case to test, not a confirmed issue in the public datasets.

---

## 8. Command 6 — Evaluate retrieval quality

**Implementation:** `CLI.evaluate(student_search_results_path, dataset_path)`

```bash
uv run python -m src evaluate \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

For the code dataset:

```bash
uv run python -m src evaluate \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
```

The CLI creates an `Evaluator`, calls `evaluate(...)`, and prints the question count and all returned Recall@K values:

```text
Evaluation Results
Questions evaluated: ...
Recall@1: ...
Recall@3: ...
Recall@5: ...
Recall@10: ...
Evaluation completed successfully.
Total evaluation time: ...
```

If the evaluator returns a result dictionary containing key `0`, the CLI instead prints:

```text
No sources retrieved (k=0).
Recall evaluation skipped.
```

**My own evaluator is not the Moulinette.** It independently calculates recall using the implementations explained in [06 — Evaluation](06-evaluation.md). To use the 42 executable for official verification, follow the commands in the repository's main README.

---

## 9. A complete practical workflow

The six commands can be viewed as three connected workflows:

```mermaid
flowchart TD
    A[Prepare corpus and datasets] --> B[index]
    B --> C[(BM25 index)]
    C --> D[search / answer: one question]
    C --> E[search_dataset: many questions]
    E --> F[StudentSearchResults JSON]
    F --> G[evaluate + answered dataset]
    F --> H[answer_dataset]
    H --> I[StudentSearchResultsAndAnswer JSON]
    G --> J[Recall@K]
```

**To reproduce retrieval evaluation**, the shortest reliable route is:

```bash
# 1. Build the index (only required if absent or outdated).
uv run python -m src index --max_chunk_size 2000

# 2. Generate documentation retrieval results.
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# 3. Evaluate the generated documentation JSON locally.
uv run python -m src evaluate \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Substitute `dataset_code_public.json` for the code dataset. The 42 Moulinette remains a **separate evaluation executable**.

---

## 10. Arguments and defaults

| Command | Required arguments | Optional arguments and defaults |
|---|---|---|
| `index` | None | `max_chunk_size=2000`, `root_path="data/raw"`, `output_path="data/processed/"` |
| `search` | `query` | `k=5`, `index_path="data/processed"` |
| `search_dataset` | `dataset_path`, `k`, `save_directory` | `index_path="data/processed"` |
| `answer` | `query` | `k=5`, `index_path="data/processed"`, `model_name="Qwen/Qwen3-0.6B"` |
| `answer_dataset` | `student_search_results_path`, `save_directory` | `model_name="Qwen/Qwen3-0.6B"` |
| `evaluate` | `student_search_results_path`, `dataset_path` | None |

A helpful feature of Python Fire is that command-line options use the same names as the Python method parameters. For example, `--student_search_results_path` maps directly to `student_search_results_path` in the method signature.

> [!TIP]
> **Avoid confusing the output types.** `search` prints source references; `search_dataset` saves a JSON file. `answer` returns a human-readable answer; `answer_dataset` saves a different JSON schema containing answers. `evaluate` prints metrics; it does not create retrieval results.

---

## 11. Error handling and exit codes

Across the CLI, I deliberately turn many **expected problems** into readable messages and `SystemExit(1)`:

| Scenario | Current behavior |
|---|---|
| Invalid chunk size during index setup | Prints `ValueError` and exits with status 1 |
| Missing corpus directory / expected index-building value error | Prints exception type/message and exits |
| Missing input dataset in `search_dataset` | Explicit `Error: file ... couldn't be found.`; exits |
| Invalid dataset schema/JSON | Pydantic `ValidationError` is printed; exits |
| Missing or invalid index directory in search commands | Catches listed path/runtime exceptions; exits |
| Search query with invalid type, empty text, or invalid `k` | `Searcher` raises; relevant CLI wrappers catch value/runtime errors |
| No retrieved sources in `answer` | Returns a clear text message without loading Qwen |
| Empty question / empty retrieved source list in `answer_dataset` | Saves a fallback answer for that question |
| Evaluator dataset mismatch or invalid format | Prints `Evaluation error: ...`; exits |
| Unexpected exception outside the catch list | May still produce a traceback |

### Why use `SystemExit(1)`?

A nonzero process exit status signals failure to the shell, automation, and evaluation scripts. Merely printing an error and returning normally could make a failed command appear successful.

### What the current implementation does *not* guarantee

The CLI does not catch every possible exception. In particular, some hardware, dependency, model-download, or unexpected library failures may still propagate. It also does not implement retries or checkpoint-based recovery for incomplete batch generation.

This distinction is important during the defense: **graceful handling of selected expected errors** is more precise than claiming that the program can never fail with a traceback.

---

## 12. Performance measurements in the CLI

Every command measures a slightly different scope. All use `time.perf_counter()`:

| Method | When timing starts | When it stops |
|---|---|---|
| `index` | Before `indexer.build_index()` | After build returns |
| `search` | Before loading BM25 index | After printing retrieved sources |
| `search_dataset` | Before reading/validating dataset JSON | After JSON file is written |
| `answer` | Before loading search index | After generating an answer; **not** printed on early no-sources return |
| `answer_dataset` | Before reading student JSON | After all answers are generated and saved |
| `evaluate` | Before constructing/calling evaluator | After results have been printed |

The common conversion is:

```python
minutes, seconds = divmod(end - start, 60)
print(f"Total search time: {int(minutes)} min {seconds:.2f} sec")
```

### Which results have already been validated?

The public retrieval datasets were checked against the **official Moulinette**:

| Public dataset | Questions | Recall@5 | Required minimum |
|---|---:|---:|---:|
| Documentation | 100 | **83.0%** | 80% |
| Code | 99 | **52.5%** | 50% |

These numbers measure **retrieval quality**, not the runtime of the CLI or generated-answer quality. Indexing and retrieval performance should be measured again on the target 42 hardware before treating local machine timings as representative.

---

## 13. Small code-review findings

These findings are based on the `src/cli.py` version reviewed for this page. They are **not claims that the successful Moulinette runs contained these errors**.

### A. A single failure can stop `answer_dataset`

`answer_dataset` writes the output file **after** it processes all questions. If `generate_answer()` raises because every referenced source is unusable, the method exits before serializing the accumulated answers. A possible future robustness improvement would be to handle per-question failures deliberately, while recording which questions failed.

### B. Timing output is not always produced on early returns

`answer()` returns immediately on no sources; the final timing line is skipped. The fallback itself works, but the timing convention is inconsistent with successful answers.

### C. Validation for `k` has a small inconsistency

`Searcher.search()` rejects negative `k`, but explicitly returns `[]` for `k=0`. The error message says `k must be positive`, which does not describe the accepted zero case. This behavior belongs to `Searcher`, but it is visible through CLI commands.

### D. Very large `k` deserves an explicit test

`Searcher.search()` passes `k` directly to `bm25s.BM25.retrieve()` without clamping it to the number of indexed chunks. It is worth testing `k > corpus_size` to understand how the dependency behaves in that edge case.

### E. No need to modify passing retrieval logic casually

Given the passing public Recall@5 results, a change to `search_dataset`, chunking, tokenization, or BM25 should be followed by **regenerating the JSON files and rerunning the Moulinette**.

---

## 14. Tests I would use to defend this interface

The following are **suggested test scenarios**; they do not imply that every exact case already exists in the repository's test suite.

| Scenario | Expected check |
|---|---|
| `index` with `max_chunk_size=0` | Clean failure / nonzero status |
| `search_dataset` with missing JSON | Clean failure before index loading |
| `search_dataset` with invalid JSON | Pydantic validation error handled |
| `search` without an existing index | Clear path error |
| `search_dataset` with two questions | One index load; two result records; valid JSON |
| `answer` with no retrieved sources | No Qwen load; returns fallback message |
| `answer_dataset` with only empty-source entries | No model load; output JSON contains fallback answers |
| `answer_dataset` with unreadable nonempty sources | Document current failure and consider a targeted fix |
| `evaluate` with valid input | Prints returned Recall@K percentages |
| `evaluate` with malformed student JSON | Clean failure with nonzero status |

The most valuable checks use **mocks** for expensive components (`Searcher`, `AnswerGenerator`) so that CLI tests verify orchestration and error handling without downloading Qwen or indexing the entire vLLM corpus.

---

## 15. Connections to the other implementation pages

| Page | How it connects to the CLI |
|---|---|
| [00 — Overview](00-overview.md) | Shows the end-to-end architecture and the role of each module |
| [01 — Models](01-models.md) | Defines the JSON contracts validated and serialized by CLI commands |
| [02 — Chunking](02-chunking.md) | Used by `index` to split repository files |
| [03 — Indexer](03-indexer.md) | Implements `build_index()` and saves the retrieval index |
| [04 — Searcher](04-searcher.md) | Supplies ranked sources to `search`, `search_dataset`, and `answer` |
| [05 — Answer Generator](05-answer-generator.md) | Creates responses for `answer` and `answer_dataset` |
| [06 — Evaluation](06-evaluation.md) | Calculates Recall@K for the `evaluate` command |

### What I should remember for the defense

1. **Python Fire exposes methods of `CLI`; `__main__.py` is the package entry point.**
2. **The CLI orchestrates other classes; it does not duplicate their algorithms.**
3. **Interactive commands print or return results; dataset commands persist structured JSON.**
4. **Batch search loads the BM25 index once, before the question loop.**
5. **The answer commands avoid loading Qwen when it is unnecessary.**
6. **Pydantic validates dataset contracts; `SystemExit(1)` signals selected expected failures.**
7. **`perf_counter()` measures explicitly delimited sections, not always the entire shell-command duration.**
8. **My own `evaluate` command is independent of the 42 Moulinette.**

---

**Implementation documentation complete:** the Overview and all seven main `src/` modules now have their own explanation. The next useful step is to review cross-links, update the Docsify sidebar, and run a clean-environment test of the documented commands.
