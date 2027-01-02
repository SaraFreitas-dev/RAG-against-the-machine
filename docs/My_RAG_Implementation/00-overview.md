# 00 — My RAG Implementation: Overview

> **From source files to grounded answers.** This section documents how I built *RAG against the machine*: what each Python module does, how data moves between modules, and why the system was designed this way.

> [!NOTE]
> **Study vs implementation:** [Study RAG](../Study_RAG/understand_RAG/00-what-is-rag.md) explores the underlying ideas. These *My RAG Implementation* pages examine the actual code in `src/`.

## At a glance

| | This implementation |
|---|---|
| **Corpus** | Recursively discovered `.py`, `.md` and `.txt` files |
| **Chunking** | Python AST boundaries; language-aware recursive splitting for Markdown; recursive splitting for plain text |
| **Source references** | File path plus start/end **character offsets** in the original file |
| **Retrieval** | Lexical BM25 using `bm25s` |
| **Generation** | `Qwen/Qwen3-0.6B` via Hugging Face Transformers |
| **Validation** | Pydantic models for questions, chunks and result JSON |
| **Evaluation** | Local Recall@K with an IoU-based source match; independently checked against the 42 Moulinette |
| **Interface** | Python Fire CLI exposed through `python -m src` |

## The two paths through the system

The project has an **offline preparation path** (build the index once) and an **online question-answering path** (reuse that index for searches and answers).

```mermaid
flowchart TD
    A[Source corpus<br/>.py / .md / .txt] --> B[Indexer<br/>discover and read files]
    B --> C[Chunker<br/>split into character ranges]
    C --> D[Chunk + MinimalSource<br/>original text and offsets]
    D --> E[BM25S<br/>tokenize and build index]
    E --> F[(data/processed/<br/>persisted index + corpus)]
    F --> G[Searcher<br/>load index and rank top-k]
    Q[Question] --> G
    G --> R[Retrieved MinimalSource references]
    R --> H[AnswerGenerator<br/>read the original source text]
    Q --> H
    H --> I[Budget-aware context + prompt]
    I --> J[Qwen3-0.6B]
    J --> K[Grounded answer]
    R --> L[StudentSearchResults JSON]
    L --> M[Evaluator<br/>Recall@K + IoU]
    T[AnsweredQuestions dataset] --> M
```

**Important distinction:** BM25 retrieves **source references**, not final answers. The answer generator opens the original files again and uses their recorded offsets to assemble context. This keeps the retrieval output small and maintains a direct connection to the corpus.

## Meet the seven modules

Each of the following files has a dedicated implementation page (the pages will be added progressively).

| Module | Main responsibility | What it receives → produces |
|---|---|---|
| `models.py` | Define and validate the shapes passed between stages | Python values / JSON → Pydantic models |
| `chunking.py` | Turn original files into bounded chunks | File text + path → `list[Chunk]` |
| `indexer.py` | Discover files, collect chunks, tokenize and persist BM25 | Corpus directory → `data/processed/` index |
| `searcher.py` | Load an index and rank chunks for a question | Query + `k` → `list[MinimalSource]` |
| `answer_generator.py` | Read retrieved spans and generate a context-grounded answer | Query + sources → answer string |
| `evaluation.py` | Compare retrieved spans with reference spans | Search JSON + answered dataset → Recall@K |
| `cli.py` | Connect all these stages to reproducible commands | CLI arguments → search, answer and JSON outputs |

The small supporting files have a different role: `__main__.py` starts the Python Fire CLI and `__init__.py` marks `src` as a Python package. Neither is a separate processing stage.

## The shared data contract

The most important structure to understand first is **`MinimalSource`**:

```python
class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)
```

A source reference identifies a slice of the **original file**, not a line number and not an index into a tokenized string.

```text
Original file: data/raw/.../example.py

         first_character_index           last_character_index
                   |                              |
                   v                              v
... previous text  [    original source span     )  following text ...
                    ^ end is exclusive
```

`MinimalSource` validates that offsets are non-negative, ordered and no more than **2,000 characters apart**. `Chunk` wraps that reference together with `text` and `index_text`. In the current implementation, `index_text` is the same as the original chunk text.

For more details, see the study notes on [the corpus and character offsets](../Study_RAG/understand_RAG/01-corpus-and-offsets.md).

## How each stage works

### 1. Discover and chunk

`Indexer._discover_files()` recursively gathers `.py`, `.md` and `.txt` files. `_collect_chunks()` reads them using UTF-8 with `newline=""`, which preserves their original line endings and therefore their character offsets.

`Chunker.chunk_file()` chooses its strategy by extension:

- **Python** — parse the file with `ast`, detect top-level imports, classes and functions, and split oversized ranges with `RecursiveCharacterTextSplitter`. If parsing fails, fall back to splitting the complete source.
- **Markdown** — use a Markdown-aware recursive character splitter.
- **Plain text** — use a recursive character splitter with configured separators.

Every resulting `Chunk` stores its exact file path and `[start, end)` character range. The configured maximum chunk size cannot exceed 2,000 characters.

### 2. Build and save the lexical index

`Indexer.build_index()` collects chunks, tokenizes their `index_text` with `bm25s.tokenize()`, builds a `bm25s.BM25` index and saves both the index and chunk metadata to the chosen output directory (by default, `data/processed/`).

**Why lexical retrieval?** BM25 is lightweight, fast to query and directly matches terminology and identifiers found in technical documentation and source code. There is no embedding model in the current retrieval pipeline.

### 3. Retrieve the most relevant sources

`Searcher.load_index()` loads the persisted BM25 index and its corpus metadata. `Searcher.search(query, k)` tokenizes the question, requests the top-`k` matches and converts their stored metadata back into `MinimalSource` instances.

The returned order is the BM25 ranking. The searcher does not generate prose or open the source files.

### 4. Build context and generate an answer

`AnswerGenerator` uses `Qwen/Qwen3-0.6B` by default. It reopens each retrieved file, slices the original characters using the source offsets, and labels each excerpt with its file path.

Before accepting a source into the prompt, it tokenizes the **candidate complete conversation** with the model's chat template and checks the `max_input_tokens` budget. Sources that would exceed the budget are skipped. The final model call uses deterministic generation (`do_sample=False`), with thinking mode disabled in the chat template.

Its system prompt explicitly instructs Qwen to rely only on the supplied context and to acknowledge missing information.

### 5. Evaluate retrieval independently

`Evaluator` loads the search-results JSON and the reference `AnsweredQuestions` dataset. It matches retrieved and reference spans only when they refer to the **same file** and reach **IoU ≥ 0.05**. It then calculates average Recall@K across the questions.

This evaluator belongs to the project and **does not import the Moulinette**. For official checking, the result JSON can additionally be evaluated using the separately supplied 42 executable.

## Running the workflow

The entry point is `python -m src`, wired through `__main__.py` to the `CLI` class. These are illustrative commands; the corpus and input datasets must already be present.

**Build the index**

```bash
uv run python -m src index --max_chunk_size 2000
```

**Search for a source**

```bash
uv run python -m src search "How does the engine schedule requests?" --k 5
```

**Generate dataset search results**

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

**Evaluate with this project's evaluator**

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

**Generate an answer**

```bash
uv run python -m src answer "How does the engine schedule requests?" --k 5
```

The CLI also offers `answer_dataset`, which generates answers for an existing search-results dataset. See the project root README for the full command reference and data setup instructions.

## Current validation snapshot

The following results were obtained with the **official 42 Moulinette** on the public datasets:

| Dataset | Questions | Recall@1 | Recall@3 | **Recall@5** | Recall@10 | Required Recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| Documentation | 100 | 57.0% | 80.0% | **83.0%** | 88.0% | ≥80% |
| Code | 99 | 35.4% | 43.4% | **52.5%** | 60.6% | ≥50% |

Both JSON outputs were reported as **valid**. Runtime measurements on 42 school computers remain to be confirmed separately; local timings should not be presented as hardware-independent benchmarks.

## What I would inspect next

This implementation intentionally keeps its retrieval pipeline simple. Before changing its ranking or chunking, I would prioritize **reproducibility, input validation, and clean-environment testing**. These checks are especially important because the public-code Recall@5 result clears the requirement by a modest margin.

---

### Continue reading

Start with **`models.py`** to understand the structures used between stages, then follow the data through **`chunking.py` → `indexer.py` → `searcher.py` → `answer_generator.py`**. The **`evaluation.py`** and **`cli.py`** pages complete the picture.
