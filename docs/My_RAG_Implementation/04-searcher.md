# 04 — Searcher: From a Question to Ranked Source References

> **The Searcher is the retrieval stage of my RAG.** It loads the BM25 index created by the Indexer, ranks chunks for a question, and returns their original file paths and character ranges. It does **not** answer the question, read the source files again, or calculate Recall@K.

> [!NOTE]
> **Implementation, not theory.** This page documents the actual `src/searcher.py` provided with my project. To understand why BM25 works, see [BM25](../Study_RAG/understand_RAG/05-bm25.md). For index construction, see [my Indexer](03-indexer.md).

## At a glance

| | My implementation |
|---|---|
| **Source file** | `src/searcher.py` |
| **Main class** | `Searcher` |
| **Constructor argument** | `index_path: str` |
| **Public methods** | `load_index()` and `search(query, k)` |
| **Retrieval backend** | `bm25s.BM25` |
| **Input** | A text query and the requested number of results (`k`) |
| **Output** | `list[MinimalSource]`, in BM25 retrieval order |
| **Source fields** | `file_path`, `first_character_index`, `last_character_index` |
| **Default index location** | `data/processed` (configured by the CLI) |
| **Current scoring method** | BM25S defaults; no custom reranking layer |

---

## 1. Where search fits in the pipeline

The Indexer has already split files into chunks and stored two connected things: the BM25 search structure and the complete chunk metadata. The Searcher reuses both.

```mermaid
flowchart TD
    A[(Saved BM25 index + chunk corpus)] --> B[Searcher.load_index]
    Q[Question + k] --> C[Validate query and k]
    B --> C
    C --> D[bm25s.tokenize question]
    D --> E[BM25.retrieve top-k]
    E --> F[Ranked stored chunk dictionaries]
    F --> G[Extract source path and offsets]
    G --> H[List of MinimalSource]
    H --> I[CLI: display or serialize results]
    H --> J[Evaluator: compare with references]
    H --> K[AnswerGenerator: read original source spans]
```

**Three separate responsibilities:**

1. **Indexer:** decides *what can be searched* and saves the index.
2. **Searcher:** decides *which indexed chunks match a query best*.
3. **AnswerGenerator / Evaluator:** consume those results for different purposes.

The Searcher does not call Qwen, compute embeddings, or change the index. It provides source references for the later stages.

---

## 2. Initializing a Searcher

The constructor only records where the saved index lives:

```python
class Searcher:
    def __init__(self, index_path: str) -> None:
        if type(index_path) is not str:
            raise ValueError("index_path must be a string.")
        self.index_path: Path = Path(index_path)
        self.bm25: bm25s.BM25 | None = None
```

It converts a string path to `pathlib.Path`. Initially, `self.bm25` is `None`: **constructing a Searcher is not the same as loading an index**.

```python
from src.searcher import Searcher

searcher = Searcher("data/processed")
searcher.load_index()
sources = searcher.search("How is sampling configured?", k=5)
```

The check uses `type(index_path) is not str`, rather than `isinstance(index_path, str)`. This is a deliberate description of the current code, not a general recommendation about Python style.

### Why load explicitly?

Separating construction from loading makes the object's lifecycle clear:

```mermaid
stateDiagram-v2
    [*] --> Created: Searcher(index_path)
    Created --> Ready: load_index succeeds
    Created --> Error: invalid index path / load failure
    Ready --> Ready: search(query, k)
    Ready --> Error: invalid search input / retrieval failure
```

> [!IMPORTANT]
> Calling `search()` before `load_index()` raises `RuntimeError("BM25 index has not been loaded.")`.

---

## 3. Loading the saved BM25 index

The real `load_index()` method checks that the index path exists and is a directory:

```python
def load_index(self) -> None:
    if not self.index_path.exists():
        raise FileNotFoundError(
            f"Index directory does not exist: '{self.index_path}'"
        )

    if not self.index_path.is_dir():
        raise NotADirectoryError(
            f"Index path is not a directory: '{self.index_path}'"
        )

    self.bm25 = bm25s.BM25.load(
        str(self.index_path),
        load_corpus=True,
    )
```

### Why `load_corpus=True` matters

The Indexer saved its BM25 corpus as dictionaries produced by `Chunk.model_dump()`. The Searcher needs those dictionaries **in addition to the retrieval scores** so it can recover the location of each matched chunk.

```text
Indexed chunk
├── source
│   ├── file_path
│   ├── first_character_index
│   └── last_character_index
├── text
└── index_text
```

When retrieval returns a stored chunk, the Searcher uses its nested `source` dictionary. Without the corpus metadata, the ranking alone would not identify which file range to return.

The exact filenames inside `data/processed` are controlled by the `bm25s` library; the code relies on its `save()` / `load()` API rather than a hardcoded index-file list.

### What happens if the directory exists but contains an invalid index?

The directory checks only confirm the filesystem path. They do **not** guarantee the presence or integrity of every BM25 artifact. Errors from `bm25s.BM25.load()` can still propagate.

---

## 4. Validating search inputs

The `search()` signature is:

```python
def search(self, query: str, k: int) -> list[MinimalSource]:
```

Before tokenizing, it performs the following checks, **in this order**:

| Condition | Actual behavior |
|---|---|
| `k` is not exactly an `int` | Raises `ValueError("k must be an integer.")` |
| `query` is not exactly a `str` | Raises `ValueError` |
| BM25 has not been loaded | Raises `RuntimeError` |
| Query contains only whitespace | Raises `ValueError("Query not provided.")` |
| `k < 0` | Raises `ValueError("k must be positive.")` |
| `k == 0` | Returns `[]` without calling BM25 |
| Otherwise | Tokenizes and retrieves results |

A useful implication: `search("   ", 0)` still raises an error, because **blank-query validation happens before the special case for zero results**.

The use of `type(k) is not int` also rejects `True` and `False`, even though `bool` is a subclass of `int` in Python.

### A minor consistency issue

The message `"k must be positive."` suggests that zero is invalid, but the code explicitly permits `k == 0` and returns an empty list. This does not prevent normal retrieval, but it is worth standardizing if the project's intended contract is **nonnegative** versus **strictly positive** `k`.

---

## 5. Tokenizing the query

After validation, the implementation passes the question to BM25S:

```python
query_tokens = bm25s.tokenize([query])
```

**Why put a single question inside a list?** The BM25S tokenization API accepts a collection of texts. Here there is only one query, but it is still presented as a one-item batch.

```mermaid
flowchart LR
    A[Query string] --> B[Single-element list]
    B --> C[bm25s.tokenize]
    C --> D[Tokenized query batch]
    D --> E[BM25.retrieve]
```

The Indexer also used `bm25s.tokenize(...)` to tokenize chunks, which helps keep the index and query tokenization consistent.

> [!NOTE]
> The code passes no custom stemming, stopword, code-identifier splitting, language configuration or tokenizer parameters. The exact tokenization details come from the installed BM25S version and its defaults.

### Example of a lexical search trade-off

A query containing an exact symbol or function name can match code chunks directly when they share lexical terms. A paraphrased question with different vocabulary may be harder to retrieve. That is a limitation of lexical matching, not something `Searcher.search()` resolves with semantic embeddings.

---

## 6. Retrieving the top-k chunks

The entire ranking step is delegated to BM25S:

```python
results, _ = self.bm25.retrieve(query_tokens, k=k)
```

- `results` contains the retrieved corpus documents, ranked by BM25S.
- The second return value contains scores. The current implementation discards them with `_`.
- Since this is a **single-query** call, the code reads the first batch dimension, `results[0, i]`.

```text
Query batch
└── Query 0
    ├── Rank 1 → stored chunk dictionary
    ├── Rank 2 → stored chunk dictionary
    ├── Rank 3 → stored chunk dictionary
    └── ...    → top-k
```

### Why not return scores?

The assignment requires source references, and the ranking already determines their order. The current `Searcher` returns no confidence score or raw BM25 score, so downstream components should not claim they receive one.

This also means there is no separate score-threshold filtering step, confidence calibration, reranking model or result deduplication in the method.

### Is top-k always exactly k distinct source ranges?

The method **requests** `k` matches and then iterates over however many columns BM25S returns. It does not itself enforce the number of results or that every range is unique. Behavior for `k` exceeding the indexed corpus size should be checked against the installed BM25S version and tested locally rather than assumed.

---

## 7. Converting retrieved chunks into `MinimalSource`

The Searcher does not return the full stored chunk dictionary. It extracts exactly the location metadata required by the rest of the RAG:

```python
minimal_sources: list[MinimalSource] = []

for i in range(results.shape[1]):
    doc = results[0, i]
    minimal_source = MinimalSource(
        file_path=doc["source"]["file_path"],
        first_character_index=(
            doc["source"]["first_character_index"]
        ),
        last_character_index=(
            doc["source"]["last_character_index"]
        ),
    )
    minimal_sources.append(minimal_source)

return minimal_sources
```

For example, one returned reference may have this shape:

```json
{
  "file_path": "data/raw/vllm-0.10.1/example.py",
  "first_character_index": 120,
  "last_character_index": 380
}
```

*The path and offsets above are illustrative, not copied from a specific evaluation result.*

### Why return character ranges rather than chunk text?

The downstream evaluation format expects **precise evidence locations**, not arbitrary snippets of answer text. A `MinimalSource` identifies a slice of the original file.

```text
Original file
0 ───────────────── 120 ├──── matched chunk ────┤ 380 ───────── end
                          [start, end)
```

The end offset is **exclusive** for Python slicing: `content[start:end]`. The `AnswerGenerator` can later reopen the file and recover precisely that text.

### What Pydantic checks here

`MinimalSource` validates:

- Start and end are nonnegative integers.
- End is not earlier than start.
- The span is no longer than 2,000 characters.

It does **not** check that a file exists, that the offset fits the current on-disk file, or that a range is nonempty. Those are different kinds of checks and should not be attributed to this model.

For those validation details, see [Data Models](01-models.md).

---

## 8. Search in the public CLI

The same `Searcher` is reused for interactive and dataset searches; the CLI controls the presentation and serialization.

### Search one question

```bash
uv run python -m src search \
  --query "How does vLLM manage requests?" \
  --k 5
```

The CLI constructs the `Searcher`, loads its index, calls `search(query, k)`, and prints source paths with `[start:end]` ranges. It also reports a measured total search time.

> [!NOTE]
> `CLI.search()` starts its timer **before** `load_index()`. Therefore the printed time includes index loading as well as the actual retrieval and output loop; it is not an isolated BM25 ranking benchmark.

### Search a complete question dataset

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

For dataset mode, the CLI:

1. Reads and validates the input with `RagDataset.model_validate_json(...)`.
2. Creates **one** `Searcher` and loads the index once.
3. Calls `search(question.question, k)` for each item.
4. Wraps the returned references in `MinimalSearchResults` with the original `question_id` and `question`.
5. Serializes a `StudentSearchResults` JSON containing the search results and `k`.

```mermaid
flowchart TD
    D[Dataset of questions] --> P[CLI.search_dataset]
    P --> L[Load BM25 index once]
    L --> Loop[For every question]
    Loop --> S[Searcher.search]
    S --> M[MinimalSearchResults]
    M --> O[StudentSearchResults JSON]
    O --> E[Evaluator / official Moulinette]
```

The `Searcher` does not know about dataset filenames, JSON output locations or the official Moulinette; those responsibilities belong to other components.

### What the dataset timer includes

In the current `CLI.search_dataset()`, the timer starts before reading and validating the dataset and ends after writing the JSON output. It includes index loading, all question searches, and serialization. This is a more useful **end-to-end batch search time** than a single query's ranking time.

---

## 9. Where the source references go next

The returned `list[MinimalSource]` has multiple consumers.

| Consumer | How it uses the references |
|---|---|
| **CLI `search`** | Prints the path and `[start:end]` for each result |
| **CLI `search_dataset`** | Stores references under `retrieved_sources` in JSON |
| **Evaluator** | Compares retrieved ranges with ground truth using path equality and IoU |
| **AnswerGenerator** | Reopens original source files and slices their content to build an LLM prompt |

```mermaid
flowchart LR
    S[Searcher] --> R[List of MinimalSource]
    R --> V[Display in terminal]
    R --> J[StudentSearchResults JSON]
    J --> E[Evaluator / Moulinette]
    R --> A[AnswerGenerator]
    A --> Q[Qwen-based answer]
```

The Searcher is therefore the **boundary between ranking and evidence**. It transforms an internal BM25 result into the stable `MinimalSource` contract used elsewhere in the project.

---

## 10. Design decisions and trade-offs

| Decision in my code | Benefit | Limitation |
|---|---|---|
| Load an existing BM25 index | No need to re-chunk on each search | Index must have been built beforehand |
| `load_corpus=True` | Retrieve original file/span metadata | Requires correctly saved corpus data |
| Use BM25S tokenization for queries | Matches indexing API | Lexical rather than semantic retrieval |
| Retrieve ranked chunk dictionaries | Direct mapping from results to references | Assumes metadata structure is intact |
| Discard BM25 scores | Keeps public output minimal | No score-based diagnostics or thresholding |
| Return `MinimalSource` only | Fits evaluator/output contract | Caller must reopen source files for text |
| No second-stage reranking | Simple and fast retrieval path | BM25 order is used without refinement |
| Reuse one Searcher in dataset mode | Avoids loading the index per question | Index remains fixed for the batch |

### Why this architecture makes sense for the assignment

The project must return exact file paths and character offsets. Persisting chunk metadata and returning a typed `MinimalSource` makes the output compatible with both the local evaluator and the official evaluation format.

Using the same lexical retrieval backend for code and documentation also keeps the implementation comparatively straightforward. The trade-off is that questions with little lexical overlap can remain difficult.

---

## 11. Edge cases and code-review notes

This section separates **actual implemented behavior**, **a minor inconsistency**, and **cases that still need tests**.

| Case | What the current code does | Assessment |
|---|---|---|
| Index path does not exist | Raises `FileNotFoundError` | Handled |
| Index path is a file | Raises `NotADirectoryError` | Handled |
| `search()` before loading | Raises `RuntimeError` | Handled |
| Non-string query / non-integer `k` | Raises `ValueError` | Handled |
| Empty or whitespace-only question | Raises `ValueError` | Handled |
| Negative `k` | Raises `ValueError` | Handled |
| `k == 0` | Returns `[]` | Supported, but message about positive `k` is inconsistent |
| `k` greater than indexed chunk count | Delegates to BM25S; no explicit guard | **Needs focused test** |
| Corrupt or incomplete persisted index | BM25S load error may propagate | Not specifically recovered |
| Missing/malformed nested source metadata | May raise access or Pydantic validation errors | Assumes index was saved correctly |
| Changes to corpus after indexing | Existing references may become stale | Must rebuild the index |
| Tied scores / duplicate chunks | No custom deduplication or tie-breaking | BM25S behavior and stored corpus determine outcome |

### Review observation 1 — `k = 0`

The code explicitly supports `k=0`, which may be useful for testing degenerate inputs. A small wording correction could improve clarity:

```python
if k < 0:
    raise ValueError("k must be non-negative.")
if k == 0:
    return []
```

This is a **possible cleanup**, not a change required to pass the current public evaluation.

### Review observation 2 — requesting more results than exist

There is no check similar to `min(k, corpus_size)`. Depending on the installed `bm25s` version and its retrieval semantics, an oversized `k` may need special handling. **Do not assume it is a bug without reproducing it.** A temporary index with two chunks and `search(query, k=5)` is a useful focused check.

### Review observation 3 — trusting persisted metadata

The code accesses `doc["source"]` directly. This is appropriate for indexes produced by the project's own `Indexer`, but it is not a validator for arbitrary or corrupted index files. Rebuilding the index after a failed save is safer than relying on partially written artifacts.

### Review observation 4 — exact paths and offsets

Correct retrieval depends on using the **same corpus** for indexing, evaluation and answer generation. If files are renamed, moved or edited without rebuilding, the references can become incorrect even though BM25 still returns ranked matches.

> [!IMPORTANT]
> No issue above is evidence that the retrieval algorithm fails the subject. Both public Recall@5 thresholds were already reached with the current pipeline; changing tokenizer, chunking or ranking should be followed by a fresh evaluation.

---

## 12. Useful tests to understand or add

These are **suggested checks**, not a claim that every one is already present in the test suite.

### Validate preconditions without using an actual index

```python
import pytest
from src.searcher import Searcher

searcher = Searcher("data/processed")

with pytest.raises(RuntimeError, match="not been loaded"):
    searcher.search("a valid question", 5)

with pytest.raises(ValueError, match="integer"):
    searcher.search("a valid question", 2.5)
```

For end-to-end search tests, use a small temporary corpus, build a matching temporary index with `Indexer`, and then check:

- `load_index()` reloads the saved corpus successfully.
- A query returns `MinimalSource` instances, not full text chunks.
- Returned paths and offsets correspond to real spans of the indexed source text.
- `k=0` returns no results on a loaded index.
- Negative `k` and blank queries fail with controlled errors.
- `k` greater than the available chunk count behaves predictably.
- Running the same query on the same saved index yields a consistent ranked result list under the same environment.

### Verify the returned offsets

```python
with open(source.file_path, "r", encoding="utf-8", newline="") as file:
    original = file.read()

assert 0 <= source.first_character_index <= source.last_character_index
assert source.last_character_index <= len(original)

snippet = original[
    source.first_character_index:source.last_character_index
]
```

The snippet check is useful for diagnosing path/offset problems, but it does not by itself prove the snippet is relevant to the question; relevance is assessed separately by Recall@K.

---

## 13. Connections to the other implementation pages

| Module | Relationship with Searcher |
|---|---|
| [Overview](00-overview.md) | Overall pipeline and responsibilities |
| [Models](01-models.md) | Defines `MinimalSource` and `MinimalSearchResults` |
| [Chunking](02-chunking.md) | Creates the original source spans |
| [Indexer](03-indexer.md) | Saves the BM25 index and chunk metadata |
| `answer_generator.py` | Reads the referenced spans to build the LLM context |
| `evaluation.py` | Measures retrieval quality using the returned ranges |
| `cli.py` | Loads the index, runs searches, and formats the output |

The later pages will cover answer generation, evaluation and CLI orchestration in detail.

### What I should remember for the defense

> **My Searcher does not return answers; it returns evidence addresses.** I tokenize the question with BM25S, retrieve ranked chunk records from the saved index, and convert each result to a Pydantic `MinimalSource` containing the original file path and exact character offsets. The Evaluator and AnswerGenerator then use those same references for different purposes.
