# 03 — Indexer: From Repository Files to a Persistent BM25 Index

> **The Indexer turns a directory of source files into a reusable search structure.** It does not answer questions or decide which chunk is relevant to a specific query: it prepares the searchable collection that the `Searcher` uses later.

> [!NOTE]
> **Implementation, not theory.** This page follows the actual `src/indexer.py` in my project. For background, see [BM25](../Study_RAG/understand_RAG/05-bm25.md), [inverted indexes and persistence](../Study_RAG/understand_RAG/06-inverted-index.md), and [my chunking implementation](02-chunking.md).

## At a glance

| | My implementation |
|---|---|
| **Source file** | `src/indexer.py` |
| **Main class** | `Indexer` |
| **Input** | Corpus root directory, output directory and a configured `Chunker` |
| **Accepted extensions** | `.py`, `.md`, `.txt` (case-insensitive) |
| **Traversal** | Recursive, with `Path.rglob("*")` |
| **Text decoding** | UTF-8; `newline=""` preserves original line endings |
| **Retrieval backend** | `bm25s.BM25` |
| **Indexed field** | `Chunk.index_text` |
| **Persisted metadata** | Full `Chunk.model_dump()` dictionaries, saved as the BM25 corpus |
| **Default output** | `data/processed/` through the CLI |

---

## 1. Where indexing fits

Indexing is a **preparation stage**. It is performed before the search commands, and its output can be loaded again without re-reading and re-chunking every source file.

```mermaid
flowchart TD
    A[Corpus root directory] --> B[Discover .py / .md / .txt files]
    B --> C[Read UTF-8 text with preserved newlines]
    C --> D[Chunker.chunk_file]
    D --> E[Collect Chunk objects]
    E --> F[Extract each chunk.index_text]
    F --> G[bm25s.tokenize]
    G --> H[BM25.index]
    E --> I[Chunk.model_dump metadata]
    H --> J[BM25.save]
    I --> J
    J --> K[(Persistent index and corpus)]
    K --> L[Searcher.load_index]
```

A useful distinction:

- **Chunking** chooses the boundaries and the exact source references.
- **Indexing** builds a fast retrieval structure over those chunks.
- **Searching** ranks the indexed chunks for a question and returns source references.

The `Indexer` is **not** a vector database, embedding generator or LLM component. The current pipeline uses lexical BM25 retrieval.

---

## 2. Initializing `Indexer`

The constructor needs three inputs:

```python
Indexer(root_path: str, output_path: str, chunker: Chunker)
```

In the current implementation:

```python
self.root_path: Path = Path(root_path)
self.output_path: Path = Path(output_path)
self.chunker = chunker
self.bm25: bm25s.BM25 | None = None
self.chunks_lst: list[Chunk] = []
```

The constructor explicitly rejects values whose **exact type** is not `str` for either path. It converts valid path strings into `pathlib.Path` objects, but does **not** check whether the source directory exists until `_discover_files()` runs.

Why inject the `Chunker` instead of constructing it inside `Indexer`?

1. The maximum chunk size is configured separately.
2. Chunking and indexing have distinct responsibilities.
3. The same indexer interface can work with a differently configured `Chunker`.

```python
from src.chunking import Chunker
from src.indexer import Indexer

chunker = Chunker(max_size=2000)
indexer = Indexer(
    root_path="data/raw",
    output_path="data/processed",
    chunker=chunker,
)
indexer.build_index()
```

This is a minimal usage example; the project's public entry point is normally the CLI.

---

## 3. Discovering supported files

The `_discover_files()` method is responsible for identifying what enters the corpus.

```python
def _discover_files(self) -> list[Path]:
    if not self.root_path.exists():
        raise FileNotFoundError(
            f"Source directory does not exist: '{self.root_path}'"
        )

    if not self.root_path.is_dir():
        raise NotADirectoryError(
            f"Source path is not a directory: '{self.root_path}'"
        )

    paths_lst: list[Path] = []
    for path in self.root_path.rglob("*"):
        if (
            path.is_file()
            and path.suffix.lower() in {".py", ".md", ".txt"}
        ):
            paths_lst.append(path)
    return sorted(paths_lst)
```

### Why recursive discovery?

The vLLM corpus is a repository with nested modules and documentation folders. `Path.rglob("*")` can discover supported files throughout the directory tree without hardcoding individual subdirectories.

### Why sort the paths?

`sorted(paths_lst)` supplies a deterministic file order for the same directory contents. This helps produce a predictable sequence of collected chunks and makes local debugging easier. **It does not guarantee byte-for-byte identical BM25 artifacts across every library version or environment.**

### What is included?

| Example | Discovered? | Reason |
|---|---|---|
| `pkg/server.py` | Yes | Python file |
| `docs/guide.md` | Yes | Markdown file |
| `notes/README.TXT` | Yes | Extension is lowercased |
| `images/chart.png` | No | Unsupported extension |
| `config/settings.json` | No | Unsupported extension |
| `scripts/` | No | Directory, not a file |

> [!IMPORTANT]
> `_discover_files()` does not itself exclude generated directories, virtual environments, or hidden folders. The **scope of `root_path` matters**. Point the indexer at the intended corpus directory, not indiscriminately at the whole project workspace.

---

## 4. Reading original files and collecting chunks

The method `_collect_chunks()` handles the hand-off from filesystem to `Chunker`:

```python
paths_lst = self._discover_files()

for path in tqdm(paths_lst, desc="Chunking", unit="file", leave=True):
    try:
        with path.open("r", encoding="utf-8", newline="") as file:
            text = file.read()
    except (UnicodeDecodeError, OSError) as e:
        logging.warning(f"WARNING: Failed to read file '{path}': {e}")
        continue
    chunk_lst.extend(self.chunker.chunk_file(text, str(path)))
```

### Preserving character offsets

The choice of `newline=""` is deliberate. Automatic newline conversion could transform `\r\n` into `\n`, changing character positions relative to the original source file.

```text
Original text: "A\r\nB"
Characters:     A  \r  \n  B
Indices:        0   1   2  3

With newline conversion: "A\nB"
Characters:           A  \n  B
Indices:              0   1  2
```

The `MinimalSource` offsets created by the chunker must identify characters in the **original file**, so preserving its line endings is important.

### Handling unreadable files

The indexer catches `UnicodeDecodeError` and `OSError` while opening or reading a file. It records a warning and continues with the remaining files.

This is intentionally different from silently treating an unreadable file as an empty file. However, a **warning means the corpus was not completely indexed**, so warnings should be reviewed before an evaluation.

`chunk_file()` errors are not caught by this `try` block: a failure inside chunking propagates rather than being quietly skipped.

### What does the progress bar measure?

`tqdm` reports **files processed during chunk collection**. It does not report the total duration of BM25 tokenization, indexing or saving. Those later stages have their own progress output where supported by `bm25s`.

---

## 5. The metadata contract: a `Chunk` contains two kinds of information

The indexer imports the `Chunk` model from `models.py`. Conceptually, a chunk contains:

```python
Chunk(
    source=MinimalSource(
        file_path="data/raw/example.py",
        first_character_index=100,
        last_character_index=240,
    ),
    text="...original source span...",
    index_text="...text used for retrieval...",
)
```

| Field | Role |
|---|---|
| `source.file_path` | Identifies the original file |
| `source.first_character_index` | Beginning of the exact source span |
| `source.last_character_index` | Exclusive end of that span |
| `text` | Original content for that chunk |
| `index_text` | Content passed to the BM25 tokenizer |

In the **current** `Chunker`, `index_text` is the same as `text`. Keeping the two fields separate in the model leaves the possibility of alternative indexing text, but **no additional headings, path tokens or synthesized context are currently appended by the indexer**.

The indexer collects every returned chunk into `self.chunks_lst`. If no chunks are collected, `build_index()` raises:

```python
ValueError("No valid chunks found to build the BM25 index.")
```

This avoids building an empty retrieval index.

---

## 6. Tokenizing the corpus

`build_index()` creates one string per chunk:

```python
corpus: list[str] = [chunk.index_text for chunk in self.chunks_lst]
corpus_tokens: Tokenized = bm25s.tokenize(
    corpus,
    show_progress=True,
    leave=True,
)
```

The key idea is that **one indexed document corresponds to one `Chunk`**, not to one complete source file.

```text
File A ──► Chunk A1 ──► tokenized BM25 document 0
       └─► Chunk A2 ──► tokenized BM25 document 1
File B ──► Chunk B1 ──► tokenized BM25 document 2
```

Why? A query normally needs a relevant passage or function, not an entire repository file. Ranking chunks also lets the `Searcher` return precise character spans.

### What the tokenizer does *not* guarantee

`bm25s.tokenize()` prepares terms for lexical retrieval. It does not mean the system understands the semantic meaning of Python code or can automatically match every paraphrase. The current call does not configure a custom tokenizer, language-specific analyzer or identifier splitting strategy. It uses the library defaults applicable to the installed `bm25s` version.

For the underlying retrieval theory, see [TF-IDF](../Study_RAG/understand_RAG/04-tf-idf.md) and [BM25](../Study_RAG/understand_RAG/05-bm25.md).

---

## 7. Building the BM25 index

The actual indexing code is short:

```python
self.bm25 = bm25s.BM25()
if self.bm25 is not None:
    self.bm25.index(corpus_tokens)
```

BM25 uses corpus statistics and term frequencies to assign relevance scores to documents for a query. In this application, each document is a chunk's `index_text`.

### Why BM25 in this project?

- It is a lexical retrieval method suited to technical words, symbols and identifiers.
- The current implementation does not require downloading a separate embedding model to build the search index.
- The resulting index can be persisted and reloaded by a different stage.

**Important:** this method only **builds** the retrieval index. It does not compute Recall@K, execute a search query or generate an answer.

### What is configured?

The code calls `bm25s.BM25()` **without explicit BM25 parameters**. It therefore depends on the library's defaults for its scoring variant and parameters; the documentation should not claim a custom `k1`, `b`, stemming rule or scoring variant.

---

## 8. Persisting the index *and* its chunk metadata

After indexing, each `Chunk` becomes a serializable dictionary:

```python
chunk_store: list[dict[str, Any]] = [
    chunk.model_dump() for chunk in self.chunks_lst
]

self.output_path.mkdir(parents=True, exist_ok=True)
self.bm25.save(str(self.output_path), corpus=chunk_store)
```

The `corpus=chunk_store` argument is essential. The saved corpus includes the metadata that identifies the source of each indexed item.

```mermaid
flowchart LR
    A[Chunk objects] --> B[Chunk.index_text]
    A --> C[Chunk.model_dump]
    B --> D[bm25s BM25 index]
    C --> E[Stored chunk corpus]
    D --> F[(Output directory)]
    E --> F
    F --> G[BM25.load with load_corpus=True]
    G --> H[Ranked chunk dictionaries]
    H --> I[MinimalSource references]
```

Without the saved chunk metadata, the search score alone would not tell the application **which original file and character span** to return.

### Why is the text stored as well?

The current `Chunk.model_dump()` includes `source`, `text` **and** `index_text`. This is a straightforward implementation because the stored corpus has the information required by the searcher, although it also duplicates chunk text in the persisted data.

The searcher currently reads `doc["source"]["file_path"]` and the two character offsets, rather than returning the full stored chunk.

### Are the output files fixed?

The indexer delegates the on-disk format and filenames to **`bm25s.BM25.save()`**. The project controls the directory, not the individual names created internally by the library. Therefore, documentation and tests should avoid hardcoding an assumed list of BM25 artifact filenames.

---

## 9. Using the index from the CLI

The real CLI entry point is `CLI.index()` in `src/cli.py`. It constructs a `Chunker`, creates an `Indexer`, calls `build_index()` and reports the measured time.

From the repository root, with the corpus prepared in `data/raw/`:

```bash
uv run python -m src index --max_chunk_size 2000
```

The CLI also accepts custom paths:

```bash
uv run python -m src index \
  --max_chunk_size 1500 \
  --root_path data/raw \
  --output_path data/processed
```

> [!WARNING]
> A different chunk size may produce different chunk boundaries, retrieval scores and source offsets. If I change chunking parameters, I must rebuild the index and evaluate the resulting search output again.

### What the CLI timer measures

The timer begins immediately before `indexer.build_index()` and ends immediately after it returns. This includes discovery, file reading, chunking, tokenization, BM25 indexing and saving. It does **not** include Python interpreter startup or earlier CLI setup.

The reported time is useful locally, but the project's evaluation environment may have different hardware and I/O performance.

### Reusing the index

After indexing, search commands load the saved data:

```python
self.bm25 = bm25s.BM25.load(
    str(self.index_path),
    load_corpus=True,
)
```

This call belongs to `Searcher.load_index()`, not to `Indexer`. The two modules are connected by the persisted BM25 corpus.

---

## 10. Design decisions and trade-offs

| Decision | Advantage | Trade-off |
|---|---|---|
| Only `.py`, `.md`, `.txt` | Clear, relevant corpus scope | Other file types are not searchable |
| Recursive discovery | Handles nested repositories | Directory scope must be chosen carefully |
| Sorted file list | Stable ingestion order | Sorting itself adds a small amount of work |
| UTF-8 + `newline=""` | Preserves source character positions | Non-UTF-8 files are skipped with a warning |
| Chunk-level indexing | More precise evidence spans | More indexed items than file-level retrieval |
| External `Chunker` | Separates responsibilities | Indexing requires chunker configuration |
| BM25S defaults | Simple, reproducible configuration | Limited analyzer customization |
| Save full `Chunk` dictionaries | Searcher retains source references | More disk space due to repeated stored text |
| Full index rebuild | Straightforward pipeline | No incremental update mechanism is implemented |

### A key trade-off: exact-match retrieval

Lexical BM25 is useful for source code, but a question phrased in different vocabulary may not share enough terms with the correct chunk. That is a retrieval-quality limitation of this approach, not a defect in the persistence code.

The current implementation does **not** include semantic embeddings or hybrid ranking. Those would be separate extensions rather than something implicitly provided by `bm25s`.

---

## 11. Errors and edge cases

The table below distinguishes **implemented behavior** from potential improvements.

| Situation | Actual behavior in `indexer.py` | Assessment |
|---|---|---|
| Missing corpus directory | Raises `FileNotFoundError` | Handled |
| Corpus path points to a file | Raises `NotADirectoryError` | Handled |
| No supported/valid chunks | Raises `ValueError` | Handled |
| Unreadable/invalid UTF-8 file | Logs warning, skips file | Handled, but coverage can be reduced |
| `.PY` / `.MD` / `.TXT` | Included after `.lower()` | Supported |
| Source file changes after indexing | Existing saved index is not automatically refreshed | Rebuild required |
| Output directory already contains an index | Calls `BM25.save()` on that directory | No explicit cleanup or transactional replacement logic |
| Disk full or permission denied while saving | No custom recovery in this module | Operational failure can propagate |
| Unexpected exception inside chunking | Not caught by the file-read `try/except` | Failure propagates |
| Invalid `chunker` object supplied directly | Constructor does not validate the object type | A later error is possible |

### Code-review notes

There is **no evident defect in the normal indexing sequence** based on the provided source. Three points deserve verification before submission:

1. **Unreadable files are skipped.** This helps complete indexing, but the resulting corpus may be incomplete. When checking Recall, review any warnings and confirm the intended file count.
2. **Index updates require a rebuild.** After changing the corpus or chunking strategy, an old on-disk index can be stale. The application currently has no incremental indexing or freshness checks.
3. **Saving is not transactional.** `BM25.save()` is called directly in the target directory. If saving fails partway through, the code does not perform an automatic rollback. This is worth knowing, but it does not justify redesigning a working project without a concrete failure.

These are robustness considerations, **not claims that the current project fails the subject**. Since the current retrieval approach passed the public Moulinette recall thresholds, changes to tokenization or chunking should be made carefully.

---

## 12. Useful tests to discuss in a defense

These are examples of checks worth running; they are **not a statement that every test already exists** in the project.

```python
from pathlib import Path
from src.chunking import Chunker
from src.indexer import Indexer

# Temporary corpus root containing a Python file and a Markdown file.
indexer = Indexer(
    root_path="data/raw",
    output_path="data/processed",
    chunker=Chunker(max_size=2000),
)

files = indexer._discover_files()
assert all(path.suffix.lower() in {".py", ".md", ".txt"}
                for path in files)
assert files == sorted(files)
```

For a proper isolated test, replace the example paths with a temporary directory (for example via pytest's `tmp_path`) instead of relying on the complete corpus.

Other checks to explain:

- The indexer refuses an invalid root directory.
- A deliberately undecodable file is skipped with a warning.
- All collected chunks have valid original-file offsets.
- A nonempty corpus produces a saved index that `Searcher.load_index()` can open.
- After re-indexing changed inputs, new search results correspond to the newly built corpus.

---

## 13. How this module connects to the others

```mermaid
flowchart TD
    M[models.py: Chunk and MinimalSource] --> C[chunking.py: Chunker]
    C --> I[indexer.py: Indexer]
    I --> B[(Saved BM25 index + chunk corpus)]
    B --> S[searcher.py: Searcher]
    S --> E[evaluation.py: Evaluator]
    S --> A[answer_generator.py: AnswerGenerator]
    CLI[cli.py] --> I
    CLI --> S
```

- **[Models](01-models.md)** define `Chunk` and `MinimalSource`.
- **[Chunking](02-chunking.md)** identifies spans and produces the data to index.
- **Searcher (next)** loads the saved BM25 corpus and converts ranked matches into references.
- **CLI** configures the indexer and measures its runtime.
- **Evaluation** measures whether those retrieval references match ground-truth sources.

### What I should remember for the defense

> **I index chunks, not whole files.** I preserve the original source offsets during reading and chunking, then store the BM25 index **together with the chunk metadata**. This is what lets retrieval return exact evidence spans rather than only similarity scores.
