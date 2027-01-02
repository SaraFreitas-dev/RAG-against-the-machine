# 02 — Chunking: Turning Source Files into Traceable Evidence

> **The central rule:** a retrieved chunk must be useful for search **and** point back to the exact characters in the original file. My `Chunker` is designed around both requirements.

> [!NOTE]
> **Implementation, not theory.** This page documents the actual behavior of `src/chunking.py`. For the underlying concepts, read [Chunking](../Study_RAG/understand_RAG/02-chunking.md) and the [chunking tools study notes](../Study_RAG/chunking_tools/).

## At a glance

| | My implementation |
|---|---|
| **Source** | `src/chunking.py` |
| **Class** | `Chunker` |
| **Input** | Original file text and its path |
| **Output** | `list[Chunk]` with text and exact source offsets |
| **Python** | AST for top-level structural boundaries; recursive splitting for oversized blocks |
| **Markdown** | LangChain's Markdown-aware recursive character splitter |
| **Other text** | Recursive character splitting using a custom separator order |
| **Maximum span** | Configurable, between 1 and **2,000 characters** |
| **Overlap** | `min(15, max_size // 6)` for recursive splitting |

---

## 1. Where chunking fits in my RAG

```mermaid
flowchart LR
    A[Original corpus file] --> B[Indexer reads text]
    B --> C[Chunker.chunk_file]
    C --> D{File extension}
    D -->|.py| E[Python AST boundaries]
    D -->|.md| F[Markdown-aware splitter]
    D -->|Other| G[Plain-text splitter]
    E --> H[Split oversized ranges]
    F --> I[Source ranges]
    G --> I
    H --> I
    I --> J[Build Chunk objects]
    J --> K[Indexer tokenizes index_text]
    K --> L[BM25 index]
```

The `Indexer` discovers `.py`, `.md` and `.txt` files and reads them using UTF-8 with `newline=""`. It then calls:

```python
chunks = self.chunker.chunk_file(text, str(path))
```

The **Indexer** decides which files enter the corpus. The **Chunker** decides how the content of each supplied file is divided. The Chunker also contains a fallback text strategy for extensions other than `.py` and `.md`, even though the current Indexer only discovers `.py`, `.md` and `.txt`.

### From file to evidence

```text
Original file
┌───────────────────────────────────────────────┐
│ import os                                     │
│                                               │
│ def first():                                  │
│     ...                                       │
│                                               │
│ def second():                                 │
│     ...                                       │
└───────────────────────────────────────────────┘
                │
                ▼
       (start, end) ranges
                │
                ▼
Chunk(
    source=MinimalSource(
        file_path=".../module.py",
        first_character_index=start,
        last_character_index=end,
    ),
    text=original_text[start:end],
    index_text=original_text[start:end],
)
```

Every chunk is tied to a **half-open interval** `[start, end)` in the original string. The stored text is exactly `text[start:end]`; offsets are not inferred later from a rewritten version of the text.

---

## 2. Entry point: choosing a strategy

The public method `chunk_file()` dispatches according to the file extension:

```python
def chunk_file(self, text: str, file_path: str) -> list[Chunk]:
    ranges: list[tuple[int, int]] = []
    path = Path(file_path)
    if path.suffix.lower() == ".py":
        ranges = self._chunk_python(text)
    elif path.suffix.lower() == ".md":
        ranges = self._chunk_markdown(text)
    else:
        ranges = self._chunk_text(text)
    return self._build_chunks(text, file_path, ranges)
```

This separation keeps the file-specific logic focused on returning **ranges**. The common `_build_chunks()` method is responsible for turning them into the Pydantic `Chunk` model.

### Why not use one splitter for everything?

| Content | Useful boundary | Risk of arbitrary character splitting |
|---|---|---|
| Python | An import group, function or class | Separates a definition from its body; mixes unrelated functions |
| Markdown | Headings, paragraphs and line breaks | Splits a section without regard to document structure |
| Plain text | Blank lines, lines, spaces | Breaks readable passages at unnatural positions |

**Design decision:** prefer structure where it is available, but retain a generic splitter as a fallback whenever a structural block exceeds the configured character limit.

---

## 3. Python strategy: use AST as a map, not as rewritten code

For `.py` files, the method `_chunk_python()` first asks `_get_python_boundaries()` for structural ranges, then applies `_split_large_range()` to each one:

```python
def _chunk_python(self, text: str) -> list[tuple[int, int]]:
    chunk_pieces: list[tuple[int, int]] = []
    blocks: list[tuple[int, int]] = self._get_python_boundaries(text)

    for start, end in blocks:
        chunk_pieces.extend(self._split_large_range(text, start, end))
    return chunk_pieces
```

The Python `ast` module parses code into a syntax tree. My implementation uses that tree **only to locate top-level structures**. It does *not* reconstruct Python code from the AST, because doing so could change whitespace, comments or character offsets.

### 3.1 Convert line numbers into character offsets

AST nodes expose line-based positions such as `lineno` and `end_lineno`, whereas the project's source references require **character-based positions**.

The helper `_get_line_offsets()` creates a lookup table:

```python
def _get_line_offsets(self, text: str) -> list[int]:
    line_starts: list[int] = [0]
    for line in text.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    return line_starts
```

Example:

```python
text = "a = 1\n\ndef f():\n    pass\n"
line_starts = [0, 6, 7, 16, 25]
```

```text
Character positions
0      6 7        16       25
│      │ │        │        │
a = 1↵ ↵def f():↵    pass↵
```

For an AST node starting on line `n` and ending on line `m`, the range is calculated with:

```python
start = line_starts[node.lineno - 1]
end = line_starts[node.end_lineno]
```

Because `line_starts` measures the **original Python string**, the result can be sliced directly from `text`.

> [!IMPORTANT]
> **Line endings matter.** The Indexer opens files with `newline=""` to avoid changing `\r\n` into `\n` during input. The offsets are consequently calculated against the text as read, preserving the original line ending characters.

### 3.2 Which AST nodes become boundaries?

The method recognizes these **top-level** node types:

| AST type | What it represents |
|---|---|
| `ast.Import` | `import pathlib` |
| `ast.ImportFrom` | `from pathlib import Path` |
| `ast.FunctionDef` | A regular function |
| `ast.AsyncFunctionDef` | An `async def` function |
| `ast.ClassDef` | A class definition |

The code iterates through `tree.body`, so nested methods are **not individually extracted as AST blocks**. A class is initially treated as one block; if it is too large, it is divided using the recursive splitter.

```mermaid
flowchart TD
    A[ast.parse Python file] --> B[Walk tree.body]
    B --> C{Recognized node?}
    C -->|Import| D[Group adjacent imports]
    C -->|Function / async function| E[Use function boundaries]
    C -->|Class| F[Use class boundaries]
    C -->|Other statement| G[Include via gaps or tail where applicable]
    D --> H[Character ranges]
    E --> H
    F --> H
    G --> H
    H --> I{Range exceeds max_size?}
    I -->|No| J[Keep range]
    I -->|Yes| K[Recursive split]
```

### 3.3 Group consecutive imports

Multiple consecutive top-level imports are combined rather than stored as many tiny chunks:

```python
# Actual grouping rule, simplified from the source
if is_import and previous_was_import:
    blocks[-1] = (blocks[-1][0], end)
```

```python
import os
import json
from pathlib import Path


def load_file(path):
    ...
```

The import statements form one structural block (subject to the size limit). The following function forms a separate block. If consecutive imports have comments or blank lines between them, the combined range can contain that intervening text as well.

This grouping keeps small imports together and reduces unnecessary fragmentation.

### 3.4 Keep decorators with their definitions

A decorated function should not lose its decorators:

```python
@staticmethod
def normalize(text: str) -> str:
    return text.lower()
```

When a recognized class or function has `decorator_list`, the implementation adjusts the start to the **first decorator line**:

```python
first_decorator_line = min(
    decorator.lineno for decorator in node.decorator_list
)
start = line_starts[first_decorator_line - 1]
```

Without this adjustment, the source range could omit behavior-defining annotations such as `@classmethod`, `@property` or custom decorators.

### 3.5 Include meaningful gaps and trailing content

Not every top-level statement is an import, function or class. A file may also contain module constants, assignments, conditionals and other statements.

For gaps before recognized nodes, the implementation checks:

```python
if start > previous_end:
    gap = text[previous_end:start]
    if gap.strip():
        blocks.append((previous_end, start))
```

After the last recognized node, it also includes a **non-whitespace tail**.

This helps avoid silently dropping meaningful material outside functions and classes. The exact gap may contain comments, assignments and intervening lines. Purely whitespace gaps or tails are skipped.

**Important distinction:** this is not a full walk of every AST node. Other top-level statements are recovered through these gaps or the tail, instead of each receiving a separate structural boundary.

### 3.6 Fallback for unparsable Python

A `.py` file may contain syntax that cannot be parsed by the Python interpreter running the project. In that case:

```python
except SyntaxError:
    return [(0, len(text))] if text else []
```

The entire file becomes one candidate range and is then recursively split if it is too large. A syntax error therefore does **not automatically stop indexing the whole corpus**.

---

## 4. Oversized Python blocks: the recursive fallback

AST boundaries are a preference, **not an exemption from the character limit**. Consider a class with hundreds of lines: keeping the entire class as one chunk would violate the configured maximum.

The method `_split_large_range()` checks the range first:

```python
if curr_size <= self.max_size:
    return [(start, end)]
```

Otherwise, it creates a `RecursiveCharacterTextSplitter` for the substring `text[start:end]`:

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=self.max_size,
    chunk_overlap=min(15, self.max_size // 6),
    length_function=len,
    add_start_index=True,
    strip_whitespace=False,
)
```

The splitter reports an offset **within the substring**. My code converts it back to a position in the original file:

```python
doc_start = start + chunk.metadata["start_index"]
doc_end = doc_start + len(chunk.page_content)
```

```text
Original file
0                    start                         end
│                     │                            │
├──── earlier text ───┼──── oversized function ────┤
                      │
                      ├── local offset: 0
                      ├──── local offset: 620
                      └──────── local offset: 1,180

Global chunk start = original block start + local chunk offset
```

The addition of `start` is critical: without it, chunks from later parts of the file would incorrectly point near character zero.

### Overlap: what is actually configured?

All three recursive splitting paths use:

```python
chunk_overlap = min(15, self.max_size // 6)
```

| `max_size` | Configured overlap |
|---:|---:|
| 30 | 5 characters |
| 100 | 15 characters |
| 500 | 15 characters |
| 2,000 | 15 characters |

This is the **splitter's configured overlap**, not a guarantee that every pair of final chunks overlaps by exactly that amount. Separator choices and the splitter's merging behavior can change the actual overlap.

For Python, **two distinct AST blocks are not deliberately overlapped with each other**. Overlap is configured only when a block has to be recursively subdivided.

---

## 5. Markdown strategy: split at document-friendly separators

For `.md`, the code uses a language-aware splitter:

```python
splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size=self.max_size,
    chunk_overlap=min(15, self.max_size // 6),
    length_function=len,
    add_start_index=True,
    strip_whitespace=False,
)
chunks = splitter.create_documents([text])
```

Instead of parsing Markdown into a complete syntax tree, LangChain chooses a Markdown-oriented separator hierarchy. The goal is to preserve natural document structure **when the size constraint allows it**.

```text
# Installation

Introductory paragraph...

## Requirements

Details...

## Running

Command examples...
```

The splitter tries to keep coherent sections and paragraphs together, falling back to smaller boundaries when a section is too long. **A heading is not guaranteed to remain with all the content under it**: the limit of `max_size` still applies.

The returned `Document` metadata supplies `start_index`, which becomes the original source range:

```python
doc_start = chunk.metadata["start_index"]
doc_end = doc_start + len(chunk.page_content)
```

### Why `strip_whitespace=False`?

The project must preserve the exact relationship between a chunk's content and its original offsets. Turning on whitespace stripping could remove leading or trailing characters from the chunk content and make it less transparent how the span maps back to the corpus.

In this implementation, the stored chunk text comes directly from `text[start:end]`, and the source offsets are based on the splitters' reported positions.

---

## 6. Plain-text strategy: custom separator order

For plain text and any other extension passed directly to `chunk_file()`, `_chunk_text()` uses:

```python
separators=["\nclass ", "\ndef ", "\n\n", "\n", " ", ""]
```

The sequence is a **priority order**, not a regex and not a Python parser:

1. Prefer splitting around text that resembles a class declaration.
2. Then around text that resembles a function declaration.
3. Then at blank lines.
4. Then at line breaks.
5. Then at spaces.
6. Finally, at individual characters if needed.

This is useful for source-like plain text, but it does not identify real Python syntax. For `.py` files, the AST-based method takes precedence.

---

## 7. Build the final `Chunk` objects

All strategies return a list of `(start, end)` pairs. The shared `_build_chunks()` method constructs Pydantic objects:

```python
source = MinimalSource(
    file_path=file_path,
    first_character_index=start,
    last_character_index=end,
)
chunks.append(
    Chunk(
        source=source,
        text=text[start:end],
        index_text=text[start:end],
    )
)
```

The `MinimalSource` model checks that offsets are non-negative, ordered, and no wider than **2,000 characters**. The `Chunker` constructor additionally restricts `max_size` to the range **1–2,000**.

### `text` versus `index_text`

The `Chunk` model has two fields, allowing the system to *eventually* separate original text from search-oriented text. **In the current implementation, they are identical.**

```text
chunk.text       = original_text[start:end]
chunk.index_text = original_text[start:end]
```

There is **no extra path prefix, heading injection, identifier expansion or other enrichment** applied by the Chunker today. The Indexer tokenizes `index_text` as provided. This distinction matters when explaining the real implementation during evaluation.

---

## 8. Example: tracing one Python file

Consider a short source file:

```python
import math
from pathlib import Path

PI = math.pi


def area(radius: float) -> float:
    return PI * radius * radius


class Circle:
    def __init__(self, radius: float):
        self.radius = radius
```

With a sufficiently large `max_size`, `_get_python_boundaries()` aims to identify:

| Candidate block | Why it is grouped |
|---|---|
| Imports | Consecutive top-level imports are merged |
| `PI = math.pi` and intervening content | Non-whitespace gap before the next recognized node |
| `area(...)` | A top-level function |
| `class Circle` | A top-level class; its method remains inside the class block |

If the class exceeds `max_size`, it is recursively divided. For every emitted span, `_build_chunks()` stores its original file path and exact start/end characters.

> [!TIP]
> **How to inspect the result during development:** print each chunk's offsets and compare `chunk.text` with `original[chunk.source.first_character_index:chunk.source.last_character_index]`. They should match exactly.

---

## 9. Design decisions and trade-offs

| Decision | Why I chose it | Cost / limitation |
|---|---|---|
| Use AST for Python | Prefer semantic boundaries such as functions and classes | Large classes still need recursive splitting |
| Only walk top-level AST nodes | Keeps the boundary logic relatively simple | Individual class methods are not isolated by AST |
| Merge consecutive imports | Avoid many tiny chunks | An import group can still grow too large |
| Include non-whitespace gaps | Preserve meaningful top-level content | The gaps are not separately classified by AST |
| Fall back on syntax errors | Keep indexing useful even for unparsable files | Loses AST-level boundaries for those files |
| Track offsets against original text | Produces source references suitable for retrieval evaluation | Requires careful handling of newline and substring offsets |
| Keep `text == index_text` | Simple, transparent, no accidental changes to evidence | No extra lexical context for identifiers or file paths |
| Small recursive overlap | Retains a little neighboring context | Actual overlap depends on splitting behavior |

### What this implementation does **not** do

- It does not recursively parse classes to extract every method as a separate AST unit.
- It does not use embeddings to choose chunk boundaries.
- It does not add headers, paths or class names to `index_text`.
- It does not promise that every character, comment or blank line becomes a searchable chunk. Whitespace-only gaps and tails are intentionally omitted.
- It does not guarantee that each function or Markdown heading remains intact when it exceeds the character limit.

These are important boundaries of the **current code**, rather than missing features that should be assumed.

---

## 10. Validation checklist: what I would test

These checks focus on **invariants**: properties that should remain true even when the file content changes.

| Test | Expected property |
|---|---|
| Empty Python file | Returns an empty list |
| File containing only whitespace | No meaningful trailing range for the Python AST path |
| Ordinary Python functions | Function boundaries come from `ast` |
| Decorated function | Decorator included in its source range |
| Consecutive imports | Grouped into one initial candidate block |
| Top-level assignment | Retained in a gap or tail when meaningful |
| Invalid Python syntax | Falls back to a range covering the input, then respects `max_size` |
| Oversized class/function | Recursively divided into chunks at most `max_size` characters |
| Markdown or `.txt` | Uses the appropriate recursive strategy |
| Windows-style line endings | Offsets still reference the original string |
| Every returned chunk | `chunk.text == original[start:end]` |
| Every returned chunk | `end - start <= max_size` and `start >= 0` |

A small local test can verify the two essential invariants:

```python
from src.chunking import Chunker

sample = "import os\n\ndef hello():\n    return 'hi'\n"
chunks = Chunker(max_size=20).chunk_file(sample, "sample.py")

for chunk in chunks:
    start = chunk.source.first_character_index
    end = chunk.source.last_character_index
    assert chunk.text == sample[start:end]
    assert end - start <= 20
```

This is a **suggested test**, not a claim that the test suite already contains this exact case.

### Code-review notes

I did not find an obvious logic error in the normal flow from `chunk_file()` to `_build_chunks()` based on this source alone, but there are useful cases to check:

1. **Very small `max_size` values.** The constructor permits values as low as 1, so it is worth exercising `max_size=1`, `2`, and `3` across all strategies.
2. **Files with unusual Python syntax or encoding.** `SyntaxError` is handled; other unexpected parser errors are not explicitly caught in `_get_python_boundaries()`.
3. **Content coverage.** The Python strategy intentionally skips whitespace-only gaps; verify that this is acceptable for the corpus and grading requirements.
4. **Structural trade-offs.** For large classes, recursive character splitting can separate related methods. That is a retrieval-quality trade-off, not by itself a correctness error.

> [!CAUTION]
> **Do not change chunking casually after passing the Moulinette.** A new boundary rule can move character offsets and alter Recall@5. The reported public-dataset results were **83.0% for documentation** and **52.5% for code**, so any structural change should be followed by index rebuilding and a fresh evaluation.

---

## 11. How this module connects to the others

```mermaid
flowchart LR
    M[models.py\nChunk + MinimalSource] --> C[chunking.py\nChunker]
    C --> I[indexer.py\nchunk collection + BM25 indexing]
    I --> S[searcher.py\nranked sources]
    S --> E[evaluation.py\nRecall@K]
    S --> A[answer_generator.py\ncontext for Qwen]
```

- **[Data models](01-models.md):** define `Chunk` and `MinimalSource`, including source span validation.
- **Indexer (planned):** reads supported files, calls `chunk_file()` and indexes `chunk.index_text`.
- **Searcher (planned):** retrieves indexed chunks and returns source references.
- **Evaluator (planned):** judges how well retrieved source ranges match reference evidence.

### The idea to remember for the defense

**AST helps me choose meaningful boundaries; original character offsets make those boundaries verifiable.** The recursive splitters ensure that even oversized code blocks or documents remain within the 2,000-character constraint. Those three ideas — **structure, traceability, and bounded size** — are the core of my chunking design.
