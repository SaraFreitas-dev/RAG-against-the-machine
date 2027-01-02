# 01 — Data Models: The Contracts Between RAG Stages

> **One pipeline, one shared language.** Before indexing a file, retrieving a source or evaluating an answer, my RAG needs a consistent way to describe **where text came from**, **what question was asked** and **what the system returned**. That is the purpose of `src/models.py`.

> [!NOTE]
> **This is an implementation guide, not a Pydantic tutorial.** To study `BaseModel`, `Field` and validators separately, see [Pydantic in practice](../Study_RAG/understand_RAG/09-pydantic.md). This page explains the exact models and rules used by my project.

## At a glance

| | Implementation |
|---|---|
| **Source file** | `src/models.py` |
| **Main tool** | Pydantic `BaseModel` |
| **Core reference** | `MinimalSource` |
| **Question types** | `UnansweredQuestion` and `AnsweredQuestion` |
| **Retrieval output** | `MinimalSearchResults` inside `StudentSearchResults` |
| **Answer output** | `MinimalAnswer` inside `StudentSearchResultsAndAnswer` |
| **Main benefit** | Shared validated structures between chunking, retrieval, generation, evaluation and CLI |

## The big picture: how the models fit together

```mermaid
flowchart TD
    S[MinimalSource\nfile path + character offsets] --> C[Chunk\nsource + text + index_text]
    S --> AQ[AnsweredQuestion\nquestion + reference sources + answer]
    UQ[UnansweredQuestion\nquestion_id + question] --> AQ
    UQ --> RD[RagDataset\nrag_questions]
    AQ --> RD
    S --> MSR[MinimalSearchResults\nquestion + retrieved_sources]
    MSR --> SSR[StudentSearchResults\nsearch_results + k]
    MSR --> MA[MinimalAnswer\nsearch result + answer]
    MA --> SSRA[StudentSearchResultsAndAnswer\nsearch_results + k]
```

This diagram illustrates **inheritance and composition**, not execution order. Inheritance means that an answered question has the fields of an unanswered question *plus* answer data; composition means a chunk *contains* a source reference.

## 1. `MinimalSource`: an address inside the original file

```python
class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)

    @model_validator(mode='after')
    def check_range(self) -> Self:
        if self.last_character_index < self.first_character_index:
            raise ValueError(
                "Index error: last_character_index < first_character_index"
            )
        if self.last_character_index - self.first_character_index > 2000:
            raise ValueError("Index error: Source wider than 2000 characters")
        return self
```

The model does **not** store the source text. Instead, it stores the information required to recover a span from a file:

```text
File: data/raw/vllm-0.10.1/example.py

           0                       20                 36
           |                       |                  |
Original:  ... previous text ... [ selected excerpt ) ...
                                   ^ first index      ^ last index
```

The interval is **half-open**: `[first_character_index, last_character_index)`. The first character is included; the last index is excluded. Its length is therefore:

```python
length = last_character_index - first_character_index
```

For example:

```python
source = MinimalSource(
    file_path="data/raw/vllm-0.10.1/example.py",
    first_character_index=20,
    last_character_index=36,
)
```

This describes a **16-character span**; it does not assert that the file exists or that the file is at least 36 characters long.

### What my validator actually guarantees

| Rule | Enforced? | How? |
|---|---|---|
| Start and end are non-negative | Yes | `Field(ge=0)` |
| End is not before start | Yes | `check_range()` |
| Span is at most 2,000 characters | Yes | `check_range()` |
| Start and end are different | **No** | An empty span currently passes |
| File path is non-empty | **No** | `file_path` is just `str` |
| File exists and contains this span | **No** | Requires checking the corpus separately |

> [!IMPORTANT]
> **Source validity has two levels.** Pydantic validates a *well-formed reference*. The real corpus and the external grader determine whether it is a *correct reference*. That distinction is important because Recall@K compares **actual character ranges in actual files**.

## 2. `Chunk`: searchable text linked to its origin

```python
class Chunk(BaseModel):
    source: MinimalSource
    text: str
    index_text: str
```

There are three different responsibilities:

| Field | Role |
|---|---|
| `source` | Locate the exact original characters |
| `text` | Keep the chunk's original content |
| `index_text` | Provide the text indexed by BM25 |

In **my current `chunking.py`**, `text` and `index_text` are both assigned the same original slice:

```python
Chunk(
    source=source,
    text=text[start:end],
    index_text=text[start:end],
)
```

The separate `index_text` field allows the code to express the distinction between *source content* and *searchable representation*, even though I am not adding extra metadata to it at the moment. The `Chunk` model itself does **not** enforce that its text matches the offsets or that the text length stays under 2,000 characters; `Chunker` is responsible for producing appropriate chunks.

## 3. Questions and reference answers

```python
class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str
```

An `UnansweredQuestion` only needs an ID and a question. If an ID is omitted, its default factory generates a UUID **when a model instance is created**.

An `AnsweredQuestion` inherits both fields and adds:

- `sources`: reference source spans that support the expected answer.
- `answer`: the reference answer text.

Example of the **shape**, with illustrative values:

```json
{
  "question_id": "example-question-001",
  "question": "Where is this function defined?",
  "sources": [
    {
      "file_path": "data/raw/vllm-0.10.1/example.py",
      "first_character_index": 20,
      "last_character_index": 36
    }
  ],
  "answer": "The function is defined in example.py."
}
```

The real public datasets supply their own question IDs and reference sources; they are not generated by this example.

### `RagDataset`: one envelope for questions

```python
class RagDataset(BaseModel):
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]
```

Both kinds of question share the same top-level JSON structure:

```json
{
  "rag_questions": [
    {
      "question_id": "example-question-001",
      "question": "Where is this function defined?"
    }
  ]
}
```

That shared envelope is useful for the CLI. `search_dataset` reads questions from a `RagDataset`, while `Evaluator.evaluate()` reads a `RagDataset` and **additionally checks** that every question is actually an `AnsweredQuestion`.

> [!NOTE]
> The union annotation does not, by itself, mean the file contains *only* answered questions or *only* unanswered questions. That distinction is checked by the code that consumes the dataset when necessary.

## 4. Search results: what retrieval returns

```python
class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int = Field(ge=0)
```

`MinimalSearchResults` describes one question and its ranked source references. `StudentSearchResults` collects multiple question results and records the requested `k`.

An abbreviated example:

```json
{
  "search_results": [
    {
      "question_id": "example-question-001",
      "question": "Where is this function defined?",
      "retrieved_sources": [
        {
          "file_path": "data/raw/vllm-0.10.1/example.py",
          "first_character_index": 20,
          "last_character_index": 36
        }
      ]
    }
  ],
  "k": 10
}
```

The `retrieved_sources` list preserves the order returned by `Searcher.search()`: the first result is the highest-ranked BM25 match. `k` is the requested retrieval depth; **Pydantic does not enforce that every question has exactly `k` sources**.

### Where this model is used

```mermaid
flowchart LR
    A[Questions JSON] --> B[CLI.search_dataset]
    B --> C[Searcher.search]
    C --> D[MinimalSource list]
    D --> E[MinimalSearchResults]
    E --> F[StudentSearchResults]
    F --> G[JSON file]
    G --> H[Evaluator or Moulinette]
```

In `cli.py`, the result is serialized with the actual Pydantic method:

```python
f.write(student_results.model_dump_json(indent=4))
```

In `evaluation.py`, the JSON is parsed and validated with:

```python
student_search = StudentSearchResults.model_validate_json(student_json)
```

This reduces hand-written JSON assembly and ensures that expected fields and nested source references follow the declared schema.

## 5. Generated answers: extending a search result

```python
class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: List[MinimalAnswer]
    k: int = Field(ge=0)
```

This is a deliberate reuse of the retrieval contract. A `MinimalAnswer` carries **the same question, the same source references, and one additional answer string**.

```text
MinimalSearchResults
├── question_id
├── question
└── retrieved_sources
       │
       ▼
MinimalAnswer
├── question_id
├── question
├── retrieved_sources
└── answer                    ← generated with Qwen
```

`answer_dataset` consumes a `StudentSearchResults` file and writes a `StudentSearchResultsAndAnswer` file. In my current CLI, an empty question or an absence of retrieved sources is handled before attempting model generation, so such entries can still receive a meaningful fallback answer string.

## 6. Why use inheritance and nested models?

Three design choices are especially helpful here:

1. **One source contract everywhere.** The same `MinimalSource` type is used by chunking, reference datasets, retrieval outputs and evaluation. I do not have to reinterpret offsets in each module.
2. **Inheritance avoids duplicated question fields.** `AnsweredQuestion` extends `UnansweredQuestion`; `MinimalAnswer` extends `MinimalSearchResults`.
3. **Nested validation catches malformed structures early.** For example, a negative character offset is rejected while constructing a nested `StudentSearchResults`, before the evaluator attempts to compare spans.

The trade-off is that **schema validation is not full semantic validation**. A structurally valid result can still reference the wrong file, retrieve irrelevant text or contain an unsupported generated answer.

## 7. Examples of validation failures

These examples exercise the rules that actually exist in the source code:

```python
from pydantic import ValidationError
from src.models import MinimalSource

try:
    MinimalSource(
        file_path="example.py",
        first_character_index=30,
        last_character_index=20,  # invalid order
    )
except ValidationError as error:
    print(error)
```

The model also rejects a range longer than 2,000 characters:

```python
MinimalSource(
    file_path="example.py",
    first_character_index=0,
    last_character_index=2001,  # validation error
)
```

And `StudentSearchResults(k=-1, search_results=[])` is invalid because `k` has `ge=0`.

By contrast, the following currently **passes** the `MinimalSource` validator:

```python
MinimalSource(
    file_path="",
    first_character_index=12,
    last_character_index=12,
)
```

It is a valid instance of the *current Python schema*, but not necessarily a meaningful source in the RAG corpus.

## 8. Code review notes — improvements I would consider

These are **potential robustness improvements**, not proven failures of your retrieval results or the Moulinette evaluation.

| Observation in current code | Why it matters | Possible improvement |
|---|---|---|
| `MinimalSource` accepts zero-length spans | An empty source is usually not useful evidence | Require `last_character_index > first_character_index` if the subject's required format permits it |
| `file_path` can be `""` | A structurally valid reference cannot locate a file | Add a non-empty path constraint or a validator |
| `question` can be empty or whitespace-only | A question with no content is not useful for retrieval | Validate at the input boundary; the current CLI already handles empty questions in answer generation |
| `k >= 0` but result count is not tied to `k` | A JSON document can claim `k=10` while containing fewer results | Check consistency in the CLI/evaluator where appropriate, allowing legitimately short result lists |
| Source offsets are not checked against file length | Pydantic cannot know the corpus's current contents | Validate against the original file at the point where it is read, if needed |

**My preference:** leave the models unchanged while the public recall results are passing, unless a test demonstrates that one of these edge cases can cause an evaluation or usability problem. Stronger validation should come with explicit tests and awareness of the formats expected by the 42 tools.

## 9. Where these models appear in the rest of the project

| Module | Models it directly relies on | Purpose |
|---|---|---|
| `chunking.py` | `MinimalSource`, `Chunk` | Build correctly located corpus chunks |
| `indexer.py` | `Chunk` | Index and persist chunk metadata |
| `searcher.py` | `MinimalSource` | Return only ranked source references |
| `answer_generator.py` | `MinimalSource` | Recover excerpts from the original files |
| `evaluation.py` | `RagDataset`, `StudentSearchResults`, `AnsweredQuestion`, `MinimalSource` | Parse and compare retrieval with reference sources |
| `cli.py` | Dataset and output models | Validate inputs and write compatible JSON outputs |

> [!TIP]
> **For the 42 defense:** be able to explain why an offset is a *character* index rather than a line number; why the maximum span is 2,000; why `Chunk` contains both `text` and `index_text`; and why a valid JSON schema does **not** mean the retrieved source is relevant.

---

### Continue reading

**Next (planned):** `02-chunking.md` — how Python AST boundaries, Markdown splitting and exact character offsets produce the `Chunk` objects described here.

**Back:** [`00 — Implementation Overview`](00-overview.md) · [Study: Pydantic in practice](../Study_RAG/understand_RAG/09-pydantic.md)
