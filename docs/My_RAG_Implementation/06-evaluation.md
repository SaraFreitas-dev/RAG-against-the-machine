# 06 — Evaluation: Measuring Whether Retrieval Finds the Right Evidence

> **The Evaluator is the verification stage of my RAG.** It compares the source references returned by my Searcher with the expected source references in an answered dataset. It uses **Intersection over Union (IoU)** to determine whether two character spans match, then calculates **Recall@K** to measure retrieval quality.

> [!NOTE]
> **Implementation, not theory.** This page documents the actual [`src/evaluation.py`](../../src/evaluation.py) in my project. To study the metrics independently of this implementation, see [Evaluation: Recall@K and IoU](../Study_RAG/understand_RAG/07-evaluation.md). The **42 Moulinette is a separate executable**; my RAG does not import it.

## At a glance

| | My implementation |
|---|---|
| **Source file** | `src/evaluation.py` |
| **Main class** | `Evaluator` |
| **Main public method** | `evaluate(student_search_results_path, dataset_path)` |
| **Private helpers** | `_calculate_iou()` and `_calculate_recall()` |
| **Input A** | Search-result JSON validated as `StudentSearchResults` |
| **Input B** | Ground-truth JSON validated as `RagDataset` with `AnsweredQuestion` entries |
| **Source identity** | Exact `file_path` plus a character interval |
| **Matching rule** | Same path and IoU **≥ 0.05** |
| **Reported cutoffs** | Available values among `1`, `3`, `5`, `10`, and the JSON's `k` |
| **Return value** | `tuple[int, dict[int, float]]`: question count and mean Recall@K |
| **User-facing command** | `uv run python -m src evaluate ...` |

---

## 1. Where evaluation fits in my RAG

The evaluation path stops **after retrieval**. There is no need to load Qwen, rebuild the index, or generate answers to calculate Recall@K.

```mermaid
flowchart TD
    A[Questions from UnansweredQuestions dataset] --> B[Searcher: top-k BM25 results]
    B --> C[StudentSearchResults JSON]
    D[AnsweredQuestions dataset: reference sources] --> E[Evaluator]
    C --> E
    E --> F[Validate JSON and question IDs]
    F --> G[Compare path + character spans]
    G --> H[Calculate IoU]
    H --> I[Count matched references at each K]
    I --> J[Average per-question recall]
    J --> K[Recall@1 / @3 / @5 / @10]
    K --> L[CLI: print results]
```

This separation lets me change or test retrieval independently from answer generation.

**A crucial distinction:** this evaluator measures *whether the correct evidence was retrieved*. It does **not** judge whether a generated answer is fluent, correct, grounded, or complete.

---

## 2. The two JSON files and their data contracts

The evaluator reads two existing files. It does **not** perform a search or create the search-results file itself.

### Student search results

Produced by `search_dataset` and validated with `StudentSearchResults`:

```json
{
  "search_results": [
    {
      "question_id": "example-001",
      "question": "Where is the feature implemented?",
      "retrieved_sources": [
        {
          "file_path": "data/raw/example/module.py",
          "first_character_index": 100,
          "last_character_index": 300
        }
      ]
    }
  ],
  "k": 10
}
```

*The paths, IDs and spans in this example are illustrative.* The order of `retrieved_sources` matters: the first item is the highest-ranked result.

### Answered reference dataset

Validated with `RagDataset`. Each question must be an `AnsweredQuestion` containing the expected `sources`:

```json
{
  "rag_questions": [
    {
      "question_id": "example-001",
      "question": "Where is the feature implemented?",
      "sources": [
        {
          "file_path": "data/raw/example/module.py",
          "first_character_index": 110,
          "last_character_index": 290
        }
      ],
      "answer": "An example ground-truth answer."
    }
  ]
}
```

The `answer` field is part of the dataset model, but **my Recall@K algorithm does not compare the answer text**.

Both JSON formats rely on `MinimalSource`, which validates non-negative, ordered character offsets and a maximum source-span length of 2,000 characters.

See [01 — Models](01-models.md) for the complete contracts and their limitations.

---

## 3. Loading and validating the evaluation inputs

My `Evaluator.evaluate()` begins by turning the two path strings into `Path` objects and checking that they identify existing files:

```python
st_path = Path(student_search_results_path)
dts_path = Path(dataset_path)
if not st_path.is_file():
    print(f"Error: file {student_search_results_path} not found.")
    raise SystemExit(1)
if not dts_path.is_file():
    print(f"Error: file {dataset_path} couldn't be found.")
    raise SystemExit(1)
```

It then reads both as UTF-8 and validates their JSON with Pydantic:

```python
student_search = StudentSearchResults.model_validate_json(student_json)
rag_dataset = RagDataset.model_validate_json(answered_json)
```

The reference dataset must contain **only answered questions** for evaluation. That is important because the generic `RagDataset` model also permits `UnansweredQuestion` entries.

### Consistency checks before scoring

| Check | Why it matters | Behavior in my code |
|---|---|---|
| Non-empty search results | There is no meaningful collection to average | Raises `ValueError` |
| Non-empty answered dataset | Recall needs ground truth | Prints an error and exits |
| Every reference entry is an `AnsweredQuestion` | Each question needs expected sources | Prints an error and exits |
| No repeated reference question IDs | A dictionary would otherwise overwrite duplicates | Raises `ValueError` |
| No repeated student question IDs | Prevents counting a question more than once | Raises `ValueError` |
| Exact equality of question-ID sets | The two files must describe the same questions | Raises `ValueError` |

The evaluator matches records by **`question_id`**, not by their position in the file. The wording of the question is retained in the JSON but is **not compared** between the two files.

```mermaid
flowchart TD
    A[Read both JSON files] --> B[Pydantic validation]
    B --> C{Answered reference questions?}
    C -- No --> X[Stop with error]
    C -- Yes --> D{Student results non-empty?}
    D -- No --> X
    D -- Yes --> E{Duplicate IDs?}
    E -- Yes --> X
    E -- No --> F{Same question-ID sets?}
    F -- No --> X
    F -- Yes --> G[Evaluate Recall@K]
```

---

## 4. IoU: matching two references to original text

A retrieved source is not required to have *exactly* the same offsets as its reference. Instead, the evaluator asks how much the two intervals overlap.

My helper begins by requiring an **exact file-path match**:

```python
if source_a.file_path != source_b.file_path:
    return 0.0
```

Two identical spans in **different files** are not considered a match.

For spans inside the same file, my code calculates:

```python
start = max(
    source_a.first_character_index,
    source_b.first_character_index
)
end = min(
    source_a.last_character_index,
    source_b.last_character_index
)
intersection = max(0, end - start)

size_a = source_a.last_character_index - source_a.first_character_index
size_b = source_b.last_character_index - source_b.first_character_index
union = (size_a + size_b) - intersection
if union == 0:
    return 0.0
return intersection / union
```

Mathematically:

\[
\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A|+|B|-|A\cap B|}
\]

### A concrete interval example

Suppose the ground-truth reference is `[100, 300)` and the retrieved span is `[280, 480)` in the **same file**:

```text
Character positions
100                    280  300                   480
 |----------------------|----|----------------------|
 [      reference       =====]
                        [====== retrieved =========]
                        ^^^^^^
                        overlap: 20 characters
```

| Quantity | Calculation | Value |
|---|---|---:|
| Reference length | `300 − 100` | 200 |
| Retrieved length | `480 − 280` | 200 |
| Intersection | `300 − 280` | 20 |
| Union | `200 + 200 − 20` | 380 |
| IoU | `20 / 380` | **0.0526** |

Because **0.0526 ≥ 0.05**, the evaluator considers the reference *found*.

If the retrieved interval started at `290`, the intersection would be only 10 characters, producing IoU `10 / 390 ≈ 0.0256`, which **would not** pass the threshold.

> [!IMPORTANT]
> **The match criterion is intentionally permissive.** IoU ≥ 0.05 means that a relatively small overlap can be sufficient. It checks source localization, not whether the retrieved passage contains enough information to answer the question.

### Boundary behavior

- Both spans use **character offsets**, not line numbers or tokens.
- The interval formula treats the end offset as **exclusive**: `[start, end)`.
- Touching intervals with no shared characters have IoU `0`.
- A different `file_path` gives IoU `0`, even when the text is similar.
- Two empty intervals produce a zero union and therefore IoU `0` in my implementation.

---

## 5. Recall@K for one question

The second helper asks how many **reference sources** were found among the first `k` retrieved sources.

Here is the essential loop from my code:

```python
match_counter: int = 0
for ref in reference_sources:
    for retrieved in retrieved_sources[:k]:
        if self._calculate_iou(ref, retrieved) >= 0.05:
            match_counter += 1
            break
return match_counter / len(reference_sources)
```

The `break` ensures that one reference is counted **at most once**, even if several retrieved spans overlap it.

### Example: two expected sources

Suppose one question has two ground-truth references:

- Reference A — successfully matched in the top five.
- Reference B — no matching retrieved span in the top five.

Then:

\[
\operatorname{Recall@5}=\frac{1\text{ reference found}}{2\text{ expected references}}=0.5
\]

The value would be `0.5`, or **50%**, for that one question.

**This is reference-level recall per question**, not simply a binary “question right / question wrong” metric.

### Why K changes the result

```text
Ranked retrieval results

Top 1:   [source A]                             Recall@1
Top 3:   [source A, source B, source C]         Recall@3
Top 5:   [A, B, C, D, E]                       Recall@5
Top 10:  [A, B, C, D, E, F, G, H, I, J]        Recall@10
```

As `k` increases, the evaluator considers more retrieved candidates. Since it uses a prefix of the same ranked list, **Recall@K cannot decrease for a single question** under the current matching logic.

### Edge behavior in my implementation

- If `k < 0`, `_calculate_recall` raises `ValueError`.
- If a question has no reference sources, `_calculate_recall` returns `0.0`.
- If `k = 0`, the slice `retrieved_sources[:0]` is empty, so the helper returns zero for a question with references.
- There is **no one-to-one assignment** between retrieved spans and reference spans: one retrieved span can satisfy more than one overlapping reference if the reference dataset contains such spans. This is worth knowing when explaining the scoring rule.

---

## 6. Averaging over all questions

The public `evaluate()` method creates a `question_id → answered question` dictionary, then evaluates the student questions for several K values.

The K values are chosen from:

```python
max_k = student_search.k
if max_k == 0:
    return len(student_search.search_results), {0: 0.0}

k_values = sorted({
    k for k in [1, 3, 5, 10, max_k]
    if 0 < k <= max_k
})
```

For a result file with `k=10`, this produces **`[1, 3, 5, 10]`**. For a file with `k=7`, it produces **`[1, 3, 5, 7]`**.

For every K, my implementation loops over every question with a `tqdm` progress bar:

```python
for k in k_values:
    recall_values: list[float] = []
    for result in tqdm(
        student_search.search_results,
        desc=f"Evaluating Recall@{k}",
        unit="question"
    ):
        ref = ref_questions.get(result.question_id)
        ref_sources = ref.sources
        retrieved_sources = result.retrieved_sources
        recall_values.append(self._calculate_recall(
            ref_sources, retrieved_sources, k
        ))

    average_recalls[k] = sum(recall_values) / len(recall_values)
```

The final reported metric is the **arithmetic mean of the per-question recall values**:

\[
\operatorname{MeanRecall@K}=\frac{1}{N}\sum_{i=1}^{N}\operatorname{Recall@K}(q_i)
\]

### Why averaging per question matters

Consider three questions:

| Question | Correct references found / expected | Recall@5 |
|---|---:|---:|
| A | 1 / 1 | 100% |
| B | 1 / 2 | 50% |
| C | 0 / 1 | 0% |
| **Mean** | — | **50%** |

Each question contributes **one recall score** to the final mean, irrespective of how many reference sources it has. This is different from pooling all matched references across the whole dataset.

The function returns both the **number of evaluated questions** and a dictionary of results:

```python
# Illustrative return shape, not an actual run:
(
    3,
    {1: 0.33, 3: 0.50, 5: 0.50, 10: 0.67}
)
```

---

## 7. Running my local Evaluator

The CLI exposes the evaluator through `python -m src evaluate`. It receives a **generated search-results JSON** and the **answered reference JSON**.

### Step 1 — Produce search results

First build the index if it does not exist. Then generate the search results:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### Step 2 — Run my evaluator for documentation

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

### Step 3 — Run the same workflow for code

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
```

The CLI prints the question count, each calculated Recall@K, and the total local evaluation time. It catches `ValidationError`, `OSError`, and `ValueError` and exits with an error message for those failures.

**Why have a local evaluator?** It provides a fast, reproducible feedback loop while developing chunking and retrieval. The official Moulinette remains the external validation tool.

---

## 8. Cross-checking with the official 42 Moulinette

After the JSON files have been produced, the independently provided Moulinette can be run with:

**Documentation:**

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

**Code:**

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k 10 --max_context_length 2000
```

These commands are **not executed inside `evaluation.py`**. The official tool validates the generated JSON as well as evaluating retrieval.

### Actual public-dataset results

The following results were observed with the official Moulinette on my public datasets:

| Metric | Documentation (100 questions) | Code (99 questions) |
|---|---:|---:|
| Recall@1 | 57.0% | 35.4% |
| Recall@3 | 80.0% | 43.4% |
| **Recall@5** | **83.0%** | **52.5%** |
| Recall@10 | 88.0% | 60.6% |
| **Required Recall@5** | **≥ 80%** | **≥ 50%** |
| **Outcome** | **Pass** | **Pass** |

Both result files were reported as valid by the Moulinette. The locally computed recall values matched these reported results for those test files.

> [!NOTE]
> **Reproducibility:** these figures describe the tested public datasets and generated JSON files. A change to the corpus, chunking, tokenizer, index, or ranking may change them. They are not a guarantee of results on unseen datasets or different configurations.

---

## 9. Design decisions: what I chose and why

| Decision in my code | Benefit | Trade-off |
|---|---|---|
| Use IoU over original character spans | Allows partial overlap, not just identical offsets | Small overlaps may pass the 0.05 threshold |
| Require exact file paths | Avoids matching unrelated files | Renamed or differently rooted paths will not match |
| Match each reference against the top-k retrieved list | Measures whether the expected evidence appears in retrieval | Does not evaluate relevance of unrelated retrieved chunks |
| Average recall per question | Gives each question equal weight | Differs from a dataset-wide pooled reference recall |
| Validate complete question-ID sets | Detects mismatched datasets early | Cannot evaluate a partial subset without preparing matching input files |
| Read and validate JSON using Pydantic | Reuses the project's data contracts | Schema validity alone does not verify that files exist on disk |
| Use `tqdm` | Makes longer evaluations observable | Adds terminal progress output |
| Keep local evaluation independent of Moulinette | Makes development testing possible without the official binary | Requires checking agreement with the official tool |

---

## 10. Edge cases and code-review notes

These notes describe what the **current code does** and identify places worth testing. They are not claims that the official evaluation failed.

### A. Zero-reference questions count as zero recall

`_calculate_recall()` returns `0.0` when a reference question has `sources=[]`. The dataset-level mean therefore includes that question as zero, rather than skipping it.

That is a deliberate **behavior of the implementation**; whether it is desirable depends on the evaluation specification and dataset conventions.

### B. One retrieved span can match multiple references

For each reference, the code independently checks the same `retrieved_sources[:k]` list. A single retrieved span could match two overlapping ground-truth references and increment the counter twice.

This is not necessarily a bug, but it means the scoring algorithm is **not a one-to-one matching algorithm**. Worth explaining if asked how duplicate or overlapping references affect recall.

### C. The evaluator trusts the JSON's `k`

The maximum K is taken from `StudentSearchResults.k`. The implementation does not explicitly check that every question has exactly that many retrieved sources. If a record has fewer results, slicing simply uses those available; it can still report Recall@10 based on a shorter list.

An optional robustness improvement would be to validate the relationship between the declared `k` and the lengths of retrieved lists, according to the required contract.

### D. Question IDs are compared, question text is not

Two files can have identical ID sets while containing different question wording for the same ID. The current evaluator would still compare their source lists, because the lookup key is `question_id`.

This is generally appropriate when IDs are the stable identifiers, but it is worth knowing when assembling test files.

### E. Input errors have different paths

- Missing paths: explicit messages and `SystemExit(1)` in `Evaluator.evaluate()`.
- Invalid JSON/schema: Pydantic raises `ValidationError`, caught by the CLI.
- Duplicate or mismatched IDs: `ValueError`, caught by the CLI.
- An unexpected low-level exception may still propagate; the code does not promise to catch everything.

### F. No changes needed merely to chase a higher score

My public Recall@5 values are already above the required thresholds. Any change to chunking, tokenization, or ranking should be accompanied by a **fresh search JSON and a fresh Moulinette run**. Otherwise, a local change could silently undo a passing result.

---

## 11. Tests that explain the implementation

These are **suggested illustrative test cases**, not a claim that each exact example is present in the repository's existing test suite.

| Test | Setup | Expected behavior |
|---|---|---|
| Identical ranges | Same file and `[100, 200)` for both | IoU = `1.0` |
| Different files | Same offsets but different `file_path` | IoU = `0.0` |
| Disjoint ranges | Same file, no overlap | IoU = `0.0` |
| Small passing overlap | `[100,300)` vs `[280,480)` | IoU ≈ `0.0526`, matched |
| Small failing overlap | `[100,300)` vs `[290,490)` | IoU ≈ `0.0256`, not matched |
| Two references, one found | One overlaps a top-k source | Recall@K = `0.5` |
| Negative K | Call `_calculate_recall(..., -1)` | `ValueError` |
| No references | `reference_sources=[]` | Recall `0.0` |
| Duplicate question IDs | Same ID twice in student JSON | `ValueError` |
| Different ID sets | Missing or extra student ID | `ValueError` |
| `k=0` dataset | Valid JSON with `k=0` | Returns `{0: 0.0}`, CLI says evaluation skipped |

### Two small direct examples

```python
from src.evaluation import Evaluator
from src.models import MinimalSource

evaluator = Evaluator()
ref = MinimalSource(
    file_path="data/raw/example.py",
    first_character_index=100,
    last_character_index=300,
)
retrieved = MinimalSource(
    file_path="data/raw/example.py",
    first_character_index=280,
    last_character_index=480,
)

assert evaluator._calculate_iou(ref, retrieved) >= 0.05
assert evaluator._calculate_recall([ref], [retrieved], k=1) == 1.0
```

The helpers are private by convention (`_` prefix); these examples are useful for **unit testing the mathematical behavior**, while ordinary application use should go through `evaluate()` or the CLI.

---

## 12. Connections to the other implementation pages

| Module | Relationship to evaluation |
|---|---|
| [01 — Models](01-models.md) | Defines and validates `MinimalSource`, `StudentSearchResults`, `RagDataset`, and `AnsweredQuestion` |
| [02 — Chunking](02-chunking.md) | Creates the original character ranges later compared using IoU |
| [03 — Indexer](03-indexer.md) | Stores the chunks that can be retrieved |
| [04 — Searcher](04-searcher.md) | Produces the ranked source references being scored |
| [05 — Answer Generator](05-answer-generator.md) | Uses the same references for generation, but is not called by evaluation |
| 07 — CLI (upcoming) | Exposes `search_dataset` and `evaluate` and prints the metrics |

### What I should remember for the defense

1. **Recall@K measures retrieval, not answer quality.**
2. **IoU compares original character spans and requires matching file paths.**
3. **A source is considered found when IoU ≥ 0.05.**
4. **Each ground-truth source is counted at most once for that question.**
5. **Final recall is the mean of per-question recall values.**
6. **My evaluator and the official Moulinette are independent tools.**
7. **My public results passed the required Recall@5 thresholds**, but changes to retrieval must be reevaluated.

---

**Next:** [07 — CLI](07-cli.md) will explain how these stages are exposed as commands, how files are produced, and how the application reports failures.
