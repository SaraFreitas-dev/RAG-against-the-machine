*This project has been created as part of the 42 curriculum by sarfreit.*

<div align="center">
<a href="https://github.com/SaraFreitas-dev/42_School_Badges"><img src="https://raw.githubusercontent.com/SaraFreitas-dev/42_School_Badges/main/Badges/Milestone_4/svg/rag_against_the_machine.svg" width="250" alt="rag_against_the_machine"/></a>


# 🧠 RAG against the machine
### *Will you answer my questions?*

**Ask questions about a real codebase. Retrieve the evidence. Generate a grounded answer.**

[![42 Curriculum](https://img.shields.io/badge/42-Curriculum-000000?style=for-the-badge&logo=42&logoColor=white)](https://42.fr/)
[![42 Login](https://img.shields.io/badge/42_login-sarfreit-111827?style=for-the-badge)](https://github.com/SaraFreitas-dev)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Docsify](https://img.shields.io/badge/Docs-Docsify-2E8555?style=for-the-badge&logo=markdown&logoColor=white)](https://docsify.js.org/)

[![uv](https://img.shields.io/badge/Packages-uv-DE5FE9?style=flat-square)](https://docs.astral.sh/uv/)
[![BM25](https://img.shields.io/badge/Search-BM25-2563EB?style=flat-square)](https://bm25s.github.io/)
[![Qwen](https://img.shields.io/badge/LLM-Qwen3--0.6B-7C3AED?style=flat-square)](https://huggingface.co/Qwen/Qwen3-0.6B)
[![Pydantic](https://img.shields.io/badge/Models-Pydantic-E92063?style=flat-square)](https://docs.pydantic.dev/)
[![pytest](https://img.shields.io/badge/Tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](https://docs.pytest.org/)

**[Explore](#-the-idea)** · **[Architecture](#-system-architecture)** · **[Install](#-installation)** · **[Use](#-run-the-project)** · **[Results](#-evaluation--performance)** · **[Study guide](#-documentation)**

</div>

---

## 💡 The idea

> **What if a language model could answer questions using the actual source code — not just what it remembers from training?**

That is the idea behind **Retrieval-Augmented Generation (RAG)**. Instead of retraining a language model, a RAG system searches an external knowledge source and places the most relevant information in the model's context **before** asking it to answer.

This project builds that pipeline for **vLLM 0.10.1**, combining Python source code and technical documentation.

<p align="center">
  <img src="./assets/imgs/basic_idea.png" alt="Basic idea behind retrieval-augmented generation" width="180">
</p>

<div align="center">

| 01 · INDEX | 02 · RETRIEVE | 03 · AUGMENT | 04 · GENERATE |
| :---: | :---: | :---: | :---: |
| Split the repository into traceable chunks | Rank relevant sources with **BM25** | Assemble evidence within a token budget | Answer with **Qwen3-0.6B** |

</div>

**One additional step makes the system measurable:** evaluation with **Recall@K**, using exact source file paths and overlapping character offsets.

---

## 🏗️ System architecture

![Architecture](https://img.shields.io/badge/ARCHITECTURE-From_repository_to_answer-2563EB?style=flat-square)

```mermaid
flowchart TD
    A["vLLM 0.10.1<br/>Python · Markdown · Text"] --> B["Chunker<br/>AST + text splitting"]
    B --> C["Chunks with original paths<br/>and character offsets"]
    C --> D["Indexer<br/>BM25"]
    D --> E[("Saved index<br/>data/processed/")]
    Q["Question or JSON dataset"] --> F["Searcher<br/>Ranked top-k"]
    E --> F
    F --> G["Retrieved source references"]
    G --> H["AnswerGenerator<br/>Recover excerpts + build context"]
    Q --> H
    H --> I["Qwen3-0.6B<br/>Grounded answer"]
    G --> J["Evaluator<br/>Recall@K · IoU ≥ 0.05"]
    R["Ground-truth dataset"] --> J
```

### 🎨 The pipeline, illustrated

<p align="center">
  <img src="./assets/imgs/rag_process.png"
       alt="Educational infographic illustrating RAG indexing, retrieval, context selection and grounded answer generation"
       width="900">
</p>

<p align="center"><sub>From repository files to a source-grounded answer using BM25 and Qwen3-0.6B. The example snippets are illustrative.</sub></p>

### 🔎 Where is everything implemented?

**All application code lives in [`src/`](src/).** Each module has a distinct role:

| Module | Responsibility |
| :-- | :-- |
| [`chunking.py`](src/chunking.py) | Split Python, Markdown and text while preserving source locations |
| [`indexer.py`](src/indexer.py) | Build and persist the lexical index |
| [`searcher.py`](src/searcher.py) | Rank the chunks and return top-*k* sources |
| [`answer_generator.py`](src/answer_generator.py) | Build the context and generate a Qwen answer |
| [`evaluation.py`](src/evaluation.py) | Calculate Recall@K with character-span overlap |
| [`models.py`](src/models.py) | Validate data structures using Pydantic |
| [`cli.py`](src/cli.py) + [`__main__.py`](src/__main__.py) | Expose the workflow through Python Fire |

<details>
<summary><strong>📁 Expand the project directory tree</strong></summary>

```text
RAG-against-the-machine/
├── src/                         # Application implementation
│   ├── __main__.py              # python -m src entry point
│   ├── cli.py                   # Fire CLI
│   ├── chunking.py              # Chunking strategies
│   ├── indexer.py               # BM25 indexing
│   ├── searcher.py              # Retrieval
│   ├── answer_generator.py      # Qwen generation
│   ├── evaluation.py            # Local Recall@K
│   └── models.py                # Pydantic models
├── data/
│   ├── raw/                     # vllm-0.10.1/ (provided corpus)
│   ├── processed/               # Generated index
│   ├── datasets/
│   │   ├── AnsweredQuestions/
│   │   └── UnansweredQuestions/
│   └── output/                  # Search and answer results
├── tests/                       # Additional automated tests
├── docs/                        # Docsify learning documentation
│   ├── Study_RAG/
│   ├── My_RAG_Implementation/   # Work in progress
│   └── index.html
├── assets/
│   ├── imgs/                    # Project images
│   └── subjects/                # Optional local reference archives
├── Makefile
├── pyproject.toml
├── uv.lock
└── README.md
```

</details>

---

## 🚀 Installation

![Setup](https://img.shields.io/badge/SETUP-Clone_·_Prepare_data_·_Index-2E8555?style=flat-square)

<details open>
<summary><strong>Step 1 — Clone the repository and install dependencies</strong></summary>

Requirements: **Python 3.10+**, **uv**, Git and adequate free disk space. Linux/WSL is recommended for the commands below.

```bash
git clone https://github.com/SaraFreitas-dev/RAG-against-the-machine.git
cd RAG-against-the-machine

uv sync
# Equivalent Make task: make install
```

</details>

<details open>
<summary><strong>Step 2 — Place the vLLM corpus and question datasets</strong></summary>

**Important:** The source repository and public question datasets are **provided with the 42 subject**. They are not produced by this application.

First create the expected folders:

```bash
mkdir -p data/raw data/processed \
  data/datasets/AnsweredQuestions \
  data/datasets/UnansweredQuestions \
  data/output/search_results/UnansweredQuestions \
  data/output/search_results_and_answer/UnansweredQuestions
```

#### 📦 Option A — Working copy with `assets/subjects/`

For local development, the `assets/subjects/` folder may contain `vllm-0.10.1.zip`, `datasets_public.zip` and `moulinette.zip`. Run from the repository root:

```bash
# The archive already contains vllm-0.10.1/
unzip -q assets/subjects/vllm-0.10.1.zip -d data/raw/

# Place each dataset scope in its corresponding directory
unzip -j -o assets/subjects/datasets_public.zip \
  'datasets_public/public/AnsweredQuestions/*.json' \
  -d data/datasets/AnsweredQuestions/

unzip -j -o assets/subjects/datasets_public.zip \
  'datasets_public/public/UnansweredQuestions/*.json' \
  -d data/datasets/UnansweredQuestions/
```

#### 🎓 Option B — 42 submission without the archives

Download the original corpus and dataset archives from the 42 project attachments, then extract them to the **same destinations**. The project must not rely on `assets/subjects/` being present.

The final layout should include:

```text
data/raw/vllm-0.10.1/README.md
data/raw/vllm-0.10.1/vllm/
data/raw/vllm-0.10.1/docs/
data/datasets/AnsweredQuestions/dataset_docs_public.json
data/datasets/AnsweredQuestions/dataset_code_public.json
data/datasets/UnansweredQuestions/dataset_docs_public.json
data/datasets/UnansweredQuestions/dataset_code_public.json
```

> [!IMPORTANT]
> Retrieved paths must preserve the **exact corpus prefix**, such as `data/raw/vllm-0.10.1/...`. The reference evaluator compares file paths literally.

</details>

<details open>
<summary><strong>Step 3 — Create the search index</strong></summary>

```bash
uv run python -m src index --max_chunk_size 2000

# Or use the Makefile wrapper
make run ARGS="index --max_chunk_size 2000"
```

The BM25 index is saved under **`data/processed/`**. Index once, then reuse it for searches.

</details>

> [!NOTE]
> The archives under `assets/subjects/` are a **development convenience**, not mandatory application files. Large supplied corpora, model weights, generated indexes and outputs should not be committed in the final 42 submission.

---


## ⌨️ Run the project

![CLI](https://img.shields.io/badge/CLI-Python_Fire-7C3AED?style=flat)

The project can be executed directly through **Python Fire** or using the **Makefile**, which provides additional shortcuts and an interactive help menu.

### 🎯 Choose your workflow

| | Workflow | What does it do? |
| :---: | :--- | :--- |
| 🏗️ | **Build an index** | Prepare the repository for searching |
| 🔎 | **Search** | Find the most relevant source code or documentation |
| 🤖 | **Ask Qwen** | Generate an answer grounded in retrieved sources |
| 📚 | **Search a dataset** | Retrieve relevant sources for multiple questions |
| 🧠 | **Answer a dataset** | Generate answers for a collection of questions |
| 📊 | **Evaluate** | Measure retrieval quality using Recall@K |

### 🏗️ 01 · Build the knowledge base

Before asking questions, the repository must be indexed.

```bash
uv run python -m src index --max_chunk_size 2000
```

The index is saved in `data/processed/` and can be reused across searches.

### 🔎 02 · Explore the source code

Find the five most relevant code or documentation snippets for a question.

```bash
uv run python -m src search "How is LoRA configured?" --k 5
```

**Example output:**

```text
data/raw/vllm-0.10.1/docs/features/lora.md [120:450]
data/raw/vllm-0.10.1/vllm/lora/request.py [340:810]
...
```

*Illustrative paths and offsets, not actual search results.*

Each result identifies the original file and its exact character range.

### 🤖 03 · Ask a question

Go beyond retrieval: let Qwen read the retrieved evidence and generate an answer.

```bash
uv run python -m src answer "How does prefix caching work?" --k 5
```

The pipeline automatically performs retrieval, selects context within the token budget and generates a grounded answer using `Qwen/Qwen3-0.6B`.

### 📚 04 · Search an entire dataset

Instead of searching one question at a time, process a complete dataset.

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

The results are saved as **Pydantic-validated JSON** containing the retrieved sources for every question.

### 📊 05 · Evaluate retrieval quality

Compare retrieved sources against the ground-truth dataset to calculate Recall@K.

```bash
uv run python -m src evaluate \
  --student_search_results_path \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

The evaluator reports recall at different values of *k*, helping identify where retrieval can improve.

> [!NOTE]
> This is the project's **local evaluator**. The official 42 evaluation uses the separately provided Moulinette.

### 🧠 06 · Generate answers for a dataset

Generate answers for all questions previously processed by `search_dataset`.

```bash
uv run python -m src answer_dataset \
  --student_search_results_path \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

The output is a `StudentSearchResultsAndAnswer` JSON file containing the retrieved sources and the generated answer for each question.

---

### ⚡ Prefer shortcuts? Use the Makefile

The Makefile provides additional commands to make development, testing and documentation easier.

```bash
make help
```

**Explore the available commands through the interactive help menu.**

| Command | Purpose |
| :--- | :--- |
| `make install` | Install project dependencies |
| `make run` | Launch the application through the Makefile |
| `make tests` | Execute automated tests |
| `make lint` | Run mandatory Flake8 and mypy checks |
| `make lint-strict` | Run stricter static analysis |
| `make reset-index` | Reset the generated search index |
| `make docs` | Launch the Docsify documentation website |

> **Developer extras:** The interactive `make help` as a user guide, `make reset-index` to clean the previously generated indexes and `make docs` that generates a website with my documentation for this project - were added to improve the development workflow. They are not official bonus requirements of the subject.


### 📚 Batch workflow — datasets and JSON outputs

<details>
<summary><strong>Expand the complete command sequence</strong></summary>

```bash
# 1. Search a public dataset
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# 2. Run the project's local Recall@K evaluation
uv run python -m src evaluate \
  --student_search_results_path \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# 3. Generate answers for the retrieved results
uv run python -m src answer_dataset \
  --student_search_results_path \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

The `search_dataset` command writes **`StudentSearchResults`** JSON. The `answer_dataset` command writes **`StudentSearchResultsAndAnswer`** JSON, validated with Pydantic.

Always use the corresponding `AnsweredQuestions` or `UnansweredQuestions` output directory to avoid overwriting datasets with identical filenames.

</details>

<details>
<summary><strong>Advanced: all required CLI commands and configurable paths</strong></summary>

| Command | Main arguments | Purpose |
| :-- | :-- | :-- |
| `index` | `--max_chunk_size`, `--root_path`, `--output_path` | Build index |
| `search` | `<query>`, `--k`, `--index_path` | Top-*k* sources |
| `search_dataset` | `--dataset_path`, `--k`, `--save_directory`, `--index_path` | Batch retrieval |
| `answer` | `<query>`, `--k`, `--index_path`, `--model_name` | One answer |
| `answer_dataset` | `--student_search_results_path`, `--save_directory`, `--model_name` | Batch answers |
| `evaluate` | `--student_search_results_path`, `--dataset_path` | Local Recall@K |

All commands are available through `uv run python -m src <command>`. The dataset and output paths are configurable, as required by the subject.

</details>

---

## ⚙️ Design & implementation

![Implementation](https://img.shields.io/badge/IMPLEMENTATION-Understand_the_why-2563EB?style=flat-square)

### ✂️ Chunking strategy

**Different content needs different boundaries.** Every chunk retains its original `file_path`, `first_character_index`, and `last_character_index`, and is limited by `--max_chunk_size` (**2000 characters by default**).

| File type | How it is split | Why it matters |
| :-- | :-- | :-- |
| **Python** `.py` | `ast` identifies top-level imports, classes and functions; decorators stay with their definitions. Oversized blocks are split further. | Keeps related code together |
| **Markdown** `.md` | LangChain's Markdown-aware recursive splitter | Respects document structure |
| **Text** `.txt` | Recursive splitting with text-oriented separators | Preserves readable passages |

<p align="center">
  <img src="./assets/imgs/python_markdown.png"
       alt="Python AST chunking compared with Markdown and text chunking, including character offset preservation"
       width="900">
</p>

<p align="center"><sub>Different file structures require different chunk boundaries, but all chunks preserve their original source offsets.</sub></p>

The original text is not rewritten: source offsets point back to the exact characters in the ingested files.

### 🔎 Retrieval method: BM25

The search engine uses **[`bm25s`](https://bm25s.github.io/)**, a lexical BM25 implementation.

```text
Question → Tokenization → BM25 scoring → Ranked chunks → Top-k source offsets
```

BM25 takes into account **term frequency**, **term rarity** across the indexed corpus, and **document length**. It works especially well when a question contains technical terms or exact code identifiers.

**Why BM25?** It is a transparent, efficient lexical baseline that can be persisted and reused. TF-IDF appears in the study documentation for comparison, but the application implements BM25.

<p align="center">
  <img src="./assets/imgs/bm25.png"
       alt="BM25 lexical search and ranking illustration"
       width="850">
</p>

### 🤖 Grounded generation

After retrieval, the answer generator:

1. Reopens the original files using the retrieved offsets.
2. Adds source excerpts and file paths to the prompt.
3. Keeps only context that fits within the token budget.
4. Generates an answer with **`Qwen/Qwen3-0.6B`**.

The defaults are **4096 input tokens** and **256 new tokens**, with `do_sample=False`. The prompt instructs the model to rely on retrieved evidence and acknowledge insufficient context.

### 🧩 Why these design decisions?

| Choice | Reason |
| :-- | :-- |
| **Original character offsets** | Matches source locations expected by the evaluator |
| **AST-aware Python chunks** | Protects useful code boundaries |
| **Persistent BM25 index** | Avoids rebuilding for every question |
| **Pydantic models** | Validates data shared across stages |
| **Explicit token budget** | Keeps prompts within the model's input limit |
| **CLI-oriented modules** | Makes each stage independently testable |

### 🛠️ Challenges faced

| Challenge | Solution |
| :-- | :-- |
| Functions and documentation have different structure | Two chunking strategies |
| Splitting without losing valid references | Preserve original character offsets |
| Long source excerpts overflow the prompt | Check token count while adding sources |
| Malformed JSON and missing files | Pydantic validation and controlled error handling |
| Meeting quality thresholds within time limits | Recall@K experiments and performance checks |

---

## 📊 Evaluation & performance

<div align="center">

**Local Recall@5 — public datasets**

![Documentation Recall](https://img.shields.io/badge/Documentation-83.0%25-2E8555?style=for-the-badge)
![Code Recall](https://img.shields.io/badge/Code-52.5%25-2563EB?style=for-the-badge)

<sub>Required minimums: 80% documentation · 50% code</sub>

</div>

### 📈 Retrieval quality

| Metric | Documentation | Code |
| :-- | --: | --: |
| Recall@1 | 57.0% | 35.4% |
| Recall@3 | 80.0% | 43.4% |
| **Recall@5** | **83.0%** | **52.5%** |
| Recall@10 | 88.0% | 60.6% |
| **Required Recall@5** | **≥ 80%** | **≥ 50%** |

**How is Recall@K calculated?** For each question, it measures the proportion of correct sources found within the first *k* results. Sources match only when the file paths are identical and their character spans overlap with **IoU ≥ 0.05**.

<p align="center">
  <img src="./assets/imgs/recall_iou.png"
       alt="Recall at K and intersection-over-union visual explanation with example top-five retrieval results"
       width="900">
</p>

<p align="center"><sub>Illustrative example: two of three relevant sources found gives Recall@5 = 66.7%; source spans must overlap with IoU ≥ 0.05.</sub></p>

### ⏱️ Mandatory performance limits

| Requirement | Subject limit | Status |
| :-- | :-- | :-- |
| Full-corpus indexing | **≤ 5 minutes** | Final measurement pending |
| Retrieval for 200 questions | **≤ 90 seconds** | Final measurement pending |
| Documentation Recall@5 | **≥ 80%** | Local score: 83.0% |
| Code Recall@5 | **≥ 50%** | Local score: 52.5% |
| Maximum source span | **≤ 2000 characters** | Chunk-size constraint |

<details>
<summary><strong>🔬 How to run the official reference evaluator</strong></summary>

The project includes a local Recall@K evaluator, but the **official 42 Moulinette** is used to validate the search results during evaluation.

The Moulinette checks:
- Whether the generated JSON follows the expected format.
- Whether retrieved sources have valid paths and character offsets.
- Whether retrieved sources respect the maximum context length.
- Recall@1, Recall@3, Recall@5, and Recall@10.

### 1. Prepare the Moulinette

The executable is provided separately with the 42 project attachments.

For local development, if `moulinette.zip` is available under `assets/subjects/`:

```bash
unzip -p assets/subjects/moulinette.zip moulinette-ubuntu > moulinette
chmod +x moulinette
```

> **Note:** The `assets/subjects/` folder is only used for local development and is not required in the final submission. If it is absent, obtain the Moulinette from the original 42 project attachments.

### 2. Evaluate documentation retrieval

First, generate the search results for the documentation dataset:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Then, evaluate the generated JSON using the official Moulinette:

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

**Required Documentation Recall@5: ≥ 80%**

---

### 3. Evaluate code retrieval

First, generate the search results for the code dataset:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Then, evaluate the generated JSON using the official Moulinette:

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k 10 --max_context_length 2000
```

**Required Code Recall@5: ≥ 50%**

### 4. Understanding the results

A successful validation reports:

```text
Student data is valid: True

Evaluation Results
Recall@1: ...
Recall@3: ...
Recall@5: ...
Recall@10: ...
```

Without `assets/subjects/`, use the executable provided separately with the 42 project materials.

</details>

---

## 🧪 Testing & additional tools

The [`tests/`](tests/) directory is an **extra development tool**, rather than a required graded component. Tests use synthetic sources, temporary files and mocks to validate behavior without repeatedly indexing the full vLLM repository.

| Test area | What is checked |
| :-- | :-- |
| Chunking | File types, source offsets, size limits and malformed input |
| Indexing | File discovery, persistence and error handling |
| Searcher | Ranking, top-*k*, empty queries and invalid arguments |
| Answer generator | Context extraction, validation and real-model generation |
| Evaluator | IoU, Recall@K and invalid datasets |
| CLI | Selected edge cases, including empty questions and sources |

```bash
make tests          # pytest and unittest-based tests
make lint           # required flake8 + mypy checks
make lint-strict    # additional mypy --strict checks
```

> **Extra vs. mandatory:** The project must pass the subject's required behavior. The test suite, interactive `make help`, index reset and Docsify learning site were added to make development, debugging and review easier.

---

## 📖 Documentation

![Docs](https://img.shields.io/badge/DOCSIFY-Learn_the_fundamentals-2E8555?style=flat-square)

The [`docs/`](docs/) folder is a **beginner-friendly study guide**. It explains the concepts and Python tools behind RAG before walking through the project's own choices.

| Section | What you will learn |
| :-- | :-- |
| **RAG foundations** | Retrieval, external context, corpus and source references |
| **Chunking & tokenization** | How to divide code/text and keep meaningful boundaries |
| **Lexical retrieval** | TF-IDF, BM25 and how ranking works |
| **Augmentation & generation** | Context selection, prompting and Qwen |
| **Evaluation** | Recall@K and character-span IoU |
| **Python tools** | `ast`, regex, `bisect`, `pathlib`, `tokenize`, LangChain splitters |
| **My RAG Implementation** | Actual chunking, indexing and search code; additional notes in progress |

**Launch the Docsify site:**

```bash
make docs
```

Open **http://localhost:3000**. Docsify renders the Markdown directly. Depending on the Makefile/environment, you can also run `python3 -m http.server 3000 --directory docs`.

---

## 📚 Resources

Materials consulted while studying and building the project, followed by official references.

### 🎓 Learning articles and videos

- [RAG chunking: five practical strategies — DEV Community](https://dev.to/aiunplugged/rag-chunking-5-strategies-with-runnable-python-580h)
- [MarkdownHeaderTextSplitter explained — Medium](https://medium.com/@nachiket4jan/understanding-markdownheadertextsplitter-in-langchain-674f053fa045)
- [What is BM25? — GeeksforGeeks](https://www.geeksforgeeks.org/nlp/what-is-bm25-best-matching-25-algorithm/)
- [BM25 on PyPI](https://pypi.org/project/BM25/)
- [BM25S: efficient lexical search — Hugging Face](https://huggingface.co/blog/xhluca/bm25s)
- [BM25S: saving and reloading an index — GitHub example](https://github.com/xhluca/bm25s/blob/main/examples/save_and_reload_end_to_end.py)

<p align="center">
  <a href="https://www.youtube.com/watch?v=CSvn8BNnGe4">
    <img src="https://img.youtube.com/vi/CSvn8BNnGe4/hqdefault.jpg"
         alt="Chunking in RAG — video tutorial" width="450">
  </a>
</p>
<p align="center"><sub>Chunking in RAG — video tutorial: ingestion, chunk types and practical approaches</sub></p>

### 📘 Official documentation

[Python AST](https://docs.python.org/3/library/ast.html) · [LangChain text splitters](https://python.langchain.com/docs/concepts/text_splitters/) · [bm25s](https://bm25s.github.io/) · [Python Fire](https://google.github.io/python-fire/guide/) · [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Hugging Face Transformers](https://huggingface.co/docs/transformers/index) · [Pydantic](https://docs.pydantic.dev/) · [uv](https://docs.astral.sh/uv/) · [Docsify](https://docsify.js.org/)

### 🤝 Use of AI

AI assistance, including ChatGPT, was used to **study concepts, understand Python libraries, discuss design trade-offs, troubleshoot typing and runtime errors, and help review tests and documentation**. Suggestions were checked and adapted to the implementation. The code, architecture and decisions should be understandable and explainable independently during the 42 evaluation.

---

<div align="center">

### **Built for the 42 curriculum · `sarfreit`**

[Back to top](#-rag-against-the-machine) · [Explore the code](src/) · [Read the study notes](docs/)

</div>
