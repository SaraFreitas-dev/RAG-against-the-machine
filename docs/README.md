# RAG against the machine

> **From understanding Retrieval-Augmented Generation to building a working RAG pipeline.**
>
> Notes, design decisions, and implementation details from my **42 School** project.

---

## Welcome

This documentation follows two complementary journeys: **learning how RAG works** and **understanding how I built my own system**.

| 📚 Study RAG | 🛠️ My RAG Implementation |
|:--|:--|
| **The theory.** What the concepts mean, why they matter, and how they fit together. | **The practice.** How my Python modules implement those concepts, which decisions I made, and what I learned. |
| RAG fundamentals · chunking · tokenization · BM25 · evaluation · LLM generation | Pydantic models · AST chunker · BM25 indexing · retrieval · Qwen · evaluation · CLI |
| **Start with:** [What is RAG?](./Study_RAG/understand_RAG/00-what-is-rag.md) | **Start with:** `00-overview.md` *(coming next)* |

**New to RAG?** Begin with the study notes. **Want to understand the code?** Follow the implementation walkthrough as its pages are added.

---

## The pipeline at a glance

```text
                  ┌──────────────── OFFLINE: BUILD THE INDEX ────────────────┐
                  │                                                         │
  vLLM corpus ──► Discover files ──► Chunk files ──► Tokenize ──► BM25 index
                                    (AST / text)                  │
                  └───────────────────────────────────────────────┼─────────┘
                                                                  │
                  ┌──────────────── ONLINE: ANSWER A QUESTION ────┼─────────┐
                  │                                               ▼         │
  User question ──► Search ──► Rank top-k chunks ──► Build context ──► Qwen
                         │                                            │       │
                         └──► Evaluate retrieval (Recall@K / IoU)     ▼       │
                                                                   Answer     │
                  └───────────────────────────────────────────────────────────┘
```

The index is built **once** from the source corpus and reused for searches. The retrieval stage finds relevant file excerpts; the answer-generation stage uses those excerpts to help Qwen produce a grounded response. Evaluation measures whether retrieval finds the expected sources.

---

## 01 · Study RAG — understand the concepts

*What is it? Why do we need it? What are the trade-offs?*

### RAG fundamentals

| # | Topic | What you will learn |
|:--:|---|---|
| 00 | [What is RAG?](./Study_RAG/understand_RAG/00-what-is-rag.md) | Why retrieval is useful and how a RAG pipeline works. |
| 01 | [Corpus and character offsets](./Study_RAG/understand_RAG/01-corpus-and-offsets.md) | File paths, exact source spans, and character positions. |
| 02 | [Chunking](./Study_RAG/understand_RAG/02-chunking.md) | Chunk size, boundaries, and differences between code and prose. |
| 03 | [Tokenization](./Study_RAG/understand_RAG/03-tokenization.md) | Turning text into searchable terms. |
| 04 | [TF-IDF](./Study_RAG/understand_RAG/04-tf-idf.md) | Term frequency, rarity, and relevance scoring. |
| 05 | [BM25](./Study_RAG/understand_RAG/05-bm25.md) | Ranking, term saturation, and document-length normalization. |
| 06 | [Inverted index and persistence](./Study_RAG/understand_RAG/06-inverted-index.md) | Fast lookup and saving an index for later use. |
| 07 | [Evaluation: Recall@K and IoU](./Study_RAG/understand_RAG/07-evaluation.md) | Measuring whether retrieved sources match expected answers. |
| 08 | [Augment and generate with Qwen](./Study_RAG/understand_RAG/08-augment-and-generate.md) | Prompts, context windows, grounding, and generation. |
| 09 | [Pydantic in practice](./Study_RAG/understand_RAG/09-pydantic.md) | Data validation and contracts between pipeline stages. |
| 10 | [A robust CLI](./Study_RAG/understand_RAG/10-robust-cli.md) | Python Fire, progress bars, and error handling. |
| 11 | [Embeddings and hybrid retrieval](./Study_RAG/understand_RAG/11-embeddings-and-hybrid.md) | **Bonus study:** semantic search and hybrid ranking. |

### Python tools explored during development

| Tool | Study note |
|---|---|
| **AST** | [Reading Python syntax trees](./Study_RAG/chunking_tools/2.1_ast.md) |
| **Regular expressions** | [Pattern matching](./Study_RAG/chunking_tools/2.2_re.md) |
| **bisect** | [Searching sorted positions](./Study_RAG/chunking_tools/2.3_bisect.md) |
| **tokenize** | [Python lexical tokens](./Study_RAG/chunking_tools/2.4_tokenize.md) |
| **textwrap** | [Working with text blocks](./Study_RAG/chunking_tools/2.5_textwrap.md) |
| **pathlib** | [Filesystem paths](./Study_RAG/chunking_tools/2.6_pathlib.md) |
| **LangChain text splitters** | [Splitting strategies](./Study_RAG/chunking_tools/2.7_langchain_text_splitters.md) |

---

## 02 · My RAG Implementation — explore the code

*What did I implement? How do the modules connect? Why did I choose this approach?*

Each implementation page will explain the module's **responsibility, inputs and outputs, key functions, design decisions, edge cases, and relationship to the rest of the pipeline**. The goal is to explain the engineering—not simply reproduce the source code.

**Implementation pages — planned structure:**

| # | Page | Source module | Focus |
|:--:|---|---|---|
| 00 | **Overview** | Entire `src/` package | Architecture, data flow, and module relationships. |
| 01 | **Data models** | `models.py` | Pydantic structures, validation, and data contracts. |
| 02 | **Chunking** | `chunking.py` | AST-based Python splitting, text/Markdown handling, and exact offsets. |
| 03 | **Indexing** | `indexer.py` | Building, tokenizing, and persisting the BM25 index. |
| 04 | **Searching** | `searcher.py` | Query processing, ranking, and top-k sources. |
| 05 | **Answer generation** | `answer_generator.py` | Context assembly and Qwen inference. |
| 06 | **Evaluation** | `evaluation.py` | Recall@K and source-overlap scoring. |
| 07 | **Command-line interface** | `cli.py` | Entry points, arguments, dataset workflows, and errors. |

> **Work in progress:** These implementation pages will be linked as they are written. The study pages above are available now.

`__main__.py` and `__init__.py` will be covered briefly in the overview/CLI rather than receiving separate pages.

---

## Choose your reading path

| Your goal | Recommended path |
|---|---|
| **I'm new to RAG** | [What is RAG?](./Study_RAG/understand_RAG/00-what-is-rag.md) → [Corpus and offsets](./Study_RAG/understand_RAG/01-corpus-and-offsets.md) → [Evaluation](./Study_RAG/understand_RAG/07-evaluation.md) |
| **I want to understand retrieval quality** | [Chunking](./Study_RAG/understand_RAG/02-chunking.md) → [Tokenization](./Study_RAG/understand_RAG/03-tokenization.md) → [BM25](./Study_RAG/understand_RAG/05-bm25.md) → [Recall@K](./Study_RAG/understand_RAG/07-evaluation.md) |
| **I want to understand answer generation** | [Augment and generate with Qwen](./Study_RAG/understand_RAG/08-augment-and-generate.md) |
| **I want to understand the implementation** | Start with **My RAG Implementation → Overview**, once published. |

---

## Quick glossary

| Term | Meaning |
|---|---|
| **Corpus** | The collection of source files the RAG searches (the vLLM repository in this project). |
| **Chunk** | A portion of a source file, associated with its path and character range. |
| **Token / term** | A unit of text used during search and scoring. |
| **Index** | A precomputed representation of the corpus that supports efficient retrieval. |
| **BM25** | A lexical relevance-ranking method based on term frequencies and document lengths. |
| **Top-k** | The *k* highest-ranked retrieved results for a question. |
| **Recall@K** | A retrieval metric measuring how often expected sources are found among the top *k* results. |
| **Grounding** | Basing a generated answer on retrieved evidence. |
| **Hallucination** | Generated content that is unsupported by the available sources. |

---

<sub>Built as part of the 42 curriculum · [Project repository](https://github.com/SaraFreitas-dev/RAG-against-the-machine)</sub>
