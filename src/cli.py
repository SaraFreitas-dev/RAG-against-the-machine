import time
from tqdm import tqdm
from pydantic import ValidationError
from pathlib import Path
from .indexer import Indexer
from .searcher import Searcher
from .chunking import Chunker
from .evaluation import Evaluator
from .models import (
    RagDataset,
    MinimalSearchResults,
    StudentSearchResults,
    MinimalAnswer,
    StudentSearchResultsAndAnswer
)


class CLI:
    """
    Command-line interface for the RAG project.
    """

    # ---------------- Main entry point ----------------
    def index(self,
              max_chunk_size: int = 2000,
              root_path: str = "data/raw",
              output_path: str = "data/processed/") -> None:
        """
        Ingest data/raw/ and build the index under data/processed/.
        Run example: uv run python -m src index -–max_chunk_size <int>
        """
        try:
            chunker = Chunker(max_size=max_chunk_size)
        except ValueError as e:
            print(f"ValueError: {e}")
            raise SystemExit(1)

        try:
            indexer = Indexer(root_path, output_path, chunker)
            start = time.perf_counter()
            indexer.build_index()
        except (FileNotFoundError, NotADirectoryError, ValueError) as e:
            print(f"{type(e).__name__}: {e}")
            raise SystemExit(1)

        end = time.perf_counter()
        minutes, seconds = divmod(end - start, 60)
        print(f"Total chunks: {len(indexer.chunks_lst)}")
        print(f"Total indexing time: {int(minutes)} min {seconds:.2f} sec\n")
        print(f"Ingestion complete! Indices saved under {output_path}")

    # ---------------- Search Commands ----------------
    def search(self,
               query: str,
               k: int = 5,
               index_path: str = "data/processed") -> None:
        """
        Return the top-k sources for a single query.
        Run example: uv run python -m src search <query> -–k <int>
        """
        try:
            searcher = Searcher(index_path)
            start = time.perf_counter()
            searcher.load_index()
            print("\n============================================")
            print("Searching top-k sources for this query...")
            print("============================================\n", flush=True)
            sources = searcher.search(
                query,
                k=k,
            )

            for source in sources:
                print(
                    f"{source.file_path} "
                    f"[{source.first_character_index}:"
                    f"{source.last_character_index}]"
                )
            end = time.perf_counter()
            minutes, seconds = divmod(end - start, 60)
            print(f"Total search time: {int(minutes)} min {seconds:.2f} sec\n")

        except (FileNotFoundError, NotADirectoryError,
                ValueError, RuntimeError) as e:
            print(f"{type(e).__name__}: {e}")
            raise SystemExit(1)

    def search_dataset(self,
                       dataset_path: str,
                       k: int,
                       save_directory: str,
                       index_path: str = "data/processed") -> None:
        """
        Run search over a whole dataset and write a
        StudentSearchResults JSON file.
        Run example: uv run python -m src search_dataset -–dataset_path <path>
        -–k <int> -–save_directory <dir> --index_path <default>
        """
        path = Path(dataset_path)
        if not path.is_file():
            print(f"Error: file {dataset_path} couldn't be found.")
            raise SystemExit(1)

        print("\n==============================")
        print("Searching on the dataset...")
        print("==============================\n", flush=True)
        start = time.perf_counter()
        try:
            with open(path, "r", encoding="utf-8") as f:
                json_dataset = f.read()
            rag_dataset = RagDataset.model_validate_json(json_dataset)
        except (ValidationError, OSError) as e:
            print(f"Invalid dataset JSON: {e}")
            raise SystemExit(1)
        search_results: list[MinimalSearchResults] = []
        try:
            searcher = Searcher(index_path)
            searcher.load_index()
        except (FileNotFoundError, NotADirectoryError,
                ValueError, RuntimeError, OSError) as e:
            print(f"{type(e).__name__}: {e}")
            raise SystemExit(1)
        try:
            for question in tqdm(
                rag_dataset.rag_questions,
                desc="Searching in dataset",
                unit="question"
            ):
                sources = searcher.search(question.question, k)

                result = MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=sources
                )
                search_results.append(result)
            student_results = StudentSearchResults(
                search_results=search_results, k=k)

            output_dir = Path(save_directory)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / path.name

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(student_results.model_dump_json(indent=4))
        except (OSError, ValueError, RuntimeError) as e:
            print(f"{type(e).__name__}: {e}")
            raise SystemExit(1)

        print(f"\nSaved student_search_results to {output_path}")
        end = time.perf_counter()
        minutes, seconds = divmod(end - start, 60)
        print(f"Total search time: {int(minutes)} min {seconds:.2f} sec\n")

    # ---------------- Answer Commands ----------------
    def answer(self,
               query: str,
               k: int = 5,
               index_path: str = "data/processed",
               model_name: str = "Qwen/Qwen3-0.6B") -> str:
        """
        Answer a single query using the retrieved context
        Run example: uv run python -m src answer <query> -–k <int>
        --index_path <default> --model_name <default>
        """
        try:
            start = time.perf_counter()

            print("Loading search index...", flush=True)
            searcher = Searcher(index_path)
            searcher.load_index()

            print("Retrieving sources...", flush=True)
            sources = searcher.search(query, k)
            if not sources:
                return "No relevant sources were found for this query."

            print("Loading Qwen model...", flush=True)
            from .answer_generator import AnswerGenerator
            generator = AnswerGenerator(model_name)
            generator.load_model()

            print("\n============================")
            print("Generating answer...")
            print("============================\n", flush=True)
            answer = generator.generate_answer(query, sources)
            end = time.perf_counter()
            minutes, seconds = divmod(end - start, 60)
            print(f"Total answer time: {int(minutes)} min {seconds:.2f} sec\n")
            return answer
        except (FileNotFoundError, NotADirectoryError,
                ValueError, RuntimeError, OSError) as e:
            print(f"{type(e).__name__}: {e}")
            raise SystemExit(1)

    def answer_dataset(self,
                       student_search_results_path: str,
                       save_directory: str,
                       model_name: str = "Qwen/Qwen3-0.6B") -> None:
        """
        Generate answers for a dataset, producing a
        StudentSearchResultsAndAnswer JSON file.
        Run example: uv run python -m src answer_dataset
        -–student_search_results_path <path>
        -–save_directory <dir> --model_name <default>
        """
        from .answer_generator import AnswerGenerator

        path = Path(student_search_results_path)
        if not path.is_file():
            print(f"Error: file {student_search_results_path} "
                  "couldn't be found.")
            raise SystemExit(1)
        print("\n==============================")
        print("Answering the dataset...")
        print("==============================\n", flush=True)
        start = time.perf_counter()

        try:
            with open(path, "r", encoding="utf-8") as f:
                json_dataset = f.read()
                student_search = StudentSearchResults.model_validate_json(
                    json_dataset
                )
        except (ValidationError, OSError) as e:
            print(f"Invalid dataset JSON: {e}")
            raise SystemExit(1)
        try:
            answer_results: list[MinimalAnswer] = []
            n_questions: int = 0
            total_questions = len(student_search.search_results)
            generator = AnswerGenerator(model_name)

            if any(
                result.question.strip() and result.retrieved_sources
                for result in student_search.search_results
            ):
                generator.load_model()

            for result in tqdm(
                student_search.search_results,
                desc="Answering the dataset",
                unit="answer"
            ):
                if not result.question.strip():
                    answer = "No question was provided."
                elif not result.retrieved_sources:
                    answer = "No relevant sources were found for this query."
                else:
                    answer = generator.generate_answer(
                        result.question,
                        result.retrieved_sources
                    )
                answer_results.append(
                    MinimalAnswer(
                        question_id=result.question_id,
                        question=result.question,
                        retrieved_sources=result.retrieved_sources,
                        answer=answer
                    )
                )
                n_questions += 1

            student_answers = StudentSearchResultsAndAnswer(
                search_results=answer_results,
                k=student_search.k
            )
            output_dir = Path(save_directory)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / path.name

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(student_answers.model_dump_json(indent=4))
            print(f"\nLoaded {total_questions} questions ... Processed "
                  f"{n_questions} of {total_questions} questions")
            print("Saved student_search_results_and_answer "
                  f"to {output_path}\n")
            end = time.perf_counter()
            minutes, seconds = divmod(end - start, 60)
            print(f"Total answer time: {int(minutes)} min {seconds:.2f} sec\n")
        except (FileNotFoundError, NotADirectoryError,
                ValueError, RuntimeError, OSError) as e:
            print(f"{type(e).__name__}: {e}")
            raise SystemExit(1)

    # ---------------- Evaluation ----------------
    def evaluate(self,
                 student_search_results_path: str,
                 dataset_path: str) -> None:
        """
        Report recall@k against a ground-truth dataset, for testing.
        Run example: uv run python -m src evaluate
        –student_search_results_path <path> –dataset_path <path>
        """
        try:
            start = time.perf_counter()
            evaluator = Evaluator()
            questions_evaluated, results = evaluator.evaluate(
                student_search_results_path,
                dataset_path
            )

            print("\n========================================")
            print("           Evaluation Results           ")
            print("========================================\n")

            print(f"Questions evaluated: {questions_evaluated}")
            if 0 in results:
                print("\nNo sources retrieved (k=0).")
                print("Recall evaluation skipped.")
            else:
                for k, recall in results.items():
                    print(f"Recall@{k}: {recall:.3f} ({recall:.1%})")

            end = time.perf_counter()
            minutes, seconds = divmod(end - start, 60)
            print("\nEvaluation completed successfully.")
            print(f"Total evaluation time: {int(minutes)} min "
                  f"{seconds:.2f} sec\n")

        except (ValidationError, OSError, ValueError) as e:
            print(f"Evaluation error: {e}")
            raise SystemExit(1)
