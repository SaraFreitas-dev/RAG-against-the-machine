import time
from tqdm import tqdm
from pydantic import ValidationError
from pathlib import Path
from .indexer import Indexer
from .searcher import Searcher
from .chunking import Chunker
from .models import (
    RagDataset,
    MinimalSearchResults,
    StudentSearchResults
)


class CLI:
    """
    Command-line interface for the RAG project.
    """

    def index(self,
              max_chunk_size: int = 2000,
              root_path: str = "data/raw",
              output_path: str = "data/processed/") -> None:
        """
        Ingest data/raw/ and build the index under data/processed/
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
        print(f"Total chunks: {len(indexer.chunks_lst)}")
        print(f"Total indexing time: {end - start:.2f} seconds")
        print(f"Ingestion complete! Indices saved under {output_path}")

    def search(self,
               query: str,
               k: int = 5,
               index_path: str = "data/processed") -> None:
        """
        Return the top-k sources for a single query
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
                    f"[{source.first_character_index}:{source.last_character_index}]"
                )
            end = time.perf_counter()
            print(f"Total searching time: {end - start:.2f} seconds\n")

        except (FileNotFoundError, NotADirectoryError,
                ValueError, RuntimeError) as e:
            print(f"{type(e).__name__}: {e}")
            raise SystemExit(1)

    def answer(self,
               query: str,
               k: int = 5,
               index_path: str = "data/processed",
               model_name: str = "Qwen/Qwen3-0.6B") -> str:
        """
        Answer a single query using the retrieved context
        Run example: uv run python -m src answer <query> -–k <int>
        """
        try:
            from .answer_generator import AnswerGenerator

            start = time.perf_counter()
            print("Loading search index...", flush=True)
            searcher = Searcher(index_path)
            searcher.load_index()

            print("Retrieving sources...", flush=True)
            sources = searcher.search(query, k)

            print("Loading Qwen model...", flush=True)
            generator = AnswerGenerator(model_name)
            generator.load_model()

            print("\n============================")
            print("Generating answer...")
            print("============================\n", flush=True)
            answer = generator.generate_answer(query, sources)
            end = time.perf_counter()
            print(f"Total answer time: {end - start:.2f} seconds\n")
            return answer
        except (FileNotFoundError, NotADirectoryError,
                ValueError, RuntimeError, OSError) as e:
            print(f"{type(e).__name__}: {e}")
            raise SystemExit(1)

    def search_dataset(self,
                       dataset_path: str,
                       k: int,
                       save_directory: str,
                       index_path: str = "data/processed") -> None:
        """
        Run search over a whole dataset and write a
        StudentSearchResults JSON file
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

        with open(path, "r", encoding="utf-8") as f:
            json_dataset = f.read()
        try:
            rag_dataset = RagDataset.model_validate_json(json_dataset)
        except ValidationError as e:
            print(f"Invalid dataset JSON: {e}")
            raise SystemExit(1)
        search_results: list[MinimalSearchResults] = []
        searcher = Searcher(index_path)
        searcher.load_index()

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
        print(f"Saved student_search_results to {output_path}")
