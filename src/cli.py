import time
from .indexer import Indexer
from .searcher import Searcher
from .chunking import Chunker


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
                print(source)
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
