
from pathlib import Path
import pytest
from src.answer_generator import AnswerGenerator
from src.models import MinimalSource


SAMPLES = Path(__file__).parent / "files"


def make_source(filename: str) -> MinimalSource:
    """Create a source from an existing sample file."""
    path = SAMPLES / filename

    with open(path, "r", encoding="utf-8", newline="") as file:
        content = file.read()

    return MinimalSource(
        file_path=str(path),
        first_character_index=0,
        last_character_index=min(100, len(content))
    )


def test_extract_context() -> None:
    """Check that source text is extracted correctly."""
    generator = AnswerGenerator()
    source = make_source("sample.py")

    with open(source.file_path, "r",
              encoding="utf-8", newline="") as file:
        content = file.read()

    context = generator._extract_context([source])

    assert content[:source.last_character_index] in context
    assert source.file_path in context


def test_multiple_sources() -> None:
    """Check that multiple sources are combined."""
    generator = AnswerGenerator()

    sources = [
        make_source("sample.py"),
        make_source("sample.md"),
        make_source("sample.txt")
    ]

    context = generator._extract_context(sources)

    assert context.count("Source:") == 3


def test_empty_query() -> None:
    """Reject an empty query."""
    generator = AnswerGenerator()

    with pytest.raises(ValueError, match="No query"):
        generator.generate_answer("", [])


def test_model_not_loaded() -> None:
    """Prevent generation before loading the model."""
    generator = AnswerGenerator()
    source = make_source("sample.py")

    with pytest.raises(RuntimeError, match="Model and tokenizer"):
        generator.generate_answer("Explain this code", [source])


def test_invalid_token_budget() -> None:
    """Reject an invalid input token budget."""
    generator = AnswerGenerator(max_input_tokens=0)
    source = make_source("sample.py")

    with pytest.raises(ValueError, match="max_input_tokens"):
        generator.generate_answer("Explain this code", [source])


def test_real_answer_generation() -> None:
    """Test answer generation with real vLLM questions."""

    from src.searcher import Searcher

    searcher = Searcher("data/processed")
    searcher.load_index()

    generator = AnswerGenerator()
    generator.load_model()

    questions = [
        "How to configure OpenAI server?",
        "How does vLLM manage GPU memory?",
        "How is tensor parallelism configured in vLLM?"
    ]

    for query in questions:
        sources = searcher.search(query, k=5)

        assert sources

        answer = generator.generate_answer(query, sources)

        print(f"\nQuestion: {query}")
        print(f"Answer: {answer}\n")

        assert isinstance(answer, str)
        assert answer.strip()
