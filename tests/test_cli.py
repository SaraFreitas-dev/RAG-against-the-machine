"""Unit tests for the RAG command-line interface."""

from unittest.mock import patch
from src.cli import CLI
from pathlib import Path
from src.models import (
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    MinimalSource
)


def test_answer_without_sources() -> None:
    """Do not load the LLM when retrieval returns no sources."""

    with patch("src.cli.Searcher") as mock_searcher:
        with patch("src.answer_generator.AnswerGenerator") as mock_generator:
            mock_searcher.return_value.search.return_value = []

            cli = CLI()
            answer = cli.answer("What is RAG?", k=0)

            assert answer == (
                "No relevant sources were found for this query."
            )

            mock_searcher.return_value.search.assert_called_once_with(
                "What is RAG?", 0
            )
            mock_generator.assert_not_called()


def test_answer_dataset_without_sources(tmp_path: Path) -> None:
    """Save an answer without loading the model when no sources exist."""
    student = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="What is RAG?",
                retrieved_sources=[]
            )
        ],
        k=0
    )

    input_path = tmp_path / "input.json"
    output_dir = tmp_path / "answers"
    input_path.write_text(
        student.model_dump_json(),
        encoding="utf-8"
    )

    with patch("src.answer_generator.AnswerGenerator") as mock_generator:
        CLI().answer_dataset(
            student_search_results_path=str(input_path),
            save_directory=str(output_dir)
        )

        mock_generator.return_value.load_model.assert_not_called()

    output_path = output_dir / "input.json"
    assert output_path.is_file()

    saved = StudentSearchResultsAndAnswer.model_validate_json(
        output_path.read_text(encoding="utf-8")
    )

    assert saved.k == 0
    assert len(saved.search_results) == 1
    assert saved.search_results[0].answer == (
        "No relevant sources were found for this query."
    )


def test_answer_dataset_empty_question(tmp_path: Path) -> None:
    """Handle an empty question without generating an answer."""
    source = MinimalSource(
        file_path="example.py",
        first_character_index=0,
        last_character_index=10
    )

    student = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="   ",
                retrieved_sources=[source]
            )
        ],
        k=1
    )

    input_path = tmp_path / "input.json"
    output_dir = tmp_path / "answers"

    input_path.write_text(
        student.model_dump_json(),
        encoding="utf-8"
    )

    with patch("src.answer_generator.AnswerGenerator") as mock_generator:
        CLI().answer_dataset(
            student_search_results_path=str(input_path),
            save_directory=str(output_dir)
        )

        mock_generator.return_value.load_model.assert_not_called()
        mock_generator.return_value.generate_answer.assert_not_called()

    output_path = output_dir / "input.json"

    saved = StudentSearchResultsAndAnswer.model_validate_json(
        output_path.read_text(encoding="utf-8")
    )

    assert saved.search_results[0].answer == (
        "No question was provided."
    )
