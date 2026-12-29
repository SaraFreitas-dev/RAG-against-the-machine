"""Unit tests for recall evaluation using small synthetic datasets."""

import tempfile
import unittest
from pathlib import Path

from src.evaluation import Evaluator
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion
)


class TestEvaluator(unittest.TestCase):
    """Check Recall@K, source overlap and invalid evaluation inputs."""

    def setUp(self) -> None:
        self.evaluator = Evaluator()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)

    def make_source(
        self, file_path: str, start: int, end: int
    ) -> MinimalSource:
        """Build a source with valid character offsets."""
        return MinimalSource(
            file_path=file_path,
            first_character_index=start,
            last_character_index=end,
        )

    def evaluate_data(
        self,
        questions: list[AnsweredQuestion],
        results: list[MinimalSearchResults],
        k: int,
    ) -> tuple[int, dict[int, float]]:
        """Serialize both datasets and run the public evaluator."""
        dataset_questions: list[AnsweredQuestion | UnansweredQuestion] = list(
            questions)
        dataset = RagDataset(rag_questions=dataset_questions)
        student = StudentSearchResults(search_results=results, k=k)
        dataset_path = self.directory / "dataset.json"
        search_path = self.directory / "search.json"
        dataset_path.write_text(
            dataset.model_dump_json(), encoding="utf-8"
        )
        search_path.write_text(
            student.model_dump_json(), encoding="utf-8"
        )
        return self.evaluator.evaluate(
            str(search_path), str(dataset_path)
        )

    def make_question(
        self, question_id: str, sources: list[MinimalSource]
    ) -> AnsweredQuestion:
        """Build one ground-truth question."""
        return AnsweredQuestion(
            question_id=question_id,
            question="Where is the implementation?",
            sources=sources,
            answer="In the source code.",
        )

    def make_result(
        self, question_id: str, sources: list[MinimalSource]
    ) -> MinimalSearchResults:
        """Build one student's retrieval result."""
        return MinimalSearchResults(
            question_id=question_id,
            question="Where is the implementation?",
            retrieved_sources=sources,
        )

    def test_perfect_recall(self) -> None:
        """An exact ground-truth match gives recall equal to one."""
        source = self.make_source("module.py", 0, 100)
        count, recalls = self.evaluate_data(
            [self.make_question("q1", [source])],
            [self.make_result("q1", [source])],
            k=1,
        )
        self.assertEqual(count, 1)
        self.assertAlmostEqual(recalls[1], 1.0)

    def test_no_matching_source(self) -> None:
        """A result from another file cannot match the reference."""
        expected = self.make_source("expected.py", 0, 100)
        found = self.make_source("other.py", 0, 100)
        count, recalls = self.evaluate_data(
            [self.make_question("q1", [expected])],
            [self.make_result("q1", [found])],
            k=1,
        )
        self.assertEqual(count, 1)
        self.assertAlmostEqual(recalls[1], 0.0)

    def test_partial_recall(self) -> None:
        """Finding one of two expected sources produces 50% recall."""
        first = self.make_source("first.py", 0, 100)
        second = self.make_source("second.py", 0, 100)
        count, recalls = self.evaluate_data(
            [self.make_question("q1", [first, second])],
            [self.make_result("q1", [first])],
            k=1,
        )
        self.assertEqual(count, 1)
        self.assertAlmostEqual(recalls[1], 0.5)

    def test_overlapping_offsets_match(self) -> None:
        """Two sufficiently overlapping ranges in a file match."""
        expected = self.make_source("module.py", 0, 100)
        found = self.make_source("module.py", 50, 150)
        _, recalls = self.evaluate_data(
            [self.make_question("q1", [expected])],
            [self.make_result("q1", [found])],
            k=1,
        )
        self.assertAlmostEqual(recalls[1], 1.0)

    def test_non_overlapping_offsets_do_not_match(self) -> None:
        """Disjoint ranges in the same file are not matching sources."""
        expected = self.make_source("module.py", 0, 100)
        found = self.make_source("module.py", 200, 300)
        _, recalls = self.evaluate_data(
            [self.make_question("q1", [expected])],
            [self.make_result("q1", [found])],
            k=1,
        )
        self.assertAlmostEqual(recalls[1], 0.0)

    def test_recall_at_k(self) -> None:
        """A relevant second result improves recall between K=1 and 3."""
        expected = self.make_source("expected.py", 0, 100)
        wrong = self.make_source("wrong.py", 0, 100)
        count, recalls = self.evaluate_data(
            [self.make_question("q1", [expected])],
            [self.make_result("q1", [wrong, expected])],
            k=3,
        )
        self.assertEqual(count, 1)
        self.assertAlmostEqual(recalls[1], 0.0)
        self.assertAlmostEqual(recalls[3], 1.0)

    def test_mean_recall_over_questions(self) -> None:
        """Evaluate averages individual question scores."""
        first = self.make_source("first.py", 0, 100)
        second = self.make_source("second.py", 0, 100)
        wrong = self.make_source("wrong.py", 0, 100)
        count, recalls = self.evaluate_data(
            [
                self.make_question("q1", [first]),
                self.make_question("q2", [second]),
            ],
            [
                self.make_result("q1", [first]),
                self.make_result("q2", [wrong]),
            ],
            k=1,
        )
        self.assertEqual(count, 2)
        self.assertAlmostEqual(recalls[1], 0.5)

    def test_k_zero(self) -> None:
        """K=0 returns no retrieved-source recall."""
        expected = self.make_source("module.py", 0, 100)
        count, recalls = self.evaluate_data(
            [self.make_question("q1", [expected])],
            [self.make_result("q1", [])],
            k=0,
        )
        self.assertEqual(count, 1)
        self.assertEqual(recalls, {0: 0.0})

    def test_mismatched_question_ids(self) -> None:
        """Search results cannot refer to unrelated question IDs."""
        source = self.make_source("module.py", 0, 100)
        with self.assertRaises(ValueError):
            self.evaluate_data(
                [self.make_question("q1", [source])],
                [self.make_result("other", [source])],
                k=1,
            )

    def test_missing_dataset_file(self) -> None:
        """The evaluator reports a missing dataset path."""
        source = self.make_source("module.py", 0, 100)
        student = StudentSearchResults(
            search_results=[self.make_result("q1", [source])],
            k=1,
        )
        search_path = self.directory / "search.json"
        search_path.write_text(
            student.model_dump_json(), encoding="utf-8"
        )
        with self.assertRaises(SystemExit) as cm:
            self.evaluator.evaluate(
                str(search_path),
                str(self.directory / "missing.json")
            )

        self.assertEqual(cm.exception.code, 1)

    def test_invalid_json(self) -> None:
        """Malformed input JSON is rejected rather than evaluated."""
        search_path = self.directory / "invalid.json"
        dataset_path = self.directory / "dataset.json"
        search_path.write_text("{invalid JSON", encoding="utf-8")
        dataset_path.write_text(
            RagDataset(rag_questions=[]).model_dump_json(),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                str(search_path), str(dataset_path)
            )


if __name__ == "__main__":
    unittest.main()
