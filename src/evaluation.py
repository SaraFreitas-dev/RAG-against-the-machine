"""
Evaluation metrics
Retrieval quality is measured with a recall@k metric.

Recall@k Calculation
For each question, recall@k is the share of its correct sources that you retrieve in your
top-k results. A correct source counts as found when one of your results is in the same
file and overlaps its character range.

The overlap bar is low (an IoU of 0.05), so you do not need to match the reference span
exactly: retrieving a chunk that covers the right region of the right file is enough. A
result in a different file never counts, which is why file_path must be exact.
The moulinette validates your output, then reports recall at several values of k. Docs must
reach 80 % recall@5, code 50 %.
"""
from pydantic import ValidationError
from pathlib import Path
import time
from .models import (
    RagDataset,
    StudentSearchResults,
    AnsweredQuestion,
    MinimalSource
)


class Evaluator:
    def _calculate_iou(
        self,
        source_a: MinimalSource,
        source_b: MinimalSource
    ) -> float:
        """
        Calculate the Intersection over Union (IoU) of two sources.
        Return 0.0 if file paths differ or the union is zero.
        """
        if source_a.file_path != source_b.file_path:
            return 0.0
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
        return (intersection / union)

    def _calculate_recall(
        self,
        reference_sources: list[MinimalSource],
        retrieved_sources: list[MinimalSource],
        k: int
    ) -> float:
        """
        Calculate recall@k for a single question.
        reference_sources: Ground-truth sources.
        retrieved_sources: Sources retrieved by BM25.
        k: Number of top-ranked retrieved sources to consider.
        Recall@k= counter / len(reference_sources)
        """
        if k < 0:
            raise ValueError("K can not be negative.")
        if not reference_sources:
            return 0.0
        
        match_counter: int = 0
        for ref in reference_sources:
            for retrieved in retrieved_sources[:k]:
                if self._calculate_iou(ref, retrieved) >= 0.05:
                    match_counter += 1
                    break
        return (match_counter / len(reference_sources))

    def evaluate(self, student_search_results_path: str, dataset_path: str):
        """
        Call previous private evaluation functions
        This function will be called with cli
        """
        st_path = Path(student_search_results_path)
        dts_path = Path(dataset_path)
        if not st_path.is_file():
            print(f"Error: file {student_search_results_path} couldn't be found.")
            raise SystemExit(1)
        if not dts_path.is_file():
            print(f"Error: file {dataset_path} couldn't be found.")
            raise SystemExit(1)
        start = time.perf_counter()

        try:
            with open(st_path, "r", encoding="utf-8") as f:
                student_json = f.read()
                student_search = StudentSearchResults.model_validate_json(
                    student_json
                )

            with open(dts_path, "r", encoding="utf-8") as f:
                answered_json = f.read()
            rag_dataset = RagDataset.model_validate_json(answered_json)
            # Validate that all questions are answered in this JSON
            if not rag_dataset.rag_questions or not all(
                isinstance(question, AnsweredQuestion)
                for question in rag_dataset.rag_questions
            ):
                print("Error: dataset must contain answered questions.")
                raise SystemExit(1)

        except (ValidationError, OSError) as e:
            print(f"Invalid dataset JSON: {e}")
            raise SystemExit(1)
