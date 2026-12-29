from tqdm import tqdm
from pathlib import Path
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

    def evaluate(self, student_search_results_path: str,
                 dataset_path: str) -> tuple[int, dict[int, float]]:
        """
        Call previous private evaluation functions
        This function will be called with cli
        """
        st_path = Path(student_search_results_path)
        dts_path = Path(dataset_path)
        if not st_path.is_file():
            print(f"Error: file {student_search_results_path} not found.")
            raise SystemExit(1)
        if not dts_path.is_file():
            print(f"Error: file {dataset_path} couldn't be found.")
            raise SystemExit(1)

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

        ref_questions = {
            question.question_id: question
            for question in rag_dataset.rag_questions
        }
        student_ids = [
            result.question_id
            for result in student_search.search_results
        ]

        # Check if there are search results
        if not student_search.search_results:
            raise ValueError("No search results to evaluate.")
        # Check duplicate IDs in reference dataset
        if len(ref_questions) != len(rag_dataset.rag_questions):
            raise ValueError("Duplicate question IDs in reference dataset.")
        # Check duplicate IDs in search results
        if len(student_ids) != len(set(student_ids)):
            raise ValueError("Duplicate question IDs in search results.")
        # Check if both datasets contain the same questions
        if set(student_ids) != set(ref_questions):
            raise ValueError("Question IDs do not match reference dataset.")

        # Get the each recall value until K
        # Mandatory 1, 3, 5, 10 if max_k is superior
        max_k = student_search.k
        if max_k == 0:
            return len(student_search.search_results), {0: 0.0}

        k_values = sorted({
            k for k in [1, 3, 5, 10, max_k]
            if 0 < k <= max_k
        })
        average_recalls: dict[int, float] = {}

        for k in k_values:
            recall_values: list[float] = []
            for result in tqdm(
                student_search.search_results,
                desc=f"Evaluating Recall@{k}",
                unit="question"
            ):
                ref = ref_questions.get(result.question_id)
                if ref is None:
                    raise ValueError(
                        f"Question ID {result.question_id} "
                        "not found in reference dataset.")
                if not isinstance(ref, AnsweredQuestion):
                    raise ValueError("Expected an answered question.")

                ref_sources = ref.sources
                retrieved_sources = result.retrieved_sources

                recall_values.append(self._calculate_recall(
                    ref_sources,
                    retrieved_sources,
                    k
                ))

            average_recalls[k] = sum(recall_values) / len(recall_values)
        return len(student_search.search_results), average_recalls
