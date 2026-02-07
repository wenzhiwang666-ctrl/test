from typing import Dict, List


class PipelineDesigner:
    """Choose model candidates based on task and iteration history."""

    def design(self, task_type: str, iteration: int, previous_actions: List[str]) -> Dict:
        if task_type == "classification":
            candidates = ["majority_classifier", "linear_binary_classifier"]
        else:
            candidates = ["mean_regressor", "linear_regressor"]

        preferred = candidates[min(iteration - 1, len(candidates) - 1)]
        if "switch_model_family" in previous_actions:
            preferred = candidates[-1]

        return {
            "task_type": task_type,
            "model_candidates": candidates,
            "selected_model": preferred,
            "feature_strategy": "auto_numerical_plus_categorical_encoding",
        }
