from typing import Dict, List


class Reflector:
    def reflect(
        self,
        iteration: int,
        train_metrics: Dict[str, float],
        valid_metrics: Dict[str, float],
        primary_metric: str,
        target: float,
    ) -> Dict:
        train_value = train_metrics.get(primary_metric, 0.0)
        valid_value = valid_metrics.get(primary_metric, 0.0)
        gap = target - valid_value
        diagnosis: List[str] = []

        if train_value - valid_value > 0.1:
            diagnosis.append("overfitting")
        if valid_value < target and abs(train_value - valid_value) <= 0.1:
            diagnosis.append("underfitting")
        if not diagnosis:
            diagnosis.append("no_progress")

        actions = []
        if "overfitting" in diagnosis:
            actions.extend(["add_regularization", "early_stopping"])
        if "underfitting" in diagnosis:
            actions.extend(["increase_model_capacity", "switch_model_family"])
        if "no_progress" in diagnosis:
            actions.append("switch_model_family")

        return {
            "iteration": iteration,
            "result": {primary_metric: valid_value, "target": target},
            "gap": gap,
            "diagnosis": diagnosis,
            "evidence": [
                f"train_{primary_metric}={train_value:.4f}",
                f"valid_{primary_metric}={valid_value:.4f}",
            ],
            "next_actions": actions[:3],
        }
