from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class Constraints:
    primary_metric: str
    target: float
    max_iter: int = 10
    latency_ms_max: float | None = None


class ObjectiveChecker:
    def __init__(self, constraints: Constraints):
        self.constraints = constraints

    def check(self, metrics: Dict[str, float]) -> Tuple[bool, str]:
        metric_name = self.constraints.primary_metric
        if metric_name not in metrics:
            return False, f"missing primary metric: {metric_name}"

        metric_value = metrics[metric_name]
        meets_metric = metric_value >= self.constraints.target
        if not meets_metric:
            return False, f"{metric_name}={metric_value:.4f} < target={self.constraints.target:.4f}"

        if self.constraints.latency_ms_max is not None:
            latency = metrics.get("latency_ms")
            if latency is None:
                return False, "missing latency metric"
            if latency > self.constraints.latency_ms_max:
                return False, (
                    f"latency_ms={latency:.2f} exceeds "
                    f"{self.constraints.latency_ms_max:.2f}"
                )

        return True, "objective met"
