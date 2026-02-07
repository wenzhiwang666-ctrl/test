from collections import Counter
from typing import Dict, List


class TaskAnalyst:
    """Infer basic task type from schema or observed labels."""

    def infer_task(self, rows: List[Dict[str, str]], label_col: str, schema: Dict | None = None) -> str:
        if schema and "label" in schema and "dtype" in schema["label"]:
            dtype = schema["label"]["dtype"].lower()
            if dtype in {"binary", "multiclass", "classification"}:
                return "classification"
            if dtype in {"numerical", "regression", "float"}:
                return "regression"

        labels = [row[label_col] for row in rows if row.get(label_col, "") != ""]
        unique = set(labels)
        if len(unique) <= 20:
            is_numeric = True
            for value in unique:
                cleaned = value.replace(".", "", 1).replace("-", "", 1)
                if not cleaned.isdigit():
                    is_numeric = False
                    break
            if not is_numeric:
                return "classification"

            counter = Counter(labels)
            if len(unique) <= 10 and max(counter.values()) / max(1, len(labels)) <= 0.95:
                return "classification"

        return "regression"
