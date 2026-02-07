from collections import Counter
from typing import Dict, List


class DataProfiler:
    def profile(self, rows: List[Dict[str, str]], label_col: str) -> Dict:
        if not rows:
            return {"num_rows": 0, "num_features": 0, "missing_ratio": {}, "label_distribution": {}}

        columns = list(rows[0].keys())
        feature_cols = [c for c in columns if c != label_col]
        missing_ratio = {}
        for col in feature_cols:
            missing = sum(1 for row in rows if row.get(col, "") == "")
            missing_ratio[col] = missing / len(rows)

        label_distribution = Counter(row[label_col] for row in rows if row.get(label_col, "") != "")

        return {
            "num_rows": len(rows),
            "num_features": len(feature_cols),
            "missing_ratio": missing_ratio,
            "label_distribution": dict(label_distribution),
        }
