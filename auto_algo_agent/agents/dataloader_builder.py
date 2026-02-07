import csv
import random
from pathlib import Path
from typing import Dict, List, Tuple


class DataLoaderBuilder:
    def load_csv(self, path: str) -> List[Dict[str, str]]:
        with Path(path).open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def build(
        self,
        train_path: str,
        label_col: str,
        valid_path: str | None = None,
        valid_ratio: float = 0.2,
        seed: int = 42,
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
        train_rows = self.load_csv(train_path)

        if valid_path:
            return train_rows, self.load_csv(valid_path)

        rows = train_rows[:]
        random.Random(seed).shuffle(rows)
        split = int(len(rows) * (1 - valid_ratio))
        split = max(1, min(split, len(rows) - 1))
        return rows[:split], rows[split:]
