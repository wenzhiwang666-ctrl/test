import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple


def _to_float(value: str) -> float | None:
    cleaned = (value or "").strip()
    if cleaned == "":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


class TabularPreprocessor:
    def __init__(self):
        self.feature_cols: List[str] = []
        self.numeric_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.numeric_mean: Dict[str, float] = {}
        self.cat_vocab: Dict[str, Dict[str, int]] = {}

    def fit(self, rows: List[Dict[str, str]], label_col: str) -> None:
        if not rows:
            return
        self.feature_cols = [c for c in rows[0].keys() if c != label_col]
        for col in self.feature_cols:
            numeric_values = [_to_float(row.get(col, "")) for row in rows]
            valid = [v for v in numeric_values if v is not None]
            if len(valid) >= max(3, int(0.7 * len(rows))):
                self.numeric_cols.append(col)
                self.numeric_mean[col] = sum(valid) / len(valid)
            else:
                self.categorical_cols.append(col)
                vocab = {}
                for row in rows:
                    token = row.get(col, "") or "__MISSING__"
                    if token not in vocab:
                        vocab[token] = len(vocab)
                self.cat_vocab[col] = vocab

    def transform(self, rows: List[Dict[str, str]]) -> List[List[float]]:
        vectors = []
        for row in rows:
            vec: List[float] = []
            for col in self.numeric_cols:
                value = _to_float(row.get(col, ""))
                vec.append(value if value is not None else self.numeric_mean[col])
            for col in self.categorical_cols:
                token = row.get(col, "") or "__MISSING__"
                idx = self.cat_vocab[col].get(token)
                size = max(1, len(self.cat_vocab[col]))
                vec.append((idx if idx is not None else 0) / size)
            vectors.append(vec)
        return vectors


class MajorityClassifier:
    def __init__(self):
        self.majority = "0"

    def fit(self, _: Sequence[Sequence[float]], y: Sequence[str]) -> None:
        self.majority = Counter(y).most_common(1)[0][0]

    def predict(self, x: Sequence[Sequence[float]]) -> List[str]:
        return [self.majority for _ in x]


class MeanRegressor:
    def __init__(self):
        self.mean = 0.0

    def fit(self, _: Sequence[Sequence[float]], y: Sequence[float]) -> None:
        self.mean = sum(y) / max(1, len(y))

    def predict(self, x: Sequence[Sequence[float]]) -> List[float]:
        return [self.mean for _ in x]


class LinearBinaryClassifier:
    def __init__(self, lr: float = 0.05, epochs: int = 200):
        self.lr = lr
        self.epochs = epochs
        self.weights: List[float] = []
        self.bias = 0.0
        self.classes: List[str] = []

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[str]) -> None:
        self.classes = sorted(set(y))
        if len(self.classes) != 2:
            self.classes = [self.classes[0], self.classes[0]]
        y_bin = [1.0 if t == self.classes[1] else 0.0 for t in y]
        dim = len(x[0]) if x else 0
        self.weights = [0.0] * dim

        for _ in range(self.epochs):
            for xi, yi in zip(x, y_bin):
                z = sum(w * v for w, v in zip(self.weights, xi)) + self.bias
                pred = 1.0 / (1.0 + math.exp(-max(min(z, 35.0), -35.0)))
                error = pred - yi
                for j in range(dim):
                    self.weights[j] -= self.lr * error * xi[j]
                self.bias -= self.lr * error

    def predict(self, x: Sequence[Sequence[float]]) -> List[str]:
        out = []
        for xi in x:
            z = sum(w * v for w, v in zip(self.weights, xi)) + self.bias
            pred = 1.0 / (1.0 + math.exp(-max(min(z, 35.0), -35.0)))
            out.append(self.classes[1] if pred >= 0.5 else self.classes[0])
        return out


class LinearRegressor:
    def __init__(self, lr: float = 0.01, epochs: int = 300):
        self.lr = lr
        self.epochs = epochs
        self.weights: List[float] = []
        self.bias = 0.0

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[float]) -> None:
        dim = len(x[0]) if x else 0
        self.weights = [0.0] * dim
        for _ in range(self.epochs):
            for xi, yi in zip(x, y):
                pred = sum(w * v for w, v in zip(self.weights, xi)) + self.bias
                error = pred - yi
                for j in range(dim):
                    self.weights[j] -= self.lr * error * xi[j]
                self.bias -= self.lr * error

    def predict(self, x: Sequence[Sequence[float]]) -> List[float]:
        return [sum(w * v for w, v in zip(self.weights, xi)) + self.bias for xi in x]


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)


def mse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    if not y_true:
        return 0.0
    return sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    if not y_true:
        return 0.0
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def r2(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    if not y_true:
        return 0.0
    mean = sum(y_true) / len(y_true)
    ss_tot = sum((y - mean) ** 2 for y in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    if ss_tot == 0:
        return 0.0
    return 1 - ss_res / ss_tot


def split_xy(rows: List[Dict[str, str]], label_col: str, task_type: str) -> Tuple[List[Dict[str, str]], List]:
    x_rows = []
    y = []
    for row in rows:
        if row.get(label_col, "") == "":
            continue
        copied = dict(row)
        label = copied.pop(label_col)
        x_rows.append(copied)
        if task_type == "classification":
            y.append(label)
        else:
            y.append(float(label))
    return x_rows, y
