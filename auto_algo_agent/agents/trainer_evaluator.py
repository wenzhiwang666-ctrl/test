import time
from typing import Dict, List, Tuple

from auto_algo_agent.pipelines.tabular import (
    LinearBinaryClassifier,
    LinearRegressor,
    MajorityClassifier,
    MeanRegressor,
    TabularPreprocessor,
    accuracy,
    mae,
    mse,
    r2,
    split_xy,
)


class TrainerEvaluator:
    def train_and_validate(
        self,
        train_rows: List[Dict[str, str]],
        valid_rows: List[Dict[str, str]],
        label_col: str,
        task_type: str,
        selected_model: str,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        preprocessor = TabularPreprocessor()
        preprocessor.fit(train_rows, label_col)

        train_x_rows, train_y = split_xy(train_rows, label_col, task_type)
        valid_x_rows, valid_y = split_xy(valid_rows, label_col, task_type)
        x_train = preprocessor.transform(train_x_rows)
        x_valid = preprocessor.transform(valid_x_rows)

        model = self._build_model(selected_model)
        model.fit(x_train, train_y)

        t0 = time.perf_counter()
        valid_pred = model.predict(x_valid)
        latency_ms = (time.perf_counter() - t0) * 1000 / max(1, len(x_valid))

        train_pred = model.predict(x_train)

        train_metrics = self._metrics(task_type, train_y, train_pred)
        valid_metrics = self._metrics(task_type, valid_y, valid_pred)
        valid_metrics["latency_ms"] = latency_ms

        return train_metrics, valid_metrics

    def _build_model(self, model_name: str):
        if model_name == "majority_classifier":
            return MajorityClassifier()
        if model_name == "linear_binary_classifier":
            return LinearBinaryClassifier()
        if model_name == "mean_regressor":
            return MeanRegressor()
        if model_name == "linear_regressor":
            return LinearRegressor()
        return MeanRegressor()

    def _metrics(self, task_type: str, y_true: List, y_pred: List) -> Dict[str, float]:
        if task_type == "classification":
            acc = accuracy(y_true, y_pred)
            return {
                "accuracy": acc,
            }
        return {
            "r2": r2(y_true, y_pred),
            "mse": mse(y_true, y_pred),
            "mae": mae(y_true, y_pred),
        }
