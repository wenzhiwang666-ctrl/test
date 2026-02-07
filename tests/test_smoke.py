import csv
import tempfile
import unittest
from pathlib import Path

from auto_algo_agent.core.objective import Constraints
from auto_algo_agent.core.orchestrator import AutoAlgoOrchestrator, RunConfig


class SmokeTest(unittest.TestCase):
    def test_classification_pipeline_runs(self):
        with tempfile.TemporaryDirectory() as td:
            data_path = Path(td) / "train.csv"
            rows = [
                {"x1": "0", "x2": "a", "y": "0"},
                {"x1": "1", "x2": "a", "y": "0"},
                {"x1": "2", "x2": "b", "y": "1"},
                {"x1": "3", "x2": "b", "y": "1"},
                {"x1": "4", "x2": "b", "y": "1"},
                {"x1": "5", "x2": "a", "y": "0"},
            ]
            with data_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["x1", "x2", "y"])
                writer.writeheader()
                writer.writerows(rows)

            report_path = Path(td) / "report.json"
            orchestrator = AutoAlgoOrchestrator(
                Constraints(primary_metric="accuracy", target=0.5, max_iter=3)
            )
            report = orchestrator.run(
                RunConfig(train_path=str(data_path), label_col="y", report_path=str(report_path))
            )

            self.assertIn(report["final_state"], {"SUCCESS", "STOP_MAX_ITER"})
            self.assertTrue(report_path.exists())
            self.assertGreaterEqual(len(report["history"]), 1)


if __name__ == "__main__":
    unittest.main()
