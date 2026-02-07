#!/usr/bin/env python3
import argparse
import json

from auto_algo_agent.core.objective import Constraints
from auto_algo_agent.core.orchestrator import AutoAlgoOrchestrator, RunConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto Algo Designer Agent MVP runner")
    parser.add_argument("--train", required=True, help="Path to training CSV")
    parser.add_argument("--label", required=True, help="Label column")
    parser.add_argument("--metric", required=True, help="Primary metric, e.g. accuracy or r2")
    parser.add_argument("--target", required=True, type=float, help="Target threshold")
    parser.add_argument("--valid", default=None, help="Optional validation CSV path")
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--latency-ms-max", type=float, default=None)
    parser.add_argument("--report", default="reports/latest_report.json")
    args = parser.parse_args()

    constraints = Constraints(
        primary_metric=args.metric,
        target=args.target,
        max_iter=args.max_iter,
        latency_ms_max=args.latency_ms_max,
    )
    orchestrator = AutoAlgoOrchestrator(constraints)
    report = orchestrator.run(
        RunConfig(
            train_path=args.train,
            valid_path=args.valid,
            label_col=args.label,
            report_path=args.report,
        )
    )

    print(json.dumps({"final_state": report["final_state"], "best_iteration": report["best_iteration"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
