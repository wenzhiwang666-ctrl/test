from dataclasses import asdict, dataclass
from typing import Dict, Optional

from auto_algo_agent.agents.data_profiler import DataProfiler
from auto_algo_agent.agents.dataloader_builder import DataLoaderBuilder
from auto_algo_agent.agents.optimizer import Optimizer
from auto_algo_agent.agents.pipeline_designer import PipelineDesigner
from auto_algo_agent.agents.reflector import Reflector
from auto_algo_agent.agents.reporter import Reporter
from auto_algo_agent.agents.task_analyst import TaskAnalyst
from auto_algo_agent.agents.trainer_evaluator import TrainerEvaluator
from auto_algo_agent.core.objective import Constraints, ObjectiveChecker
from auto_algo_agent.core.state_machine import AgentState


@dataclass
class RunConfig:
    train_path: str
    label_col: str
    valid_path: Optional[str] = None
    schema: Optional[Dict] = None
    report_path: str = "reports/latest_report.json"


class AutoAlgoOrchestrator:
    def __init__(self, constraints: Constraints):
        self.constraints = constraints
        self.checker = ObjectiveChecker(constraints)
        self.state = AgentState.INIT

        self.task_analyst = TaskAnalyst()
        self.data_profiler = DataProfiler()
        self.pipeline_designer = PipelineDesigner()
        self.dataloader_builder = DataLoaderBuilder()
        self.trainer = TrainerEvaluator()
        self.reflector = Reflector()
        self.optimizer = Optimizer()
        self.reporter = Reporter()

    def run(self, config: RunConfig) -> Dict:
        self.state = AgentState.INGEST_DATA
        train_rows, valid_rows = self.dataloader_builder.build(
            train_path=config.train_path,
            valid_path=config.valid_path,
            label_col=config.label_col,
        )

        self.state = AgentState.INFER_TASK
        task_type = self.task_analyst.infer_task(train_rows, config.label_col, config.schema)

        self.state = AgentState.PROFILE_DATA
        profile = self.data_profiler.profile(train_rows, config.label_col)

        history = []
        previous_actions = []
        best_valid = None
        best_iter = 0

        for iteration in range(1, self.constraints.max_iter + 1):
            self.state = AgentState.DESIGN_PIPELINE
            design = self.pipeline_designer.design(task_type, iteration, previous_actions)

            self.state = AgentState.TRAIN
            train_metrics, valid_metrics = self.trainer.train_and_validate(
                train_rows,
                valid_rows,
                config.label_col,
                task_type,
                design["selected_model"],
            )

            self.state = AgentState.CHECK_GOAL
            met, reason = self.checker.check(valid_metrics)

            history_item = {
                "iteration": iteration,
                "state": self.state.value,
                "design": design,
                "train_metrics": train_metrics,
                "valid_metrics": valid_metrics,
                "objective_reason": reason,
            }
            history.append(history_item)

            metric_name = self.constraints.primary_metric
            current_value = valid_metrics.get(metric_name, float("-inf"))
            if best_valid is None or current_value > best_valid:
                best_valid = current_value
                best_iter = iteration

            if met:
                self.state = AgentState.SUCCESS
                break

            self.state = AgentState.REFLECT
            reflection = self.reflector.reflect(
                iteration,
                train_metrics,
                valid_metrics,
                self.constraints.primary_metric,
                self.constraints.target,
            )
            history_item["reflection"] = reflection

            self.state = AgentState.OPTIMIZE
            previous_actions = self.optimizer.choose_actions(reflection)
            history_item["selected_actions"] = previous_actions
        else:
            self.state = AgentState.STOP_MAX_ITER

        report = {
            "final_state": self.state.value,
            "task_type": task_type,
            "constraints": asdict(self.constraints),
            "profile": profile,
            "best_iteration": best_iter,
            "best_valid_primary_metric": best_valid,
            "history": history,
        }
        self.reporter.write(report, config.report_path)
        return report
