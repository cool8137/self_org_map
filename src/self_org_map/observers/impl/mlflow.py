import mlflow
from typing import Dict, Any, Optional
from ..interface import Observer

class MLflowObserver(Observer):
    """Observer that logs to MLflow."""
    def __init__(self, experiment_name: str, run_name: Optional[str] = None):
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.should_end_run = False
        mlflow.set_experiment(experiment_name)
        if not mlflow.active_run():
            mlflow.start_run(run_name=run_name)
            self.should_end_run = True

    def log_metric(self, name: str, value: float, step: Optional[int] = None):
        mlflow.log_metric(name, value, step=step)

    def log_text(self, message: str, level: str = "INFO"):
        mlflow.log_text(f"[{level}] {message}", f"logs/{level.lower()}.txt")

    def log_params(self, params: Dict[str, Any]):
        mlflow.log_params(params)

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        mlflow.log_artifact(local_path, artifact_path)

    def end_run(self):
        """Ends the MLflow run."""
        if self.should_end_run and mlflow.active_run():
            mlflow.end_run()
