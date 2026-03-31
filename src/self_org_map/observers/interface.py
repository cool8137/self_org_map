from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class Observer(ABC):
    """Abstract interface for observability (logging, metrics, etc.)."""

    @abstractmethod
    def log_metric(self, name: str, value: float, step: Optional[int] = None):
        """Logs a numeric metric."""
        pass

    @abstractmethod
    def log_text(self, message: str, level: str = "INFO"):
        """Logs a text message."""
        pass

    @abstractmethod
    def log_params(self, params: Dict[str, Any]):
        """Logs configuration parameters."""
        pass

    @abstractmethod
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        """Logs/uploads an artifact file."""
        pass

    def end_run(self):
        """Optional: Signals the end of a logging session (e.g., closing an MLflow run)."""
        pass


class CompositeObserver(Observer):
    """Broadcasts to multiple observers."""
    def __init__(self, observers: list[Observer]):
        self.observers = observers

    def log_metric(self, name: str, value: float, step: Optional[int] = None):
        for obs in self.observers:
            obs.log_metric(name, value, step)

    def log_text(self, message: str, level: str = "INFO"):
        for obs in self.observers:
            obs.log_text(message, level)

    def log_params(self, params: Dict[str, Any]):
        for obs in self.observers:
            obs.log_params(params)

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        for obs in self.observers:
            obs.log_artifact(local_path, artifact_path)

    def end_run(self):
        for obs in self.observers:
            obs.end_run()
