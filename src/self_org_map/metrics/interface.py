from abc import ABC, abstractmethod
from typing import Any, Optional
import numpy as np
import torch


class Metric(ABC):
    """Abstract interface for evaluation metrics."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def update(self, input_vector: np.ndarray, self_org_map: np.ndarray):
        """Updates internal state with batch predictions and targets."""
        pass

    @abstractmethod
    def compute(self) -> float:
        """Computes the final metric value from internal state."""
        pass

    @abstractmethod
    def reset(self):
        """Resets the internal state."""
        pass