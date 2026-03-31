

import os
from pathlib import Path
from uuid import uuid4

import numpy as np


class LocalDatasetRepo:
    """
    Local Dataset Reposetory
    to locally save and retireve numpy arrays.
    """

    def __init__(self) -> None:
        self.artifacts_path = Path("artifacts/datasets")
        if not os.path.exists(self.artifacts_path):
            os.makedirs(self.artifacts_path)

    def save(self, arr: np.ndarray) -> str:
        dataset_id = str(uuid4())
        np.save(self.dataset_path(dataset_id), arr)
        return dataset_id
    
    def retrieve(self, dataset_id: str) -> np.ndarray:
        arr = np.load(self.dataset_path(dataset_id))
        return arr

    def dataset_path(self, dataset_id: str) -> Path:
        return self.artifacts_path / f"{dataset_id}.npy"
