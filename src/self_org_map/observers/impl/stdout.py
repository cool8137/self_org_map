import os
import shutil
import uuid
from typing import Dict, Any, Optional
from ..interface import Observer

class StdOutObserver(Observer):
    """Simple observer that logs to stdout and saves artifacts locally."""
    def __init__(self, artifacts_base_path: str = "artifacts/visualisations"):
        self.artifacts_base_path = artifacts_base_path
        os.makedirs(self.artifacts_base_path, exist_ok=True)

    def log_metric(self, name: str, value: float, step: Optional[int] = None):
        step_str = f" [step {step}]" if step is not None else ""
        print(f"Metric: {name} = {value:.4f}{step_str}")

    def log_text(self, message: str, level: str = "INFO"):
        print(f"[{level}] {message}")

    def log_params(self, params: Dict[str, Any]):
        print(f"Parameters: {params}")

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        if not os.path.exists(local_path):
            print(f"[WARNING] Artifact source path does not exist: {local_path}")
            return

        # Generate a unique name if not provided
        filename = os.path.basename(local_path)
        if artifact_path:
            dest_path = os.path.join(self.artifacts_base_path, artifact_path)
        else:
            unique_prefix = str(uuid.uuid4())[:8]
            dest_path = os.path.join(self.artifacts_base_path, f"{unique_prefix}_{filename}")

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        shutil.copy(local_path, dest_path)
        print(f"Artifact logged: {dest_path}")
