
import numpy as np
from self_org_map.metrics.interface import Metric



class QuantisationErrorMetric(Metric):
    """Quantisation Error metric.

    """
    def __init__(self, name: str = "quantisation_error"):
        super().__init__(name)
        self.reset()

    def update(self, input_vector: np.ndarray, self_org_map: np.ndarray) -> None:
        """
        input_vector: (num_data, num_feat)
        self_org_map: (width, depth, num_feat)
        """
        # shape: (width*height, num_feat)
        som_flat = self_org_map.reshape(-1, self_org_map.shape[-1])  # (M, F)
        # shape: (num_data, width*height)
        dists = np.linalg.norm(
            input_vector[:, np.newaxis, :] - som_flat[np.newaxis, :, :],
            axis=2
        )
        # shape: (num_data,)
        bmu_dists = np.min(dists, axis=1)

        self.total_bmu_dists += bmu_dists.sum()
        self.count += bmu_dists.shape[0]

    def compute(self) -> float:
        return self.total_bmu_dists / self.count if self.count > 0 else 0.0

    def reset(self):
        self.total_bmu_dists = 0.0
        self.count = 0