
import numpy as np
from self_org_map.metrics.interface import Metric



class TopographicErrorMetric(Metric):
    """Topographic Error metric.

    """
    def __init__(self, name: str = "topographic_error"):
        super().__init__(name)
        self.reset()

    def update(self, input_vector: np.ndarray, self_org_map: np.ndarray) -> None:
        """
        input_vector: (num_data, num_feat)
        self_org_map: (width, depth, num_feat)
        """
        width, height, num_feat = self_org_map.shape
        num_neurons = width * height
        if num_neurons < 2:
            # Cannot calculate 2nd BMU if there's only one neuron.
            # We'll treat this as 0 violations (or 100% topographic accuracy).
            self.total_is_adjacent += input_vector.shape[0]
            self.count += input_vector.shape[0]
            return

        # shape: (width*height, num_feat)
        som_flat = self_org_map.reshape(-1, num_feat)
        # shape: (num_data, width*height)
        dists = np.linalg.norm(
            input_vector[:, None, :] - som_flat[None, :, :],
            axis=2
        )
        # Get indices of BMU and 2nd BMU
        # shape: (num_data, 2)
        bmu_indices = np.argsort(dists, axis=1)[:, :2]
        # Convert flat indices to 2D grid coords
        # shape: (num_data, 2)
        first_bmu_coords = np.column_stack(np.unravel_index(bmu_indices[:, 0], (width, height)))
        second_bmu_coords = np.column_stack(np.unravel_index(bmu_indices[:, 1], (width, height)))

        # Compute grid distance between BMU and 2nd BMU
        # shape: (num_data, 2)
        grid_dist = np.abs(first_bmu_coords - second_bmu_coords)

        # Adjacent if 8-neighbors (Chebyshev distance max == 1)
        # This also ensures they are NOT the same neuron (max_dist would be 0)
        max_dist = np.max(grid_dist, axis=1)
        is_adjacent = (max_dist == 1)

        self.total_is_adjacent += is_adjacent.sum()
        self.count += is_adjacent.shape[0]

    def compute(self) -> float:
        return 1.0 - self.total_is_adjacent / self.count if self.count > 0 else 1.0

    def reset(self):
        self.total_is_adjacent = 0.0
        self.count = 0
