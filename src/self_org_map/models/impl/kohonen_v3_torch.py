

import numpy as np
import torch

from self_org_map.models.interface import SelfOrgMapConfig, SelfOrgMapModel
from self_org_map.models.registry import ModelRegistry, ModelType
from self_org_map.observers.interface import Observer
from self_org_map.metrics.impl.quantisation_error import QuantisationErrorMetric
from self_org_map.metrics.impl.topographic_error import TopographicErrorMetric


@ModelRegistry.register(ModelType.KOHONEN_V3_TORCH)
class KohonenV3TorchModel(SelfOrgMapModel):
    """
    Kohonen V3 PyTorch based model
    Implementation of Kohonen model that uses pytorch based vectorised calculations
    which is more efficient when used with GPU or MPS on large dataset.
    """
    def __init__(self, observer: Observer) -> None:
        self.observer = observer
        self.weights: torch.Tensor = None
        self.device = _get_best_device()
    
    def train(self, input_data: np.ndarray, config: SelfOrgMapConfig) -> None:
        self.observer.log_text(f"Starting training, model_type: {self.model_type}")
        sigma_0 = config.neighbourhood_radious_0
        alpha_0 = config.learning_rate_0
        num_data, num_feat = input_data.shape
        self.weights = torch.rand(
            (config.width, config.height, num_feat),
            device=self.device,
        )
        time_constant = config.n_max_iterations / np.log(sigma_0)
        # shape: (num_data, num_feat)
        vt = torch.tensor(input_data.astype(np.float32), device=self.device)
        
        qe_metric = QuantisationErrorMetric()
        te_metric = TopographicErrorMetric()

        for t in range(config.n_max_iterations):
            sigma_t = sigma_0 * np.exp(-t/time_constant)
            alpha_t = alpha_0 * np.exp(-t/time_constant)
            # shape: (width, height, 1, num_feat)
            weights_reshaped = self.weights.reshape((config.width, config.height, 1, num_feat))
            # shape: (1, 1, num_data, num_feat)
            vt_reshaped = vt.reshape((1, 1, num_data, num_feat))
            # shape: (width*height, num_data)
            weight_to_vt_distances = torch.sum(
                (weights_reshaped - vt_reshaped) ** 2,
                axis=3,
            ).reshape((config.width * config.height, num_data))
            # shape: (num_data,)
            bmu_indices_for_each_data = torch.argmin(
                weight_to_vt_distances,
                axis=0,
            )
            # shape: (num_data,)
            bmu_coords = torch.stack(torch.unravel_index(bmu_indices_for_each_data, (config.width, config.height)), dim=1)
            bmu_x, bmu_y = bmu_coords[:, 0], bmu_coords[:, 1]

            # shape: (width, height)
            grid_x, grid_y = torch.meshgrid(
                torch.arange(config.width, device=self.device),
                torch.arange(config.height, device=self.device),
                indexing='ij'
            )
            
            # shape: (width, height, num_data)
            di = torch.sqrt(((grid_x.unsqueeze(-1) - bmu_x) ** 2).float() + ((grid_y.unsqueeze(-1) - bmu_y) ** 2).float())
            theta_t = torch.exp(-(di ** 2) / (2*(sigma_t ** 2)))
            
            # Update weights: weights += alpha_t * sum_over_data(theta_t * (vt - weight))
            # shape: (width, height, num_data, num_feat)
            delta = vt_reshaped - weights_reshaped
            # shape: (width, height, num_feat)
            update = torch.sum(theta_t.unsqueeze(-1) * delta, dim=2)
            self.weights += alpha_t * update

            if t % 10 == 0:
                qe_metric.reset()
                te_metric.reset()
                # Use .numpy() for weights since metrics expect ndarray
                self_org_map_np = self.weights.detach().cpu().numpy()
                qe_metric.update(input_data, self_org_map_np)
                te_metric.update(input_data, self_org_map_np)
                self.observer.log_metric("quantisation_error", qe_metric.compute(), step=t)
                self.observer.log_metric("topographic_error", te_metric.compute(), step=t)

    def get_map(self) -> np.ndarray:
        return self.weights.detach().cpu().numpy() if self.weights is not None else None

def _get_best_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")
