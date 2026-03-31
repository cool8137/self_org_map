

import numpy as np

from self_org_map.models.interface import SelfOrgMapConfig, SelfOrgMapModel
from self_org_map.models.registry import ModelRegistry, ModelType
from self_org_map.observers.interface import Observer
from self_org_map.metrics.impl.quantisation_error import QuantisationErrorMetric
from self_org_map.metrics.impl.topographic_error import TopographicErrorMetric


@ModelRegistry.register(ModelType.KOHONEN_V2_NUMPY)
class KohonenV2NumpyModel(SelfOrgMapModel):
    """
    Kohonen V2 Numpy based model
    Implementation of Kohonen model that uses numpy based vectorised calculations
    which is more efficient than python for loops.
    """

    def __init__(self, observer: Observer) -> None:
        self.observer = observer
        self.weights = None
    
    def train(self, input_data: np.ndarray, config: SelfOrgMapConfig) -> None:
        self.observer.log_text(f"Starting training, model_type: {self.model_type}")
        sigma_0 = config.neighbourhood_radious_0
        alpha_0 = config.learning_rate_0
        num_data, num_feat = input_data.shape
        self.weights = np.random.random((config.width, config.height, num_feat))
        time_constant = config.n_max_iterations / np.log(sigma_0)
        vt = input_data  # shape: (num_data, num_feat)
        
        qe_metric = QuantisationErrorMetric()
        te_metric = TopographicErrorMetric()

        for t in range(config.n_max_iterations):
            sigma_t = sigma_0 * np.exp(-t/time_constant)
            alpha_t = alpha_0 * np.exp(-t/time_constant)
            # shape: (width, height, 1, num_feat)
            weights_reshaped = self.weights[:,:,np.newaxis,:]
            # shape: (1, 1, num_data, num_feat)
            vt_reshaped = vt[np.newaxis, np.newaxis, :, :]
            # shape: (width*height, num_data)
            weight_to_vt_distances = np.sum(
                (weights_reshaped - vt_reshaped) ** 2,
                axis=3,
            ).reshape((config.width * config.height, num_data))
            # shape: (num_data,)
            bmu_indices_for_each_data = np.argmin(
                weight_to_vt_distances,
                axis=0,
            )
            # shape: (num_data,)
            bmu_x, bmu_y = np.unravel_index(bmu_indices_for_each_data, (config.width, config.height))
            # shape: (2, width, height)
            weight_x, weight_y = np.indices((config.width, config.height))
            
            # shape: (width, height, num_data)
            di = np.sqrt(((weight_x[:, :, np.newaxis] - bmu_x) ** 2) + ((weight_y[:, :, np.newaxis] - bmu_y) ** 2))
            theta_t = np.exp(-(di ** 2) / (2*(sigma_t ** 2)))
            
            # Update weights: weights += alpha_t * sum_over_data(theta_t * (vt - weight))
            # shape: (width, height, num_data, num_feat)
            delta = vt_reshaped - weights_reshaped
            # shape: (width, height, num_feat)
            update = np.sum(theta_t[:, :, :, np.newaxis] * delta, axis=2)
            self.weights += alpha_t * update

            if t % 10 == 0:
                qe_metric.reset()
                te_metric.reset()
                qe_metric.update(input_data, self.weights)
                te_metric.update(input_data, self.weights)
                self.observer.log_metric("quantisation_error", qe_metric.compute(), step=t)
                self.observer.log_metric("topographic_error", te_metric.compute(), step=t)

    def get_map(self) -> np.ndarray:
        return self.weights
