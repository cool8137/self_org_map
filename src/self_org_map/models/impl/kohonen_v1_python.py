

import numpy as np

from self_org_map.models.interface import SelfOrgMapConfig, SelfOrgMapModel
from self_org_map.models.registry import ModelRegistry, ModelType
from self_org_map.observers.interface import Observer
from self_org_map.metrics.impl.quantisation_error import QuantisationErrorMetric
from self_org_map.metrics.impl.topographic_error import TopographicErrorMetric


@ModelRegistry.register(ModelType.KOHONEN_V1_PYTHON)
class KohonenV1PythonModel(SelfOrgMapModel):
    """
    Kohonen V1 Python based model
    Baseline implementation of Kohonen model that uses python for loops to perform calculations which is not efficient.
    """

    def __init__(self, observer: Observer) -> None:
        self.observer = observer
        self.weights = None
    
    def train(self, input_data: np.ndarray, config: SelfOrgMapConfig) -> None:
        self.observer.log_text(f"Starting training, model_type: {self.model_type}")
        sigma_0 = config.neighbourhood_radious_0
        alpha_0 = config.learning_rate_0
        self.weights = np.random.random((config.width, config.height, 3))
        time_constant = config.n_max_iterations / np.log(sigma_0)
        
        qe_metric = QuantisationErrorMetric()
        te_metric = TopographicErrorMetric()

        for t in range(config.n_max_iterations):
            sigma_t = sigma_0 * np.exp(-t/time_constant)
            alpha_t = alpha_0 * np.exp(-t/time_constant)
            for vt in input_data:
                bmu = np.argmin(np.sum((self.weights - vt) ** 2, axis=2))
                bmu_x, bmu_y = np.unravel_index(bmu, (config.width, config.height))
                for x in range(config.width):
                    for y in range(config.height):
                        di = np.sqrt(((x - bmu_x) ** 2) + ((y - bmu_y) ** 2))
                        θt = np.exp(-(di ** 2) / (2*(sigma_t ** 2)))
                        self.weights[x, y] += alpha_t * θt * (vt - self.weights[x, y])
            
            if t % 10 == 0:
                qe_metric.reset()
                te_metric.reset()
                qe_metric.update(input_data, self.weights)
                te_metric.update(input_data, self.weights)
                self.observer.log_metric("quantisation_error", qe_metric.compute(), step=t)
                self.observer.log_metric("topographic_error", te_metric.compute(), step=t)

    def get_map(self) -> np.ndarray:
        return self.weights
