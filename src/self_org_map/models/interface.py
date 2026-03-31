

from abc import ABC, abstractmethod

import numpy as np
from pydantic import BaseModel, model_validator

from self_org_map.models.registry import ModelType

class SelfOrgMapConfig(BaseModel):
    """Self organisation map model training configuration"""
    n_max_iterations: int
    """Maximum number of iterations"""
    width: int
    """Width (number of pixels wide) of the Self Organised Map"""
    height: int
    """Width (number of pixels high) of the Self Organised Map"""
    neighbourhood_radious_0: float = None
    r"""Neighbourhood radius at iteration t=0. Also known as $\sigma_0$."""
    time_constant: float = None
    r"""Time constant used to normalise time when updating the neighbourhood radius.
    Also known as $\lambda_0$."""
    learning_rate_0: float = 0.1
    r"""Learning rate at iteration t=0. Also known as $\alpha_0$"""

    @model_validator(mode='after')
    def calcualte_default_values(self) -> float:
        if self.neighbourhood_radious_0 is None:
            self.neighbourhood_radious_0 = max(self.width, self.height) / 2.0
        if self.time_constant is None:
            self.time_constant = self.n_max_iterations / np.log(self.neighbourhood_radious_0)
        return self



class SelfOrgMapModel(ABC):
    """Abstract class for self organisation map models"""
    model_type: ModelType

    @abstractmethod
    def train(self, input_data: np.ndarray, config: SelfOrgMapConfig) -> None:
        """Train the self organising map and save weights internally."""
        pass

    @abstractmethod
    def get_map(self) -> np.ndarray:
        """Return the trained self organised map (weights) as a (width, height, num_feat) array."""
        pass

    def visualise(self, input_data: np.ndarray = None, title: str = "Self Organising Map", save_path: str = None) -> None:
        """
        Visualise the trained self organised map.
        If the feature dimension is 3, it is treated as RGB values.
        Points are plotted for each input_data at its nearest BMU.
        """
        import matplotlib.pyplot as plt
        som_map = self.get_map()
        if som_map is None:
            raise ValueError("Model must be trained before visualisation.")

        width, height, num_feat = som_map.shape

        fig, ax = plt.subplots(figsize=(8, 8))
        
        if num_feat == 3:
            # Display as an image if it's RGB
            ax.imshow(som_map, interpolation='none')
            
            if input_data is not None:
                # Find BMUs for each input
                # som_map is (width, height, 3), flatten to (width*height, 3)
                som_flat = som_map.reshape(-1, 3)
                # input_data is (N, 3)
                # Compute Euclidean distances: (N, width*height)
                diff = input_data[:, np.newaxis, :] - som_flat[np.newaxis, :, :]
                dists = np.linalg.norm(diff, axis=2)
                bmu_indices = np.argmin(dists, axis=1)
                # unravel_index returns (row_indices, col_indices)
                bmu_y, bmu_x = np.unravel_index(bmu_indices, (width, height))
                
                # Plot points on the map
                # Add a bit of jitter to avoid overlapping points if many inputs share a BMU
                jitter_x = np.random.uniform(-0.3, 0.3, size=len(bmu_x))
                jitter_y = np.random.uniform(-0.3, 0.3, size=len(bmu_y))
                ax.scatter(bmu_x + jitter_x, bmu_y + jitter_y, c=input_data, edgecolors='black', 
                           s=50, alpha=1.0, label='Input Data BMUs')
                ax.legend()
        else:
            # For non-RGB, show a placeholder
            ax.text(0.5, 0.5, f"SOM with {num_feat} features\n(Visualisation only supported for RGB)", 
                    ha='center', va='center', transform=ax.transAxes)

        ax.set_title(title)
        
        if save_path:
            plt.savefig(save_path)
            plt.close(fig)
        else:
            plt.show()
