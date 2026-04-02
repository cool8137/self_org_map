

import numpy as np
import pytest

from self_org_map.models.impl.kohonen_v1_python import KohonenV1PythonModel
from self_org_map.models.impl.kohonen_v2_numpy import KohonenV2NumpyModel
from self_org_map.models.impl.kohonen_v3_torch import KohonenV3TorchModel
from self_org_map.models.interface import SelfOrgMapConfig
from self_org_map.observers.impl.stdout import StdOutObserver

@pytest.fixture(scope="function")
def observer():
    return StdOutObserver()

@pytest.fixture(scope="session")
def config():
    return SelfOrgMapConfig(
        n_max_iterations=10,
        width=10,
        height=10,
    )

def test_kohonen_v1_python(observer, config):
    model = KohonenV1PythonModel(observer=observer)
    input_data = np.random.random((5, 3))
    model.train(input_data=input_data, config=config)
    image_data = model.get_map()
    assert image_data.shape == (config.width, config.height, 3)

def test_kohonen_v2_numpy(observer, config):
    model = KohonenV2NumpyModel(observer=observer)
    input_data = np.random.random((5, 3))
    np.random.seed(123)
    model.train(input_data=input_data, config=config)
    image_data = model.get_map()
    assert image_data.shape == (config.width, config.height, 3)

def test_kohonen_v3_torch(observer, config):
    model = KohonenV3TorchModel(observer=observer)
    input_data = np.random.random((5, 3))
    np.random.seed(123)
    model.train(input_data=input_data, config=config)
    image_data = model.get_map()
    assert image_data.shape == (config.width, config.height, 3)
