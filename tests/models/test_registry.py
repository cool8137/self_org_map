
import pytest
from unittest.mock import MagicMock
from self_org_map.models.registry import ModelRegistry, ModelType
from self_org_map.models.interface import SelfOrgMapModel
from self_org_map.observers.interface import Observer

def test_model_registry_factory_success():
    """Test that factory correctly creates instances of all registered models."""
    mock_observer = MagicMock(spec=Observer)
    
    for model_type in ModelType:
        model = ModelRegistry.factory(model_type, observer=mock_observer)
        assert isinstance(model, SelfOrgMapModel)
        assert model.model_type == model_type
        assert model.observer == mock_observer

def test_model_registry_factory_unregistered():
    """Test that factory raises ValueError for unregistered model types."""
    with pytest.raises(ValueError, match="is not registered"):
        ModelRegistry.factory("non_existent_model")

def test_model_registry_duplicate_registration():
    """Test that registering a model type twice raises ValueError."""
    # ModelType.KOHONEN_V1_PYTHON is already registered
    with pytest.raises(ValueError, match="is already registered"):
        @ModelRegistry.register(ModelType.KOHONEN_V1_PYTHON)
        class DuplicateModel(SelfOrgMapModel):
            def train(self, input_data, config): pass
            def get_map(self): pass

def test_model_registry_gather():
    """Test that gather ensures models are registered."""
    ModelRegistry.gather()
    assert ModelType.KOHONEN_V1_PYTHON in ModelRegistry.REGISTERED_MODELS
    assert ModelType.KOHONEN_V2_NUMPY in ModelRegistry.REGISTERED_MODELS
    assert ModelType.KOHONEN_V3_TORCH in ModelRegistry.REGISTERED_MODELS
