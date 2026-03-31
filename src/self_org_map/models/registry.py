from __future__ import annotations

import importlib
from enum import StrEnum
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from self_org_map.models.interface import SelfOrgMapModel


class ModelType(StrEnum):
    KOHONEN_V1_PYTHON = "kohonen_v1_python"
    KOHONEN_V2_NUMPY = "kohonen_v2_numpy"
    KOHONEN_V3_TORCH = "kohonen_v3_torch"


class ModelRegistry:
    """
    Model Registry to register and use various implementations of SelfOrgModelModels
    """
    REGISTERED_MODELS: dict[ModelType, SelfOrgMapModel] = {}

    @classmethod
    def register(
        cls,
        model_type: ModelType,
    ) -> Callable[[type[SelfOrgMapModel]], type[SelfOrgMapModel]]:
        """Use this decorator on the model class definition to register the model"""
        def decorator(model_class: type[SelfOrgMapModel]) -> type[SelfOrgMapModel]:
            if model_type in cls.REGISTERED_MODELS:
                raise ValueError(f"{model_type=} is already registered.")
            cls.REGISTERED_MODELS[model_type] = model_class
            model_class.model_type = model_type
            return model_class
        return decorator

    @classmethod
    def factory(
        cls,
        model_type: ModelType,
        *args,
        **kwargs,
    ) -> SelfOrgMapModel:
        """Create an instance of model with the specified model_type.
        If not registered, tries to lazy-load the implementation from the impl package.
        """
        if model_type not in cls.REGISTERED_MODELS:
            # Lazy-load: assumes filename in .impl package matches the model_type string
            try:
                importlib.import_module(f"self_org_map.models.impl.{model_type}")
            except ImportError:
                raise ValueError(f"{model_type=} implementation not found in .impl package.")

        model_class = cls.REGISTERED_MODELS.get(model_type)
        if model_class is None:
            raise ValueError(f"{model_type=} is not registered. Cannot create a model.")
        return model_class(*args, **kwargs)
