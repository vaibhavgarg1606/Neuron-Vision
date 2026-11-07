from typing import Dict, List, Optional

from ..adapters.base import ModelAdapter


class ModelRegistry:
    """Maps model names to adapters. Contains no model-specific logic."""

    def __init__(self) -> None:
        self._adapters: Dict[str, ModelAdapter] = {}

    def register(self, name: str, adapter: ModelAdapter) -> None:
        self._adapters[name.lower()] = adapter

    def get(self, name: str) -> Optional[ModelAdapter]:
        return self._adapters.get(name.lower())

    def list_models(self) -> List[str]:
        return list(self._adapters.keys())
