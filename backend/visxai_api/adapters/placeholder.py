from typing import Any, Dict, Optional

from .base import ModelAdapter


class PlaceholderAdapter(ModelAdapter):
    """Stand-in for models that are listed in the catalogue but not implemented yet."""

    def __init__(self, name: str):
        self.name = name

    def predict(self, data: Any) -> Dict[str, Any]:
        return {"message": f"Prediction for {self.name} not implemented yet."}

    def get_features(self, data: Any, layer_id: Optional[str] = None) -> Dict[str, Any]:
        return {"message": f"Features for {self.name} not implemented yet."}
