from typing import Any, Dict, List, Optional

import torch

from ..adapters.base import InvalidAnalysisInput, ModelAdapter
from ..analysis.store import AnalysisStore, AnalysisTooLargeError, StoredAnalysis
from ..analytics.activation_stats import compute_activation_stats, compute_channel_stats
from ..explainability.feature_maps import feature_map_png_bytes
from ..registry.registry import ModelRegistry
from .errors import (
    AnalysisCapacityError,
    AnalysisNotFoundError,
    AnalysisNotSupportedError,
    ChannelNotFoundError,
    InvalidInputError,
    LayerNotFoundError,
    ModelNotFoundError,
)


def channel_count(tensor: torch.Tensor) -> int:
    """Conv-style [C, H, W] tensors have C channels; a 1-D vector (FC layer) is a single channel."""
    return int(tensor.shape[0]) if tensor.dim() == 3 else 1


def channel_view(tensor: torch.Tensor, channel: int) -> torch.Tensor:
    return tensor[channel] if tensor.dim() == 3 else tensor


class AnalysisService:
    """Use cases of the lazy analysis API: run inference once, then serve layers and channels on demand.

    HTTP-agnostic. Every read goes through the store with the caller's owner id, so an analysis is only ever
    visible to the client that created it.
    """

    def __init__(self, registry: ModelRegistry, store: AnalysisStore) -> None:
        self._registry = registry
        self._store = store

    # -- create / read -----------------------------------------------------------------------------------

    def adapter_for(self, model_name: str) -> ModelAdapter:
        adapter = self._registry.get(model_name)
        if adapter is None:
            raise ModelNotFoundError(model_name)
        if not adapter.supports_analysis:
            raise AnalysisNotSupportedError(model_name)
        return adapter

    def input_kind(self, model_name: str) -> str:
        """"image" (multipart upload) or "pixels" (JSON numbers)."""
        return self.adapter_for(model_name).analysis_input

    def architecture(self, model_name: str) -> Dict[str, Any]:
        adapter = self.adapter_for(model_name)
        return {
            **adapter.describe_architecture(),
            "analysis_input": adapter.analysis_input,
            "insights": sorted(adapter.supported_insights),
        }

    def create(self, model_name: str, payload: Any, owner_id: str) -> Dict[str, Any]:
        adapter = self.adapter_for(model_name)
        try:
            result = adapter.analyze(payload)
        except InvalidAnalysisInput as e:
            raise InvalidInputError(str(e))
        layers = self._layer_summaries(adapter, result.activations)
        try:
            analysis = self._store.create(
                owner_id=owner_id,
                model_name=model_name.lower(),
                prediction=result.prediction,
                layers=layers,
                activations=result.activations,
                input_tensor=result.input_tensor,
            )
        except AnalysisTooLargeError:
            raise AnalysisCapacityError()
        return self._summary(analysis)

    def get_summary(self, analysis_id: str, owner_id: Optional[str]) -> Dict[str, Any]:
        return self._summary(self._require(analysis_id, owner_id))

    def get_layers(self, analysis_id: str, owner_id: Optional[str]) -> Dict[str, Any]:
        analysis = self._require(analysis_id, owner_id)
        return {"analysis_id": analysis.analysis_id, "layers": analysis.layers}

    def list_feature_maps(
        self, analysis_id: str, owner_id: Optional[str], layer_id: str, offset: int, limit: int
    ) -> Dict[str, Any]:
        """Page of channel descriptors for one layer (statistics only; images are fetched per channel)."""
        analysis = self._require(analysis_id, owner_id)
        tensor, summary = self._layer(analysis, layer_id)
        channels = summary["channels"]
        stop = min(offset + limit, channels)
        items = [
            {"channel": c, "stats": compute_channel_stats(channel_view(tensor, c))}
            for c in range(min(offset, channels), stop)
        ]
        return {
            "analysis_id": analysis.analysis_id,
            "layer_id": layer_id,
            "channels": channels,
            "offset": offset,
            "limit": limit,
            "next_offset": stop if stop < channels else None,
            "feature_maps": items,
        }

    def render_channel(self, analysis_id: str, owner_id: Optional[str], layer_id: str, channel: int) -> bytes:
        """PNG bytes of one channel, rendered on demand."""
        analysis = self._require(analysis_id, owner_id)
        tensor, summary = self._layer(analysis, layer_id)
        if channel < 0 or channel >= summary["channels"]:
            raise ChannelNotFoundError(channel)
        return feature_map_png_bytes(channel_view(tensor, channel))

    def delete(self, analysis_id: str, owner_id: Optional[str]) -> None:
        if not self._store.delete(analysis_id, owner_id):
            raise AnalysisNotFoundError()

    # -- internals ---------------------------------------------------------------------------------------

    def _require(self, analysis_id: str, owner_id: Optional[str]) -> StoredAnalysis:
        analysis = self._store.get(analysis_id, owner_id)
        if analysis is None:
            raise AnalysisNotFoundError()
        return analysis

    @staticmethod
    def _layer(analysis: StoredAnalysis, layer_id: str):
        summary = analysis.layer_summary(layer_id)
        tensor = analysis.activations.get(layer_id)  # empty if the analysis was released meanwhile
        if summary is None or tensor is None:
            raise LayerNotFoundError(layer_id)
        return tensor, summary

    @staticmethod
    def _layer_summaries(adapter: ModelAdapter, activations: Dict[str, torch.Tensor]) -> List[Dict[str, Any]]:
        summaries = []
        for layer in adapter.get_analysis_layers():
            tensor = activations.get(layer.layer_id)
            if tensor is None:
                continue
            summaries.append({
                "layer_id": layer.layer_id,
                "index": len(summaries),
                "name": layer.label,
                "kind": layer.kind,
                "shape": list(tensor.shape),
                "channels": channel_count(tensor),
                "gradcam_eligible": layer.gradcam_eligible,
                "stats": compute_activation_stats(tensor),
            })
        return summaries

    def _summary(self, analysis: StoredAnalysis) -> Dict[str, Any]:
        return {
            "analysis_id": analysis.analysis_id,
            "model": analysis.model_name,
            "created_at": analysis.created_at.isoformat(),
            "expires_in_seconds": self._store.remaining_seconds(analysis),
            "prediction": analysis.prediction,
            "layers": analysis.layers,
            "insights": sorted(getattr(self._registry.get(analysis.model_name), "supported_insights", ())),
        }
