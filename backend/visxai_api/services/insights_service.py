from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from ..adapters.base import ModelAdapter
from ..analysis.store import AnalysisStore, StoredAnalysis
from ..analytics import explanations
from ..analytics import insight_kinds as kinds
from ..analytics.channel_insights import THRESHOLDS, channel_statistics, progression_row
from ..registry.registry import ModelRegistry
from .errors import (
    AnalysisNotFoundError,
    InsightNotSupportedError,
    InvalidInsightParameterError,
    LayerNotFoundError,
)

GRADCAM_GRID = 56  # heat-map resolution returned to the client (the map is upscaled by the UI)


def _focus_metrics(grid: torch.Tensor) -> Dict[str, Any]:
    """Where is the positive mass of a 2-D map? Concentration of the top 10% pixels and the centre of mass."""
    positive = grid.clamp(min=0)
    total = float(positive.sum())
    rows, cols = grid.shape
    if total <= 0:
        return {"concentration": 0.0, "region": "centre", "row": 0.5, "col": 0.5}
    k = max(1, int(round(0.10 * positive.numel())))
    concentration = float(torch.topk(positive.flatten(), k).values.sum()) / total
    ys = torch.arange(rows, dtype=torch.float32).unsqueeze(1)
    xs = torch.arange(cols, dtype=torch.float32).unsqueeze(0)
    row = float((positive * ys).sum()) / total / max(rows - 1, 1)
    col = float((positive * xs).sum()) / total / max(cols - 1, 1)
    return {"concentration": concentration, "region": explanations.region_words(row, col), "row": row, "col": col}


def _rounded(grid: torch.Tensor, places: int) -> list:
    return [[round(float(v), places) for v in row] for row in grid]


class InsightsService:
    """Deterministic, model-specific insights computed from a stored analysis (activations, input, prediction).

    Which insights exist is declared by each adapter (`supported_insights`); anything else is refused, so the API
    never returns an insight a model cannot honestly produce. Results are cached on the analysis and freed with it.
    """

    def __init__(self, registry: ModelRegistry, store: AnalysisStore) -> None:
        self._registry = registry
        self._store = store

    # -- plumbing ----------------------------------------------------------------------------------------

    def _context(self, analysis_id: str, owner_id: Optional[str], kind: Optional[str] = None) -> Tuple[StoredAnalysis, ModelAdapter]:
        analysis = self._store.get(analysis_id, owner_id)
        adapter = self._registry.get(analysis.model_name) if analysis else None
        if analysis is None or adapter is None:
            raise AnalysisNotFoundError()
        if kind is not None and kind not in adapter.supported_insights:
            raise InsightNotSupportedError(kind)
        return analysis, adapter

    @staticmethod
    def _cached(analysis: StoredAnalysis, key: str, compute):
        if key not in analysis.cache:
            analysis.cache[key] = compute()
        return analysis.cache[key]

    @staticmethod
    def _resolve_class(analysis: StoredAnalysis, class_idx: Optional[int]) -> Tuple[int, str]:
        entries = analysis.prediction["probabilities"]
        if class_idx is None:
            return int(entries[0]["class_idx"]), str(entries[0]["label"])
        for entry in entries:
            if entry.get("class_idx") == class_idx:
                return class_idx, str(entry["label"])
        allowed = ", ".join(str(e["class_idx"]) for e in entries)
        raise InvalidInsightParameterError(f"class_idx must be one of the predicted classes ({allowed}).")

    # -- insights ----------------------------------------------------------------------------------------

    def overview(self, analysis_id: str, owner_id: Optional[str]) -> Dict[str, Any]:
        analysis, adapter = self._context(analysis_id, owner_id)
        result: Dict[str, Any] = {
            "analysis_id": analysis.analysis_id,
            "model": analysis.model_name,
            "supported": sorted(adapter.supported_insights),
            "thresholds": dict(THRESHOLDS),
            "progression": None,
        }
        if kinds.PROGRESSION in adapter.supported_insights:
            def compute():
                rows = []
                for layer in analysis.layers:
                    row = progression_row(analysis.activations[layer["layer_id"]])
                    rows.append({"layer_id": layer["layer_id"], "name": layer["name"], "kind": layer["kind"], "shape": layer["shape"], **row})
                return {"rows": rows, "explanation": explanations.explain_progression(rows)}
            result["progression"] = self._cached(analysis, "progression", compute)
        return result

    def layer(self, analysis_id: str, owner_id: Optional[str], layer_id: str) -> Dict[str, Any]:
        analysis, _ = self._context(analysis_id, owner_id, kinds.ACTIVATIONS)
        summary = analysis.layer_summary(layer_id)
        tensor = analysis.activations.get(layer_id)
        if summary is None or tensor is None:
            raise LayerNotFoundError(layer_id)

        def compute():
            stats = channel_statistics(tensor)
            return {
                "analysis_id": analysis.analysis_id,
                "layer_id": layer_id,
                "name": summary["name"],
                "kind": summary["kind"],
                "shape": summary["shape"],
                "stats": stats,
                "explanation": explanations.explain_layer(summary["name"], stats),
            }
        return self._cached(analysis, f"layer:{layer_id}", compute)

    def occlusion(self, analysis_id: str, owner_id: Optional[str], class_idx: Optional[int]) -> Dict[str, Any]:
        analysis, adapter = self._context(analysis_id, owner_id, kinds.OCCLUSION)
        target, label = self._resolve_class(analysis, class_idx)

        def compute():
            raw = adapter.compute_occlusion(analysis.input_tensor, target)
            grid: torch.Tensor = raw["map"]
            focus = _focus_metrics(grid)
            peak = float(grid.max())
            ink = (analysis.input_tensor[0, 0] > 0)
            k = max(1, int(round(0.10 * grid.numel())))
            top = torch.topk(grid.clamp(min=0).flatten(), k).indices
            ink_overlap = float(ink.flatten()[top].to(torch.float32).mean())
            metrics = {
                "baseline_probability": raw["baseline_probability"], "patch": raw["patch"], "stride": raw["stride"],
                "positions": raw["positions"], "peak_drop": peak, "region": focus["region"],
                "concentration": focus["concentration"], "ink_overlap": ink_overlap,
            }
            return {
                "analysis_id": analysis.analysis_id, "class_idx": target, "class_label": label,
                "rows": int(grid.shape[0]), "cols": int(grid.shape[1]), "grid": _rounded(grid, 4),
                **metrics, "explanation": explanations.explain_occlusion(label, metrics),
            }
        return self._cached(analysis, f"occlusion:{target}", compute)

    def gradcam(self, analysis_id: str, owner_id: Optional[str], layer_id: Optional[str], class_idx: Optional[int]) -> Dict[str, Any]:
        analysis, adapter = self._context(analysis_id, owner_id, kinds.GRADCAM)
        eligible = [l for l in analysis.layers if l["gradcam_eligible"]]
        if layer_id is None and eligible:
            layer_id = eligible[-1]["layer_id"]
        summary = next((l for l in eligible if l["layer_id"] == layer_id), None)
        if summary is None:
            raise InvalidInsightParameterError("layer_id must be a convolutional layer of this model.")
        target, label = self._resolve_class(analysis, class_idx)

        def compute():
            raw = adapter.compute_gradcam_map(analysis.input_tensor, layer_id, target)
            cam = torch.as_tensor(raw["cam"], dtype=torch.float32)
            grid = F.adaptive_avg_pool2d(cam[None, None], GRADCAM_GRID)[0, 0]
            focus = _focus_metrics(grid)
            return {
                "analysis_id": analysis.analysis_id, "layer_id": layer_id, "layer_name": summary["name"],
                "class_idx": target, "class_label": label, "rows": GRADCAM_GRID, "cols": GRADCAM_GRID,
                "grid": _rounded(grid, 3), "region": focus["region"], "concentration": focus["concentration"],
                "explanation": explanations.explain_gradcam(label, summary["name"], focus),
            }
        return self._cached(analysis, f"gradcam:{layer_id}:{target}", compute)
