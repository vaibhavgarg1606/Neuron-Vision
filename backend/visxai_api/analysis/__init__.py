"""Analysis store: per-analysis activation data, kept in process memory only.

Not persistent and not shared across processes: a restart (or a second worker) loses every analysis.
See docs/MODEL_LIFECYCLE.md for the lifecycle and what changes for multi-instance deployments.
"""
from .store import (
    AnalysisStore,
    AnalysisTooLargeError,
    StoredAnalysis,
    get_analysis_store,
)

__all__ = ["AnalysisStore", "AnalysisTooLargeError", "StoredAnalysis", "get_analysis_store"]
