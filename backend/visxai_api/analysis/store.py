import hmac
import logging
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import torch

from ..infrastructure import config

logger = logging.getLogger(__name__)


class AnalysisTooLargeError(Exception):
    """A single analysis exceeds the store's total byte budget."""


@dataclass
class StoredAnalysis:
    """One analysis: its prediction, layer summaries and activation tensors.

    `activations` holds detached CPU tensors (batch dimension removed) and is treated as read-only.
    It is emptied when the analysis is released so memory does not outlive the entry.
    """
    analysis_id: str
    owner_id: str
    model_name: str
    created_at: datetime
    prediction: Dict[str, Any]
    layers: List[Dict[str, Any]]
    activations: Dict[str, torch.Tensor]
    nbytes: int
    expires_at: float = 0.0
    last_access: float = 0.0
    released: bool = field(default=False, repr=False)
    # Preprocessed input (CPU), for input-dependent insights; counted in `nbytes`.
    input_tensor: Optional[torch.Tensor] = None
    # Computed insights keyed by request (small, derived from the tensors above); freed with the analysis.
    cache: Dict[str, Any] = field(default_factory=dict, repr=False)

    def layer_summary(self, layer_id: str) -> Optional[Dict[str, Any]]:
        for layer in self.layers:
            if layer["layer_id"] == layer_id:
                return layer
        return None


def _tensor_bytes(tensors: Dict[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in tensors.values())


class AnalysisStore:
    """Thread-safe in-memory store with ownership, expiry and bounded size.

    Cleanup: expired entries are purged on every create/get and by an optional daemon reaper, so an idle server
    also frees memory. When full, the owner's oldest analysis is replaced first, then the least recently used
    analysis of anyone. Releasing an entry drops every tensor reference it holds.
    """

    def __init__(
        self,
        ttl_seconds: float,
        max_total_bytes: int,
        max_count: int,
        max_per_owner: int,
        clock: Callable[[], float] = time.monotonic,
        reaper_interval: Optional[float] = None,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_bytes = max_total_bytes
        self._max_count = max_count
        self._max_per_owner = max_per_owner
        self._clock = clock
        self._reaper_interval = reaper_interval
        self._items: Dict[str, StoredAnalysis] = {}
        self._total_bytes = 0
        self._lock = threading.RLock()
        self._reaper: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # -- public API --------------------------------------------------------------------------------------

    def create(
        self,
        *,
        owner_id: str,
        model_name: str,
        prediction: Dict[str, Any],
        layers: List[Dict[str, Any]],
        activations: Dict[str, torch.Tensor],
        input_tensor: Optional[torch.Tensor] = None,
    ) -> StoredAnalysis:
        nbytes = _tensor_bytes(activations) + (_tensor_bytes({'x': input_tensor}) if input_tensor is not None else 0)
        if nbytes > self._max_bytes:
            raise AnalysisTooLargeError("analysis exceeds the activation memory budget")

        now = self._clock()
        analysis = StoredAnalysis(
            analysis_id=secrets.token_urlsafe(16),  # 128 bits from the OS CSPRNG: not guessable
            owner_id=owner_id,
            model_name=model_name,
            created_at=datetime.now(timezone.utc),
            prediction=prediction,
            layers=layers,
            activations=activations,
            nbytes=nbytes,
            input_tensor=input_tensor,
            expires_at=now + self._ttl,
            last_access=now,
        )
        with self._lock:
            self._purge_expired_locked(now)
            self._make_room_locked(owner_id, nbytes)
            self._items[analysis.analysis_id] = analysis
            self._total_bytes += nbytes
        self._ensure_reaper()
        return analysis

    def get(self, analysis_id: str, owner_id: Optional[str]) -> Optional[StoredAnalysis]:
        """Return the analysis if it exists, is not expired and belongs to `owner_id`; renews its lifetime."""
        if not owner_id:
            return None
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            analysis = self._items.get(analysis_id)
            if analysis is None or not hmac.compare_digest(analysis.owner_id, owner_id):
                return None
            analysis.last_access = now
            analysis.expires_at = now + self._ttl
            return analysis

    def remaining_seconds(self, analysis: StoredAnalysis) -> int:
        return max(0, int(analysis.expires_at - self._clock()))

    def delete(self, analysis_id: str, owner_id: Optional[str]) -> bool:
        if not owner_id:
            return False
        with self._lock:
            analysis = self._items.get(analysis_id)
            if analysis is None or not hmac.compare_digest(analysis.owner_id, owner_id):
                return False
            self._release_locked(analysis_id)
            return True

    def purge_expired(self) -> int:
        with self._lock:
            return self._purge_expired_locked(self._clock())

    def clear(self) -> None:
        with self._lock:
            for analysis_id in list(self._items):
                self._release_locked(analysis_id)

    def shutdown(self) -> None:
        """Stop the reaper thread and release everything (used by tests)."""
        self._stop.set()
        reaper = self._reaper
        if reaper is not None and reaper.is_alive():
            reaper.join(timeout=2)
        self._reaper = None
        self.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    # -- internals ---------------------------------------------------------------------------------------

    def _release_locked(self, analysis_id: str) -> None:
        analysis = self._items.pop(analysis_id, None)
        if analysis is None:
            return
        self._total_bytes -= analysis.nbytes
        analysis.released = True
        analysis.activations = {}  # drop tensor references even if a request still holds the entry
        analysis.input_tensor = None
        analysis.cache = {}

    def _purge_expired_locked(self, now: float) -> int:
        expired = [i for i, a in self._items.items() if a.expires_at <= now]
        for analysis_id in expired:
            self._release_locked(analysis_id)
        return len(expired)

    def _make_room_locked(self, owner_id: str, incoming_bytes: int) -> None:
        owned = sorted((a for a in self._items.values() if a.owner_id == owner_id), key=lambda a: a.last_access)
        while len(owned) >= self._max_per_owner:
            self._release_locked(owned.pop(0).analysis_id)

        while self._items and (
            len(self._items) >= self._max_count or self._total_bytes + incoming_bytes > self._max_bytes
        ):
            oldest = min(self._items.values(), key=lambda a: a.last_access)
            logger.info("Evicting analysis to stay within limits (count=%d, bytes=%d)", len(self._items), self._total_bytes)
            self._release_locked(oldest.analysis_id)

    def _ensure_reaper(self) -> None:
        if not self._reaper_interval or (self._reaper is not None and self._reaper.is_alive()):
            return
        self._stop.clear()
        self._reaper = threading.Thread(target=self._reap_loop, name="analysis-reaper", daemon=True)
        self._reaper.start()

    def _reap_loop(self) -> None:
        while not self._stop.wait(self._reaper_interval):
            try:
                removed = self.purge_expired()
                if removed:
                    logger.info("Reaper released %d expired analyses", removed)
            except Exception:  # never let the reaper die silently
                logger.exception("Analysis reaper failed")


_default_store: Optional[AnalysisStore] = None
_default_lock = threading.Lock()


def get_analysis_store() -> AnalysisStore:
    """Process-wide store configured from settings (created on first use)."""
    global _default_store
    with _default_lock:
        if _default_store is None:
            _default_store = AnalysisStore(
                ttl_seconds=config.analysis_ttl_seconds(),
                max_total_bytes=config.analysis_max_total_bytes(),
                max_count=config.analysis_max_count(),
                max_per_owner=config.analysis_max_per_owner(),
                reaper_interval=config.analysis_reaper_interval_seconds(),
            )
        return _default_store
