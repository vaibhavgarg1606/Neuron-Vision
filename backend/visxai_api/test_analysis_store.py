import threading
import time
import weakref

import torch
from django.test import SimpleTestCase

from .analysis.store import AnalysisStore, AnalysisTooLargeError


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_store(clock=None, **overrides) -> AnalysisStore:
    params = dict(ttl_seconds=60, max_total_bytes=10_000_000, max_count=100, max_per_owner=10, clock=clock or FakeClock())
    params.update(overrides)
    return AnalysisStore(**params)


def create(store: AnalysisStore, owner: str = "owner-a", n_floats: int = 100):
    return store.create(
        owner_id=owner,
        model_name="m",
        prediction={"top_class": "x"},
        layers=[{"layer_id": "l1"}],
        activations={"l1": torch.zeros(n_floats)},
    )


class AnalysisStoreTests(SimpleTestCase):
    def test_roundtrip_and_unpredictable_ids(self):
        store = make_store()
        a, b = create(store), create(store)
        self.assertNotEqual(a.analysis_id, b.analysis_id)
        self.assertGreaterEqual(len(a.analysis_id), 22)  # 128 bits, urlsafe base64
        self.assertIs(store.get(a.analysis_id, "owner-a"), a)

    def test_other_owner_and_anonymous_cannot_read_or_delete(self):
        store = make_store()
        a = create(store, owner="owner-a")
        self.assertIsNone(store.get(a.analysis_id, "owner-b"))
        self.assertIsNone(store.get(a.analysis_id, None))
        self.assertIsNone(store.get(a.analysis_id, ""))
        self.assertFalse(store.delete(a.analysis_id, "owner-b"))
        self.assertEqual(len(store), 1)

    def test_expiry_releases_entry_and_bytes(self):
        clock = FakeClock()
        store = make_store(clock, ttl_seconds=60)
        a = create(store)
        clock.advance(61)
        self.assertIsNone(store.get(a.analysis_id, "owner-a"))
        self.assertEqual(len(store), 0)
        self.assertEqual(store.total_bytes, 0)

    def test_access_renews_lifetime(self):
        clock = FakeClock()
        store = make_store(clock, ttl_seconds=60)
        a = create(store)
        clock.advance(50)
        self.assertIsNotNone(store.get(a.analysis_id, "owner-a"))
        clock.advance(50)  # 100s after creation but only 50s after last access
        self.assertIsNotNone(store.get(a.analysis_id, "owner-a"))
        clock.advance(61)
        self.assertIsNone(store.get(a.analysis_id, "owner-a"))

    def test_purge_expired_reports_count(self):
        clock = FakeClock()
        store = make_store(clock, ttl_seconds=10)
        create(store), create(store)
        clock.advance(5)
        fresh = create(store)
        clock.advance(6)  # first two are 11s old, the third 6s
        self.assertEqual(store.purge_expired(), 2)
        self.assertEqual(len(store), 1)
        self.assertIsNotNone(store.get(fresh.analysis_id, "owner-a"))

    def test_release_drops_tensor_references(self):
        clock = FakeClock()
        store = make_store(clock, ttl_seconds=10)
        analysis = create(store)
        tensor_ref = weakref.ref(analysis.activations["l1"])
        self.assertIsNotNone(tensor_ref())
        clock.advance(11)
        store.purge_expired()
        # `analysis` is still referenced here (as an in-flight request would), yet the tensors are gone.
        self.assertTrue(analysis.released)
        self.assertEqual(analysis.activations, {})
        self.assertIsNone(tensor_ref())

    def test_delete_releases_immediately(self):
        store = make_store()
        a = create(store)
        self.assertTrue(store.delete(a.analysis_id, "owner-a"))
        self.assertEqual((len(store), store.total_bytes), (0, 0))
        self.assertFalse(store.delete(a.analysis_id, "owner-a"))

    def test_per_owner_limit_replaces_own_oldest_only(self):
        clock = FakeClock()
        store = make_store(clock, max_per_owner=2)
        other = create(store, owner="owner-b")
        first = create(store, owner="owner-a"); clock.advance(1)
        second = create(store, owner="owner-a"); clock.advance(1)
        third = create(store, owner="owner-a")
        self.assertIsNone(store.get(first.analysis_id, "owner-a"))
        self.assertIsNotNone(store.get(second.analysis_id, "owner-a"))
        self.assertIsNotNone(store.get(third.analysis_id, "owner-a"))
        self.assertIsNotNone(store.get(other.analysis_id, "owner-b"))

    def test_byte_budget_evicts_least_recently_used(self):
        clock = FakeClock()
        store = make_store(clock, max_total_bytes=1000)  # each analysis is 400 bytes (100 float32)
        a = create(store, owner="a"); clock.advance(1)
        b = create(store, owner="b"); clock.advance(1)
        store.get(a.analysis_id, "a"); clock.advance(1)  # a is now more recent than b
        c = create(store, owner="c")
        self.assertIsNone(store.get(b.analysis_id, "b"))
        self.assertIsNotNone(store.get(a.analysis_id, "a"))
        self.assertIsNotNone(store.get(c.analysis_id, "c"))
        self.assertLessEqual(store.total_bytes, 1000)

    def test_count_limit(self):
        store = make_store(max_count=2)
        for owner in ("a", "b", "c"):
            create(store, owner=owner)
        self.assertEqual(len(store), 2)

    def test_single_analysis_over_budget_is_rejected(self):
        store = make_store(max_total_bytes=100)
        with self.assertRaises(AnalysisTooLargeError):
            create(store, n_floats=1000)
        self.assertEqual(len(store), 0)

    def test_background_reaper_frees_memory_without_any_access(self):
        store = AnalysisStore(ttl_seconds=0.1, max_total_bytes=10_000_000, max_count=10, max_per_owner=10, reaper_interval=0.05)
        try:
            create(store)
            deadline = time.time() + 3
            while len(store) and time.time() < deadline:
                time.sleep(0.05)
            self.assertEqual(len(store), 0)
            self.assertEqual(store.total_bytes, 0)
        finally:
            store.shutdown()

    def test_shutdown_releases_everything(self):
        store = make_store()
        create(store)
        store.shutdown()
        self.assertEqual((len(store), store.total_bytes), (0, 0))

    def test_concurrent_creates_keep_accounting_consistent(self):
        store = make_store(max_per_owner=1000, max_count=1000)
        errors = []

        def worker(i: int) -> None:
            try:
                for _ in range(25):
                    a = create(store, owner=f"owner-{i}")
                    assert store.get(a.analysis_id, f"owner-{i}") is a
            except Exception as e:  # pragma: no cover - reported below
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(store), 8 * 25)
        self.assertEqual(store.total_bytes, 8 * 25 * 400)
