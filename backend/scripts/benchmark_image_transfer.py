"""Benchmark: legacy JSON/Base64 transfer vs the multipart + lazy analysis API, on the same image and model.

Usage (from backend/):  python scripts/benchmark_image_transfer.py [--repeat 5] [--model vgg16] [--out results.json]

Everything runs in-process through Django's test client, so numbers cover server work, serialization and payload
sizes but NOT real network latency or browser rendering. Sizes are exact; times are wall-clock medians on this machine.
"""
import argparse
import base64
import io
import json
import os
import statistics
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "visxai_backend.settings")

import django  # noqa: E402

django.setup()

import numpy as np  # noqa: E402
from django.core.files.uploadedfile import SimpleUploadedFile  # noqa: E402
from django.test import Client  # noqa: E402
from PIL import Image  # noqa: E402

try:
    import psutil
except ImportError:  # optional
    psutil = None


def make_photo_like_jpeg(width: int = 1024, height: int = 768) -> bytes:
    """Deterministic photo-like JPEG (smooth gradients, shapes and noise) so file size is realistic."""
    rs = np.random.RandomState(7)
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack([128 + 100 * np.sin(x / 90.0), 128 + 100 * np.sin(y / 70.0 + x / 300.0), 128 + 100 * np.cos((x + y) / 120.0)], axis=-1)
    base += rs.normal(0, 12, base.shape)
    img = Image.fromarray(np.clip(base, 0, 255).astype("uint8"))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def timed(fn, repeat: int):
    samples, result = [], None
    for _ in range(repeat):
        t = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - t) * 1000)
    return statistics.median(samples), result


def rss_mb() -> float:
    """Resident memory of this process in MB (psutil if present, else Win32 / resource fallbacks)."""
    if psutil:
        return psutil.Process().memory_info().rss / 1e6
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return counters.WorkingSetSize / 1e6
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # peak, not current (Linux: KB)
    except ImportError:
        return float("nan")


def multipart_size(client: Client, path: str, data: dict) -> int:
    """Exact multipart request body size, as the test client would encode it."""
    from django.test.client import encode_multipart, BOUNDARY
    return len(encode_multipart(BOUNDARY, data))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--model", default="vgg16")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    jpeg = make_photo_like_jpeg()
    client = Client(SERVER_NAME="localhost", raise_request_exception=False)
    report: dict = {"model": args.model, "image_bytes": len(jpeg), "repeat": args.repeat, "psutil": bool(psutil)}

    # Warm up (loads weights; excluded from every measurement).
    t = time.perf_counter()
    client.post(f"/api/v1/analyses/", {"model": args.model, "image": SimpleUploadedFile("w.jpg", jpeg, "image/jpeg")})
    report["first_request_includes_model_load_ms"] = round((time.perf_counter() - t) * 1000)
    rss_before = rss_mb()

    # ---- legacy: one JSON request, everything inline as Base64 ------------------------------------------
    legacy_body = json.dumps({"image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()})

    def legacy():
        return client.post(f"/api/models/{args.model}/predict/", data=legacy_body, content_type="application/json")

    ms, resp = timed(legacy, args.repeat)
    data = resp.json()
    maps = sum(len(v["maps"]) for v in data["feature_maps"].values())
    report["legacy"] = {
        "requests_to_see_everything": 1,
        "request_bytes": len(legacy_body),
        "response_bytes": len(resp.content),
        "total_bytes": len(legacy_body) + len(resp.content),
        "feature_map_images_in_response": maps,
        "server_ms_median": round(ms, 1),
    }

    # ---- new: multipart create, then lazy reads ----------------------------------------------------------
    form = {"model": args.model, "image": SimpleUploadedFile("p.jpg", jpeg, "image/jpeg")}
    req_bytes = multipart_size(client, "", {"model": args.model, "image": SimpleUploadedFile("p.jpg", jpeg, "image/jpeg")})

    def create():
        return client.post("/api/v1/analyses/", {"model": args.model, "image": SimpleUploadedFile("p.jpg", jpeg, "image/jpeg")})

    ms_create, resp = timed(create, args.repeat)
    created = resp.json()
    aid = created["analysis_id"]
    layers = created["layers"]
    report["new_create"] = {
        "request_bytes": req_bytes,
        "response_bytes": len(resp.content),
        "server_ms_median": round(ms_create, 1),
        "layers": len(layers),
    }

    def one_layer(layer_id: str, page: int = 16):
        listing = client.get(f"/api/v1/analyses/{aid}/layers/{layer_id}/feature-maps/?offset=0&limit={page}")
        body = listing.json()
        sizes = [len(client.get(item["image_url"]).content) for item in body["feature_maps"]]
        return len(listing.content), sizes

    scenarios = {}
    for name, layer_ids in {
        "inspect_1_layer_conv_1_first_16_channels": ["conv_1"],
        "inspect_1_layer_conv_13_first_16_channels": ["conv_13"],
        "inspect_all_16_layers_first_16_channels": [l["layer_id"] for l in layers],
    }.items():
        t = time.perf_counter()
        listing_bytes = image_bytes = n_images = 0
        for lid in layer_ids:
            lb, sizes = one_layer(lid)
            listing_bytes += lb
            image_bytes += sum(sizes)
            n_images += len(sizes)
        elapsed = (time.perf_counter() - t) * 1000
        total = req_bytes + len(resp.content) + listing_bytes + image_bytes
        scenarios[name] = {
            "http_requests": 1 + len(layer_ids) + n_images,
            "images": n_images,
            "png_bytes": image_bytes,
            "listing_json_bytes": listing_bytes,
            "total_transfer_bytes": total,
            "server_ms_for_reads": round(elapsed, 1),
        }
    report["new_scenarios"] = scenarios

    # ---- per-image PNG rendering cost (decides whether server-side caching is worth it) -------------------
    render = {}
    for lid in ("conv_1", "conv_5", "conv_13", "fc_1"):
        ms_png, png = timed(lambda lid=lid: client.get(f"/api/v1/analyses/{aid}/layers/{lid}/channels/0/image/"), max(args.repeat, 10))
        layer = next(l for l in layers if l["layer_id"] == lid)
        render[lid] = {"shape": layer["shape"], "png_bytes": len(png.content), "request_ms_median": round(ms_png, 2)}
    report["png_on_demand"] = render

    # ---- memory ------------------------------------------------------------------------------------------
    import gc
    from visxai_api.api import analysis_views
    store = analysis_views.analysis_service._store
    store.clear()
    gc.collect()
    mem = {"rss_mb_model_loaded_store_empty": round(rss_mb(), 1)}
    c = Client(SERVER_NAME="localhost", raise_request_exception=False)
    c.post("/api/v1/analyses/", {"model": args.model, "image": SimpleUploadedFile("p.jpg", jpeg, "image/jpeg")})
    mem["stored_mb_per_analysis"] = round(store.total_bytes / 1e6, 1)
    mem["rss_mb_after_1_analysis"] = round(rss_mb(), 1)
    for _ in range(3):
        c.post("/api/v1/analyses/", {"model": args.model, "image": SimpleUploadedFile("p.jpg", jpeg, "image/jpeg")})
    mem["analyses_in_store"] = len(store)
    mem["rss_mb_after_4_analyses"] = round(rss_mb(), 1)
    store.clear()
    gc.collect()
    mem["store_bytes_after_clear"] = store.total_bytes
    mem["rss_mb_after_clear"] = round(rss_mb(), 1)
    c.post(f"/api/models/{args.model}/predict/", data=legacy_body, content_type="application/json")
    gc.collect()
    mem["rss_mb_after_one_legacy_predict_(retains_last_forward_in_adapter)"] = round(rss_mb(), 1)
    report["memory"] = mem

    # ---- concurrency: N simultaneous analyses ------------------------------------------------------------
    def parallel(n: int, legacy_mode: bool) -> float:
        errors = []

        def run():
            c = Client(SERVER_NAME="localhost", raise_request_exception=False)
            try:
                if legacy_mode:
                    r = c.post(f"/api/models/{args.model}/predict/", data=legacy_body, content_type="application/json")
                else:
                    r = c.post("/api/v1/analyses/", {"model": args.model, "image": SimpleUploadedFile("p.jpg", jpeg, "image/jpeg")})
                if r.status_code not in (200, 201):
                    errors.append(r.status_code)
            except Exception as e:  # pragma: no cover
                errors.append(repr(e))

        threads = [threading.Thread(target=run) for _ in range(n)]
        t = time.perf_counter()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        elapsed = (time.perf_counter() - t) * 1000
        assert not errors, errors
        return elapsed

    conc = {}
    for n in (1, 4, 8):
        conc[str(n)] = {"legacy_total_ms": round(parallel(n, True)), "new_total_ms": round(parallel(n, False))}
    report["concurrency_total_ms_for_n_simultaneous_requests"] = conc

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
