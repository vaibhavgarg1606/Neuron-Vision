# Development Guide

Related: [ARCHITECTURE.md](ARCHITECTURE.md) · [API_REFERENCE.md](API_REFERENCE.md) · [KNOWN_ISSUES.md](KNOWN_ISSUES.md)

## 1. Prerequisites

Verified on Windows with: Python **3.14.6**, Node **25.2.1** / npm 11.6, torch **2.9.1+cpu**. Next.js 16 needs Node >= 20.9. No GPU is required; a GPU path exists but has **not been tested**.

## 2. Backend

```powershell
cd backend
python -m venv venv
venv\Scripts\Activate.ps1          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt     # Django 5.2.8, DRF 3.16.1, torch 2.9.1, torchvision 0.24.1, ...
python manage.py check              # expect: no issues
python manage.py runserver 8000
```

- Startup loads **no** model. The first VGG16/ResNet50 request downloads weights (~528 MB / ~98 MB) into the torch cache (`~/.cache/torch/hub/checkpoints/`), so it needs internet once.
- **Environment variables:** none are required. `manage.py` sets `DJANGO_SETTINGS_MODULE=visxai_backend.settings`. Optional tuning is done with Django settings (see below), not environment variables.
- **Secrets:** `SECRET_KEY` is hard-coded in `visxai_backend/settings.py` (development only; see [KNOWN_ISSUES.md](KNOWN_ISSUES.md)).

### Optional settings (`visxai_backend/settings.py`)

| Setting | Default | Meaning |
|---|---|---|
| `NV_UPLOAD_MAX_BYTES` | 10 MiB | multipart upload limit |
| `NV_UPLOAD_MAX_PIXELS` | 50,000,000 | decoded-size limit |
| `NV_ANALYSIS_TTL_SECONDS` | 900 | idle lifetime of an analysis |
| `NV_ANALYSIS_MAX_TOTAL_BYTES` | 512 MiB | activation memory budget |
| `NV_ANALYSIS_MAX_COUNT` / `NV_ANALYSIS_MAX_PER_OWNER` | 32 / 4 | analysis count limits |
| `NV_ANALYSIS_REAPER_INTERVAL_SECONDS` | 60 | expiry sweep interval |
| `NV_OWNER_COOKIE_NAME` | `nv_owner` | owner cookie name |

### Model weights

- **MNIST:** `backend/saved_models/mnist_cnn.pth` ships with the repo. To retrain: `python manage.py train_mnist` (downloads MNIST to `backend/data/`, 5 epochs, overwrites the weights file, writes kernel PNGs under `MEDIA_ROOT/kernels`). Without the file the app logs a warning and uses random weights.
- **VGG16 / ResNet50:** automatic download on first use.

### Database

`db.sqlite3` is Django's default scaffolding. **No API uses it** and activations are never stored in it. `manage.py runserver` prints "18 unapplied migration(s)"; run `python manage.py migrate` only if you need `/admin/`.

## 3. Frontend

```powershell
cd frontend
npm install
npm run dev          # http://localhost:3000 (CORS only allows this origin)
npm test             # Vitest (unit tests)
npm run lint
npm run build        # currently FAILS: pre-existing type errors, see KNOWN_ISSUES.md
```

The API base URL comes from `NEXT_PUBLIC_API_BASE_URL` in `frontend/.env.local` (default `/backend`, proxied to `BACKEND_URL`); see the root README.

## 4. Running the tests

```powershell
# Backend (97 tests). Tests that need real weights run only if the weights are cached locally.
cd backend
python manage.py test visxai_api
python manage.py test visxai_api.test_analysis_api.CreateAnalysisTests     # one class
python manage.py test visxai_api.test_analysis_store                       # store only

# Frontend (61 tests, Node environment, no browser)
cd frontend
npm test
npx tsc --noEmit
```

Test layout: `visxai_api/tests.py` (registry, service, adapters, legacy API contract), `test_analysis_store.py` (store, expiry, eviction, reaper, concurrency), `test_analysis_api.py` (v1 API, uploads, ownership, binary PNG, legacy multipart, MNIST JSON, real VGG16/ResNet50 equivalence). Frontend tests live next to the code as `*.test.ts(x)`.

The frontend unit tests do **not** drive a real browser. The end-to-end flow was checked manually with a browser automation session; there is no committed E2E suite.

## 5. How to add things

### A new model

1. Subclass `TorchAdapter` (`adapters/`), implement `_build_model()` (use `infrastructure/model_loading.py`), `get_layer_metadata()` (a list of `LayerInfo(layer_id, module_path, gradcam_eligible, kind, display_name)`), `preprocess()`, `predict()`, `get_features()`.
2. For the lazy analysis API set `supports_analysis = True` and implement `analyze(image) -> AnalysisResult` (see `ImageNetAdapter.analyze`: activations as CPU tensors with the batch dimension removed).
3. Register it in `registry/bootstrap.py`.
4. Add tests (fake models are easy: see `FakeAnalysisAdapter` in `test_analysis_api.py`) and a row in [MODEL_LIFECYCLE.md](MODEL_LIFECYCLE.md).
5. Frontend: an entry in `data/model-catalog.ts`, layer layout in `data/layer-configs.ts`, and a page (reuse `useAnalysis(model)` and `LayerFeaturesPanel`).

Never keep activations on the adapter between requests; return them from `analyze`.

### A new explainability method

Put the computation in `explainability/<method>.py` as a pure function (model, layer, tensor -> result). Add an optional method with a "not supported" default to `ModelAdapter`, implement it in the adapters that support it, expose it through `ModelService` and either a new legacy action (`api/views.py`) or a new v1 route. Add tests with a tiny network.

### A new API endpoint

View in `api/` (v1 views extend `_AnalysisAPIView` to inherit the error mapping and no-auth/no-CSRF behaviour), use case in `services/`, route in `urls.py`, domain errors in `services/errors.py` (map them in the view), tests, and a row in [API_REFERENCE.md](API_REFERENCE.md).

## 6. Testing the API with Postman

1. **Create an analysis:** `POST http://localhost:8000/api/v1/analyses/`, Body -> `form-data`: key `model` (Text) = `vgg16`; key `image` (File) = choose a PNG/JPEG. **Do not add a `Content-Type` header**; Postman sets the multipart boundary.
2. Postman's cookie jar stores `nv_owner` automatically (Cookies link under Send). Copy `analysis_id` from the response.
3. `GET .../api/v1/analyses/{id}/layers/` and `.../layers/conv_1/feature-maps/?offset=0&limit=16`.
4. `GET .../layers/conv_1/channels/0/image/`: use the **Preview** tab, or "Send and Download".
5. Legacy JSON: `POST /api/models/mnist/predict/`, Body -> raw -> JSON `{"pixels": [ ...784 numbers... ]}`.

Without the cookie every analysis URL returns `404`; that is expected.

## 7. Debugging

**Backend inference.** Check the server console (errors are logged with tracebacks; v1 clients only see "Internal server error."). Reproduce in a shell:

```python
# python manage.py shell
from visxai_api.registry import default_registry
a = default_registry.get("vgg16")
from PIL import Image
r = a.analyze(Image.open("some.jpg").convert("RGB"))
{k: tuple(v.shape) for k, v in r.activations.items()}
```

Use `ActivationRecorder` directly to inspect an arbitrary layer, and `python scripts/benchmark_image_transfer.py` to measure sizes and timings.

**Frontend requests.** Browser DevTools -> Network, filter `analyses`. Check: the create request has `Content-Type: multipart/form-data; boundary=...` and no Base64; image requests are `image/png`; revisiting a layer makes no requests; the request `Cookie` header contains `nv_owner`. In Application -> Cookies (host `localhost`), `nv_owner` is HttpOnly (not visible to JavaScript).

**Inspect binary image responses.**

```bash
curl -s -D - -b cookies.txt -o ch.png "http://localhost:8000/api/v1/analyses/<id>/layers/conv_1/channels/0/image/"
file ch.png        # PNG image data, 224 x 224, 8-bit grayscale
```

**"404 Analysis not found or expired" right after creating one:** the request did not carry the cookie (different host name, `credentials` missing, cookies blocked), the server restarted (the store is in memory), or the TTL elapsed.

**Slow first request:** weights are downloading or loading.
