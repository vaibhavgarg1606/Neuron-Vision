# API Reference

Base URL (development): `http://localhost:8000`. All JSON unless stated. Verified against the code and, for the v1 API and legacy contract, by the automated tests and a live browser session (see [KNOWN_ISSUES.md](KNOWN_ISSUES.md) for what was *not* verified).

Legend: **Public** = reachable over HTTP. **Internal** = code interface only. **Mock** = returns hard-coded data. **Legacy** = pre-v1 route, kept for compatibility. **Unused** = no caller found in the repository (searched `frontend/src`, `backend/`, scripts).

## A. Public HTTP endpoints

### A.1 Final route inventory

| # | Method | URL | View | Purpose | Frontend caller | Status |
|---|---|---|---|---|---|---|
| 1 | POST | `/api/v1/analyses/` | `AnalysisCollectionView` | Upload image, run inference, store activations, return prediction + layer metadata | `lib/api/analyses.ts: createAnalysis` via `useAnalysis` (VoxelStack page) | **Working** (tested) |
| 2 | GET | `/api/v1/analyses/{id}/` | `AnalysisDetailView` | Same summary as #1 (renews lifetime) | none | Working, **unused** by UI |
| 3 | DELETE | `/api/v1/analyses/{id}/` | `AnalysisDetailView` | Release activations immediately | `deleteAnalysis` (on a new analysis / reset) | **Working** (tested) |
| 4 | GET | `/api/v1/analyses/{id}/layers/` | `AnalysisLayersView` | Layer metadata + statistics | none (the UI uses the layers inside #1) | Working, **unused** by UI |
| 5 | GET | `/api/v1/analyses/{id}/layers/{layer_id}/feature-maps/?offset=&limit=` | `FeatureMapsView` | One page of channel descriptors for a layer | `fetchFeatureMapPage` (on layer selection / "Load more") | **Working** (tested) |
| 6 | GET | `/api/v1/analyses/{id}/layers/{layer_id}/channels/{n}/image/` | `ChannelImageView` | One channel as binary PNG | `fetchChannelImage` | **Working** (tested; pixel-identical to the legacy Base64 maps) |
| 7 | POST | `/api/models/{model}/predict/` | `UnifiedModelView` | Legacy prediction (+ Base64 feature maps for `mnist`, `vgg16`) | `predictMnist` (MNIST page). VGG16 no longer calls it | MNIST: **Working**. VGG16/ResNet50: Working, **deprecated** (superseded by #1). `voxelstack`: **Mock**. 10 others: placeholder |
| 8 | POST / GET | `/api/models/{model}/features/?layer_id=` | `UnifiedModelView` | Legacy: raw activations of the *last* forward pass | none | **Unused**, exposes shared state (see A.6) |
| 9 | POST | `/api/models/{model}/adversarial/` | `UnifiedModelView` | Adversarial example | none | **Unused**. Not implemented (`vgg16`: message; `voxelstack`: Mock; others: error body) |
| 10 | POST | `/api/models/{model}/gradcam/` | `UnifiedModelView` | Grad-CAM heatmap | `requestGradcam` (multipart) | `vgg16`, `resnet50`: **Working**. `voxelstack`: Mock. `mnist`/placeholders: not supported |
| 11 | POST | `/api/models/{model}/train/` | `UnifiedModelView` | MNIST "training step" | `trainMnist` | **Mock** (returns a constant loss) |
| 12 | GET | `/admin/` | Django admin | Admin site | none | **Unused** (database migrations for auth/sessions are not applied) |
| 13 | GET | `/media/...` | `django.conf.urls.static` | Serves `backend/media` (only when `DEBUG=True`) | none | **Unused** (directory does not exist) |
| N | GET | `/api/images?path=` | Next.js route `app/api/images/route.ts` (frontend server, port 3000) | Serves PNGs from `backend/output` | `RGBExplosion.tsx` | Working; traversal-safe (`lib/safe-path.ts`, tested) |

Models registered (case-insensitive): `mnist`, `vgg16`, `resnet50`, `voxelstack`, and the placeholders `patchflow`, `latentmorph`, `attentiocore`, `chronocoil`, `transflow`, `hypersector`, `fractallogic`, `simplefit`, `graphweaver`, `gridwalker`.

### A.2 Common behaviour

| Topic | Behaviour |
|---|---|
| Authentication | None. All endpoints are open. v1 additionally requires the anonymous `nv_owner` cookie to access an analysis (below). |
| Owner cookie | Issued by `POST /api/v1/analyses/` when absent: `HttpOnly; SameSite=Lax; Path=/; Max-Age=86400; Secure` (Secure only when `DEBUG=False`). Random 256-bit token. Analyses are readable only with the cookie that created them. Missing, foreign, expired and deleted analyses are **indistinguishable** (`404`). |
| CORS | `django-cors-headers`; allowed origin `http://localhost:3000` only; `CORS_ALLOW_CREDENTIALS=True` (needed for the cookie). Browsers must send `credentials: 'include'` (the frontend client does). |
| CSRF | v1 views have no DRF authentication classes, so no CSRF check applies; the cookie is `SameSite=Lax`. Legacy views use DRF defaults (`SessionAuthentication` only enforces CSRF for logged-in sessions; none exist). |
| Rate limiting | **None.** Throttling is disabled on v1 views and not configured elsewhere. |
| Upload limits (multipart) | Body > `NV_UPLOAD_MAX_BYTES` (10 MiB) + 64 KiB declared in `Content-Length` -> `413` before the body is parsed; file > limit -> `413`; decoded pixels > `NV_UPLOAD_MAX_PIXELS` (50,000,000) -> `413`. |
| Upload limits (legacy JSON) | **No effective limit.** A 7.85 MB Base64 body was accepted (Django's `DATA_UPLOAD_MAX_MEMORY_SIZE` does not apply to DRF's JSON parser). |
| Accepted images | MIME must start with `image/`, and Pillow must identify the content as PNG, JPEG, WebP, GIF or BMP (the client's MIME claim is not trusted). Converted to RGB. |
| Error format (v1) | `{"error": "<message>"}`. Unexpected failures: `500 {"error": "Internal server error."}`; details only in server logs. |
| Error format (legacy) | `404`/`400`: `{"error": "..."}`. `500`: `{"error": "...", "traceback": "<text or null>"}`; the traceback is included **only when `DEBUG=True`** (it is, in the shipped settings). Several adapters report problems as `200` with an `error` key. |

### A.3 v1 endpoints in detail

#### 1. `POST /api/v1/analyses/`

- **Content type (request):** `multipart/form-data`. JSON is rejected with `415`.
- **Fields:** `model` (string, required; a model whose adapter supports analysis: `vgg16`, `resnet50`), `image` (file, required).
- **Response:** `201`, `application/json`, header `Location: /api/v1/analyses/{id}/`, plus `Set-Cookie: nv_owner=...` the first time.
- **No feature-map images are in this response.**

```bash
curl -i -c cookies.txt -F model=vgg16 -F image=@cat.jpg http://localhost:8000/api/v1/analyses/
```

```json
{
  "analysis_id": "JBNdTiZ9o0_TbtG4mhOa2g",
  "model": "vgg16",
  "created_at": "2026-11-06T14:08:37.861289+00:00",
  "expires_in_seconds": 899,
  "prediction": {
    "top_class": "envelope",
    "confidence": 0.1014,
    "probabilities": [ {"label": "envelope", "score": 0.1014}, {"label": "binder", "score": 0.0351}, "... 3 more entries (top-5)" ]
  },
  "layers": [
    {
      "layer_id": "conv_1", "index": 0, "name": "Conv1_1", "kind": "conv",
      "shape": [64, 224, 224], "channels": 64, "gradcam_eligible": true,
      "stats": {"mean": 0.4561, "std": 0.6208, "min": 0.0, "max": 7.9329, "sparsity": 0.3459}
    },
    "... 14 more layers ...",
    {
      "layer_id": "fc_3", "index": 15, "name": "FC3", "kind": "fc",
      "shape": [1000], "channels": 1, "gradcam_eligible": false,
      "stats": {"mean": 0.001, "std": 1.5431, "min": -3.8957, "max": 6.0205, "sparsity": 0.0}
    }
  ]
}
```

(Captured from a real run on a 300x200 test image; floats rounded to 4 places, `analysis_id` shortened. The field set is exactly what the code returns.)

`layers` order = network order. VGG16 has 16 (13 conv + 3 FC); ResNet50 has 4 (`layer1`..`layer4`). `shape` excludes the batch dimension. `sparsity` is the fraction of exactly-zero activations. VGG16 conv/FC captures are **post-ReLU** (see [MODEL_LIFECYCLE.md](MODEL_LIFECYCLE.md)).

| Status | When | Body |
|---|---|---|
| 201 | success | summary above |
| 400 | missing `model` / `image`; image cannot be decoded; model does not support analyses | `{"error": "Missing 'image' file field."}`, `{"error": "Could not decode image."}`, `{"error": "Model 'mnist' does not support analyses."}` |
| 404 | unknown model | `{"error": "Model 'x' not found."}` |
| 413 | file/body too large; too many pixels | `{"error": "Upload too large (limit 10 MB)."}`, `{"error": "Image dimensions too large."}` |
| 415 | request is not multipart; MIME is not `image/*`; format not allowed | `{"error": "Expected multipart/form-data."}`, `{"error": "Unsupported file type: expected an image."}` |
| 503 | one analysis exceeds the store's byte budget | `{"error": "Analysis is too large for the server's memory budget."}` |
| 500 | unexpected | `{"error": "Internal server error."}` |

#### 2. `GET /api/v1/analyses/{id}/` and 4. `GET /api/v1/analyses/{id}/layers/`

`2` returns the same object as the `201` body (with a fresh `expires_in_seconds`). `4` returns `{"analysis_id": "...", "layers": [ ... ]}`. Both: `404 {"error": "Analysis not found or expired."}`. Response sets `Vary: Cookie`.

#### 3. `DELETE /api/v1/analyses/{id}/`

`204` (no body) on success; `404` if not found/expired/not yours. Frees the activation memory immediately.

#### 5. `GET /api/v1/analyses/{id}/layers/{layer_id}/feature-maps/`

Query: `offset` (integer >= 0, default 0), `limit` (1..64, default 16). Anything else -> `400 {"error": "'limit' must be an integer between 1 and 64."}` (or `>= 0` for `offset`).

```bash
curl -b cookies.txt "http://localhost:8000/api/v1/analyses/JBNdTiZ9o0_TbtG4mhOa2g/layers/conv_1/feature-maps/?offset=0&limit=2"
```

```json
{
  "analysis_id": "JBNdTiZ9o0_TbtG4mhOa2g",
  "layer_id": "conv_1",
  "channels": 64,
  "offset": 0,
  "limit": 2,
  "next_offset": 2,
  "feature_maps": [
    {"channel": 0, "stats": {"min": 0.0, "max": 7.9329, "mean": 0.5001}, "image_url": "/api/v1/analyses/JBNdTiZ9o0_TbtG4mhOa2g/layers/conv_1/channels/0/image/"},
    {"channel": 1, "stats": {"min": 0.0, "max": 3.6622, "mean": 0.4258}, "image_url": "/api/v1/analyses/JBNdTiZ9o0_TbtG4mhOa2g/layers/conv_1/channels/1/image/"}
  ]
}
```

`next_offset` is `null` on the last page. A 1-D (FC) layer has one channel. Errors: `404` analysis/layer.

**Why a JSON listing plus one PNG per channel (and not a ZIP or montage):** one ZIP/sprite per layer would be one request, but it can't be fetched partially, can't be cached per channel by the browser, and needs client-side unpacking (a ZIP library or a canvas). Individual PNGs are plain `<img>`/texture sources, cache independently, and let the UI fetch exactly the channels it shows. The cost is more requests (17 for a 16-channel page); the measured numbers are in [DATA_FLOW.md](DATA_FLOW.md).

#### 6. `GET /api/v1/analyses/{id}/layers/{layer_id}/channels/{n}/image/`

- **Response:** `200`, `Content-Type: image/png`, raw PNG bytes (no Base64, no JSON), grayscale (`mode L`), native activation size (conv_1: 224x224; FC vectors are zero-padded to a square). Min-max normalised per channel.
- **Headers:** `Cache-Control: private, max-age=300`, `Vary: Cookie`; `X-Content-Type-Options: nosniff` (Django `SecurityMiddleware`).
- **Errors (JSON):** `404` for unknown/expired/foreign analysis, unknown layer, channel out of range (including negative numbers, which do not match the route).

```bash
curl -b cookies.txt -o ch0.png "http://localhost:8000/api/v1/analyses/<id>/layers/conv_1/channels/0/image/"
```

### A.4 Legacy endpoints in detail

All: `POST /api/models/{model}/{action}/` with the `model` and `action` in the path. Unknown model -> `404 {"error": "Model 'x' not found."}` (checked first); unknown action -> `400 {"error": "Action 'x' not supported."}`.

| Action | Request | Response (real implementations) |
|---|---|---|
| `predict`, `mnist` | JSON `{"pixels": [784 floats in 0..1]}` | `{"probabilities": [{"label": "0", "score": ...} x10], "top_class": "1", "feature_maps": {"0": [16 data URLs], "1": [16], "2": [32], "3": [32]}}` (64x64 PNG data URLs; `"0"=conv1 "1"=pool1 "2"=conv2 "3"=pool2`). Missing/empty pixels -> `200 {"error": "No pixels provided"}`; wrong size -> `200 {"error": "Invalid pixel data: ..."}`. |
| `predict`, `vgg16` / `resnet50` | JSON `{"image": "<base64 or data URL>"}` **or** multipart `image` file | `{"top_class": "...", "probabilities": [top-5], "feature_maps": {"conv_1": {"maps": [<=16 data URLs], "total": 64}, ... "fc_3": {...}}}`. `resnet50` returns `"feature_maps": {}` (pre-existing; kept). Missing image -> `500 {"error": "Invalid input data format", ...}`. |
| `gradcam`, `vgg16` / `resnet50` | JSON `{"image": ..., "layer_index": int, "class_idx": int\|null}` **or** multipart `image`, `layer_index`, optional `class_idx` | `{"heatmap": "<data URL>", "class_idx": 488, "class_label": "envelope", "layer_name": "conv_5", "layer_index": 4, "available_layers": [...], "heatmap_data": [[... 224 floats] x224]}`. Errors are `500 {"error": "Grad-CAM error: ..."}`. |
| `train`, `mnist` | JSON `{}` | `{"status": "success", "loss": 0.123, "message": "Training step completed"}` (**constant, mock**). Other models: `400 {"error": "Training not supported for this model."}`. |
| `features` (POST, or GET) | optional `?layer_id=` | `mnist`: `{"message": "Use predict for live features"}`; `vgg16`/`resnet50`: raw activations of the last forward pass (see A.6); `voxelstack`: mock. |
| `adversarial` | JSON `{"epsilon": float}` (default 0.01; non-numeric -> `500`) | `vgg16`: `{"message": "Adversarial generation not yet implemented"}`; `voxelstack`: mock Gibbon result; others: `200 {"error": "Adversarial generation not supported for this model."}` |
| any, `voxelstack` | - | hard-coded Giant Panda / Indri results (**Mock**) |
| any, placeholders | - | `{"message": "Prediction for <name> not implemented yet."}` (predict/features) |

Multipart on legacy routes is validated by the same rules as v1 (415 / 413 / 400 bodies are `{"error": ...}`). JSON requests are untouched.

### A.5 MNIST input transport: why JSON with 784 floats

The drawing canvas is downscaled to 28x28 on the client and sent as `{"pixels": [784 numbers]}`. Sending a PNG blob via FormData was evaluated and rejected: the numeric array is already the model's exact input (no encode/decode round-trip, no resampling difference), is ~5 KB of JSON, and needs no server-side image validation. PNG would add Pillow decoding and a second place where preprocessing could diverge. Additionally, the MNIST tunnel renders all 96 small maps at once, so lazy per-layer loading would add requests without saving transfer (the whole response is ~35 KB). The MNIST flow is therefore unchanged, and is covered by `JsonMnistFlowTests` and the frontend `MNIST keeps its JSON transport` tests.

### A.6 Shared state and sensitive data

- **Legacy `features` action:** returns the raw activations of the most recent `predict`/`gradcam` call on that model, **from any client** (one attribute on the adapter, replaced wholesale). It is the only cross-request activation state left in the codebase, kept because it was an observable contract. It has no caller; it is a candidate for removal ([KNOWN_ISSUES.md](KNOWN_ISSUES.md)).
- **Legacy 500 responses** include Python tracebacks (file paths, source lines) when `DEBUG=True`. v1 never does.
- No endpoint returns weights, environment variables, or secrets. `SECRET_KEY` is hard-coded in `settings.py` (known issue).

### A.7 Architecture and Insights endpoints (additive)

All are GET, owner-scoped like the other `/api/v1/analyses` routes, and return JSON. Errors use the same `{"error": ...}` bodies (404 unknown/expired analysis, layer or model; 400 bad `class_idx`; 404 `insight not supported` when the model's adapter does not declare it).

| Route | Purpose |
|---|---|
| `GET /api/v1/models/{model}/architecture/` | Real layer sequence grouped for display (name, kind, input/output shape, channels, params) and the `layer_id` to inspect. Built by running a zero input through the real torch module on the `meta` device (no weights, no inference). Cached per model. |
| `GET /api/v1/analyses/{id}/insights/` | Supported insight kinds plus per-layer summary and layer progression. MNIST: `activations, progression, occlusion`; VGG16: `activations, progression, gradcam`. |
| `GET /api/v1/analyses/{id}/layers/{layer}/insights/` | Per-channel stats (mean, std, min, max, zero and near-zero fraction), active-channel analysis, ranking, template explanation. |
| `GET /api/v1/analyses/{id}/insights/occlusion/?class_idx=` | MNIST only. |
| `GET /api/v1/analyses/{id}/insights/gradcam/?layer_id=&class_idx=` | VGG16 only (default layer: last conv; class must be in the stored top-5). |

`POST /api/v1/analyses/` also accepts JSON `{"model": "mnist", "pixels": [784]}`. The create/summary response gained `insights` (list of kinds) and predictions gained `class_idx`; no existing field changed.

**How the numbers are computed (deterministic, no learned explainer):**

- Near-zero: `|x| <= 0.01 * layer_max_abs`. A channel is active when its max exceeds `0.10 * layer_max` and at least 1% of its values are not near-zero. Progression = share of active channels per layer.
- Occlusion (MNIST): a 4x4 patch of value -1 (the background value after normalisation) slides with stride 2; each cell stores the drop in the chosen class probability, averaged over the pixels it covers. This is sensitivity, not proof of causation.
- Grad-CAM (VGG16): gradient of the chosen class logit w.r.t. the layer's activations, channel weights = spatial mean of the gradient, ReLU of the weighted sum, resized to a 56x56 grid and normalised to 0..1. Uses the stored pre-processed input; the stored tensors are cloned so repeated calls do not change each other.
- Explanations are fixed templates filled with these numbers; each has a "Technical details" block with the exact thresholds.

## B. Internal interfaces (code APIs)

These are the stable seams between layers. Signatures are as in the source.

| Interface | Signature | Responsibility | Callers |
|---|---|---|---|
| `ModelRegistry` | `register(name: str, adapter: ModelAdapter) -> None`; `get(name: str) -> ModelAdapter \| None`; `list_models() -> list[str]` | name -> adapter (lower-cased) | services, `registry/bootstrap.py`, tests |
| `register_default_models` | `(registry: ModelRegistry) -> None` | the list of served models | `apps.py` |
| `ModelService` | `get_adapter(model_name)`, `predict(model_name, data)`, `get_features(model_name, data, layer_id=None)`, `generate_adversarial(model_name, data, epsilon)`, `get_gradcam(model_name, data)`, `train(model_name, data)` | legacy use cases; raises `ModelNotFoundError`, `TrainingNotSupportedError` | `api/views.py` |
| `AnalysisService` | `create(model_name, image: PIL.Image, owner_id) -> dict`; `get_summary(analysis_id, owner_id)`; `get_layers(...)`; `list_feature_maps(analysis_id, owner_id, layer_id, offset, limit)`; `render_channel(analysis_id, owner_id, layer_id, channel) -> bytes`; `delete(analysis_id, owner_id)` | v1 use cases; raises `ModelNotFoundError`, `AnalysisNotSupportedError`, `AnalysisNotFoundError`, `LayerNotFoundError`, `ChannelNotFoundError`, `AnalysisCapacityError` | `api/analysis_views.py` |
| `ModelAdapter` (ABC) | `predict(data)`, `get_features(data, layer_id=None)` (abstract); `load_model()`, `get_layer_metadata() -> list[LayerInfo]`, `analyze(image) -> AnalysisResult`, `generate_adversarial(data, epsilon)`, `get_gradcam(data)`, `train_step(data)`; flags `supports_training`, `supports_analysis` | per-model behaviour | services |
| `TorchAdapter` | `model` (property, lazy), `get_activations(input_tensor, to_cpu=False) -> (logits, {layer_id: tensor})`; abstract `_build_model()`, `preprocess(raw_input)` | lazy load, lock, hooks per call | `MNISTAdapter`, `ImageNetAdapter` |
| `AnalysisResult` | dataclass `prediction: dict`, `activations: dict[str, Tensor]` (CPU, batch dim removed) | return value of `analyze` | `AnalysisService` |
| `AnalysisStore` | `create(*, owner_id, model_name, prediction, layers, activations) -> StoredAnalysis`; `get(id, owner_id)`; `delete(id, owner_id) -> bool`; `purge_expired() -> int`; `clear()`; `shutdown()`; `remaining_seconds(a)`; `total_bytes`; `len()` | owned, bounded, expiring in-memory storage | `AnalysisService` |
| `ActivationRecorder` | context manager `(model, layers: Iterable[LayerInfo], to_cpu=False)`; `.activations` | hooks on enter, removed on exit (also on error) | `TorchAdapter.get_activations` |
| `feature_map_png_bytes` / `feature_map_data_url` / `feature_map_thumbnail_data_url` | `(tensor) -> bytes / str / str` | tensor -> PNG (native / data URL / 64x64) | adapters, `AnalysisService` |
| `compute_gradcam` | `(model, target_layer, input_tensor, class_idx) -> (cam: ndarray, class_idx: int)` | Grad-CAM | `ImageNetAdapter` |
| `compute_activation_stats` / `compute_channel_stats` | `(tensor) -> dict` | analytics | `AnalysisService` |
| `run_inference`, `top_k_predictions`, `class_probabilities` | see `inference/prediction.py` | forward pass, softmax, top-k | adapters |
| `read_uploaded_image` / `extract_payload` | `(request, field="image") -> PIL.Image` / `(request) -> payload` | upload validation | views |
| Frontend `AnalysisController` | `analyze(model, file)`, `loadLayer(id)`, `loadMore(id)`, `reset()`, `dispose()`, `subscribe`, `getState` | client state machine | `useAnalysis` |

## C. Internal-only implementation details (not public interfaces)

Anything with a leading underscore (`_build_model`, `_as_image`, `_layer_summaries`, `_make_room_locked`, ...), `ImageNetAdapter._legacy_features`, `AnalysisStore._items`/lock/reaper thread, `apply_jet_colormap`, `heatmap_data_url`, the `_vgg16_layers()`/`_resnet50_layers()` tables, `StoredAnalysis` fields, `ownership.py` helpers, and all frontend modules not listed in section B.

## D. Unused and legacy APIs

| Item | Evidence | Recommendation |
|---|---|---|
| `POST /api/models/vgg16/predict/` (Base64) | VoxelStack page no longer calls it | Deprecated; keep for external clients, remove after a deprecation period |
| `POST|GET /api/models/*/features/` | no caller; exposes shared state | Remove |
| `POST /api/models/*/adversarial/` | no caller; not implemented | Keep as a placeholder or remove |
| `GET /api/v1/analyses/{id}/` and `/layers/` | no frontend caller (UI uses the create response) | Keep (cheap, useful for Postman/refresh) |
| `/api/models/voxelstack/*` | mock; the UI uses `vgg16` | Remove or replace |
| `/admin/`, `/media/` | no caller; DB unmigrated; no `media/` dir | Remove or document |
| 10 placeholder models | catalogue only | Keep until implemented |
