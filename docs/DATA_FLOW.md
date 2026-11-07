# Data Flow

Related: [ARCHITECTURE.md](ARCHITECTURE.md) · [API_REFERENCE.md](API_REFERENCE.md) · [MODEL_LIFECYCLE.md](MODEL_LIFECYCLE.md)

## 1. MNIST drawing flow (unchanged JSON transport)

| Step | Where | What happens |
|---|---|---|
| 1 | `components/DrawingCanvas.tsx` | 280x280 `<canvas>`, white stroke on black; `onMouseUp`/`onTouchEnd` triggers extraction |
| 2 | same | Drawing is downscaled to 28x28 via a temporary canvas; RGBA pixels -> one value per pixel in 0..1 (784 numbers). "Clear" emits 784 zeros |
| 3 | `app/models/mnist/page.tsx` -> `lib/api/models.ts: predictMnist` | `POST /api/models/mnist/predict/`, JSON `{"pixels": [...]}` (the only request; status is not inspected, as before) |
| 4 | `api/views.py` -> `ModelService.predict` -> `MNISTAdapter.predict` | `data.get('pixels')`; empty -> `{"error": ...}` |
| 5 | `inference/preprocessing.mnist_pixels_to_tensor` | reshape to 28x28, `(x - 0.5) / 0.5` (model expects -1..1), tensor `[1,1,28,28]` |
| 6 | `TorchAdapter.get_activations` | lock; hooks on `block1.0` (conv1, pre-ReLU), `pool1`, `block2.0` (conv2, pre-ReLU), `pool2`; no-grad forward; hooks removed; captured with `.cpu()` |
| 7 | `inference/prediction.class_probabilities` | softmax over 10 logits |
| 8 | `explainability/feature_maps.feature_map_thumbnail_data_url` | per channel: min-max normalise, resize to 64x64 (nearest), PNG, Base64 data URL; 96 images total |
| 9 | response | `{"probabilities", "top_class", "feature_maps": {"0": [...], "1": [...], "2": [...], "3": [...]}}` (~35 KB) |
| 10 | page | converts to `{layer: {maps, total}}`, `MnistLayerTunnel` renders all four layers as textures; the Features tab shows the grids; `OutputNodes` shows probabilities |

**Decision: keep JSON + 784 floats** (see [API_REFERENCE.md A.5](API_REFERENCE.md)). It is the model's exact input, tiny, and has no decoding step to diverge. The all-at-once tunnel and a ~35 KB response make lazy loading pointless here.

## 2. VGG16 upload flow (new)

| Step | Where | What happens |
|---|---|---|
| 1 | `components/ImageUpload.tsx` | file chosen or dropped; `validateImageFile` (type `image/*`, <= 10 MB, `lib/upload-limits.ts`); `alert` on failure (as before) |
| 2 | same | preview via `URL.createObjectURL(file)` (no `FileReader`, no Base64); the `File` goes to the page |
| 3 | `useAnalysis.analyze` -> `AnalysisController.analyze` -> `lib/api/analyses.createAnalysis` | `FormData`: `model=vgg16`, `image=<File>`; `fetch(..., {method:'POST', body: formData, credentials:'include'})`. **No `Content-Type` header is set**: the browser adds `multipart/form-data; boundary=...` |
| 4 | `api/analysis_views.AnalysisCollectionView.post` | multipart check -> `model` field -> `read_uploaded_image` |
| 5 | `api/uploads.read_uploaded_image` | `Content-Length` pre-check (413), presence, size, MIME `image/*`, Pillow format sniff (PNG/JPEG/WebP/GIF/BMP), pixel count, `load()`, `convert('RGB')` |
| 6 | `AnalysisService.create` | resolve adapter (404 / 400 if analysis unsupported), `adapter.analyze(image)` |
| 7 | `ImageNetAdapter.analyze` | `Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize(ImageNet)` -> `[1,3,224,224]`; `get_activations` (lock, 16 hooks, no-grad forward, hooks off); top-5 softmax; activations moved to CPU **after** the forward pass, batch dim dropped |
| 8 | `AnalysisService._layer_summaries` | per layer: id, index, display name, kind, shape, channel count, Grad-CAM flag, statistics (mean/std/min/max/sparsity) |
| 9 | `AnalysisStore.create` | new 128-bit ID; owned by the `nv_owner` cookie; counted against TTL/count/byte limits |
| 10 | response | `201` JSON (~4.4 KB): prediction + 16 layers. `Set-Cookie` the first time. **No images** |
| 11 | `AnalysisController` | stores the summary; layer states start `idle`; the 3D tunnel shows placeholder slabs; `VoxelStackOutput` shows predictions and, in the Features tab, the layer chips |

## 3. Layer selection and binary image retrieval

```mermaid
sequenceDiagram
  participant U as User
  participant C as AnalysisController
  participant API as Django API
  participant ST as AnalysisStore
  U->>C: select layer (chip or 3D click)
  alt layer already loaded or loading
    C-->>U: show cached blob URLs (0 requests)
  else first time
    C->>API: GET .../layers/{id}/feature-maps/?offset=0&limit=16
    API->>ST: get(analysis, owner cookie)
    ST-->>API: tensors (renews lifetime)
    API-->>C: JSON: 16 channel descriptors (stats, image_url)
    par 16 images
      C->>API: GET .../channels/{n}/image/ (credentials)
      API-->>C: image/png (raw bytes)
    end
    C->>C: Blob -> URL.createObjectURL, cache in layer state
    C-->>U: grid of <img src=blob:...> and 3D textures
  end
  U->>C: "Load more"
  C->>API: GET ...?offset=16&limit=16 (+16 PNGs)
  U->>C: new Predict
  C->>C: abort in-flight, revoke all blob URLs, clear state
  C->>API: DELETE old analysis (best effort)
  C->>API: POST new analysis
```

Client-side rules (all in `lib/analysis/analysis-controller.ts`, unit-tested):

- A layer is fetched at most once; a layer in `loading` is not fetched twice; a page is committed atomically (all 16 images or none, so the cached list is always a contiguous prefix).
- Failures set the layer to `error` with a readable message; `Retry` re-fetches; partial blobs are never leaked.
- A new analysis (or unmount) aborts in-flight requests via `AbortController`, revokes every object URL, and ignores late responses of the old analysis (epoch check).
- A server `404` (expired) becomes "This analysis has expired. Upload the image and press Predict again."

## 4. ResNet50

`resnet50` shares `ImageNetAdapter` with VGG16 and therefore the same preprocessing, hook machinery, Grad-CAM and `analyze()` path. Differences:

| | VGG16 | ResNet50 |
|---|---|---|
| Captured layers | 13 conv + 3 FC = 16 | `layer1`..`layer4` (residual stages) = 4 |
| Legacy `predict` feature maps | returned | **empty `{}`** (pre-existing: the response only lists VGG layer ids; kept to preserve the contract) |
| v1 `analyze` | 16 layers | 4 layers (channels 256/512/1024/2048) |
| Frontend page | `/models/voxelstack` | **none** (UI hard-wired to `vgg16`) |

Verified by `RealResNet50AnalysisTests` (real weights).

## 5. Activation and feature-map lifecycle

### 5.1 Answers to the audit questions, before and after

| # | Question | Before (legacy `predict`) | Now (v1 `analyze`) |
|---|---|---|---|
| 1 | Where are hooks registered? | persistent hooks registered in the old handler constructor | `ActivationRecorder` in `TorchAdapter.get_activations` (`explainability/activations.py`) |
| 2 | When? | once, at startup | on entering `get_activations`, per request |
| 3 | When removed? | never | on exit of the `with` block, also when the forward raises (tested) |
| 4 | Where are raw tensors stored? | `self.feature_maps` on the adapter | request-local dict -> `StoredAnalysis.activations` in the `AnalysisStore` (per analysis ID) |
| 5 | Copied or referenced? | referenced (`output.detach()`, no copy) | hook captures `output.detach()` (no copy; required, see 5.3); then moved to CPU and the batch dim removed (a view) |
| 6 | Detached from the graph? | yes (`detach()`), inference under `no_grad` | yes; no graph is ever retained |
| 7 | GPU -> CPU? | no (stayed on the model device) | yes, after the forward pass, so the store never holds device memory |
| 8 | Retained after inference? | yes, until the next `predict` | yes, until expiry/deletion/eviction (that is the point of the store) |
| 9 | Shared across requests/users? | **yes** (one attribute) | **no**: keyed by analysis ID, readable only by the owner cookie |
| 10 | When overwritten? | by the next `predict` or Grad-CAM of anyone | never (immutable after creation) |
| 11 | When released? | on overwrite | TTL (idle 15 min, sliding), `DELETE`, eviction, reaper, `clear()`; entries are emptied explicitly (`activations = {}`) |
| 12 | PNG files on disk? | no | no |
| 13 | Feature maps cached? | no | no server-side PNG cache (rendering costs ~0.4-1.7 ms, section 7); browser caches per URL (`private, max-age=300`) and the frontend caches blobs |
| 14 | Stored in SQLite/DB? | no | no (SQLite is only Django's unused scaffolding) |
| 15 | Frontend keeps Base64 in React state? | **yes**: ~211 Base64 PNGs for the whole network in `liveFeatureMaps` | no Base64 for VGG16; `blob:` object URLs for the loaded layers only. (MNIST still keeps its 96 small data URLs, by design) |
| 16 | When navigating away or choosing another input? | state lived in the page; replaced on the next Predict; data URLs freed by GC | unmount: `dispose()` revokes URLs and aborts requests; new Predict: revoke, abort, `DELETE` the old analysis |

### 5.2 Where data lives

| Kind | What | Lifetime |
|---|---|---|
| Temporary GPU memory | model weights (when CUDA is available, **untested here**: this machine has a CPU-only torch build); forward-pass activations | forward pass only for activations; weights for the process lifetime |
| Temporary CPU memory | uploaded file (Django spools > 2.5 MB to a temp file), decoded PIL image, tensors during inference | request |
| **Process memory (analysis store)** | `float32` activations (about **54 MB per VGG16 analysis**), prediction, layer summaries | until expiry/deletion/eviction; bounded by 512 MiB / 32 analyses / 4 per owner (settings) |
| Persistent local disk | model weights (`saved_models/mnist_cnn.pth`, torch hub cache for VGG16/ResNet50), `imagenet_classes.json`; Django temp upload files are removed by Django after the request | permanent |
| Database | nothing activation-related | - |
| Cloud/object storage | none | - |
| Browser memory | `File` selected, `blob:` URLs and decoded images of loaded layers; for MNIST, 96 data URLs | until the next analysis, unmount or tab close |

### 5.3 Activation data lifecycle (diagram)

```mermaid
stateDiagram-v2
  [*] --> Captured: forward pass (hooks on)
  Captured --> OnCPU: after forward, hooks removed
  OnCPU --> Summarised: stats computed
  Summarised --> Stored: AnalysisStore.create (owner, TTL)
  Stored --> Stored: access renews TTL
  Stored --> Released: expiry / DELETE / eviction / reaper / clear
  Released --> [*]: tensor references dropped
```

**Why "move to CPU after the forward pass":** torchvision's VGG16 uses `ReLU(inplace=True)`, which rewrites each conv output *during* the forward pass. The hooks capture the conv module's output tensor by reference, so after the forward pass it holds post-ReLU values, and every legacy response shows those values. Copying to CPU inside the hook would capture pre-ReLU values on a GPU but post-ReLU on a CPU (a no-op `.cpu()`), i.e. different pictures per device. Moving after the forward keeps one behaviour everywhere. The test `test_png_endpoint_matches_legacy_base64_maps` asserts byte-equality with the legacy output.

### 5.4 Leak and isolation findings

- **Fixed:** cross-user visibility of activations in v1 (per-analysis, owner-bound); persistent hooks (removed per request); unbounded growth (store is bounded and expiring).
- **Remaining:** the legacy `features` action still exposes one shared snapshot (unused, [KNOWN_ISSUES.md](KNOWN_ISSUES.md)). Both legacy VGG paths also overwrite that snapshot, so legacy calls from different users still race on it.
- **Not a leak but worth knowing:** after `clear()` the Python process's resident memory does not return all the way to its previous level (allocator behaviour; measured below).
- **three.js textures:** react-three-fiber/drei caches textures by URL; stale textures from earlier analyses are not explicitly disposed (pre-existing; each analysis creates new URLs). See known issues.

## 6. Error and cleanup paths

| Failure | Result | Cleanup |
|---|---|---|
| Bad upload | 4xx JSON, nothing stored | Django removes temp files |
| Exception during `analyze` | `500 {"error": "Internal server error."}` logged | hooks removed by `ActivationRecorder.__exit__`; nothing stored (tested) |
| Analysis larger than the whole budget | 503 | nothing stored |
| Store full | oldest of the same owner, then least-recently-used of anyone, is evicted | released immediately |
| Client disappears | nothing to do | TTL / reaper releases after idle expiry |

## 7. Performance: old vs new (measured)

Method: `backend/scripts/benchmark_image_transfer.py`, run in-process through Django's test client against the real VGG16 on CPU (torch 2.9.1+cpu), same input for both flows: a deterministic photo-like 1024x768 JPEG of **290,851 bytes**, 7 repetitions, median times. This measures server work and payload sizes **exactly**; it does **not** include network latency, browser decoding/rendering, or first-paint time (those were not measured; a browser session confirmed the flows work and that "Predict -> layer chips visible" took ~0.3 s on the small test image with the server on localhost).

| Metric | Legacy (JSON + Base64) | New (multipart + lazy) |
|---|---|---|
| Request body | 387,840 B (Base64 of the 290,851 B file: +33%) | 291,056 B (file + multipart framing: +0.07%) |
| Initial response | **1,207,528 B**, 211 Base64 images | **4,392 B**, 0 images |
| HTTP requests to get the first answer | 1 | 1 |
| Server time, initial request (median) | 225 ms | 172 ms (no PNG encoding of 211 maps; adds statistics) |
| Inspect **one** layer (conv_1, first 16 channels) | already delivered | +18 requests (1 listing + 16 PNG + the create), total transfer **599,357 B** |
| Inspect one deep layer (conv_13) | already delivered | 18 requests, total **299,293 B** (PNGs of 14x14 maps are ~76 B each) |
| Inspect **all 16 layers** (first 16 channels each) | 1 request, **1,595,368 B** total | 228 requests, **1,234,099 B** total (JSON listings add ~38 KB; PNG bytes 900,892) |
| Server time for those reads | - | one layer 10-38 ms; all layers ~326 ms |
| Per-image PNG render (request round-trip, median) | - | conv_1 (224x224) 1.4 ms, 20,252 B; conv_5 0.5 ms, 1,522 B; conv_13 0.4 ms, 76 B; fc_1 1.7 ms, 2,500 B |
| Stored memory per analysis | the adapter kept the last forward pass (same tensors, so also ~54 MB; not measured separately) | **54.2 MB** per analysis, bounded; released on expiry |
| Process memory (Windows working set) | - | 1126 MB (model loaded, empty store) -> 1157 MB (1 analysis) -> 1252 MB (4 analyses) -> 1192 MB (after clear) |
| Concurrency (total wall time for N simultaneous requests) | N=1: 232 ms, 4: 719 ms, 8: 1987 ms | N=1: 154 ms, 4: 708 ms, 8: 2306 ms |

Reading the numbers:

- **The win is the first answer and what is never requested.** The initial payload drops by 99.6%. If the user only looks at a few layers, total transfer is 2-5x smaller. If the user opens *every* layer, total transfer is still ~23% smaller but needs 228 requests instead of 1 (HTTP/1.1 browsers cap at 6 parallel connections per host; HTTP/2 would cut the cost, which the Django dev server does not provide).
- **On-demand PNG generation is cheap** (0.4-1.7 ms including routing), far below a network round-trip, so no server-side PNG cache was added. The browser caches per URL (`private, max-age=300`) and the frontend keeps blobs per analysis. Revisit cost: 0 requests (verified in a browser).
- **Concurrency is unchanged in kind:** inference on one model is serialised by the adapter lock (N=8: ~2 s for either flow). The new flow does not make inference parallel; it makes everything after inference lighter.
- **Memory:** an analysis costs ~54 MB, so the default budget (512 MiB) holds about 9 VGG16 analyses. After `clear()` the working set drops by ~60 MB of the 126 MB growth; the remainder is allocator retention (not a leak in the store, whose byte counter returns to 0).
- **Resizing/quantisation/thumbnails:** conv_1 maps are the only sizeable PNGs (20 KB each at 224x224, 300 KB per 16-channel page). A `?size=` thumbnail option would roughly quarter that and is a reasonable next step; it was not implemented because the measured cost does not yet justify the extra API surface.
- **Not measured:** browser first-paint time, layer-selection latency in the browser for the old flow (the old frontend is gone; for the new flow a layer opened in ~0.65 s end-to-end including 17 localhost requests), GPU behaviour.
