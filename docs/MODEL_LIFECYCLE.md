# Model Lifecycle

Related: [ARCHITECTURE.md](ARCHITECTURE.md) · [DATA_FLOW.md](DATA_FLOW.md) · [API_REFERENCE.md](API_REFERENCE.md)

## 1. Registered models

Source of truth: `backend/visxai_api/registry/bootstrap.py`. Names are case-insensitive.

| Property | `mnist` | `vgg16` | `resnet50` | `voxelstack` | 10 placeholders |
|---|---|---|---|---|---|
| Adapter | `MNISTAdapter` | `ImageNetAdapter("vgg16")` | `ImageNetAdapter("resnet50")` | `MockCNNAdapter("vgg16")` | `PlaceholderAdapter(name)` |
| Real or mock | **Real** | **Real** | **Real** (no UI) | **Mock** (hard-coded responses, no model) | **Not implemented** |
| Architecture | `SmallMNISTCNN`: conv(1->16,3x3) + ReLU, maxpool 2, conv(16->32,3x3) + ReLU, maxpool 2, linear 1568->10 (`ml_models.py`) | torchvision VGG16 | torchvision ResNet50 | none | none |
| Pretrained / custom | Custom, trained by `manage.py train_mnist` (5 epochs, Adam 1e-3, batch 64) | Pretrained ImageNet-1k (`pretrained=True`, deprecated API; same weights as `IMAGENET1K_V1`) | Pretrained ImageNet-1k (same) | - | - |
| Weights location | `backend/saved_models/mnist_cnn.pth` (85,101 B in this checkout). If missing: a warning is logged and **random weights are used** | torch hub cache: `~/.cache/torch/hub/checkpoints/vgg16-397923af.pth` (528 MB), downloaded on first use | `~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth` (98 MB), downloaded on first use | - | - |
| Class labels | digits `"0".."9"` | `backend/visxai_api/imagenet_classes.json` (first synonym per class; falls back to `class_<i>` if unreadable) | same | - | - |
| Loading strategy | **Lazy**: adapter is constructed at startup (cheap); weights load on first request, under a lock, once | Lazy (download on first use needs network) | Lazy | n/a | n/a |
| Input | `{"pixels": [784 floats 0..1]}` -> tensor `[1,1,28,28]` | image -> `[1,3,224,224]` | same | ignored | ignored |
| Preprocessing | `(x - 0.5) / 0.5` | `Resize(256)` -> `CenterCrop(224)` -> `ToTensor` -> `Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])` | same | none | none |
| Output | 10 probabilities, `top_class` | top-5 `{label, score}`; v1 adds `confidence` | same | fixed Giant Panda / Indri / Lesser Panda | `{"message": "... not implemented yet."}` |
| Layers captured | `conv1` (pre-ReLU), `pool1`, `conv2` (pre-ReLU), `pool2` -> response keys `"0".."3"` | 16: `conv_1`..`conv_13` (post-ReLU, see 3) and `fc_1`..`fc_3` | 4: `layer1`..`layer4` | none | none |
| Explainability | none | Grad-CAM on the 13 conv layers (class = top class from the UI; `class_idx` accepted by the API) | Grad-CAM on `layer1`..`layer4` (API only) | mock heatmap URL | none |
| Lazy analysis API (v1) | not supported (400) | yes (16 layers) | yes (4 layers) | not supported | not supported |
| GPU support | `cuda` if `torch.cuda.is_available()`, else CPU. **Not verified**: this checkout has torch `2.9.1+cpu` | same, **not verified** | same, **not verified** | n/a | n/a |
| Current limitations | "Train Step" is a mock (constant loss 0.123); real training is CLI-only | hooks serialise requests per model; `pretrained=True` is deprecated; first request downloads ~528 MB | legacy `predict` returns empty `feature_maps`; no frontend page | mock; frontend uses `vgg16` instead | catalogue entries only; backend `attentiocore` vs frontend slug `attentio-core`; `graphweaver` has no catalogue entry |

## 2. Model loading lifecycle

```mermaid
sequenceDiagram
  participant D as Django startup (apps.ready)
  participant B as registry/bootstrap
  participant R as ModelRegistry
  participant Q as First request
  participant A as TorchAdapter
  participant L as infrastructure/model_loading
  D->>B: register_default_models(registry)
  B->>R: register(name, adapter) x14 (no weights, ~1 ms)
  Q->>R: get("vgg16")
  Q->>A: analyze(...) / predict(...)
  A->>A: model property -> load_model() under RLock
  A->>L: load_pretrained_imagenet_model (download if not cached)
  L-->>A: model on device, eval()
  Note over A: later requests reuse the loaded model
```

- **Startup is cheap** (`manage.py check`, migrations, `train_mnist` no longer load or download models).
- **Failures surface at first use** as a 500 (legacy) or `{"error": "Internal server error."}` (v1), and the next request retries the load.
- **Device:** `infrastructure/device.get_device()` picks CUDA when available. All tensors are created on that device; stored activations are always CPU.
- **Eval mode:** adapters call `model.eval()` before inference.

## 3. Inference lifecycle (one request)

1. Decode/validate input (API layer) and preprocess (`inference/preprocessing.py`).
2. Acquire the adapter's `RLock` (same model: one request at a time; other models: parallel).
3. `ActivationRecorder` registers forward hooks on the layers from `get_layer_metadata()` (resolved by `model.get_submodule(path)`).
4. `run_inference`: `torch.no_grad()` forward pass.
5. Hooks are removed on exit from the `with` block, even if the forward raised.
6. Release the lock; post-process (top-k, statistics, PNG encoding) **outside** the lock.

**Post-ReLU captures (VGG16).** torchvision's VGG16 uses in-place ReLU after each conv, so the tensor a conv hook captures is rewritten to post-ReLU values by the time the forward pass ends. MNIST uses a non-in-place `nn.ReLU()`, so its `conv1`/`conv2` hooks capture pre-ReLU values. The code keeps these semantics deliberately; they are what the original application displayed. Statistics follow the captured values (e.g. VGG `sparsity` counts ReLU zeros).

## 4. Analysis store lifecycle

`analysis/store.py`, configured in `infrastructure/config.py` (override with Django settings):

| Setting | Default | Meaning |
|---|---|---|
| `NV_ANALYSIS_TTL_SECONDS` | 900 | idle lifetime; every access (summary, layers, listing, image) renews it |
| `NV_ANALYSIS_MAX_TOTAL_BYTES` | 512 MiB | total activation bytes held (about 9 VGG16 analyses) |
| `NV_ANALYSIS_MAX_COUNT` | 32 | maximum number of analyses |
| `NV_ANALYSIS_MAX_PER_OWNER` | 4 | per browser; the owner's oldest is replaced first |
| `NV_ANALYSIS_REAPER_INTERVAL_SECONDS` | 60 | daemon thread that purges expired entries so an **idle server still frees memory** |

Create: new `secrets.token_urlsafe(16)` ID -> purge expired -> make room (owner's oldest, then least-recently-used globally) -> insert. A single analysis larger than the whole budget is rejected (503). Release: remove from the dict, subtract bytes, mark `released`, and empty `activations` (so memory is freed even if a request still holds the entry; such a request then gets a 404/layer-not-found).

Concurrent requests: the store is guarded by one `RLock`; tensors are never mutated after creation, so reads (PNG rendering, statistics) happen outside the lock. Tests: 8 threads x 25 creates keep exact accounting; 8 simultaneous API analyses each read back their own data.

### Ownership

An anonymous `nv_owner` cookie (256-bit random, `HttpOnly; SameSite=Lax; Path=/`) identifies a browser. Without it, or with another browser's cookie, every analysis route answers 404. This is **isolation between browsers, not authentication**: anyone who obtains the cookie value acts as that owner; shared machines/browser profiles share analyses; there are no user accounts.

### Storage alternatives (decision)

| Option | Fit | Verdict |
|---|---|---|
| **In-process Python dict (chosen)** | Zero dependencies, zero copy (tensors are read directly), trivial TTL/byte accounting, ~100 lines, fully tested | **Chosen** for the single-instance development setup |
| Django cache (locmem) | Same process-local limits, but pickles values, has no byte budget, no per-owner limits | No benefit over the dict |
| Django cache with Redis / plain Redis | Shared across workers; but a 54 MB tensor set per analysis is expensive to serialise on every create and to deserialise per request, and Redis memory is a hard constraint | Only with a smaller representation (below) |
| DB metadata + local artifact files | Survives restarts | Needs migrations (not applied here), disk cleanup, and still single-host; persistence is not required |
| Object storage (S3-like) | Multi-host, durable | Cloud dependency; unjustified for a development-stage app |

**Not persistent:** a restart, crash or autoreload loses all analyses (clients get 404 and the UI tells the user to press Predict again).

### What changes for multiple backend instances

1. The store is per process, so requests for one analysis must reach the process that created it. Either pin by session (sticky routing keyed on the `nv_owner` cookie) or move the store out of process.
2. To move it out: define a store interface (the `AnalysisStore` public methods already are one), keep **ownership and ID format**, and store a compact representation instead of raw tensors, e.g. per-channel `uint8` pre-normalised arrays (4x smaller: ~13.5 MB for VGG16) or pre-rendered PNGs, in Redis/object storage with TTL. The PNG endpoint is already stateless once it can read that representation.
3. Per-model locks protect a model *within one process*; multiple workers each load their own copy of VGG16 (~528 MB weights), so memory scales with worker count.
4. The reaper becomes the store's native TTL (Redis `EXPIRE`).
5. Set `Secure` cookies behind HTTPS and add real rate limiting at the proxy.

## 5. Extending

See [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md): adding a model, a layer, an explainability method, or an endpoint.
