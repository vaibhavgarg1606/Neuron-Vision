# Architecture

Neuron Vision is a **modular monolith**: one Django process serving a REST API, and one Next.js application that renders it. There are no queues, caches, databases of activations, or separate inference services. This document describes the code as it is.

Related: [API_REFERENCE.md](API_REFERENCE.md) · [DATA_FLOW.md](DATA_FLOW.md) · [MODEL_LIFECYCLE.md](MODEL_LIFECYCLE.md) · [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md) · [KNOWN_ISSUES.md](KNOWN_ISSUES.md)

## 1. System overview

```mermaid
flowchart LR
  subgraph Browser
    UI[Next.js pages<br/>models/mnist, models/voxelstack]
    CTRL[AnalysisController<br/>cache, abort, invalidate]
    CLIENT[lib/api client<br/>JSON, multipart, blob]
    TUN[3D tunnels<br/>react-three-fiber]
    UI --> CTRL --> CLIENT
    UI --> TUN
  end
  subgraph Django["Django process (single instance)"]
    API[api/<br/>views, uploads, ownership]
    SVC[services/<br/>ModelService, AnalysisService]
    REG[registry/<br/>ModelRegistry]
    STORE[(analysis/<br/>AnalysisStore<br/>in-memory)]
    AD[adapters/<br/>MNIST, ImageNet, mock, placeholder]
    INF[inference/]
    EXP[explainability/]
    ANA[analytics/]
    INFRA[infrastructure/<br/>config, device, model_loading]
    API --> SVC
    SVC --> REG --> AD
    SVC --> STORE
    SVC --> EXP
    SVC --> ANA
    AD --> INF
    AD --> EXP
    AD --> INFRA
  end
  CLIENT -- "HTTP: JSON / multipart / PNG" --> API
  INFRA --> W[(weights on disk<br/>saved_models/, torch hub cache)]
```

## 2. Backend structure (`backend/visxai_api/`)

Dependency direction is strictly downward: `api -> services -> registry -> adapters -> (inference, explainability, analytics, infrastructure)`. A static import-graph scan found 0 cycles across the app's modules.

| Package / file | Responsibility | Called by | Depends on | Kind of logic |
|---|---|---|---|---|
| `urls.py` | Route table (`/api/models/...`, `/api/v1/analyses/...`) | `visxai_backend/urls.py` | `api/` | API |
| `apps.py` | On startup registers every model (cheap, no weights) | Django | `registry/` | Wiring |
| `api/views.py` | Legacy `UnifiedModelView` (`/api/models/<model>/<action>/`): status codes, 404/400/500 shapes | Django router | `services/`, `api/uploads`, `api/responses` | API |
| `api/analysis_views.py` | v1 analysis endpoints (create, summary, layers, feature-map pages, PNG, delete); maps domain errors to HTTP | Django router | `services/analysis_service`, `api/ownership`, `api/uploads` | API |
| `api/uploads.py` | Validates uploads (size, MIME, real format, pixel count), decodes to RGB; `extract_payload` for legacy routes | both view modules | `infrastructure/config`, Pillow | API / validation |
| `api/ownership.py` | Anonymous owner cookie (`nv_owner`) | `analysis_views` | `infrastructure/config` | API / security |
| `api/responses.py`, `api/errors.py` | Error body formatting, `ClientError` | views | - | API |
| `services/model_service.py` | Legacy use cases: resolve adapter, delegate predict/features/adversarial/gradcam/train | `api/views` | `registry`, `adapters.base` | Application |
| `services/analysis_service.py` | v1 use cases: run inference once, summarise layers, page channels, render PNG, delete | `api/analysis_views` | `registry`, `analysis/`, `analytics/`, `explainability/feature_maps` | Application |
| `services/errors.py` | Domain errors (`ModelNotFoundError`, `AnalysisNotFoundError`, ...) | services, api | - | Application |
| `registry/registry.py` | `ModelRegistry`: name -> adapter (case-insensitive). No model logic | services | `adapters.base` | Infrastructure |
| `registry/bootstrap.py` | `register_default_models`: the list of served models | `apps.py` | `adapters/*` | Wiring |
| `adapters/base.py` | `ModelAdapter` contract + `AnalysisResult` | everything model-facing | `explainability.layers` | Domain interface |
| `adapters/torch_base.py` | Lazy weight loading, per-model `RLock`, `get_activations` (hooks per call) | torch adapters | `explainability.activations`, `inference`, `infrastructure.device` | Inference |
| `adapters/mnist.py` | `MNISTAdapter`: 28x28 digit CNN, mock training step | registry | `torch_base`, `inference`, `explainability`, `infrastructure` | Model |
| `adapters/imagenet.py` | `ImageNetAdapter`: VGG16 / ResNet50; legacy predict, Grad-CAM, `analyze()` | registry | as above | Model |
| `adapters/mock_cnn.py` | `voxelstack` key: hard-coded mock responses | registry | `base` | Mock |
| `adapters/placeholder.py` | 10 catalogue models that return "not implemented yet" | registry | `base` | Placeholder |
| `inference/preprocessing.py` | Base64/data-URL decoding, ImageNet transform, MNIST pixel tensor | adapters | Pillow, torchvision | Inference |
| `inference/prediction.py` | `run_inference` (no-grad forward), softmax, top-k | adapters | torch | Inference |
| `explainability/activations.py` | `ActivationRecorder`: request-scoped forward hooks, always removed | `torch_base` | torch | Explainability |
| `explainability/feature_maps.py` | Activation tensor -> PNG bytes / data URL / 64x64 thumbnail | adapters, services | Pillow, numpy | Visualization |
| `explainability/gradcam.py` | Grad-CAM computation + jet colour map | `ImageNetAdapter` | torch | Explainability |
| `explainability/layers.py` | `LayerInfo` (id, module path, kind, display name, Grad-CAM flag) | adapters | - | Domain |
| `analytics/activation_stats.py` | mean/std/min/max/sparsity per layer; min/max/mean per channel | `analysis_service` | torch | Analytics |
| `analysis/store.py` | `AnalysisStore`: in-memory, TTL, byte budget, ownership, reaper | `analysis_service` | `infrastructure/config` | State |
| `infrastructure/config.py` | Paths and tunable limits (`NV_*` settings) | everywhere | Django settings | Configuration |
| `infrastructure/device.py`, `model_loading.py` | Device selection, weight/label loading | adapters | torch, torchvision | Infrastructure |
| `ml_models.py` | `SmallMNISTCNN` network definition | `model_loading`, `train_mnist` | torch | Model |
| `management/commands/train_mnist.py` | CLI training; writes `saved_models/mnist_cnn.pth` | developer | `ml_models` | Training |
| `models.py`, `admin.py`, `migrations/` | Empty Django scaffolding | - | - | Unused |

### Assessment

- **Is the modular monolith appropriate?** Yes. One process, one model family per adapter, no shared resources that need independent scaling. See [KNOWN_ISSUES.md](KNOWN_ISSUES.md) for the limits (single worker, GPU contention) and what would justify splitting inference out.
- **Violations found and where they stand:** the legacy `features` action returns the last forward pass of *any* request (shared state kept for backward compatibility, isolated in one adapter attribute). The legacy API is not versioned. `voxelstack` is a mock registered next to real models.
- **Dead code:** `models.py`, `admin.py` (empty), `MockCNNAdapter` (never called by the UI), `create_feature_maps.py` and `create_dummy_images.py` (standalone scripts), the legacy `adversarial`/`features` actions (no caller).

## 3. Frontend structure (`frontend/src/`)

| Path | Responsibility |
|---|---|
| `app/models/mnist/page.tsx` | MNIST page: draw, predict via JSON, 3D tunnel + feature grid, mock "Train Step" |
| `app/models/voxelstack/page.tsx` | VGG16 page: upload, analysis, layer selection, Grad-CAM |
| `app/models/[slug]/page.tsx` | Mock experiences for planned models |
| `app/api/images/route.ts` | Serves files from `backend/output` (RGB explosion textures); traversal-safe via `lib/safe-path.ts` |
| `lib/api/client.ts` | `fetch` wrappers: `postModelAction` (legacy JSON), `postForm` (multipart), `getJson`, `getBlob`, `deleteRequest`, `ApiError` |
| `lib/api/analyses.ts` | Typed v1 API: `createAnalysis`, `fetchFeatureMapPage`, `fetchChannelImage`, `deleteAnalysis` |
| `lib/api/models.ts` | Legacy-route calls: `predictMnist`, `trainMnist`, `requestGradcam` (multipart) |
| `lib/analysis/analysis-controller.ts` | Framework-free state machine: lazy loading, client cache, request cancellation, invalidation |
| `hooks/useAnalysis.ts` | React binding (`useSyncExternalStore`) |
| `lib/upload-limits.ts` | Client-side image validation (type, 10 MB) |
| `data/layer-configs.ts`, `data/model-catalog.ts` | Per-model layer layout and the model catalogue |
| `types/model-api.ts` | Shared response types |
| `components/voxelstack/*` | Controls, scene wrapper, `LayerSelector`, `LayerFeaturesPanel`, `VoxelStackOutput` |
| `components/{Mnist,VGG16,}LayerTunnel.tsx`, `Scene.tsx`, `VoxelStack.tsx` | react-three-fiber visualisations |

## 4. Request lifecycle (v1 analysis)

```mermaid
sequenceDiagram
  participant B as Browser (AnalysisController)
  participant V as api/analysis_views
  participant U as api/uploads
  participant S as AnalysisService
  participant R as ModelRegistry
  participant A as ImageNetAdapter
  participant ST as AnalysisStore
  B->>V: POST /api/v1/analyses/ (multipart: model, image)
  V->>U: read_uploaded_image (size, type, format, pixels)
  V->>S: create(model, image, owner)
  S->>R: get(model)
  S->>A: analyze(image)
  Note over A: lock, hooks on, forward pass, hooks off
  A-->>S: prediction + activations (CPU tensors)
  S->>S: layer summaries + statistics
  S->>ST: create(owner, activations)
  V-->>B: 201 JSON (prediction, layers) + Set-Cookie on first use
```

See [DATA_FLOW.md](DATA_FLOW.md) for the layer-selection flow, the activation lifecycle diagram, and performance numbers.

## 5. Model adapter and registry

```mermaid
classDiagram
  class ModelRegistry {
    +register(name, adapter)
    +get(name) ModelAdapter?
    +list_models() list
  }
  class ModelAdapter {
    <<abstract>>
    +supports_training bool
    +supports_analysis bool
    +load_model()
    +get_layer_metadata() list~LayerInfo~
    +predict(data)*
    +get_features(data, layer_id)*
    +generate_adversarial(data, epsilon)
    +get_gradcam(data)
    +analyze(image) AnalysisResult
    +train_step(data)
  }
  class TorchAdapter {
    -_lock RLock
    +model
    +get_activations(tensor, to_cpu)
    #_build_model()*
    #preprocess(raw)*
  }
  ModelAdapter <|-- TorchAdapter
  TorchAdapter <|-- MNISTAdapter
  TorchAdapter <|-- ImageNetAdapter
  ModelAdapter <|-- MockCNNAdapter
  ModelAdapter <|-- PlaceholderAdapter
  ModelRegistry o-- ModelAdapter
```

The registry only maps names to adapters. Adapters own everything model-specific (preprocessing, layer list, response shape). Adapters are constructed at startup but load weights on first use.

## 6. Cross-cutting behaviour

- **Concurrency.** Each `TorchAdapter` holds an `RLock` around hook-instrumented forward passes, because hooks attach to a shared `nn.Module`. Requests to the same model are therefore serialised; requests to different models and all non-inference work run in parallel. The analysis store has its own lock and is safe for concurrent create/get/delete.
- **Memory.** See [MODEL_LIFECYCLE.md](MODEL_LIFECYCLE.md).
- **Error handling.** v1 endpoints return `{"error": "..."}` only: uniform 404 for unknown/expired/foreign analyses, 4xx for validation, `{"error": "Internal server error."}` for anything unexpected (details are logged server-side, never returned). The legacy endpoint keeps its original shape, including a `traceback` field that is populated only when `DEBUG=True`.
- **Configuration.** `infrastructure/config.py` reads optional `NV_*` Django settings with defaults; see [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md).
- **Authentication.** None. v1 uses an anonymous, HttpOnly owner cookie so one browser cannot read another's analysis. It is not an identity and gives no protection against someone who copies the cookie.

## 7. Model explorer and Insights (frontend + backend)

- Frontend: `components/explorer/ModelExplorer` is the shared page for MNIST and VGG16 (input, prediction, 2D/3D architecture, feature maps, insights). Selected layer and channel live in one reducer (`lib/explorer/explorer-state.ts`), so 2D, 3D, feature maps and insights stay in sync. 3D (`ArchitectureView3D`, react-three-fiber) is lazily imported; feature maps are only fetched for the selected layer and are cached by `AnalysisController` / `ResourceCache`.
- Backend: adapters declare `supported_insights` (read via the registry); `services/insights_service.py` computes insights from the stored activations in `AnalysisStore`; `analytics/{channel_insights,explanations}.py`, `explainability/{architecture,occlusion}.py` hold the maths. A new model gets insights by listing the kinds it supports.

