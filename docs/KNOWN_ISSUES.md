# Known Issues

Status labels: **Pre-existing** (present before the image-transfer work), **New** (introduced by it), **Changed** (intentional behaviour change), **Mitigated**, **Not verified**. Baselines were recorded before any edit (backend: 35 tests, `check` clean; frontend: `tsc` 5 errors, `eslint` 41 problems, `next build` failing).

Related: [ARCHITECTURE.md](ARCHITECTURE.md) · [API_REFERENCE.md](API_REFERENCE.md) · [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md)

## 1. Build and tooling

| # | Issue | Status |
|---|---|---|
| 1 | **`npm run build` fails.** Four TypeScript errors: `app/models/[slug]/page.tsx:30` (no `mnist` key in the registry), `app/models/mnist/page.tsx` (`noiseLevel` not in `SceneProps`), `components/voxelstack/VoxelStackScene.tsx` (`viewMode` not in `SceneProps`), `components/ui/card.tsx` (props type). The build compiles successfully and stops at the type check. `next dev` and the tests are unaffected. | Pre-existing, **not fixed** (fixing needs product decisions, e.g. what `/models/mnist` should render in the `[slug]` route) |
| 2 | ESLint: 38 problems (12 errors, 26 warnings), mostly `no-explicit-any`, unused imports, `<img>` warnings | Pre-existing (was 41 / 15 errors; reduced by the shared typings) |
| 3 | `npm audit`: 16 findings (1 critical in `next`, high in `sharp`, `postcss`, `minimatch`, ...) | Pre-existing (production and transitive dependencies; the added `vitest` dev dependency is not the source). Not addressed |
| 4 | `three` 0.160 with `@types/three` 0.181 | Pre-existing |
| 5 | `torchvision` `pretrained=True` and `Image.fromarray(..., mode=...)` are deprecated (the latter is removed in Pillow 13) | Pre-existing |
| 6 | `opencv-python` was in `requirements.txt` but never imported | Fixed (removed from `requirements.txt`) |

## 2. Security and reliability

| # | Issue | Status |
|---|---|---|
| 7 | `DEBUG=True`, hard-coded `SECRET_KEY`, empty `ALLOWED_HOSTS` | Pre-existing; development-only configuration |
| 8 | Legacy 500 responses return Python tracebacks while `DEBUG=True` | Pre-existing; v1 never returns them |
| 9 | **No authentication, no rate limiting, no request timeouts.** Anyone who can reach the server can run inference (CPU-heavy) repeatedly | Pre-existing |
| 10 | Owner cookie is a bearer secret, not authentication: shared browsers share analyses; cookie theft grants access | New (by design, documented) |
| 11 | A client that discards its cookie on every request bypasses the per-owner limit and can make the store evict other users' analyses (global LRU) | New; needs rate limiting to close |
| 12 | Legacy JSON endpoints accept arbitrarily large Base64 bodies (7.85 MB accepted in a test) | Pre-existing; the multipart path enforces limits |
| 13 | Oversized multipart bodies are rejected from `Content-Length` before parsing; how the dev server's socket behaves when it replies without reading the body was **not verified** over a real connection (the browser also blocks > 10 MB client-side) | Not verified |
| 14 | The legacy `features` action returns the last forward pass from any client (shared state) | Pre-existing; has no caller; recommend removal |
| 15 | Next route `app/api/images` used a `startsWith` path check (sibling directories sharing the prefix passed) | **Fixed** (`lib/safe-path.ts`, unit-tested) |
| 16 | Frontend API base URL and Django CORS/hosts/secret are now configured through `.env.local` / `backend/.env` (see README) | Pre-existing |
| 17 | In-memory store is lost on restart/autoreload and is per process | New (by design); see [MODEL_LIFECYCLE.md](MODEL_LIFECYCLE.md) for multi-instance changes |
| 18 | Sliding TTL: a client that keeps polling keeps its analysis alive (bounded by the per-owner/byte limits) | New (by design) |
| 19 | Django admin/auth/sessions migrations are unapplied (`/admin/` unusable); `/media/` serves a directory that does not exist | Pre-existing |

## 3. Functional gaps (existing behaviour kept)

| # | Issue | Status |
|---|---|---|
| 20 | MNIST "Train Step" returns a constant loss (0.123); real training is CLI-only | Pre-existing mock |
| 21 | `voxelstack` backend model is a mock; the UI uses `vgg16` | Pre-existing |
| 22 | Adversarial examples are not implemented anywhere | Pre-existing |
| 23 | Grad-CAM in the UI always explains the top class (`class_idx` is accepted by the API) | Pre-existing |
| 24 | ResNet50: legacy `predict` returns empty `feature_maps`; no frontend page. (v1 analysis works: 4 layers) | Pre-existing; v1 improves it |
| 25 | 10 placeholder models; backend slug `attentiocore` vs frontend `attentio-core`; `graphweaver` has no catalogue entry | Pre-existing |
| 26 | The "3D Tunnel View" toggle has no effect (`Scene` does not forward `viewMode`) | Pre-existing |
| 27 | GPU/CUDA path is untested (this environment has CPU-only torch) | Not verified |
| 28 | Inference on one model is serialised by a lock; N simultaneous requests take ~N times as long | Pre-existing in effect (it was racy before); now safe |
| 29 | Animated GIFs use their first frame | New (Pillow default) |

## 4. Intentional behaviour changes in the VoxelStack (VGG16) page

| # | Change | Why |
|---|---|---|
| 30 | After Predict the 3D scene shows placeholder slabs; a layer's textures appear when that layer is selected (chip or 3D click) and stay while the analysis lives. Previously all 16 layers' images appeared at once | Lazy loading is the point of the change. Selecting several layers fills in more of the tunnel |
| 31 | The Features tab shows real layer name/kind/shape and real statistics (mean, std/max, sparsity) | It previously showed hard-coded text ("64 filters", "Activation Mean 0.42") for every layer |
| 32 | Features tab: layer chips, loading/error/Retry states, "Load more" (16 channels per page) | Needed for lazy loading |
| 33 | Clearing the preview (X) now disables Predict | Before, the cleared image could still be submitted |
| 34 | Files over 10 MB are rejected on the client (the label always said "up to 10MB") | Matches the server limit |
| 35 | Grad-CAM requests are multipart (no Base64) | Same Grad-CAM output (tested for equality) |

## 5. Performance and visualisation

| # | Issue | Status |
|---|---|---|
| 36 | Selecting a conv_1 layer costs 17 requests and ~300 KB (the first-layer maps are 224x224). With HTTP/1.1 (Django dev server) browsers run 6 at a time. Thumbnails (`?size=`) or a per-page montage would help; not implemented because the measured cost is small | Open |
| 37 | three.js/drei caches textures by URL; textures for old analyses are not explicitly disposed | Pre-existing pattern (now with `blob:` URLs) |
| 38 | MNIST keeps 96 small data URLs in React state (by design) | Pre-existing |
| 39 | `Image`/`<img>` lint warnings remain (`next/image` is not used for blob/data URLs) | Pre-existing |

## 6. Dead and unused code (verified by reference search)

`components/CameraController.tsx`, `components/GhostKernel.tsx`, `components/theme-provider.tsx` (all removed); backend `models.py`, `admin.py` (removed, empty); scripts `create_feature_maps.py` / `create_dummy_images.py` (standalone); legacy `features` and `adversarial` actions; `GET /api/v1/analyses/{id}/` and `/layers/` (new, no UI caller by choice).

## 7. Redesign and Insights (Task 3)

| # | Item | Status |
|---|---|---|
| 40 | The mock "Train Step" button was removed from the MNIST page (the endpoint still exists and is still mock) | Intentional |
| 41 | `requestGradcam` (legacy Grad-CAM client) is no longer used by the UI; Insights use the v1 Grad-CAM endpoint | Unused, kept |
| 42 | three.js textures are still not disposed explicitly; `/api/images` route is unused | Open |
| 43 | Occlusion and Grad-CAM are sensitivity/attribution estimates, not causal proof; Grad-CAM is limited to the top-5 classes and conv layers | By design |
| 44 | No browser/E2E tests are committed (DOM interaction was verified manually; committed tests are Vitest static-render and backend API tests) | Open |
| 45 | `next build` still fails type checking at `models/[slug]/page.tsx:30` (missing `mnist` entry), plus 1 other tsc error in `ui/card.tsx` | Pre-existing |

## 8. Test coverage notes

- Backend: 97 tests including real VGG16/ResNet50 equivalence tests (skipped automatically if the weights are not cached).
- Frontend: 61 unit tests in a Node environment (API client, controller state machine, components via static rendering, path/limit helpers). **There are no DOM interaction or committed end-to-end tests**; the browser flow was verified by hand with an automation session.
- Not tested: CUDA, multiple backend workers, behaviour under real network latency, HTTPS/`Secure` cookies, `DEBUG=False` deployment settings.
