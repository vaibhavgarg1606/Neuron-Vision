# Neuron Vision

Next.js frontend (`frontend/`) and Django backend (`backend/`) for exploring CNN layers, feature maps and insights.

## Portfolio deployment: Vercel + Render

Use the **`vercel-deployment` branch on both services**. The free configuration serves live MNIST and 12 recorded VGG16 photographs. It does not send images to Render. Full mode remains the default locally.

1. Push this branch to GitHub: `git push -u origin vercel-deployment`.
2. In [Render](https://dashboard.render.com/), select **New > Blueprint**, connect this repository and select `vercel-deployment` with the root [render.yaml](render.yaml). Confirm the single web service uses **Free** before applying. No database or disk is needed. Stop if asked to accept billing you do not want.
3. Wait for `https://YOUR-SERVICE.onrender.com/api/v1/models/mnist/architecture/` to return JSON. The blueprint generates a Django secret, uses the Render hostname, and runs a single CPU worker because analyses are in memory.
4. In [Vercel](https://vercel.com/new), import the repository on **Hobby**, choose Next.js, set **Root Directory** to `frontend` and configure these variables for Production and Preview **before building**:

   | Variable | Value |
   |---|---|
   | `BACKEND_URL` | `https://YOUR-SERVICE.onrender.com` (replace with Render's actual URL, no `/api` suffix) |
   | `NEXT_PUBLIC_API_BASE_URL` | `/backend` |
   | `NEXT_PUBLIC_DEPLOYMENT_MODE` | `lite` |

5. Set **Settings > Environments > Production > Branch Tracking** to `vercel-deployment` and deploy that branch to Production. If the initial import built `main`, do not share that build. Redeploy after changing variables. Keep the `/backend` proxy so the browser uses same-site cookies.
6. Open the production URL in a private window. Draw a digit and verify prediction, maps and occlusion. Check Render's memory chart under load against the 512 MB free limit. After 15 minutes idle, the first request can take about a minute or require a retry. Restarts discard analyses. Use the VGG16 page as an immediate demo even while Render sleeps.

**Recorded examples:** The [photo manifest](frontend/src/data/vgg-samples.json) lists the 12 source photos from [Unsplash](https://unsplash.com/license), available at `https://images.unsplash.com/photo-<photo-id>`. The gallery uses local 224px crops. To regenerate results from these crops, run `python manage.py export_vgg_demo` from `backend` with full dependencies and `DEPLOYMENT_MODE=full`. To import new square JPEGs, use `--photos <directory>` with filenames `<photo-id>.jpg`. Commit the generated `frontend/public/vgg-demo` assets. They include up to 16 maps per layer, extra ranked previews, statistics and final convolution Grad-CAM for the five leading predictions. Photo captions identify the subject; model predictions can differ.

**Local lite test:** Set `DEPLOYMENT_MODE=lite` for Django and `NEXT_PUBLIC_DEPLOYMENT_MODE=lite` for Next.js before building. Use the local proxy values below. Run `npm run test:e2e` with `NEXT_PUBLIC_DEPLOYMENT_MODE=lite` in the test terminal too. The test blocks backend calls during the recorded demo. Use the full environment for the general unit suites and model export; `requirements-lite.txt` is the Render runtime only.

## Configuration

Environment files are git-ignored; copy the templates and edit them.

| File | Copy from |
|---|---|
| `backend/.env` | `backend/.env.example` |
| `frontend/.env.local` | `frontend/.env.local.example` |

### Backend (`backend/.env`)

| Variable | Purpose |
|---|---|
| `DJANGO_DEBUG` | `True` for development. Defaults to `False`; when `False`, `DJANGO_SECRET_KEY` is required and the owner cookie is `Secure`. |
| `DJANGO_SECRET_KEY` | Django secret key. |
| `DJANGO_ALLOWED_HOSTS` | Comma-separated hosts Django serves (e.g. `localhost,127.0.0.1,.ngrok-free.dev`). |
| `CORS_ALLOWED_ORIGINS` | Comma-separated browser origins allowed to call Django directly (only needed without the `/backend` proxy). |
| `CSRF_TRUSTED_ORIGINS` | Comma-separated origins, with scheme, trusted for unsafe requests (e.g. `https://*.ngrok-free.dev`). |
| `NV_OWNER_COOKIE_PATH` | Path of the anonymous `nv_owner` cookie. Keep `/` so it is sent through the proxy. |

### Frontend (`frontend/.env.local`)

| Variable | Purpose |
|---|---|
| `NEXT_PUBLIC_API_BASE_URL` | Prefix for every API request. `/backend` (default) uses the Next.js proxy; an absolute URL calls Django directly. |
| `BACKEND_URL` | Django address the proxy forwards `/backend/*` to (server-side only). |
| `ALLOWED_DEV_ORIGINS` | Comma-separated extra hosts allowed to open the dev server, e.g. `*.ngrok-free.dev`. |

The two files are independent; the only values that must agree are the Django address in `BACKEND_URL` and the hosts in `DJANGO_ALLOWED_HOSTS`.

## Run locally

```bash
# backend (from backend/)
python -m venv venv && venv\Scripts\activate   # first time only
pip install -r requirements.txt
python manage.py runserver 127.0.0.1:8000

# frontend (from frontend/)
npm install
npm run dev            # http://localhost:3000  (use `npm run dev -- -p 3001` to change the port)
```

If you change the Django host or port, update `BACKEND_URL`.

## Share through ngrok

The browser only talks to Next.js, which proxies `/backend/*` to Django, so one tunnel is enough:

1. Keep `NEXT_PUBLIC_API_BASE_URL=/backend` and `BACKEND_URL=http://127.0.0.1:8000`.
2. Start both servers, then `ngrok http 3000`.
3. Make sure `ALLOWED_DEV_ORIGINS` matches your ngrok host (e.g. `*.ngrok-free.dev`) and restart `npm run dev`.
4. Open the ngrok URL. If you also call Django through its own tunnel, add that host to `DJANGO_ALLOWED_HOSTS` and its origin to `CSRF_TRUSTED_ORIGINS`/`CORS_ALLOWED_ORIGINS`.

Restart the servers after editing any env file.

## Testing

```bash
# Backend smoke tests (Django test client, one real MNIST inference; no servers needed). From backend/:
python manage.py test visxai_api.test_smoke
# Whole backend suite:
python manage.py test visxai_api

# Frontend unit tests, from frontend/:
npm test
npm run lint
npm run build

# Browser tests: run Django and npm start in separate terminals first.
npx playwright install chromium
npm run test:e2e
```

The browser suite defaults to `http://localhost:3000`. Set `E2E_BASE_URL` for a different local port or `E2E_CHANNEL=chrome` to use installed Chrome instead of downloading Chromium. It runs real predictions; VGG16 downloads weights on first use. Use a local test instance, not a production service.

## Production checklist

- Build with the intended `BACKEND_URL` and `NEXT_PUBLIC_API_BASE_URL=/backend`. Use the same-site proxy for the `SameSite=Lax` analysis cookie.
- Use a production WSGI/ASGI server, `DJANGO_DEBUG=False`, a private `DJANGO_SECRET_KEY`, and explicit allowed hosts. Serve HTTPS, redirect HTTP and configure HSTS at the public proxy after confirming HTTPS works. Run `python manage.py check --deploy` and verify proxy-managed settings separately.
- Preload model weights, set upload and inference rate limits at the proxy, and keep analyses on one process until a shared store is configured. Test HTTPS cookie persistence and inference on staging before release.

**Proxy vs direct.** The mode is decided by `frontend/.env.local`:

- Proxy (default): `NEXT_PUBLIC_API_BASE_URL=/backend`, requests go browser -> Next.js -> Django.
- Direct: `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000`, requests go browser -> Django (needs `CORS_ALLOWED_ORIGINS`).

Restart `npm run dev` after switching.
