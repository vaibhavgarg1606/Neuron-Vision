# Neuron Vision

Next.js frontend (`frontend/`) and Django backend (`backend/`) for exploring CNN layers, feature maps and insights.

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
```

**Proxy vs direct.** The mode is decided by `frontend/.env.local`:

- Proxy (default): `NEXT_PUBLIC_API_BASE_URL=/backend`, requests go browser -> Next.js -> Django.
- Direct: `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000`, requests go browser -> Django (needs `CORS_ALLOWED_ORIGINS`).

Restart `npm run dev` after switching.
