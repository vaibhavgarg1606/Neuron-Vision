/** API prefix from NEXT_PUBLIC_API_BASE_URL: `/backend` (Next.js proxy, default) or an absolute Django URL. */
export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? '/backend').replace(/\/+$/, '');

/** Every request URL is built here so no caller can bypass the configured base. */
export function apiUrl(path: string): string {
    return `${API_BASE_URL}${path}`;
}

/** A non-2xx response from the backend, carrying its HTTP status and the server's `error` message. */
export class ApiError extends Error {
    readonly status: number;

    constructor(message: string, status: number) {
        super(message);
        this.name = 'ApiError';
        this.status = status;
    }
}

export function isAbortError(error: unknown): boolean {
    return error instanceof DOMException && error.name === 'AbortError';
}

/**
 * POST `/api/models/<model>/<action>/` with a JSON body and return the parsed JSON body.
 * The HTTP status is intentionally not inspected: legacy callers have always consumed the body as-is.
 */
export async function postModelAction<TResponse>(
    model: string,
    action: string,
    body: unknown
): Promise<TResponse> {
    const response = await fetch(apiUrl(`/api/models/${model}/${action}/`), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
    });
    return response.json();
}

interface RequestOptions {
    signal?: AbortSignal;
}

async function toApiError(response: Response): Promise<ApiError> {
    let message = response.statusText || `Request failed (${response.status})`;
    try {
        const body = await response.json();
        if (body && typeof body.error === 'string') message = body.error;
    } catch {
        // non-JSON error body: keep the status text
    }
    return new ApiError(message, response.status);
}

async function send(path: string, init: RequestInit): Promise<Response> {
    // `credentials: 'include'` carries the anonymous ownership cookie set by the backend.
    console.log("[FETCH URL]", apiUrl(path));
    const response = await fetch(apiUrl(path), { credentials: 'include', ...init });
    if (!response.ok) throw await toApiError(response);
    return response;
}

/**
 * POST multipart/form-data. The `Content-Type` header is deliberately left unset so the browser adds the
 * multipart boundary itself.
 */
export async function postForm<TResponse>(
    path: string,
    form: FormData,
    options: RequestOptions = {}
): Promise<TResponse> {
    const response = await send(path, { method: 'POST', body: form, signal: options.signal });
    return response.json();
}

/** POST a JSON body to a v1 endpoint (credentials included, non-2xx -> ApiError). */
export async function postJson<TResponse>(
    path: string,
    body: unknown,
    options: RequestOptions = {}
): Promise<TResponse> {
    const response = await send(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: options.signal,
    });
    return response.json();
}

export async function getJson<TResponse>(path: string, options: RequestOptions = {}): Promise<TResponse> {
    const response = await send(path, { method: 'GET', signal: options.signal });
    return response.json();
}

export async function getBlob(path: string, options: RequestOptions = {}): Promise<Blob> {
    const response = await send(path, { method: 'GET', signal: options.signal });
    return response.blob();
}

export async function deleteRequest(path: string, options: RequestOptions = {}): Promise<void> {
    await send(path, { method: 'DELETE', signal: options.signal });
}
