import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { API_BASE_URL, ApiError, deleteRequest, getBlob, getJson, postForm, postModelAction } from './client';

const fetchMock = vi.fn();

beforeEach(() => {
    vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
    fetchMock.mockReset();
    vi.unstubAllGlobals();
});

const json = (body: unknown, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

describe('postForm (multipart)', () => {
    it('sends the FormData as the body with POST and credentials', async () => {
        fetchMock.mockResolvedValue(json({ ok: true }, 201));
        const form = new FormData();
        form.append('image', new File(['x'], 'a.png', { type: 'image/png' }));

        const result = await postForm('/api/v1/analyses/', form);

        expect(result).toEqual({ ok: true });
        const [url, init] = fetchMock.mock.calls[0];
        expect(url).toBe(`${API_BASE_URL}/api/v1/analyses/`);
        expect(init.method).toBe('POST');
        expect(init.body).toBe(form);
        expect(init.credentials).toBe('include');
    });

    it('never sets Content-Type, so the browser can add the multipart boundary', async () => {
        fetchMock.mockResolvedValue(json({}));
        await postForm('/x/', new FormData());
        const init = fetchMock.mock.calls[0][1];
        expect(init.headers).toBeUndefined();
        expect(JSON.stringify(init)).not.toMatch(/content-type/i);
    });

    it('forwards the abort signal', async () => {
        fetchMock.mockResolvedValue(json({}));
        const controller = new AbortController();
        await postForm('/x/', new FormData(), { signal: controller.signal });
        expect(fetchMock.mock.calls[0][1].signal).toBe(controller.signal);
    });

    it('turns non-2xx responses into ApiError with the server message', async () => {
        fetchMock.mockResolvedValue(json({ error: 'Upload too large (limit 10 MB).' }, 413));
        const error = (await postForm('/x/', new FormData()).catch((e) => e)) as ApiError;
        expect(error).toBeInstanceOf(ApiError);
        expect(error.status).toBe(413);
        expect(error.message).toBe('Upload too large (limit 10 MB).');
    });

    it('falls back to the status text when the error body is not JSON', async () => {
        fetchMock.mockResolvedValue(new Response('<html>', { status: 502, statusText: 'Bad Gateway' }));
        const error = (await postForm('/x/', new FormData()).catch((e) => e)) as ApiError;
        expect(error).toMatchObject({ status: 502, message: 'Bad Gateway' });
    });
});

describe('other helpers', () => {
    it('getJson and getBlob use GET with credentials and no body', async () => {
        fetchMock.mockResolvedValueOnce(json({ a: 1 })).mockResolvedValueOnce(new Response(new Blob(['png'], { type: 'image/png' })));
        expect(await getJson('/a/')).toEqual({ a: 1 });
        const blob = await getBlob('/b/');
        expect(blob.type).toBe('image/png');
        for (const [, init] of fetchMock.mock.calls) {
            expect(init).toMatchObject({ method: 'GET', credentials: 'include' });
            expect(init.body).toBeUndefined();
        }
    });

    it('getBlob rejects on 404', async () => {
        fetchMock.mockResolvedValue(json({ error: 'Analysis not found or expired.' }, 404));
        await expect(getBlob('/b/')).rejects.toMatchObject({ status: 404 });
    });

    it('deleteRequest sends DELETE and accepts 204', async () => {
        fetchMock.mockResolvedValue(new Response(null, { status: 204 }));
        await expect(deleteRequest('/a/1/')).resolves.toBeUndefined();
        expect(fetchMock.mock.calls[0][1]).toMatchObject({ method: 'DELETE', credentials: 'include' });
    });
});

describe('postModelAction (legacy JSON endpoints)', () => {
    it('is unchanged: JSON body, explicit Content-Type, status not inspected', async () => {
        fetchMock.mockResolvedValue(json({ error: 'No pixels provided' }, 200));
        const result = await postModelAction('mnist', 'predict', { pixels: [0, 1] });
        expect(result).toEqual({ error: 'No pixels provided' });
        const [url, init] = fetchMock.mock.calls[0];
        expect(url).toBe(`${API_BASE_URL}/api/models/mnist/predict/`);
        expect(init).toEqual({
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ pixels: [0, 1] }),
        });
    });

    it('still returns the body of an error status without throwing', async () => {
        fetchMock.mockResolvedValue(json({ error: 'boom' }, 500));
        await expect(postModelAction('vgg16', 'predict', {})).resolves.toEqual({ error: 'boom' });
    });
});
