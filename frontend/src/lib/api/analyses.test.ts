import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { channelImageUrl, createAnalysis, deleteAnalysis, fetchArchitecture, fetchChannelImage, fetchFeatureMapPage } from './analyses';
import { predictMnist, requestGradcam, trainMnist } from './models';

const fetchMock = vi.fn();

beforeEach(() => {
    vi.stubGlobal('fetch', fetchMock);
    fetchMock.mockImplementation(async () => new Response(JSON.stringify({}), { status: 200 }));
});

afterEach(() => {
    fetchMock.mockReset();
    vi.unstubAllGlobals();
});

describe('createAnalysis', () => {
    it('uploads the File as a multipart part named "image" with the model name', async () => {
        const file = new File([new Uint8Array([1, 2, 3])], 'cat.png', { type: 'image/png' });
        await createAnalysis('vgg16', file);

        const [url, init] = fetchMock.mock.calls[0];
        expect(url).toMatch(/\/api\/v1\/analyses\/$/);
        expect(init.method).toBe('POST');
        expect(init.body).toBeInstanceOf(FormData);
        expect(init.body.get('model')).toBe('vgg16');
        const sent = init.body.get('image') as File;
        expect(sent).toBeInstanceOf(File);
        expect(sent.name).toBe('cat.png');
        expect(sent.size).toBe(3);
    });

    it('sets no Content-Type header and sends no Base64', async () => {
        await createAnalysis('vgg16', new File(['x'], 'a.png', { type: 'image/png' }));
        const init = fetchMock.mock.calls[0][1];
        expect(init.headers).toBeUndefined();
        expect(typeof init.body).not.toBe('string');
    });
});

describe('createAnalysis with pixels (MNIST) and architecture', () => {
    it('sends pixel models as JSON {model, pixels}, not multipart', async () => {
        const pixels = [0, 0.5, 1];
        await createAnalysis('mnist', pixels);
        const [url, init] = fetchMock.mock.calls[0];
        expect(url).toMatch(/\/api\/v1\/analyses\/$/);
        expect(init.headers).toEqual({ 'Content-Type': 'application/json' });
        expect(JSON.parse(init.body)).toEqual({ model: 'mnist', pixels });
        expect(init.credentials).toBe('include');
    });

    it('fetches the architecture of a model with GET', async () => {
        await fetchArchitecture('vgg16');
        expect(fetchMock.mock.calls[0][0]).toMatch(/\/api\/v1\/models\/vgg16\/architecture\/$/);
        expect(fetchMock.mock.calls[0][1].method).toBe('GET');
    });

    it('builds a direct channel image URL', () => {
        expect(channelImageUrl('a1', 'conv_1', 3)).toMatch(/\/api\/v1\/analyses\/a1\/layers\/conv_1\/channels\/3\/image\/$/);
    });
});

describe('fetchFeatureMapPage', () => {
    it('requests one page of a layer with offset and limit', async () => {
        await fetchFeatureMapPage('abc-DEF_1', 'conv_1', 16, 16);
        const url = fetchMock.mock.calls[0][0] as string;
        expect(url).toMatch(/\/api\/v1\/analyses\/abc-DEF_1\/layers\/conv_1\/feature-maps\/\?offset=16&limit=16$/);
        expect(fetchMock.mock.calls[0][1].method).toBe('GET');
    });

    it('encodes ids so they cannot alter the path', async () => {
        await fetchFeatureMapPage('a/../b', 'x?y', 0, 1);
        const url = fetchMock.mock.calls[0][0] as string;
        expect(url).not.toContain('a/../b');
        expect(url).toContain(encodeURIComponent('a/../b'));
    });
});

describe('fetchChannelImage', () => {
    it('GETs the server-relative image URL as a blob', async () => {
        fetchMock.mockResolvedValue(new Response(new Blob(['png'], { type: 'image/png' })));
        const blob = await fetchChannelImage('/api/v1/analyses/a1/layers/conv_1/channels/0/image/');
        expect(blob.type).toBe('image/png');
        expect(fetchMock.mock.calls[0][0]).toMatch(/\/api\/v1\/analyses\/a1\/layers\/conv_1\/channels\/0\/image\/$/);
    });

    it('refuses URLs outside the analysis API (credentials are attached to these requests)', async () => {
        for (const url of ['https://evil.example/x.png', '//evil.example/x', '/api/models/mnist/predict/']) {
            await expect(fetchChannelImage(url)).rejects.toMatchObject({ status: 400 });
        }
        expect(fetchMock).not.toHaveBeenCalled();
    });
});

describe('deleteAnalysis', () => {
    it('DELETEs the analysis', async () => {
        fetchMock.mockResolvedValue(new Response(null, { status: 204 }));
        await deleteAnalysis('a1');
        expect(fetchMock.mock.calls[0][0]).toMatch(/\/api\/v1\/analyses\/a1\/$/);
        expect(fetchMock.mock.calls[0][1].method).toBe('DELETE');
    });
});

describe('requestGradcam (multipart)', () => {
    it('sends the file and layer index as form fields', async () => {
        const file = new File(['x'], 'a.png', { type: 'image/png' });
        await requestGradcam('vgg16', file, 4, null);
        const [url, init] = fetchMock.mock.calls[0];
        expect(url).toMatch(/\/api\/models\/vgg16\/gradcam\/$/);
        expect(init.body).toBeInstanceOf(FormData);
        expect(init.body.get('image')).toBeInstanceOf(File);
        expect(init.body.get('layer_index')).toBe('4');
        expect(init.body.has('class_idx')).toBe(false);
        expect(init.headers).toBeUndefined();
    });

    it('includes class_idx only when one is chosen', async () => {
        await requestGradcam('vgg16', new File(['x'], 'a.png', { type: 'image/png' }), 0, 281);
        expect(fetchMock.mock.calls[0][1].body.get('class_idx')).toBe('281');
    });
});

describe('MNIST keeps its JSON transport', () => {
    it('predict sends the 784 numeric pixel values as JSON', async () => {
        const pixels = new Array(784).fill(0);
        pixels[10] = 1;
        await predictMnist(pixels);
        const [url, init] = fetchMock.mock.calls[0];
        expect(url).toMatch(/\/api\/models\/mnist\/predict\/$/);
        expect(init.headers).toEqual({ 'Content-Type': 'application/json' });
        expect(JSON.parse(init.body)).toEqual({ pixels });
        expect(init.body).not.toBeInstanceOf(FormData);
    });

    it('train is an unchanged JSON POST', async () => {
        await trainMnist();
        expect(fetchMock.mock.calls[0][1].body).toBe('{}');
    });
});
