import { describe, expect, it, vi, type Mock } from 'vitest';
import { ApiError } from '@/lib/api/client';
import type { AnalysisLayer, AnalysisSummary, FeatureMapPage } from '@/lib/api/analyses';
import {
    AnalysisController,
    type AnalysisApi,
    selectLiveFeatureMaps,
} from './analysis-controller';

const stats = { mean: 0.5, std: 1, min: 0, max: 2, sparsity: 0.25 };

function layer(layer_id: string, index: number, channels: number): AnalysisLayer {
    return { layer_id, index, name: layer_id.toUpperCase(), kind: 'conv', shape: [channels, 8, 8], channels, gradcam_eligible: true, stats };
}

function summary(id: string, channelsPerLayer = 40): AnalysisSummary {
    return {
        analysis_id: id,
        model: 'vgg16',
        created_at: '2026-01-01T00:00:00Z',
        expires_in_seconds: 900,
        prediction: { top_class: 'envelope', confidence: 0.9, probabilities: [{ label: 'envelope', score: 0.9, class_idx: 0 }] },
        layers: [layer('conv_1', 0, channelsPerLayer), layer('conv_2', 1, 8)],
        insights: ['activations'],
    };
}

function page(analysisId: string, layerId: string, total: number, offset: number, limit: number): FeatureMapPage {
    const stop = Math.min(offset + limit, total);
    return {
        analysis_id: analysisId,
        layer_id: layerId,
        channels: total,
        offset,
        limit,
        next_offset: stop < total ? stop : null,
        feature_maps: Array.from({ length: stop - offset }, (_, i) => ({
            channel: offset + i,
            stats: { min: 0, max: 1, mean: 0.5 },
            image_url: `/api/v1/analyses/${analysisId}/layers/${layerId}/channels/${offset + i}/image/`,
        })),
    };
}

interface Deferred<T> {
    promise: Promise<T>;
    resolve: (value: T) => void;
    reject: (reason: unknown) => void;
}

function deferred<T>(): Deferred<T> {
    let resolve!: (value: T) => void;
    let reject!: (reason: unknown) => void;
    const promise = new Promise<T>((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return { promise, resolve, reject };
}

type MockedApi = { [K in keyof AnalysisApi]: Mock<AnalysisApi[K]> };

function setup(overrides: Partial<AnalysisApi> = {}) {
    let counter = 0;
    const defaults = {
        createAnalysis: vi.fn(async () => summary(`a${++counter}`)),
        fetchFeatureMapPage: vi.fn(async (id: string, layerId: string, offset: number, limit: number) =>
            page(id, layerId, layerId === 'conv_1' ? 40 : 8, offset, limit)
        ),
        fetchChannelImage: vi.fn(async () => new Blob(['png'], { type: 'image/png' })),
        deleteAnalysis: vi.fn(async () => undefined),
    };
    // Overrides are vi.fn() mocks too; the cast keeps `.mock` available on every member.
    const api = { ...defaults, ...overrides } as unknown as MockedApi;

    let urlCounter = 0;
    const live = new Set<string>();
    const deps = {
        api,
        createObjectUrl: vi.fn(() => {
            const url = `blob:test/${++urlCounter}`;
            live.add(url);
            return url;
        }),
        revokeObjectUrl: vi.fn((url: string) => {
            live.delete(url);
        }),
    };
    const controller = new AnalysisController(deps);
    return { controller, api, deps, live };
}

const file = () => new File(['x'], 'a.png', { type: 'image/png' });

describe('analysis (initial upload)', () => {
    it('uploads the file and exposes prediction and layer metadata without fetching any image', async () => {
        const { controller, api } = setup();
        await controller.analyze('vgg16', file());

        const state = controller.getState();
        expect(state.status).toBe('ready');
        expect(state.analysis?.prediction.top_class).toBe('envelope');
        expect(state.analysis?.layers.map((l) => l.layer_id)).toEqual(['conv_1', 'conv_2']);
        expect(api.createAnalysis).toHaveBeenCalledWith('vgg16', expect.any(File), expect.objectContaining({ signal: expect.any(AbortSignal) }));
        expect(api.fetchFeatureMapPage).not.toHaveBeenCalled();
        expect(api.fetchChannelImage).not.toHaveBeenCalled();
        expect(Object.values(state.layers).every((l) => l.status === 'idle' && l.urls.length === 0)).toBe(true);
    });

    it('goes through "analyzing" and notifies subscribers', async () => {
        const gate = deferred<AnalysisSummary>();
        const { controller } = setup({ createAnalysis: vi.fn(() => gate.promise) });
        const seen: string[] = [];
        controller.subscribe(() => seen.push(controller.getState().status));

        const run = controller.analyze('vgg16', file());
        expect(controller.getState().status).toBe('analyzing');
        gate.resolve(summary('a1'));
        await run;
        expect(seen).toEqual(['analyzing', 'ready']);
    });

    it('reports a readable error when the upload fails', async () => {
        const { controller } = setup({ createAnalysis: vi.fn(async () => { throw new ApiError('Upload too large (limit 10 MB).', 413); }) });
        await controller.analyze('vgg16', file());
        expect(controller.getState()).toMatchObject({ status: 'error', error: 'Upload too large (limit 10 MB).', analysis: null });
    });

    it('reports an unreachable server', async () => {
        const { controller } = setup({ createAnalysis: vi.fn(async () => { throw new TypeError('Failed to fetch'); }) });
        await controller.analyze('vgg16', file());
        expect(controller.getState().error).toBe('Could not reach the server.');
    });
});

describe('input kinds and channel statistics', () => {
    it('passes a pixel array through to the API unchanged (MNIST)', async () => {
        const { controller, api } = setup();
        const pixels = new Array(784).fill(0);
        await controller.analyze('mnist', pixels);
        expect(api.createAnalysis).toHaveBeenCalledWith('mnist', pixels, expect.anything());
        expect(controller.getState().status).toBe('ready');
    });

    it('keeps min/max/mean of every loaded channel, aligned with the images', async () => {
        const { controller } = setup();
        await controller.analyze('vgg16', file());
        await controller.loadLayer('conv_2');
        const layer = controller.getState().layers.conv_2;
        expect(layer.stats).toHaveLength(layer.urls.length);
        expect(layer.stats[0]).toEqual({ min: 0, max: 1, mean: 0.5 });
    });
});

describe('lazy layer loading', () => {
    it('fetches only the first page of the selected layer', async () => {
        const { controller, api } = setup();
        await controller.analyze('vgg16', file());
        await controller.loadLayer('conv_1');

        expect(api.fetchFeatureMapPage).toHaveBeenCalledTimes(1);
        expect(api.fetchFeatureMapPage).toHaveBeenCalledWith('a1', 'conv_1', 0, 16, expect.anything());
        expect(api.fetchChannelImage).toHaveBeenCalledTimes(16); // 16 of 40 channels, not all
        const conv1 = controller.getState().layers.conv_1;
        expect(conv1).toMatchObject({ status: 'loaded', total: 40, nextOffset: 16 });
        expect(conv1.urls).toHaveLength(16);
        expect(controller.getState().layers.conv_2.status).toBe('idle'); // untouched layers cost nothing
    });

    it('shows a loading state while a layer is being fetched', async () => {
        const gate = deferred<FeatureMapPage>();
        const { controller } = setup({ fetchFeatureMapPage: vi.fn(() => gate.promise) });
        await controller.analyze('vgg16', file());
        const pending = controller.loadLayer('conv_1');
        expect(controller.getState().layers.conv_1.status).toBe('loading');
        gate.resolve(page('a1', 'conv_1', 40, 0, 16));
        await pending;
        expect(controller.getState().layers.conv_1.status).toBe('loaded');
    });

    it('does not refetch a layer that is already loaded (client-side cache)', async () => {
        const { controller, api } = setup();
        await controller.analyze('vgg16', file());
        await controller.loadLayer('conv_1');
        await controller.loadLayer('conv_2');
        const calls = api.fetchChannelImage.mock.calls.length;

        await controller.loadLayer('conv_1'); // revisit
        await controller.loadLayer('conv_2');

        expect(api.fetchChannelImage.mock.calls.length).toBe(calls);
        expect(api.fetchFeatureMapPage).toHaveBeenCalledTimes(2);
    });

    it('does not start a second request while the same layer is loading', async () => {
        const gate = deferred<FeatureMapPage>();
        const { controller, api } = setup({ fetchFeatureMapPage: vi.fn(() => gate.promise) });
        await controller.analyze('vgg16', file());
        const first = controller.loadLayer('conv_1');
        const second = controller.loadLayer('conv_1');
        gate.resolve(page('a1', 'conv_1', 40, 0, 16));
        await Promise.all([first, second]);
        expect(api.fetchFeatureMapPage).toHaveBeenCalledTimes(1);
    });

    it('fetches further channels only on request', async () => {
        const { controller, api } = setup();
        await controller.analyze('vgg16', file());
        await controller.loadLayer('conv_1');
        await controller.loadMore('conv_1');

        expect(api.fetchFeatureMapPage).toHaveBeenLastCalledWith('a1', 'conv_1', 16, 16, expect.anything());
        expect(controller.getState().layers.conv_1.urls).toHaveLength(32);

        await controller.loadMore('conv_1');
        expect(controller.getState().layers.conv_1).toMatchObject({ nextOffset: null });
        expect(controller.getState().layers.conv_1.urls).toHaveLength(40);

        const calls = api.fetchFeatureMapPage.mock.calls.length;
        await controller.loadMore('conv_1'); // nothing left
        expect(api.fetchFeatureMapPage.mock.calls.length).toBe(calls);
    });

    it('ignores unknown layers', async () => {
        const { controller, api } = setup();
        await controller.analyze('vgg16', file());
        await controller.loadLayer('nope');
        expect(api.fetchFeatureMapPage).not.toHaveBeenCalled();
    });

    it('loadLayer before any analysis does nothing', async () => {
        const { controller, api } = setup();
        await controller.loadLayer('conv_1');
        expect(api.fetchFeatureMapPage).not.toHaveBeenCalled();
    });
});

describe('errors and retry', () => {
    it('keeps the layer in an error state, frees partial images, and allows a retry', async () => {
        let failImages = true;
        const { controller, live } = setup({
            fetchChannelImage: vi.fn(async () => {
                if (failImages) throw new ApiError('Channel not found in this layer.', 404);
                return new Blob(['png']);
            }),
        });
        await controller.analyze('vgg16', file());
        await controller.loadLayer('conv_2');

        let conv2 = controller.getState().layers.conv_2;
        expect(conv2.status).toBe('error');
        expect(conv2.error).toMatch(/expired/i);
        expect(conv2.urls).toHaveLength(0);
        expect(live.size).toBe(0);

        failImages = false;
        await controller.loadLayer('conv_2'); // retry
        conv2 = controller.getState().layers.conv_2;
        expect(conv2).toMatchObject({ status: 'loaded', error: null });
        expect(conv2.urls).toHaveLength(8);
    });

    it('does not create object URLs when any image of the page fails', async () => {
        const { controller, deps } = setup({
            fetchChannelImage: vi.fn(async (url: string) => {
                if (url.includes('/channels/3/')) throw new ApiError('boom', 500);
                return new Blob(['png']);
            }),
        });
        await controller.analyze('vgg16', file());
        await controller.loadLayer('conv_2');
        expect(deps.createObjectUrl).not.toHaveBeenCalled();
        expect(controller.getState().layers.conv_2).toMatchObject({ status: 'error', error: 'boom' });
    });
});

describe('invalidation on a new analysis', () => {
    it('revokes every cached object URL and clears the state', async () => {
        const { controller, live } = setup();
        await controller.analyze('vgg16', file());
        await controller.loadLayer('conv_1');
        await controller.loadLayer('conv_2');
        expect(live.size).toBe(16 + 8);

        await controller.analyze('vgg16', file());

        expect(live.size).toBe(0);
        const state = controller.getState();
        expect(state.analysis?.analysis_id).toBe('a2');
        expect(Object.values(state.layers).every((l) => l.urls.length === 0 && l.status === 'idle')).toBe(true);
    });

    it('asks the server to release the previous analysis (best effort)', async () => {
        const { controller, api } = setup();
        await controller.analyze('vgg16', file());
        await controller.analyze('vgg16', file());
        expect(api.deleteAnalysis).toHaveBeenCalledWith('a1');
    });

    it('does not fail when releasing the previous analysis fails', async () => {
        const { controller } = setup({ deleteAnalysis: vi.fn(async () => { throw new Error('offline'); }) });
        await controller.analyze('vgg16', file());
        await controller.analyze('vgg16', file());
        expect(controller.getState().status).toBe('ready');
    });

    it('aborts in-flight requests of the old analysis', async () => {
        let signal: AbortSignal | undefined;
        const gate = deferred<FeatureMapPage>();
        const { controller } = setup({
            fetchFeatureMapPage: vi.fn((_id, _layer, _offset, _limit, options) => {
                signal = options?.signal;
                return gate.promise;
            }),
        });
        await controller.analyze('vgg16', file());
        void controller.loadLayer('conv_1');
        expect(signal?.aborted).toBe(false);

        await controller.analyze('vgg16', file());
        expect(signal?.aborted).toBe(true);
        gate.resolve(page('a1', 'conv_1', 40, 0, 16));
    });

    it('discards a late layer response that belongs to the previous analysis', async () => {
        const gate = deferred<FeatureMapPage>();
        let first = true;
        const { controller, live, deps } = setup({
            fetchFeatureMapPage: vi.fn((id, layerId, offset, limit) => {
                if (first) { first = false; return gate.promise; }
                return Promise.resolve(page(id, layerId, 40, offset, limit));
            }),
        });
        await controller.analyze('vgg16', file());
        const stale = controller.loadLayer('conv_1');
        await controller.analyze('vgg16', file()); // user uploads another image meanwhile
        gate.resolve(page('a1', 'conv_1', 40, 0, 16));
        await stale;

        expect(controller.getState().analysis?.analysis_id).toBe('a2');
        expect(controller.getState().layers.conv_1.urls).toHaveLength(0);
        expect(deps.createObjectUrl).not.toHaveBeenCalled();
        expect(live.size).toBe(0);
    });

    it('ignores the result of an upload that was superseded', async () => {
        const slow = deferred<AnalysisSummary>();
        let calls = 0;
        const { controller } = setup({
            createAnalysis: vi.fn(() => (++calls === 1 ? slow.promise : Promise.resolve(summary('fast')))),
        });
        const first = controller.analyze('vgg16', file());
        await controller.analyze('vgg16', file());
        slow.resolve(summary('slow'));
        await first;
        expect(controller.getState().analysis?.analysis_id).toBe('fast');
    });

    it('reset() clears everything and releases server memory', async () => {
        const { controller, api, live } = setup();
        await controller.analyze('vgg16', file());
        await controller.loadLayer('conv_1');
        controller.reset();
        expect(controller.getState()).toMatchObject({ status: 'idle', analysis: null, layers: {} });
        expect(live.size).toBe(0);
        expect(api.deleteAnalysis).toHaveBeenCalledWith('a1');
    });

    it('dispose() frees object URLs without calling the server', async () => {
        const { controller, api, live } = setup();
        await controller.analyze('vgg16', file());
        await controller.loadLayer('conv_1');
        controller.dispose();
        expect(live.size).toBe(0);
        expect(api.deleteAnalysis).not.toHaveBeenCalled();
    });
});

describe('selectLiveFeatureMaps', () => {
    it('exposes only layers with cached images, in the shape the 3D tunnels use', async () => {
        const { controller } = setup();
        await controller.analyze('vgg16', file());
        expect(selectLiveFeatureMaps(controller.getState())).toEqual({});

        await controller.loadLayer('conv_2');
        const maps = selectLiveFeatureMaps(controller.getState());
        expect(Object.keys(maps)).toEqual(['conv_2']);
        expect(maps.conv_2.total).toBe(8);
        expect(maps.conv_2.maps).toHaveLength(8);
        expect(maps.conv_2.maps[0]).toMatch(/^blob:/);
    });
});
