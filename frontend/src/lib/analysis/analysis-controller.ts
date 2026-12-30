import { ApiError, isAbortError } from '@/lib/api/client';
import type { AnalysisInput, AnalysisLayer, AnalysisSummary, ChannelDescriptor, FeatureMapPage } from '@/lib/api/analyses';
import type { LiveFeatureMaps } from '@/types/model-api';

export const DEFAULT_PAGE_SIZE = 16;

export type LoadStatus = 'idle' | 'loading' | 'loaded' | 'error';

/** Client-side cache entry for one layer: channel images fetched so far, as object URLs. */
export interface LayerLoadState {
    /** Recorded previews for ranked channels outside the demo's first page. */
    previews?: Record<number, string>;
    status: LoadStatus;
    error: string | null;
    /** Channel count reported by the server. */
    total: number;
    /** Object URLs of channels 0..urls.length-1 (always a contiguous prefix: pages are committed atomically). */
    urls: string[];
    /** min/max/mean of each loaded channel, aligned with `urls`. */
    stats: ChannelDescriptor['stats'][];
    /** Offset of the next page to request, or null when every channel is loaded. */
    nextOffset: number | null;
}

export interface AnalysisState {
    status: 'idle' | 'analyzing' | 'ready' | 'error';
    error: string | null;
    analysis: AnalysisSummary | null;
    layers: Record<string, LayerLoadState>;
}

/** The backend calls the controller depends on (injectable for tests). */
export interface AnalysisApi {
    createAnalysis(model: string, input: AnalysisInput, options?: { signal?: AbortSignal }): Promise<AnalysisSummary>;
    fetchFeatureMapPage(
        analysisId: string,
        layerId: string,
        offset: number,
        limit: number,
        options?: { signal?: AbortSignal }
    ): Promise<FeatureMapPage>;
    fetchChannelImage(imageUrl: string, options?: { signal?: AbortSignal }): Promise<Blob>;
    deleteAnalysis(analysisId: string): Promise<void>;
}

export interface AnalysisControllerDeps {
    api: AnalysisApi;
    createObjectUrl: (blob: Blob) => string;
    revokeObjectUrl: (url: string) => void;
    pageSize?: number;
}

type Listener = () => void;

const EMPTY_STATE: AnalysisState = { status: 'idle', error: null, analysis: null, layers: {} };

export function describeError(error: unknown): string {
    if (error instanceof ApiError) {
        if (error.status === 404) return 'This analysis has expired. Upload the image and press Predict again.';
        return error.message;
    }
    if (error instanceof TypeError) return 'Could not reach the server.';
    return error instanceof Error ? error.message : 'Unexpected error';
}

/**
 * Owns the lifecycle of one analysis on the client.
 *
 * - `analyze` uploads the file; the server returns the prediction and layer metadata only.
 * - `loadLayer` fetches a layer's first page of channel images on demand and caches them; revisiting a loaded
 *   (or loading) layer issues no request. `loadMore` fetches the next page.
 * - Starting a new analysis (or `reset`) aborts in-flight requests, revokes every cached object URL and
 *   asks the server to release the previous analysis. Late responses from an old analysis are discarded.
 */
export class AnalysisController {
    private state: AnalysisState = EMPTY_STATE;
    private listeners = new Set<Listener>();
    private epoch = 0;
    private abort: AbortController | null = null;
    private readonly pageSize: number;

    constructor(private readonly deps: AnalysisControllerDeps) {
        this.pageSize = deps.pageSize ?? DEFAULT_PAGE_SIZE;
    }

    // Arrow properties so they can be handed to useSyncExternalStore directly.
    subscribe = (listener: Listener): (() => void) => {
        this.listeners.add(listener);
        return () => {
            this.listeners.delete(listener);
        };
    };

    getState = (): AnalysisState => this.state;

    async analyze(model: string, input: AnalysisInput): Promise<void> {
        const previousId = this.state.analysis?.analysis_id;
        const { epoch, signal } = this.invalidate();
        this.setState({ status: 'analyzing', error: null, analysis: null, layers: {} });
        if (previousId) {
            this.deps.api.deleteAnalysis(previousId).catch(() => undefined); // best effort: the TTL releases it anyway
        }

        try {
            const analysis = await this.deps.api.createAnalysis(model, input, { signal });
            if (epoch !== this.epoch) return;
            const layers: Record<string, LayerLoadState> = {};
            for (const layer of analysis.layers) {
                layers[layer.layer_id] = { status: 'idle', error: null, total: layer.channels, urls: [], stats: [], nextOffset: 0 };
            }
            this.setState({ status: 'ready', error: null, analysis, layers });
        } catch (error) {
            if (epoch !== this.epoch || isAbortError(error)) return;
            this.setState({ status: 'error', error: describeError(error), analysis: null, layers: {} });
        }
    }

    /** Loads the first page of a layer unless it is already loaded or loading. */
    async loadLayer(layerId: string): Promise<void> {
        const layer = this.state.layers[layerId];
        if (!layer || layer.status === 'loading' || layer.status === 'loaded') return;
        await this.loadPage(layerId, layer.urls.length);
    }

    /** Loads the next page of an already-loaded layer. */
    async loadMore(layerId: string): Promise<void> {
        const layer = this.state.layers[layerId];
        if (!layer || layer.status === 'loading' || layer.nextOffset === null) return;
        await this.loadPage(layerId, layer.nextOffset);
    }

    reset(): void {
        const previousId = this.state.analysis?.analysis_id;
        this.invalidate();
        this.setState(EMPTY_STATE);
        if (previousId) this.deps.api.deleteAnalysis(previousId).catch(() => undefined);
    }

    /** Stops all work and frees cached images without notifying the server. Safe to call repeatedly. */
    dispose(): void {
        this.invalidate();
        this.state = EMPTY_STATE;
    }

    // -- internals ---------------------------------------------------------------------------------------

    private async loadPage(layerId: string, offset: number): Promise<void> {
        const analysisId = this.state.analysis?.analysis_id;
        const epoch = this.epoch;
        const signal = this.abort?.signal;
        if (!analysisId) return;

        this.patchLayer(layerId, { status: 'loading', error: null });

        // Aborts sibling image requests of this page as soon as one fails.
        const page = new AbortController();
        const onParentAbort = () => page.abort();
        signal?.addEventListener('abort', onParentAbort);
        const blobUrls: string[] = [];

        try {
            const descriptors = await this.deps.api.fetchFeatureMapPage(analysisId, layerId, offset, this.pageSize, { signal: page.signal });
            const blobs = await Promise.all(
                descriptors.feature_maps.map((item: ChannelDescriptor) =>
                    this.deps.api.fetchChannelImage(item.image_url, { signal: page.signal })
                )
            );
            if (epoch !== this.epoch) return; // a newer analysis took over: drop this page
            for (const blob of blobs) blobUrls.push(this.deps.createObjectUrl(blob));

            const current = this.state.layers[layerId];
            this.patchLayer(layerId, {
                status: 'loaded',
                error: null,
                total: descriptors.channels,
                previews: descriptors.previews,
                urls: [...current.urls, ...blobUrls],
                stats: [...current.stats, ...descriptors.feature_maps.map((item: ChannelDescriptor) => item.stats)],
                nextOffset: descriptors.next_offset,
            });
        } catch (error) {
            page.abort();
            blobUrls.forEach((url) => this.deps.revokeObjectUrl(url));
            if (epoch !== this.epoch || isAbortError(error)) return;
            this.patchLayer(layerId, { status: 'error', error: describeError(error) });
        } finally {
            signal?.removeEventListener('abort', onParentAbort);
        }
    }

    /** Aborts in-flight requests, frees cached object URLs and starts a new epoch. */
    private invalidate(): { epoch: number; signal: AbortSignal } {
        this.abort?.abort();
        for (const layer of Object.values(this.state.layers)) {
            layer.urls.forEach((url) => this.deps.revokeObjectUrl(url));
        }
        this.epoch += 1;
        this.abort = new AbortController();
        return { epoch: this.epoch, signal: this.abort.signal };
    }

    private patchLayer(layerId: string, patch: Partial<LayerLoadState>): void {
        const current = this.state.layers[layerId];
        if (!current) return;
        this.setState({ ...this.state, layers: { ...this.state.layers, [layerId]: { ...current, ...patch } } });
    }

    private setState(next: AnalysisState): void {
        this.state = next;
        this.listeners.forEach((listener) => listener());
    }
}

/** Cached channel images in the shape the 3D tunnels consume (only layers with at least one image). */
export function selectLiveFeatureMaps(state: AnalysisState): LiveFeatureMaps {
    const result: LiveFeatureMaps = {};
    for (const [layerId, layer] of Object.entries(state.layers)) {
        if (layer.urls.length > 0) result[layerId] = { maps: layer.urls, total: layer.total };
    }
    return result;
}

export function findLayer(state: AnalysisState, index: number | null): AnalysisLayer | undefined {
    return index === null ? undefined : state.analysis?.layers[index];
}
