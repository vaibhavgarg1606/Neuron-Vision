import { API_BASE_URL, ApiError, deleteRequest, getBlob, getJson, postForm, postJson } from './client';
import { demoFolder, demoJson, liteMode, type Sample } from './demo';
import type { ClassProbability } from '@/types/model-api';

export interface LayerStats {
    mean: number;
    std: number;
    min: number;
    max: number;
    /** Fraction of exactly-zero activations. */
    sparsity: number;
}

export interface AnalysisLayer {
    layer_id: string;
    index: number;
    name: string;
    kind: string;
    /** Tensor shape without the batch dimension: [C, H, W] for conv layers, [N] for FC layers. */
    shape: number[];
    channels: number;
    gradcam_eligible: boolean;
    stats: LayerStats;
}

export interface PredictedClass extends ClassProbability {
    /** Class index in the model's output; present on analysis predictions. */
    class_idx: number;
}

export interface AnalysisPrediction {
    top_class: string;
    confidence: number;
    probabilities: PredictedClass[];
}

export interface AnalysisSummary {
    analysis_id: string;
    model: string;
    created_at: string;
    expires_in_seconds: number;
    prediction: AnalysisPrediction;
    layers: AnalysisLayer[];
    /** Insight ids the model supports (activations, progression, occlusion, gradcam). */
    insights: string[];
}

export interface ArchitectureNode {
    name: string;
    module_path: string;
    type: string;
    output_shape: number[];
    channels: number | null;
    params: number;
    details: Record<string, unknown>;
    activation: string | null;
    /** Set when the analysis captures this layer's activations. */
    layer_id: string | null;
    inspectable: boolean;
}

export interface ArchitectureGroup {
    name: string;
    nodes: ArchitectureNode[];
}

export interface Architecture {
    model: string;
    input_shape: number[];
    groups: ArchitectureGroup[];
    analysis_input: 'image' | 'pixels';
    insights: string[];
}

export interface ChannelDescriptor {
    channel: number;
    stats: { min: number; max: number; mean: number };
    /** Server-relative path of the binary PNG for this channel. */
    image_url: string;
}

export interface FeatureMapPage {
    previews?: Record<number, string>;
    analysis_id: string;
    layer_id: string;
    channels: number;
    offset: number;
    limit: number;
    next_offset: number | null;
    feature_maps: ChannelDescriptor[];
}

interface RequestOptions {
    signal?: AbortSignal;
}

const ANALYSES_PATH = '/api/v1/analyses/';

/**
 * Image models: multipart/form-data with the file in the `image` part and the model name in `model`.
 * Pixel models (MNIST): JSON `{model, pixels}`, the numeric input the model consumes.
 */
export type AnalysisInput = File | number[] | Sample;

export function createAnalysis(model: string, input: AnalysisInput, options: RequestOptions = {}): Promise<AnalysisSummary> {
    if (typeof input === 'string') {
        const folder = demoFolder(`demo-${input}`);
        if (!folder || model !== 'vgg16') return Promise.reject(new Error('Unknown example.'));
        return demoJson(`${folder}/summary.json`, options.signal);
    }
    if (liteMode && model !== 'mnist') return Promise.reject(new Error('Only MNIST supports live inference in this deployment.'));
    if (Array.isArray(input)) {
        return postJson<AnalysisSummary>(ANALYSES_PATH, { model, pixels: input }, options);
    }
    const formData = new FormData();
    formData.append('model', model);
    formData.append('image', input);
    return postForm<AnalysisSummary>(ANALYSES_PATH, formData, options);
}

/** Layer sequence derived from the real model; available before any analysis. */
export function fetchArchitecture(model: string, options: RequestOptions = {}): Promise<Architecture> {
    if (liteMode && model === 'vgg16') return demoJson('/vgg-demo/architecture.json', options.signal);
    const path = `/api/v1/models/${encodeURIComponent(model)}/architecture/`;

    return getJson<Architecture>(path, options);
}

export function fetchFeatureMapPage(
    analysisId: string,
    layerId: string,
    offset: number,
    limit: number,
    options: RequestOptions = {}
): Promise<FeatureMapPage> {
    const folder = demoFolder(analysisId);
    if (folder) return demoJson(`${folder}/${encodeURIComponent(layerId)}-maps.json`, options.signal);
    const query = new URLSearchParams({ offset: String(offset), limit: String(limit) });
    return getJson<FeatureMapPage>(
        `${ANALYSES_PATH}${encodeURIComponent(analysisId)}/layers/${encodeURIComponent(layerId)}/feature-maps/?${query}`,
        options
    );
}

/** Fetches one channel as a PNG Blob from the `image_url` the server returned in a feature-map page. */
export function fetchChannelImage(imageUrl: string, options: RequestOptions = {}): Promise<Blob> {
    if (liteMode && imageUrl.startsWith('data:image/png;base64,')) {
        return fetch(imageUrl, { signal: options.signal }).then(response => response.blob());
    }
    // Credentials are sent with this request, so only ever follow server-relative analysis URLs.
    if (!imageUrl.startsWith(ANALYSES_PATH)) {
        return Promise.reject(new ApiError('Unexpected image URL', 400));
    }
    return getBlob(imageUrl, options);
}

/** Server URL of one channel's PNG (usable directly as an <img> source: the owner cookie travels with it). */
export function channelImageUrl(analysisId: string, layerId: string, channel: number): string {
    return `${ANALYSES_PATH}${encodeURIComponent(analysisId)}/layers/${encodeURIComponent(layerId)}/channels/${channel}/image/`;
}

export function deleteAnalysis(analysisId: string, options: RequestOptions = {}): Promise<void> {
    if (demoFolder(analysisId)) return Promise.resolve();
    return deleteRequest(`${ANALYSES_PATH}${encodeURIComponent(analysisId)}/`, options);
}

export { API_BASE_URL };
