import { getJson } from './client';
import { demoFolder, demoJson } from './demo';

interface RequestOptions {
    signal?: AbortSignal;
}

export interface Explanation {
    summary: string;
    details: string[];
}

export interface ChannelStat {
    channel: number;
    mean: number;
    std: number;
    min: number;
    max: number;
    zero_fraction: number;
    near_zero_fraction: number;
    active: boolean;
}

export interface Thresholds {
    near_zero_rel: number;
    active_rel_max: number;
    active_min_fraction: number;
}

export interface LayerInsights {
    analysis_id: string;
    layer_id: string;
    name: string;
    kind: string;
    shape: number[];
    stats: {
        layer_abs_max: number;
        channel_count: number;
        active_count: number;
        active_fraction: number;
        thresholds: Thresholds;
        channels: ChannelStat[];
        ranking: { by_mean: number[]; by_max: number[] };
    };
    explanation: Explanation;
}

export interface ProgressionRow {
    layer_id: string;
    name: string;
    kind: string;
    shape: number[];
    channel_count: number;
    active_count: number;
    active_fraction: number;
    mean: number;
    zero_fraction: number;
    near_zero_fraction: number;
    layer_abs_max: number;
}

export interface InsightsOverview {
    analysis_id: string;
    model: string;
    supported: string[];
    thresholds: Thresholds;
    progression: { rows: ProgressionRow[]; explanation: Explanation } | null;
}

export interface HeatmapInsight {
    analysis_id: string;
    class_idx: number;
    class_label: string;
    rows: number;
    cols: number;
    /** Row-major values; occlusion: probability drop (can be negative), Grad-CAM: 0..1. */
    grid: number[][];
    explanation: Explanation;
}

export interface OcclusionInsight extends HeatmapInsight {
    baseline_probability: number;
    peak_drop: number;
    patch: number;
    stride: number;
}

export interface GradcamInsight extends HeatmapInsight {
    layer_id: string;
    layer_name: string;
}

const base = (analysisId: string) => `/api/v1/analyses/${encodeURIComponent(analysisId)}`;

export function fetchInsightsOverview(analysisId: string, options: RequestOptions = {}): Promise<InsightsOverview> {
    const folder = demoFolder(analysisId);
    if (folder) return demoJson(`${folder}/overview.json`, options.signal);
    return getJson(`${base(analysisId)}/insights/`, options);
}

export function fetchLayerInsights(analysisId: string, layerId: string, options: RequestOptions = {}): Promise<LayerInsights> {
    const folder = demoFolder(analysisId);
    if (folder) return demoJson(`${folder}/${encodeURIComponent(layerId)}-insights.json`, options.signal);
    return getJson(`${base(analysisId)}/layers/${encodeURIComponent(layerId)}/insights/`, options);
}

export function fetchOcclusion(analysisId: string, classIdx: number | null, options: RequestOptions = {}): Promise<OcclusionInsight> {
    const query = classIdx === null ? '' : `?class_idx=${classIdx}`;
    return getJson(`${base(analysisId)}/insights/occlusion/${query}`, options);
}

export function fetchGradcamInsight(
    analysisId: string,
    layerId: string | null,
    classIdx: number | null,
    options: RequestOptions = {}
): Promise<GradcamInsight> {
    const folder = demoFolder(analysisId);
    if (folder && layerId && classIdx !== null) {
        return demoJson(`${folder}/${encodeURIComponent(layerId)}-${classIdx}.json`, options.signal);
    }
    const query = new URLSearchParams();
    if (layerId) query.set('layer_id', layerId);
    if (classIdx !== null) query.set('class_idx', String(classIdx));
    const suffix = query.size ? `?${query}` : '';
    return getJson(`${base(analysisId)}/insights/gradcam/${suffix}`, options);
}
