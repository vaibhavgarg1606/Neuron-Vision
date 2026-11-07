import { postForm, postModelAction } from './client';
import type { ClassProbability } from '@/types/model-api';

export interface MnistPredictResponse {
    top_class?: string;
    probabilities?: ClassProbability[];
    /** Layer id ("0".."3") -> feature-map data URLs. */
    feature_maps?: Record<string, string[]>;
}

export interface TrainResponse {
    status?: string;
    loss: number;
    message?: string;
}

export interface GradcamResponse {
    heatmap?: string;
    heatmap_data?: number[][];
    class_idx?: number;
    class_label?: string;
    layer_name?: string;
    layer_index?: number;
    available_layers?: string[];
}

export function predictMnist(pixels: number[]): Promise<MnistPredictResponse> {
    return postModelAction('mnist', 'predict', { pixels });
}

export function trainMnist(): Promise<TrainResponse> {
    return postModelAction('mnist', 'train', {});
}

/** Grad-CAM for an uploaded image (multipart). Omitting `classIdx` explains the top class. */
export function requestGradcam(
    architecture: string,
    image: File,
    layerIndex: number,
    classIdx: number | null,
    options: { signal?: AbortSignal } = {}
): Promise<GradcamResponse> {
    const formData = new FormData();
    formData.append('image', image);
    formData.append('layer_index', String(layerIndex));
    if (classIdx !== null) formData.append('class_idx', String(classIdx));
    return postForm<GradcamResponse>(`/api/models/${architecture}/gradcam/`, formData, options);
}
