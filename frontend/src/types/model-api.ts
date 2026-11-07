/** Types shared by pages and visualization components for the model API responses. */

/** Feature maps of one layer: base64 PNG data URLs plus the layer's total channel count. */
export interface LayerFeatureMaps {
    maps: string[];
    total: number;
}

/** Layer id -> feature maps, in the shape the 3D layer tunnels consume. */
export type LiveFeatureMaps = Record<string, LayerFeatureMaps>;

export interface ClassProbability {
    label: string;
    score: number;
}

export interface PredictionResult {
    top_class: string;
    probabilities: ClassProbability[];
}
