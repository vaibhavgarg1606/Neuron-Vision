'use client';

import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import * as analysesApi from '@/lib/api/analyses';
import { AnalysisController, selectLiveFeatureMaps } from '@/lib/analysis/analysis-controller';

/** React binding for `AnalysisController`: one controller per mounted component. */
export function useAnalysis(model: string) {
    const [controller] = useState(
        () =>
            new AnalysisController({
                api: analysesApi,
                createObjectUrl: (blob) => URL.createObjectURL(blob),
                revokeObjectUrl: (url) => URL.revokeObjectURL(url),
            })
    );

    useEffect(() => () => controller.dispose(), [controller]);

    const state = useSyncExternalStore(controller.subscribe, controller.getState, controller.getState);
    const liveFeatureMaps = useMemo(() => selectLiveFeatureMaps(state), [state]);

    const analyze = useCallback((input: analysesApi.AnalysisInput) => controller.analyze(model, input), [controller, model]);
    const loadLayer = useCallback((layerId: string) => controller.loadLayer(layerId), [controller]);
    const loadMore = useCallback((layerId: string) => controller.loadMore(layerId), [controller]);
    const reset = useCallback(() => controller.reset(), [controller]);

    return { state, liveFeatureMaps, analyze, loadLayer, loadMore, reset };
}
