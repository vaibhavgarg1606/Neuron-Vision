'use client';

import { useCallback, useEffect, useState } from 'react';
import { fetchArchitecture, type Architecture } from '@/lib/api/analyses';
import { describeError } from '@/lib/analysis/analysis-controller';

const loaded = new Map<string, Architecture>();

export interface ArchitectureState {
    architecture: Architecture | null;
    loading: boolean;
    error: string | null;
    retry: () => void;
}

/** The model's real layer sequence from the backend (no weights needed). Cached per model for the session. */
export function useArchitecture(model: string): ArchitectureState {
    const [state, setState] = useState<{ model: string; architecture: Architecture | null; error: string | null }>({
        model, architecture: loaded.get(model) ?? null, error: null,
    });
    const [attempt, setAttempt] = useState(0);

    useEffect(() => {
        if (loaded.has(model)) return;
        const controller = new AbortController();
        fetchArchitecture(model, { signal: controller.signal })
            .then((architecture) => {
                loaded.set(model, architecture);
                setState({ model, architecture, error: null });
            })
            .catch((error) => {
                if (!controller.signal.aborted) setState({ model, architecture: null, error: describeError(error) });
            });
        return () => controller.abort();
    }, [model, attempt]);

    const cached = loaded.get(model);
    const current = cached
        ? { model, architecture: cached, error: null }
        : state.model === model ? state : { model, architecture: null, error: null };
    const retry = useCallback(() => {
        setState({ model, architecture: null, error: null });
        setAttempt((n) => n + 1);
    }, [model]);
    return { architecture: current.architecture, loading: !current.architecture && !current.error, error: current.error, retry };
}
