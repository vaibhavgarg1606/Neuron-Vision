'use client';

import { useEffect, useMemo, useSyncExternalStore } from 'react';
import { ResourceCache, type Resource } from '@/lib/analysis/resource-cache';

/** One cache per analysis id; it is aborted and dropped when the analysis changes or the component unmounts. */
export function useResourceCache(analysisId: string | null): ResourceCache {
    // eslint-disable-next-line react-hooks/exhaustive-deps
    const cache = useMemo(() => new ResourceCache(), [analysisId]);
    useEffect(() => () => cache.clear(), [cache]);
    return cache;
}

/** Fetches `key` once (when non-null) and returns its current state. Pass a stable `fetcher` per key. */
export function useResource<T>(
    cache: ResourceCache,
    key: string | null,
    fetcher: (signal: AbortSignal) => Promise<T>
): Resource<T> & { retry: () => void } {
    const state = useSyncExternalStore(
        cache.subscribe,
        () => cache.get<T>(key),
        () => cache.get<T>(null)
    );
    useEffect(() => {
        if (key !== null) void cache.load(key, fetcher);
        // `fetcher` is intentionally not a dependency: callers build it per key.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [cache, key]);
    return { ...state, retry: () => key !== null && void cache.load(key, fetcher) };
}
