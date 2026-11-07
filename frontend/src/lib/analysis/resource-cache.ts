import { describeError } from '@/lib/analysis/analysis-controller';
import { isAbortError } from '@/lib/api/client';

export interface Resource<T> {
    status: 'idle' | 'loading' | 'loaded' | 'error';
    data: T | null;
    error: string | null;
}

const IDLE: Resource<never> = { status: 'idle', data: null, error: null };

/**
 * Keyed cache for read-only requests (insights): each key is fetched once, concurrent callers share the request,
 * errors can be retried, and `clear` aborts everything in flight. One cache is created per analysis.
 */
export class ResourceCache {
    private entries = new Map<string, Resource<unknown>>();
    private aborts = new Map<string, AbortController>();
    private listeners = new Set<() => void>();
    private disposed = false;

    subscribe = (listener: () => void): (() => void) => {
        this.listeners.add(listener);
        return () => {
            this.listeners.delete(listener);
        };
    };

    get<T>(key: string | null): Resource<T> {
        return (key !== null && (this.entries.get(key) as Resource<T> | undefined)) || (IDLE as Resource<T>);
    }

    async load<T>(key: string, fetcher: (signal: AbortSignal) => Promise<T>): Promise<void> {
        const current = this.entries.get(key);
        if (this.disposed || current?.status === 'loading' || current?.status === 'loaded') return;
        const controller = new AbortController();
        this.aborts.set(key, controller);
        this.set(key, { status: 'loading', data: null, error: null });
        try {
            const data = await fetcher(controller.signal);
            if (this.aborts.get(key) !== controller) return;
            this.set(key, { status: 'loaded', data, error: null });
        } catch (error) {
            if (this.aborts.get(key) !== controller || isAbortError(error)) return;
            this.set(key, { status: 'error', data: null, error: describeError(error) });
        } finally {
            if (this.aborts.get(key) === controller) this.aborts.delete(key);
        }
    }

    clear(): void {
        this.disposed = true;
        this.aborts.forEach((controller) => controller.abort());
        this.aborts.clear();
        this.entries.clear();
    }

    private set(key: string, value: Resource<unknown>): void {
        this.entries.set(key, value);
        this.listeners.forEach((listener) => listener());
    }
}
