import { cn } from '@/lib/utils';
import type { AnalysisLayer } from '@/lib/api/analyses';
import type { LayerLoadState } from '@/lib/analysis/analysis-controller';

interface LayerFeaturesPanelProps {
    layer: AnalysisLayer;
    state: LayerLoadState | undefined;
    selectedChannel: number | null;
    /** Image for the large preview (a cached blob URL, or the channel's server URL when it is not loaded yet). */
    previewSrc?: string;
    onSelectChannel: (channel: number) => void;
    onRetry: () => void;
    onLoadMore: () => void;
}

const PAGE = 16;

function formatStat(value: number): string {
    return Number.isFinite(value) ? value.toFixed(3) : '-';
}

/** Layer details, activation statistics and lazily loaded feature maps for the selected layer. */
export default function LayerFeaturesPanel({
    layer, state, selectedChannel, previewSrc, onSelectChannel, onRetry, onLoadMore,
}: LayerFeaturesPanelProps) {
    const loaded = state?.urls.length ?? 0;
    const status = state?.status ?? 'idle';
    const pixelated = layer.shape.length === 3 && layer.shape[2] <= 32; // tiny maps (e.g. MNIST 7x7) stay crisp
    const pending = status === 'loading' || (status === 'idle' && loaded === 0) ? Math.min(PAGE, layer.channels - loaded) : 0;
    const channelStat = selectedChannel !== null ? state?.stats[selectedChannel] : undefined;

    return (
        <div className="flex flex-col gap-5" data-testid="layer-features">
            <div>
                <div className="flex items-center justify-between">
                    <h3 className="text-lg font-semibold text-white">{layer.name}</h3>
                    <span className="text-xs font-mono text-gray-500">{layer.kind}</span>
                </div>
                <p className="mt-1 text-xs text-gray-400">
                    {layer.channels} {layer.channels === 1 ? 'channel' : 'channels'}, output shape {layer.shape.join(' x ')}.
                </p>
            </div>

            {selectedChannel !== null && previewSrc && (
                <div className="flex flex-col gap-4 rounded-2xl border border-cyan-400/20 bg-cyan-400/[0.04] p-3 sm:flex-row" data-testid="channel-preview">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                        src={previewSrc}
                        alt={`Channel ${selectedChannel} of ${layer.name}`}
                        className={cn('h-32 w-32 shrink-0 rounded-lg bg-black object-contain', pixelated && '[image-rendering:pixelated]')}
                    />
                    <dl className="min-w-0 flex-1 space-y-1 text-xs">
                        <dt className="text-[10px] uppercase tracking-wider text-gray-500">Channel</dt>
                        <dd className="text-base font-semibold text-white">#{selectedChannel}</dd>
                        {channelStat && (
                            <>
                                <dd className="font-mono text-gray-300">min {formatStat(channelStat.min)} · max {formatStat(channelStat.max)}</dd>
                                <dd className="font-mono text-gray-300">mean {formatStat(channelStat.mean)}</dd>
                            </>
                        )}
                        <dd className="text-[11px] leading-snug text-gray-500">
                            Brightness is scaled per channel (dark = lowest value, bright = highest).
                        </dd>
                    </dl>
                </div>
            )}

            <div>
                <div className="mb-3 flex items-center justify-between">
                    <h4 className="text-xs font-medium uppercase tracking-wider text-gray-500">Feature maps</h4>
                    <span className="rounded bg-white/10 px-1.5 py-0.5 text-[10px] text-gray-400">
                        Showing {loaded} of {layer.channels}
                    </span>
                </div>

                {status === 'error' && (
                    <div className="mb-3 rounded-xl border border-red-400/20 bg-red-400/5 p-3 text-center text-red-300" role="alert">
                        <p className="text-xs">{state?.error ?? 'Could not load feature maps'}</p>
                        <button
                            onClick={onRetry}
                            className="mt-2 rounded-lg bg-white/10 px-3 py-1.5 text-xs text-white transition-colors hover:bg-white/20"
                        >
                            Retry
                        </button>
                    </div>
                )}

                <div className="grid grid-cols-4 gap-2 sm:grid-cols-6 lg:grid-cols-8" role={pending > 0 ? 'status' : undefined} aria-busy={pending > 0}>
                    {state?.urls.map((url, i) => (
                        <button
                            key={i}
                            type="button"
                            onClick={() => onSelectChannel(i)}
                            aria-pressed={selectedChannel === i}
                            aria-label={`Channel ${i}`}
                            className={cn(
                                'group relative aspect-square overflow-hidden rounded border bg-white/5 transition-all duration-150 hover:scale-[1.04] hover:border-cyan-400/60',
                                selectedChannel === i ? 'border-cyan-400 ring-1 ring-cyan-400/60' : 'border-white/5'
                            )}
                        >
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img src={url} alt={`Feature map ${i}`} className={cn('h-full w-full object-cover', pixelated && '[image-rendering:pixelated]')} />
                            <span className="absolute bottom-0.5 right-1 font-mono text-[9px] text-white/70 opacity-0 transition-opacity group-hover:opacity-100">#{i}</span>
                        </button>
                    ))}
                    {Array.from({ length: pending }).map((_, i) => (
                        <div key={`skeleton-${i}`} data-testid="skeleton" className="aspect-square animate-pulse rounded bg-white/[0.07]" />
                    ))}
                </div>
                {pending > 0 && <p className="mt-2 text-center text-xs text-gray-500">Loading feature maps...</p>}

                {status === 'loaded' && state?.nextOffset != null && (
                    <button
                        onClick={onLoadMore}
                        className="mt-3 w-full rounded-lg bg-white/5 py-2 text-xs text-gray-300 transition-colors hover:bg-white/10"
                    >
                        Load more
                    </button>
                )}
            </div>

            <div className="space-y-2 rounded-xl border border-white/5 bg-white/5 p-4">
                <div className="flex items-center justify-between">
                    <span className="text-xs text-gray-400">Activation Mean</span>
                    <span className="font-mono text-xs text-white">{formatStat(layer.stats.mean)}</span>
                </div>
                <div className="flex items-center justify-between">
                    <span className="text-xs text-gray-400">Std / Max</span>
                    <span className="font-mono text-xs text-white">
                        {formatStat(layer.stats.std)} / {formatStat(layer.stats.max)}
                    </span>
                </div>
                <div className="flex items-center justify-between">
                    <span className="text-xs text-gray-400">Sparsity (zeros)</span>
                    <span className="font-mono text-xs text-white">{(layer.stats.sparsity * 100).toFixed(1)}%</span>
                </div>
            </div>
        </div>
    );
}
