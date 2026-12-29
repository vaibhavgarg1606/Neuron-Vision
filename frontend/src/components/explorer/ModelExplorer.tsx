'use client';

import dynamic from 'next/dynamic';
import { useEffect, useMemo, useReducer, useState, type ReactNode } from 'react';
import { WebGLGuard } from '@/components/ui/webgl-guard';
import Link from 'next/link';
import { ArrowLeft } from 'lucide-react';
import { cn } from '@/lib/utils';
import { channelImageUrl, type AnalysisInput } from '@/lib/api/analyses';
import { demoFolder, liteMode } from '@/lib/api/demo';
import { explorerReducer, initialExplorerState, type InspectorTab, type ViewMode } from '@/lib/explorer/explorer-state';
import { useAnalysis } from '@/hooks/useAnalysis';
import { useArchitecture } from '@/hooks/useArchitecture';
import { useResourceCache } from '@/hooks/useResource';
import Panel from '@/components/common/Panel';
import ArchitectureView2D, { formatShape } from './ArchitectureView2D';
import InsightsPanel from './InsightsPanel';
import LayerFeaturesPanel from './LayerFeaturesPanel';
import PredictionSummary from './PredictionSummary';
import type { HeatmapBase } from './HeatmapCanvas';

const ArchitectureView3D = dynamic(() => import('./ArchitectureView3D'), {
    ssr: false,
    loading: () => <div className="h-full animate-pulse rounded-2xl bg-white/[0.04]" />,
});

export interface ExplorerInputContext {
    analyze: (input: AnalysisInput) => void;
    busy: boolean;
}

interface ModelExplorerProps {
    model: string;
    title: string;
    description: string;
    renderInput: (ctx: ExplorerInputContext) => ReactNode;
}

function SegmentedToggle<T extends string>({
    value, options, onChange, label,
}: { value: T; options: { id: T; label: string }[]; onChange: (v: T) => void; label: string }) {
    return (
        <div role="tablist" aria-label={label} className="inline-flex overflow-hidden rounded-full border border-white/10 bg-black/30 text-xs">
            {options.map((o) => (
                <button
                    key={o.id}
                    role="tab"
                    aria-selected={value === o.id}
                    onClick={() => onChange(o.id)}
                    className={cn('px-4 py-1.5 transition-colors', value === o.id ? 'bg-cyan-400/15 text-cyan-200' : 'text-white/50 hover:text-white')}
                >
                    {o.label}
                </button>
            ))}
        </div>
    );
}

/** Shared page for exploring one model: input, prediction, architecture (2D/3D), feature maps and insights. */
export default function ModelExplorer({ model, title, description, renderInput }: ModelExplorerProps) {
    const { state: analysisState, analyze, loadLayer, loadMore } = useAnalysis(model);
    const { architecture, loading: archLoading, error: archError, retry: retryArch } = useArchitecture(model);
    const [explorer, dispatch] = useReducer(explorerReducer, initialExplorerState);
    const analysis = analysisState.analysis;
    const cache = useResourceCache(analysis?.analysis_id ?? null);

    // What the heat maps are drawn over: the input of the analysis that is currently shown.
    const [lastInput, setLastInput] = useState<AnalysisInput | null>(null);
    const [heatmapBase, setHeatmapBase] = useState<HeatmapBase | null>(null);
    useEffect(() => {
        const input = lastInput;
        // An object URL needs an effect for its lifecycle (revoked in the cleanup), so state is set here on purpose.
        /* eslint-disable react-hooks/set-state-in-effect */
        if (!analysis || !input) return setHeatmapBase(null);
        if (typeof input === 'string') return setHeatmapBase({ kind: 'image', src: `/vgg-demo/${input}/input.png` });
        if (Array.isArray(input)) return setHeatmapBase({ kind: 'pixels', pixels: input });
        const url = URL.createObjectURL(input);
        setHeatmapBase({ kind: 'image', src: url });
        /* eslint-enable react-hooks/set-state-in-effect */
        return () => URL.revokeObjectURL(url);
    }, [analysis, lastInput]);

    // New analysis -> first layer. Selected layer -> its feature maps (cached after the first load).
    const analysisId = analysis?.analysis_id;
    const firstLayerId = analysis?.layers[0]?.layer_id ?? null;
    useEffect(() => {
        if (analysisId) dispatch({ type: 'analysisReady', firstLayerId });
        else dispatch({ type: 'analysisCleared' });
    }, [analysisId, firstLayerId]);
    useEffect(() => {
        if (analysisId && explorer.layerId) void loadLayer(explorer.layerId);
    }, [analysisId, explorer.layerId, loadLayer]);

    const selectLayer = (layerId: string) => dispatch({ type: 'selectLayer', layerId });
    const layer = analysis?.layers.find((l) => l.layer_id === explorer.layerId);
    const layerState = explorer.layerId ? analysisState.layers[explorer.layerId] : undefined;
    const node = useMemo(
        () => architecture?.groups.flatMap((g) => g.nodes).find((n) => n.layer_id === explorer.layerId),
        [architecture, explorer.layerId]
    );
    const previewSrc = layer && explorer.channel !== null && analysisId
        ? layerState?.urls[explorer.channel] ?? layerState?.previews?.[explorer.channel]
          ?? (demoFolder(analysisId) ? undefined : channelImageUrl(analysisId, layer.layer_id, explorer.channel))
        : undefined;
    const busy = analysisState.status === 'analyzing';

    return (
        <main className="min-h-screen bg-background pb-20 pt-8 text-white">
            <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(circle_at_top,rgba(34,211,238,0.08),transparent_55%)]" />
            <div className="relative mx-auto max-w-[1500px] space-y-8 px-4 sm:px-6">
                <header className="space-y-3">
                    <Link href="/selection" className="group inline-flex items-center gap-2 text-sm text-gray-400 transition-colors hover:text-white">
                        <ArrowLeft className="h-4 w-4 transition-transform group-hover:-translate-x-1" />
                        All models
                    </Link>
                    <h1 className="bg-gradient-to-r from-white to-white/60 bg-clip-text text-4xl font-bold tracking-tight text-transparent sm:text-5xl">{title}</h1>
                    <p className="max-w-3xl text-base text-gray-400">{description}</p>
                    {liteMode && model === 'mnist' && (archLoading || busy || archError || analysisState.error) && (
                        <p role="status" className="max-w-2xl text-sm text-cyan-200">
                            The free MNIST server may take about a minute to wake up. If loading fails, retry after a minute or{' '}
                            <Link className="underline" href="/models/voxelstack">explore the VGG16 demo now</Link>.
                        </p>
                    )}
                </header>

                <div className="grid gap-6 lg:grid-cols-[21rem_minmax(0,1fr)]">
                    <div className="min-w-0 space-y-6">
                        <Panel className="space-y-4">
                            <h2 className="text-sm font-medium text-gray-300">Input</h2>
                            {renderInput({
                                busy,
                                analyze: (input) => {
                                    setLastInput(input);
                                    void analyze(input);
                                },
                            })}
                        </Panel>
                        <Panel className="space-y-4">
                            <h2 className="text-sm font-medium text-gray-300">Prediction</h2>
                            <PredictionSummary prediction={analysis?.prediction ?? null} error={analysisState.error} busy={busy} />
                        </Panel>
                    </div>

                    <div className="min-w-0 space-y-6">
                        <Panel className="space-y-4">
                            <div className="flex flex-wrap items-center justify-between gap-3">
                                <div>
                                    <h2 className="text-sm font-medium text-gray-300">Architecture</h2>
                                    <p className="text-[11px] text-gray-500">Read from the model itself. Select a layer to inspect it.</p>
                                </div>
                                <SegmentedToggle<ViewMode>
                                    label="Architecture view"
                                    value={explorer.view}
                                    options={[{ id: '2d', label: '2D' }, { id: '3d', label: '3D' }]}
                                    onChange={(view) => dispatch({ type: 'setView', view })}
                                />
                            </div>
                            {archError ? (
                                <div className="rounded-xl border border-red-400/20 bg-red-400/5 p-4 text-center" role="alert">
                                    <p className="text-sm text-red-300">{archError}</p>
                                    <button onClick={retryArch} className="mt-2 rounded-lg bg-white/10 px-3 py-1.5 text-xs hover:bg-white/20">Retry</button>
                                </div>
                            ) : archLoading || !architecture ? (
                                <div className="h-36 animate-pulse rounded-2xl bg-white/[0.04]" role="status" aria-label="Loading architecture" />
                            ) : explorer.view === '2d' ? (
                                <ArchitectureView2D architecture={architecture} selectedLayerId={explorer.layerId} onSelect={selectLayer} />
                            ) : (
                                <div className="h-[26rem] overflow-hidden rounded-2xl border border-white/5 bg-black/40">
                                    <WebGLGuard>
                                        <ArchitectureView3D
                                            architecture={architecture}
                                            layerStates={analysisState.layers}
                                            selectedLayerId={explorer.layerId}
                                            onSelect={selectLayer}
                                        />
                                    </WebGLGuard>
                                </div>
                            )}
                        </Panel>

                        <Panel className="space-y-5">
                            <SegmentedToggle<InspectorTab>
                                label="Inspector"
                                value={explorer.tab}
                                options={[{ id: 'maps', label: 'Feature maps' }, { id: 'insights', label: 'Insights' }]}
                                onChange={(tab) => dispatch({ type: 'setTab', tab })}
                            />
                            {explorer.tab === 'maps' ? (
                                layer ? (
                                    <LayerFeaturesPanel
                                        layer={layer}
                                        state={layerState}
                                        selectedChannel={explorer.channel}
                                        previewSrc={previewSrc}
                                        onSelectChannel={(channel) => dispatch({ type: 'selectChannel', channel })}
                                        onRetry={() => void loadLayer(layer.layer_id)}
                                        onLoadMore={() => void loadMore(layer.layer_id)}
                                    />
                                ) : node ? (
                                    <div className="rounded-xl border border-white/5 bg-white/[0.03] p-4 text-sm text-gray-400">
                                        <p className="font-semibold text-white">{node.name} <span className="font-normal text-gray-500">· {node.type}</span></p>
                                        <p className="mt-1 font-mono text-xs text-cyan-200/80">{formatShape(node.output_shape)}</p>
                                        <p className="mt-3 text-xs">Run a prediction to see this layer&apos;s feature maps.</p>
                                    </div>
                                ) : (
                                    <p className="py-8 text-center text-sm text-gray-500">Select a layer in the architecture to inspect it.</p>
                                )
                            ) : (
                                <InsightsPanel
                                    key={analysisId ?? 'none'}
                                    analysis={analysis}
                                    cache={cache}
                                    selectedLayerId={explorer.layerId}
                                    selectedChannel={explorer.channel}
                                    onSelectLayer={selectLayer}
                                    onSelectChannel={(layerId, channel) => {
                                        dispatch({ type: 'selectLayer', layerId });
                                        dispatch({ type: 'selectChannel', channel });
                                        dispatch({ type: 'setTab', tab: 'maps' });
                                    }}
                                    heatmapBase={heatmapBase}
                                />
                            )}
                        </Panel>
                    </div>
                </div>
            </div>
        </main>
    );
}
