'use client';

import { useState, type ReactNode } from 'react';
import { cn } from '@/lib/utils';
import type { AnalysisSummary } from '@/lib/api/analyses';
import {
    fetchGradcamInsight,
    fetchInsightsOverview,
    fetchLayerInsights,
    fetchOcclusion,
    type Explanation,
    type GradcamInsight,
    type LayerInsights,
    type OcclusionInsight,
    type ProgressionRow,
} from '@/lib/api/insights';
import type { Resource, ResourceCache } from '@/lib/analysis/resource-cache';
import { useResource } from '@/hooks/useResource';
import HeatmapCanvas, { type HeatmapBase } from './HeatmapCanvas';

const pct = (v: number) => `${Math.round(v * 100)}%`;

export function ExplanationBlock({ explanation }: { explanation: Explanation }) {
    return (
        <div className="rounded-xl border border-white/5 bg-white/[0.03] p-3">
            <p className="text-sm leading-relaxed text-gray-200">{explanation.summary}</p>
            {explanation.details.length > 0 && (
                <details className="group mt-2">
                    <summary className="cursor-pointer text-[11px] uppercase tracking-wider text-cyan-300/80 hover:text-cyan-200">
                        Technical details
                    </summary>
                    <ul className="mt-2 list-disc space-y-1 pl-4 text-xs leading-relaxed text-gray-400">
                        {explanation.details.map((d) => <li key={d}>{d}</li>)}
                    </ul>
                </details>
            )}
        </div>
    );
}

function Section({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
    return (
        <section className="space-y-3">
            <div>
                <h4 className="text-sm font-semibold text-white">{title}</h4>
                {hint && <p className="text-[11px] text-gray-500">{hint}</p>}
            </div>
            {children}
        </section>
    );
}

/** Shows a skeleton while loading, the error with Retry, or the content. */
export function ResourceBoundary<T>({
    resource, retry, children,
}: { resource: Resource<T> & { retry?: () => void }; retry?: () => void; children: (data: T) => ReactNode }) {
    if (resource.status === 'error') {
        return (
            <div className="rounded-xl border border-red-400/20 bg-red-400/5 p-3 text-center" role="alert">
                <p className="text-xs text-red-300">{resource.error}</p>
                <button onClick={retry ?? resource.retry} className="mt-2 rounded-lg bg-white/10 px-3 py-1.5 text-xs text-white hover:bg-white/20">Retry</button>
            </div>
        );
    }
    if (resource.status !== 'loaded' || resource.data === null) {
        return <div className="h-24 animate-pulse rounded-xl bg-white/[0.06]" role="status" aria-label="Loading insight" />;
    }
    return <>{children(resource.data)}</>;
}

export function ProgressionView({
    rows, explanation, selectedLayerId, onSelect,
}: { rows: ProgressionRow[]; explanation: Explanation; selectedLayerId: string | null; onSelect: (layerId: string) => void }) {
    return (
        <div className="space-y-3">
            <ul className="space-y-1.5" data-testid="progression">
                {rows.map((row) => (
                    <li key={row.layer_id}>
                        <button
                            type="button"
                            onClick={() => onSelect(row.layer_id)}
                            aria-pressed={row.layer_id === selectedLayerId}
                            className={cn(
                                'grid w-full grid-cols-[5.5rem_1fr_2.5rem] items-center gap-2 rounded-lg px-2 py-1 text-left text-xs transition-colors',
                                row.layer_id === selectedLayerId ? 'bg-cyan-400/10 text-white' : 'text-gray-400 hover:bg-white/5 hover:text-white'
                            )}
                            title={`${row.active_count} of ${row.channel_count} channels active`}
                        >
                            <span className="truncate">{row.name}</span>
                            <span className="h-2 overflow-hidden rounded-full bg-white/10">
                                <span className="block h-full rounded-full bg-cyan-400/80 transition-all duration-500" style={{ width: pct(row.active_fraction) }} />
                            </span>
                            <span className="text-right font-mono">{pct(row.active_fraction)}</span>
                        </button>
                    </li>
                ))}
            </ul>
            <ExplanationBlock explanation={explanation} />
        </div>
    );
}

export type RankBy = 'by_mean' | 'by_max';

export function ChannelRankingView({
    data, rankBy, onRankBy, selectedChannel, onSelectChannel, limit = 8,
}: {
    data: LayerInsights; rankBy: RankBy; onRankBy: (r: RankBy) => void;
    selectedChannel: number | null; onSelectChannel: (channel: number) => void; limit?: number;
}) {
    const order = data.stats.ranking[rankBy].slice(0, limit);
    const top = Math.max(...order.map((i) => data.stats.channels[i][rankBy === 'by_mean' ? 'mean' : 'max']), 1e-9);
    return (
        <div className="space-y-3">
            <ExplanationBlock explanation={data.explanation} />
            {data.stats.channel_count > 1 && (
                <>
                    <div className="flex items-center justify-between text-[11px] text-gray-500">
                        <span>Top {order.length} channels</span>
                        <div className="inline-flex overflow-hidden rounded-full border border-white/10">
                            {(['by_mean', 'by_max'] as const).map((r) => (
                                <button
                                    key={r}
                                    type="button"
                                    onClick={() => onRankBy(r)}
                                    aria-pressed={rankBy === r}
                                    className={cn('px-2.5 py-1', rankBy === r ? 'bg-white/15 text-white' : 'hover:text-white')}
                                >
                                    {r === 'by_mean' ? 'mean' : 'max'}
                                </button>
                            ))}
                        </div>
                    </div>
                    <ul className="space-y-1" data-testid="channel-ranking">
                        {order.map((index) => {
                            const c = data.stats.channels[index];
                            const value = rankBy === 'by_mean' ? c.mean : c.max;
                            return (
                                <li key={index}>
                                    <button
                                        type="button"
                                        onClick={() => onSelectChannel(index)}
                                        aria-pressed={selectedChannel === index}
                                        className={cn(
                                            'grid w-full grid-cols-[3.5rem_1fr_3.5rem] items-center gap-2 rounded-lg px-2 py-1 text-left text-xs transition-colors',
                                            selectedChannel === index ? 'bg-cyan-400/10 text-white' : 'text-gray-400 hover:bg-white/5 hover:text-white'
                                        )}
                                    >
                                        <span className="font-mono">#{index}{c.active ? '' : ' ·'}</span>
                                        <span className="h-1.5 overflow-hidden rounded-full bg-white/10">
                                            <span className="block h-full rounded-full bg-cyan-400/70" style={{ width: `${Math.max(0, (value / top) * 100)}%` }} />
                                        </span>
                                        <span className="text-right font-mono">{value.toFixed(2)}</span>
                                    </button>
                                </li>
                            );
                        })}
                    </ul>
                    <p className="text-[10px] text-gray-600">A dot after the number marks a channel below the activity threshold.</p>
                </>
            )}
        </div>
    );
}

interface ClassChoice { class_idx: number; label: string; score: number }

export function ClassSelect({
    label, classes, value, onChange,
}: { label: string; classes: ClassChoice[]; value: number; onChange: (classIdx: number) => void }) {
    return (
        <label className="flex min-w-0 max-w-full flex-wrap items-center gap-2 text-xs text-gray-400">
            {label}
            <select
                value={value}
                onChange={(e) => onChange(Number(e.target.value))}
                className="min-w-0 max-w-[min(12rem,100%)] rounded-lg border border-white/10 bg-[#0A0C10] px-2 py-1 text-xs text-white focus:border-cyan-400/60 focus:outline-none"
            >
                {classes.map((c) => (
                    <option key={c.class_idx} value={c.class_idx}>{c.label} ({pct(c.score)})</option>
                ))}
            </select>
        </label>
    );
}

export function HeatmapInsightView({
    data, base, caption,
}: { data: OcclusionInsight | GradcamInsight; base: HeatmapBase | null; caption: string }) {
    return (
        <div className="space-y-3">
            <div className="flex flex-wrap items-start gap-4">
                <HeatmapCanvas base={base} grid={data.grid} label={`${caption} for ${data.class_label}`} />
                <div className="min-w-[10rem] flex-1 text-[11px] text-gray-500">
                    <div className="mb-1 flex items-center gap-2">
                        <span className="h-2 w-16 rounded-full bg-gradient-to-r from-cyan-400 via-amber-300 to-red-500" />
                        <span>low to high</span>
                    </div>
                    {caption}: class <span className="text-gray-300">{data.class_label}</span>
                </div>
            </div>
            <ExplanationBlock explanation={data.explanation} />
        </div>
    );
}

interface InsightsPanelProps {
    analysis: AnalysisSummary | null;
    cache: ResourceCache;
    selectedLayerId: string | null;
    selectedChannel: number | null;
    onSelectLayer: (layerId: string) => void;
    onSelectChannel: (layerId: string, channel: number) => void;
    /** Input drawn under the occlusion / Grad-CAM overlays. */
    heatmapBase: HeatmapBase | null;
}

/** Deterministic insights for the current analysis. Only the insights the model declares are shown. */
export default function InsightsPanel(props: InsightsPanelProps) {
    const { analysis, cache, selectedLayerId, selectedChannel, onSelectLayer, onSelectChannel, heatmapBase } = props;
    const id = analysis?.analysis_id ?? null;
    const supported = new Set(analysis?.insights ?? []);
    const classes: ClassChoice[] = (analysis?.prediction.probabilities ?? []).slice(0, 5);
    const topClass = classes[0]?.class_idx ?? 0;

    const [rankBy, setRankBy] = useState<RankBy>('by_mean');
    const [occlusionClass, setOcclusionClass] = useState<number | null>(null);
    const [gradcamClass, setGradcamClass] = useState<number | null>(null);
    const [gradcamLayer, setGradcamLayer] = useState<string | null>(null);

    const wantProgression = id !== null && supported.has('progression');
    const overview = useResource(cache, wantProgression ? 'overview' : null, (signal) => fetchInsightsOverview(id!, { signal }));

    const wantChannels = id !== null && supported.has('activations') && selectedLayerId !== null;
    const layer = useResource(cache, wantChannels ? `layer:${selectedLayerId}` : null, (signal) => fetchLayerInsights(id!, selectedLayerId!, { signal }));

    const wantOcclusion = id !== null && supported.has('occlusion');
    const occClass = occlusionClass ?? topClass;
    const occlusion = useResource(cache, wantOcclusion ? `occlusion:${occClass}` : null, (signal) => fetchOcclusion(id!, occClass, { signal }));

    const wantGradcam = id !== null && supported.has('gradcam');
    const camLayers = (analysis?.layers ?? []).filter((l) => l.gradcam_eligible);
    const camLayer = gradcamLayer ?? camLayers[camLayers.length - 1]?.layer_id ?? null;
    const camClass = gradcamClass ?? topClass;
    const gradcam = useResource(cache, wantGradcam && camLayer ? `gradcam:${camLayer}:${camClass}` : null, (signal) => fetchGradcamInsight(id!, camLayer, camClass, { signal }));

    if (!analysis) {
        return <p className="py-8 text-center text-sm text-gray-500">Run a prediction to unlock insights for this model.</p>;
    }
    if (supported.size === 0) {
        return <p className="py-8 text-center text-sm text-gray-500">This model does not provide insights yet.</p>;
    }

    return (
        <div className="space-y-8" data-testid="insights">
            {wantProgression && (
                <Section title="Layer activity" hint="Share of channels that respond strongly, layer by layer. Click a layer to select it.">
                    <ResourceBoundary resource={overview}>
                        {(data) => data.progression && (
                            <ProgressionView rows={data.progression.rows} explanation={data.progression.explanation} selectedLayerId={selectedLayerId} onSelect={onSelectLayer} />
                        )}
                    </ResourceBoundary>
                </Section>
            )}

            {wantChannels && (
                <Section title="Channels in this layer" hint="Ranked by this input's activation. Click a channel to preview it.">
                    <ResourceBoundary resource={layer}>
                        {(data) => (
                            <ChannelRankingView
                                data={data}
                                rankBy={rankBy}
                                onRankBy={setRankBy}
                                selectedChannel={selectedChannel}
                                onSelectChannel={(c) => onSelectChannel(selectedLayerId!, c)}
                            />
                        )}
                    </ResourceBoundary>
                </Section>
            )}

            {wantOcclusion && (
                <Section title="Occlusion sensitivity" hint="Which parts of the input does this prediction depend on?">
                    <ClassSelect label="Explain class" classes={classes} value={occClass} onChange={setOcclusionClass} />
                    <ResourceBoundary resource={occlusion}>
                        {(data) => <HeatmapInsightView data={data} base={heatmapBase} caption="Occlusion map" />}
                    </ResourceBoundary>
                </Section>
            )}

            {wantGradcam && camLayer && (
                <Section title="Grad-CAM" hint="Where did a convolutional layer contribute to the chosen class?">
                    <div className="flex flex-wrap gap-3">
                        <ClassSelect label="Explain class" classes={classes} value={camClass} onChange={setGradcamClass} />
                        <label className="flex items-center gap-2 text-xs text-gray-400">
                            Layer
                            <select
                                value={camLayer}
                                onChange={(e) => setGradcamLayer(e.target.value)}
                                className="rounded-lg border border-white/10 bg-[#0A0C10] px-2 py-1 text-xs text-white focus:border-cyan-400/60 focus:outline-none"
                            >
                                {camLayers.map((l) => <option key={l.layer_id} value={l.layer_id}>{l.name}</option>)}
                            </select>
                        </label>
                    </div>
                    <ResourceBoundary resource={gradcam}>
                        {(data) => <HeatmapInsightView data={data} base={heatmapBase} caption="Grad-CAM" />}
                    </ResourceBoundary>
                </Section>
            )}
        </div>
    );
}
