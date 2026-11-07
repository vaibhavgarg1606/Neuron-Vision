import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '@/lib/api/client';
import type { LayerInsights, ProgressionRow } from '@/lib/api/insights';
import { ResourceCache } from '@/lib/analysis/resource-cache';
import {
    ChannelRankingView, ClassSelect, ExplanationBlock, HeatmapInsightView, ProgressionView, ResourceBoundary,
} from './InsightsPanel';

const noop = vi.fn();
const explanation = { summary: '3 of 8 channels responded strongly.', details: ['Active channel: max >= 10% of layer max.', 'A channel number is only its position.'] };

const rows: ProgressionRow[] = [
    { layer_id: 'conv1', name: 'Conv1', kind: 'conv', shape: [16, 28, 28], channel_count: 16, active_count: 12, active_fraction: 0.75, mean: 0.2, zero_fraction: 0.5, near_zero_fraction: 0.6, layer_abs_max: 3 },
    { layer_id: 'conv2', name: 'Conv2', kind: 'conv', shape: [32, 14, 14], channel_count: 32, active_count: 8, active_fraction: 0.25, mean: 0.1, zero_fraction: 0.7, near_zero_fraction: 0.8, layer_abs_max: 5 },
];

const channels = (n: number) => Array.from({ length: n }, (_, i) => ({ channel: i, mean: 1 - i / 10, std: 0.1, min: 0, max: 5 - i, zero_fraction: 0.5, near_zero_fraction: 0.6, active: i < 2 }));
const layerInsights: LayerInsights = {
    analysis_id: 'a', layer_id: 'conv1', name: 'Conv1', kind: 'conv', shape: [16, 28, 28],
    stats: {
        layer_abs_max: 5, channel_count: 5, active_count: 2, active_fraction: 0.4,
        thresholds: { near_zero_rel: 0.01, active_rel_max: 0.1, active_min_fraction: 0.01 },
        channels: channels(5), ranking: { by_mean: [0, 1, 2, 3, 4], by_max: [0, 1, 2, 3, 4] },
    },
    explanation,
};

describe('ExplanationBlock', () => {
    it('shows the summary and keeps technical details in an expandable section', () => {
        const html = renderToStaticMarkup(<ExplanationBlock explanation={explanation} />);
        expect(html).toContain('3 of 8 channels responded strongly.');
        expect(html).toContain('<details');
        expect(html).toContain('Technical details');
        expect(html).toContain('A channel number is only its position.');
    });

    it('omits the expander when there are no details', () => {
        expect(renderToStaticMarkup(<ExplanationBlock explanation={{ summary: 'x', details: [] }} />)).not.toContain('<details');
    });
});

describe('ProgressionView', () => {
    it('lists every layer with its measured active share and highlights the selected one', () => {
        const html = renderToStaticMarkup(<ProgressionView rows={rows} explanation={explanation} selectedLayerId="conv2" onSelect={noop} />);
        expect(html).toContain('Conv1');
        expect(html).toContain('75%');
        expect(html).toContain('25%');
        expect(html).toContain('title="12 of 16 channels active"');
        expect(html.match(/aria-pressed="true"/g)).toHaveLength(1);
        expect(html).toContain('width:75%');
    });
});

describe('ChannelRankingView', () => {
    const render = (props: Partial<Parameters<typeof ChannelRankingView>[0]> = {}) =>
        renderToStaticMarkup(<ChannelRankingView data={layerInsights} rankBy="by_mean" onRankBy={noop} selectedChannel={null} onSelectChannel={noop} {...props} />);

    it('ranks channels and marks those below the activity threshold', () => {
        const html = render();
        expect(html).toContain('Top 5 channels');
        expect(html).toContain('#0</span>');
        expect(html).toContain('#4 ·'); // inactive channel carries a dot
        expect(html.indexOf('#0')).toBeLessThan(html.indexOf('#3'));
    });

    it('honours the ranking order and the requested limit', () => {
        const data = { ...layerInsights, stats: { ...layerInsights.stats, ranking: { by_mean: [4, 3, 2, 1, 0], by_max: [0, 1, 2, 3, 4] } } };
        const html = render({ data, limit: 2 });
        expect(html).toContain('Top 2 channels');
        expect(html.indexOf('#4')).toBeLessThan(html.indexOf('#3'));
        expect(html).not.toContain('#0');
    });

    it('highlights the selected channel and reflects the sort mode', () => {
        const html = render({ selectedChannel: 2, rankBy: 'by_max' });
        expect(html.match(/aria-pressed="true"/g)).toHaveLength(2); // sort toggle + channel
    });

    it('does not show a ranking for single-vector layers', () => {
        const data = { ...layerInsights, stats: { ...layerInsights.stats, channel_count: 1, channels: channels(1), ranking: { by_mean: [0], by_max: [0] } } };
        const html = render({ data });
        expect(html).not.toContain('channel-ranking');
        expect(html).toContain('3 of 8 channels responded strongly.');
    });
});

describe('ResourceBoundary (loading, error, loaded)', () => {
    const base = { data: null, error: null };
    it('shows a skeleton for idle and loading states', () => {
        for (const status of ['idle', 'loading'] as const) {
            expect(renderToStaticMarkup(<ResourceBoundary resource={{ ...base, status }}>{() => <p>never</p>}</ResourceBoundary>)).toContain('Loading insight');
        }
    });
    it('shows the error with Retry', () => {
        const html = renderToStaticMarkup(<ResourceBoundary resource={{ status: 'error', data: null, error: 'Could not reach the server.' }} retry={noop}>{() => null}</ResourceBoundary>);
        expect(html).toContain('role="alert"');
        expect(html).toContain('Could not reach the server.');
        expect(html).toContain('Retry');
    });
    it('renders the loaded data', () => {
        const html = renderToStaticMarkup(<ResourceBoundary resource={{ status: 'loaded', data: 41, error: null }}>{(n) => <p>value {n + 1}</p>}</ResourceBoundary>);
        expect(html).toContain('value 42');
    });
});

describe('class selection and heat map views', () => {
    const classes = [{ class_idx: 7, label: 'seven', score: 0.8 }, { class_idx: 1, label: 'one', score: 0.1 }];

    it('offers the predicted classes with their probabilities', () => {
        const html = renderToStaticMarkup(<ClassSelect label="Explain class" classes={classes} value={1} onChange={noop} />);
        expect(html).toContain('seven (80%)');
        expect(html).toContain('one (10%)');
        expect(html).toMatch(/<option value="1" selected/);
    });

    it('describes the heat map with its class and the explanation', () => {
        const data = { analysis_id: 'a', class_idx: 7, class_label: 'seven', rows: 1, cols: 1, grid: [[1]], explanation, baseline_probability: 0.9, peak_drop: 0.5, patch: 4, stride: 2 };
        const html = renderToStaticMarkup(<HeatmapInsightView data={data} base={null} caption="Occlusion map" />);
        expect(html).toContain('role="img"');
        expect(html).toContain('Occlusion map for seven');
        expect(html).toContain('3 of 8 channels responded strongly.');
    });
});

describe('ResourceCache', () => {
    it('fetches a key once and shares the request between callers', async () => {
        const cache = new ResourceCache();
        const fetcher = vi.fn(async () => 'data');
        await Promise.all([cache.load('k', fetcher), cache.load('k', fetcher)]);
        await cache.load('k', fetcher);
        expect(fetcher).toHaveBeenCalledTimes(1);
        expect(cache.get<string>('k')).toMatchObject({ status: 'loaded', data: 'data' });
    });

    it('reports a loading state, then a readable error, and allows a retry', async () => {
        const cache = new ResourceCache();
        let fail = true;
        const fetcher = vi.fn(async () => {
            if (fail) throw new ApiError('x', 404);
            return 'ok';
        });
        const pending = cache.load('k', fetcher);
        expect(cache.get('k').status).toBe('loading');
        await pending;
        expect(cache.get('k')).toMatchObject({ status: 'error', error: expect.stringMatching(/expired/i) });
        fail = false;
        await cache.load('k', fetcher);
        expect(cache.get('k')).toMatchObject({ status: 'loaded', data: 'ok' });
    });

    it('returns a stable idle value for unknown keys and notifies subscribers', async () => {
        const cache = new ResourceCache();
        expect(cache.get('nope')).toBe(cache.get('other'));
        const seen: string[] = [];
        cache.subscribe(() => seen.push(cache.get('k').status));
        await cache.load('k', async () => 1);
        expect(seen).toEqual(['loading', 'loaded']);
    });

    it('clear aborts in-flight requests and ignores their late results', async () => {
        const cache = new ResourceCache();
        let signal: AbortSignal | undefined;
        let release!: (v: string) => void;
        const pending = cache.load('k', (s) => {
            signal = s;
            return new Promise<string>((resolve) => { release = resolve; });
        });
        cache.clear();
        expect(signal?.aborted).toBe(true);
        release('late');
        await pending;
        expect(cache.get('k').status).toBe('idle');
        await cache.load('again', async () => 1); // a cleared cache accepts no new work
        expect(cache.get('again').status).toBe('idle');
    });
});
