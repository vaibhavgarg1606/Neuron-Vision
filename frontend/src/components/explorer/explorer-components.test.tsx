import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import type { AnalysisLayer } from '@/lib/api/analyses';
import type { LayerLoadState } from '@/lib/analysis/analysis-controller';
import { mnistArchitecture, stats } from '@/lib/explorer/fixtures';
import ArchitectureView2D from './ArchitectureView2D';
import LayerFeaturesPanel from './LayerFeaturesPanel';
import PredictionSummary from './PredictionSummary';

const layer: AnalysisLayer = {
    layer_id: 'conv_3', index: 2, name: 'Conv2_1', kind: 'conv', shape: [128, 112, 112], channels: 128,
    gradcam_eligible: true, stats: { mean: 0.4567, std: 1.2346, min: 0, max: 9.8766, sparsity: 0.3333 },
};
const base: LayerLoadState = { status: 'idle', error: null, total: 128, urls: [], stats: [], nextOffset: 0 };
const noop = vi.fn();
const render = (state: LayerLoadState | undefined, extra: Partial<Parameters<typeof LayerFeaturesPanel>[0]> = {}) =>
    renderToStaticMarkup(
        <LayerFeaturesPanel layer={layer} state={state} selectedChannel={null} onSelectChannel={noop} onRetry={noop} onLoadMore={noop} {...extra} />
    );

describe('LayerFeaturesPanel', () => {
    it('renders layer metadata and real activation statistics', () => {
        const html = render(base);
        expect(html).toContain('Conv2_1');
        expect(html).toContain('128 channels');
        expect(html).toContain('128 x 112 x 112');
        expect(html).toContain('0.457');
        expect(html).toContain('1.235 / 9.877');
        expect(html).toContain('33.3%');
        expect(html).not.toContain('0.42');
    });

    it('shows skeleton tiles, not blank thumbnails, while the first page loads', () => {
        for (const state of [base, { ...base, status: 'loading' as const }]) {
            const html = render(state);
            expect(html.match(/data-testid="skeleton"/g)).toHaveLength(16);
            expect(html).toContain('Loading feature maps...');
            expect(html).toContain('aria-busy="true"');
            expect(html).not.toContain('<img');
        }
    });

    it('limits skeletons to the channels that remain', () => {
        const html = render({ ...base, status: 'loading', urls: ['blob:a'], stats: [{ min: 0, max: 1, mean: 0.5 }], total: 4 }, { layer: { ...layer, channels: 4 } });
        expect(html.match(/data-testid="skeleton"/g)).toHaveLength(3);
    });

    it('renders loaded channels as selectable buttons and offers Load more', () => {
        const urls = Array.from({ length: 16 }, (_, i) => `blob:test/${i}`);
        const html = render({ status: 'loaded', error: null, total: 128, urls, stats: [], nextOffset: 16 }, { selectedChannel: 3 });
        expect(html.match(/<img /g)).toHaveLength(16);
        expect(html.match(/aria-pressed="true"/g)).toHaveLength(1);
        expect(html).toContain('Showing 16 of 128');
        expect(html).toContain('Load more');
        expect(html).not.toContain('data-testid="skeleton"');
    });

    it('hides Load more once every channel is loaded', () => {
        expect(render({ status: 'loaded', error: null, total: 128, urls: ['blob:0'], stats: [], nextOffset: null })).not.toContain('Load more');
    });

    it('shows a large preview with the channel statistics for the selected channel', () => {
        const html = render(
            { status: 'loaded', error: null, total: 128, urls: ['blob:0', 'blob:1'], stats: [{ min: 0, max: 1, mean: 0.5 }, { min: -1, max: 4.25, mean: 0.75 }], nextOffset: 2 },
            { selectedChannel: 1, previewSrc: 'blob:1' }
        );
        expect(html).toContain('data-testid="channel-preview"');
        expect(html).toContain('#1');
        expect(html).toContain('max 4.250');
        expect(html).toContain('mean 0.750');
    });

    it('can preview a channel that is not loaded yet from its server URL', () => {
        const html = render(base, { selectedChannel: 90, previewSrc: 'http://x/api/v1/analyses/a/layers/conv_3/channels/90/image/' });
        expect(html).toContain('channels/90/image/');
        expect(html).not.toContain('max ');
    });

    it('shows the error with a retry button, keeping loaded images', () => {
        const html = render({ status: 'error', error: 'This analysis has expired.', total: 128, urls: ['blob:0', 'blob:1'], stats: [], nextOffset: 2 });
        expect(html).toContain('role="alert"');
        expect(html).toContain('This analysis has expired.');
        expect(html).toContain('Retry');
        expect(html.match(/<img /g)).toHaveLength(2);
    });

    it('keeps tiny maps crisp and uses singular wording for single-channel layers', () => {
        const small = render(base, { layer: { ...layer, shape: [32, 7, 7] } });
        expect(small).not.toContain('[image-rendering:pixelated]'); // no images yet
        const loaded = render({ ...base, status: 'loaded', urls: ['blob:0'], stats: [] }, { layer: { ...layer, shape: [32, 7, 7] } });
        expect(loaded).toContain('[image-rendering:pixelated]');
        expect(render(base, { layer: { ...layer, channels: 1, shape: [4096] } })).toContain('1 channel,');
    });
});

describe('ArchitectureView2D', () => {
    const html = (selected: string | null) =>
        renderToStaticMarkup(<ArchitectureView2D architecture={mnistArchitecture} selectedLayerId={selected} onSelect={noop} />);

    it('shows the input, the groups and every layer with type, shape and channels', () => {
        const out = html(null);
        for (const text of ['Input', '1 × 28 × 28', 'Stage 1', 'Stage 2', 'Classifier', 'Conv1', 'Conv2d', '16 × 28 × 28', '16 channels', 'MaxPool2d', '32 × 7 × 7', '10 units']) {
            expect(out).toContain(text);
        }
        expect(out).toContain('ReLU');
    });

    it('highlights only the selected layer', () => {
        const out = html('conv2');
        expect(out.match(/aria-pressed="true"/g)).toHaveLength(1);
        expect(out.match(/aria-pressed="false"/g)).toHaveLength(3);
        expect(out).toContain('border-cyan-400/70');
    });

    it('renders layers that analysis does not capture as non-interactive', () => {
        const out = html(null);
        expect(out.match(/<button/g)).toHaveLength(4); // fc has no layer_id
        expect(out).toContain('Not captured by the analysis');
    });
});

describe('PredictionSummary', () => {
    const prediction = {
        top_class: '3', confidence: 0.9,
        probabilities: [3, 8, 5, 2, 0, 1].map((c, i) => ({ label: String(c), score: 0.9 - i * 0.15, class_idx: c })),
    };

    it('shows the top class and the next four', () => {
        const out = renderToStaticMarkup(<PredictionSummary prediction={prediction} error={null} busy={false} />);
        expect(out).toContain('90.0%');
        expect(out.match(/<li/g)).toHaveLength(4);
    });

    it('has empty, busy and error states', () => {
        expect(renderToStaticMarkup(<PredictionSummary prediction={null} error={null} busy={false} />)).toContain('No prediction yet.');
        expect(renderToStaticMarkup(<PredictionSummary prediction={null} error={null} busy />)).toContain('Analyzing...');
        expect(renderToStaticMarkup(<PredictionSummary prediction={null} error="Upload too large" busy={false} />)).toContain('Upload too large');
    });

    void stats;
});
