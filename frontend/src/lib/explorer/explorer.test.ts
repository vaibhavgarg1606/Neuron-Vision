import { describe, expect, it } from 'vitest';
import { explorerReducer, initialExplorerState, type ExplorerState } from './explorer-state';
import { layoutLayers } from './layer-layout';
import { heatColor, normalizeGrid } from './heat-color';
import { mnistArchitecture } from './fixtures';

const reduce = (s: ExplorerState, ...actions: Parameters<typeof explorerReducer>[1][]) => actions.reduce(explorerReducer, s);

describe('explorer state (selection shared by 2D, 3D and the inspector)', () => {
    it('starts in 2D with nothing selected', () => {
        expect(initialExplorerState).toEqual({ view: '2d', layerId: null, channel: null, tab: 'maps' });
    });

    it('selects the first layer when an analysis becomes ready', () => {
        expect(reduce(initialExplorerState, { type: 'analysisReady', firstLayerId: 'conv1' }).layerId).toBe('conv1');
    });

    it('keeps the selected layer and channel when switching between 2D and 3D', () => {
        const selected = reduce(initialExplorerState, { type: 'analysisReady', firstLayerId: 'conv1' }, { type: 'selectLayer', layerId: 'conv2' }, { type: 'selectChannel', channel: 5 });
        const in3d = reduce(selected, { type: 'setView', view: '3d' });
        expect(in3d).toMatchObject({ view: '3d', layerId: 'conv2', channel: 5 });
        expect(reduce(in3d, { type: 'setView', view: '2d' })).toMatchObject({ view: '2d', layerId: 'conv2', channel: 5 });
    });

    it('a selection made in either view is the same state update', () => {
        const from2d = reduce(initialExplorerState, { type: 'setView', view: '2d' }, { type: 'selectLayer', layerId: 'pool1' });
        const from3d = reduce(initialExplorerState, { type: 'setView', view: '3d' }, { type: 'selectLayer', layerId: 'pool1' });
        expect(from2d.layerId).toBe(from3d.layerId);
    });

    it('selecting another layer clears the channel; reselecting the same layer keeps it', () => {
        const s = reduce(initialExplorerState, { type: 'selectLayer', layerId: 'conv1' }, { type: 'selectChannel', channel: 3 });
        expect(reduce(s, { type: 'selectLayer', layerId: 'conv1' }).channel).toBe(3);
        expect(reduce(s, { type: 'selectLayer', layerId: 'conv2' }).channel).toBeNull();
    });

    it('cannot select a channel without a layer', () => {
        expect(reduce(initialExplorerState, { type: 'selectChannel', channel: 2 }).channel).toBeNull();
    });

    it('a new analysis resets layer and channel but keeps the user\'s view and tab', () => {
        const s = reduce(initialExplorerState, { type: 'setView', view: '3d' }, { type: 'setTab', tab: 'insights' }, { type: 'selectLayer', layerId: 'conv2' }, { type: 'selectChannel', channel: 1 });
        expect(reduce(s, { type: 'analysisCleared' })).toMatchObject({ view: '3d', tab: 'insights', layerId: null, channel: null });
        expect(reduce(s, { type: 'analysisReady', firstLayerId: 'conv1' })).toMatchObject({ view: '3d', tab: 'insights', layerId: 'conv1', channel: null });
    });
});

describe('3D layout represents the same layers as the 2D view', () => {
    it('lists exactly the inspectable layers, in order, with their real shapes', () => {
        const layers = layoutLayers(mnistArchitecture);
        const inspectable = mnistArchitecture.groups.flatMap((g) => g.nodes).filter((n) => n.inspectable).map((n) => n.layer_id);
        expect(layers.map((l) => l.id)).toEqual(inspectable);
        expect(layers.map((l) => l.shape)).toEqual([[16, 28, 28], [16, 14, 14], [32, 14, 14], [32, 7, 7]]);
        expect(layers.map((l) => l.channels)).toEqual([16, 16, 32, 32]);
    });

    it('scales slabs with spatial size and caps the drawn planes', () => {
        const [conv1, pool1, , pool2] = layoutLayers(mnistArchitecture);
        expect(conv1.width).toBeGreaterThan(pool1.width);
        expect(pool1.width).toBeGreaterThan(pool2.width);
        expect(conv1.planes).toBe(10); // 16 channels, at most 10 planes drawn
    });

    it('draws vectors as thin bars', () => {
        const arch = structuredClone(mnistArchitecture);
        arch.groups[2].nodes[0] = { ...arch.groups[2].nodes[0], layer_id: 'fc', inspectable: true, output_shape: [4096], channels: 4096 };
        const fc = layoutLayers(arch).at(-1)!;
        expect(fc.width).toBeLessThan(0.3);
        expect(fc.planes).toBe(1);
    });
});

describe('heat map helpers', () => {
    it('is transparent at zero and opaque-ish at the top', () => {
        expect(heatColor(0).alpha).toBe(0);
        expect(heatColor(1).alpha).toBeGreaterThan(0.8);
        expect(heatColor(1).rgb).toEqual([239, 68, 68]);
        expect(heatColor(2)).toEqual(heatColor(1));
    });

    it('normalises by the largest positive value and drops negatives', () => {
        expect(normalizeGrid([[0.5, -0.2], [1, 0.25]])).toEqual([[0.5, 0], [1, 0.25]]);
        expect(normalizeGrid([[0, -1]])).toEqual([[0, 0]]);
    });
});
