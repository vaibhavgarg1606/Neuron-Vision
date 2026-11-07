import type { Architecture } from '@/lib/api/analyses';

const stats = (n: number) => ({ mean: 0.5, std: 1, min: 0, max: 2, sparsity: 0.25, n });
export { stats };

const node = (name: string, type: string, shape: number[], layer_id: string | null) => ({
    name, module_path: name.toLowerCase(), type, output_shape: shape, channels: shape[0], params: 10, details: {},
    activation: type === 'Conv2d' ? 'ReLU' : null, layer_id, inspectable: layer_id !== null,
});

/** Shape of the real MNIST architecture response (groups, inspectable layers, one non-inspectable output layer). */
export const mnistArchitecture: Architecture = {
    model: 'mnist',
    input_shape: [1, 28, 28],
    analysis_input: 'pixels',
    insights: ['activations', 'occlusion', 'progression'],
    groups: [
        { name: 'Stage 1', nodes: [node('Conv1', 'Conv2d', [16, 28, 28], 'conv1'), node('Pool1', 'MaxPool2d', [16, 14, 14], 'pool1')] },
        { name: 'Stage 2', nodes: [node('Conv2', 'Conv2d', [32, 14, 14], 'conv2'), node('Pool2', 'MaxPool2d', [32, 7, 7], 'pool2')] },
        { name: 'Classifier', nodes: [node('fc', 'Linear', [10], null)] },
    ],
};
