import type { Architecture } from '@/lib/api/analyses';

const MAX_PLANES = 10;

export interface Layer3D {
    id: string;
    name: string;
    shape: number[];
    channels: number;
    width: number;
    height: number;
    planes: number;
}

/** Slab size grows with the layer's real spatial size (log scale); vectors become thin bars. */
export function layoutLayers(architecture: Architecture): Layer3D[] {
    return architecture.groups
        .flatMap((group) => group.nodes)
        .filter((node) => node.inspectable && node.layer_id)
        .map((node) => {
            const shape = node.output_shape;
            const spatial = shape.length === 3;
            const side = spatial ? 0.6 + 1.5 * (Math.log2(Math.max(shape[1], shape[2]) + 1) / Math.log2(225)) : 0;
            const channels = node.channels ?? 1;
            return {
                id: node.layer_id as string,
                name: node.name,
                shape,
                channels,
                width: spatial ? side : 0.22,
                height: spatial ? side : 0.5 + 1.5 * (Math.log10(Math.max(shape[0], 10)) / Math.log10(4096)),
                planes: spatial ? Math.min(channels, MAX_PLANES) : 1,
            };
        });
}

