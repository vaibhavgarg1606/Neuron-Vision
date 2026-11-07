'use client';

import { useEffect, useRef } from 'react';
import { cn } from '@/lib/utils';
import type { Architecture, ArchitectureNode } from '@/lib/api/analyses';

interface ArchitectureView2DProps {
    architecture: Architecture;
    selectedLayerId: string | null;
    onSelect: (layerId: string) => void;
}

export function formatShape(shape: number[]): string {
    return shape.join(' × ');
}

function NodeCard({ node, selected, onSelect }: { node: ArchitectureNode; selected: boolean; onSelect: () => void }) {
    const body = (
        <>
            <span className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold text-white">{node.name}</span>
                {node.activation && (
                    <span className="rounded-full border border-white/15 px-1.5 text-[9px] uppercase tracking-wider text-white/50">
                        {node.activation}
                    </span>
                )}
            </span>
            <span className="mt-0.5 block text-[11px] text-white/45">{node.type}</span>
            <span className="mt-2 block font-mono text-[11px] text-cyan-200/80">{formatShape(node.output_shape)}</span>
            {node.channels !== null && (
                <span className="block text-[10px] text-white/40">
                    {node.channels} {node.output_shape.length === 1 ? 'units' : 'channels'}
                </span>
            )}
        </>
    );

    if (!node.inspectable || !node.layer_id) {
        return (
            <div className="w-36 shrink-0 rounded-xl border border-white/5 bg-white/[0.02] p-3 opacity-60" title="Not captured by the analysis">
                {body}
            </div>
        );
    }
    return (
        <button
            type="button"
            data-layer-id={node.layer_id}
            onClick={onSelect}
            aria-pressed={selected}
            title={`${node.name}: ${formatShape(node.output_shape)}`}
            className={cn(
                'w-36 shrink-0 rounded-xl border p-3 text-left transition-all duration-200',
                selected
                    ? 'border-cyan-400/70 bg-cyan-400/10 shadow-[0_0_24px_rgba(34,211,238,0.18)]'
                    : 'border-white/10 bg-white/5 hover:-translate-y-0.5 hover:border-cyan-400/40 hover:bg-white/10'
            )}
        >
            {body}
        </button>
    );
}

/** The model's real layer sequence, grouped (blocks/stages). Selecting a layer is shared with the 3D view. */
export default function ArchitectureView2D({ architecture, selectedLayerId, onSelect }: ArchitectureView2DProps) {
    const strip = useRef<HTMLDivElement>(null);

    // Centre the selected layer inside the strip only; never scroll the page itself.
    useEffect(() => {
        const container = strip.current;
        const el = selectedLayerId ? container?.querySelector<HTMLElement>(`[data-layer-id="${selectedLayerId}"]`) : null;
        if (!container || !el) return;
        const left = el.offsetLeft - (container.clientWidth - el.clientWidth) / 2;
        container.scrollTo?.({ left: Math.max(0, left), behavior: 'smooth' });
    }, [selectedLayerId]);

    return (
        <div ref={strip} className="relative overflow-x-auto pb-2" data-testid="architecture-2d">
            <div className="flex w-max items-stretch gap-4">
                <div className="flex w-24 shrink-0 flex-col justify-center rounded-xl border border-dashed border-white/15 p-3 text-center">
                    <span className="text-[10px] uppercase tracking-wider text-white/40">Input</span>
                    <span className="mt-1 font-mono text-[11px] text-white/70">{formatShape(architecture.input_shape)}</span>
                </div>
                {architecture.groups.map((group) => (
                    <section key={group.name} aria-label={group.name} className="flex shrink-0 flex-col gap-2">
                        <h4 className="text-[10px] font-medium uppercase tracking-[0.25em] text-white/40">{group.name}</h4>
                        <div className="flex gap-2">
                            {group.nodes.map((node) => (
                                <NodeCard
                                    key={node.module_path}
                                    node={node}
                                    selected={node.layer_id !== null && node.layer_id === selectedLayerId}
                                    onSelect={() => node.layer_id && onSelect(node.layer_id)}
                                />
                            ))}
                        </div>
                    </section>
                ))}
            </div>
        </div>
    );
}
