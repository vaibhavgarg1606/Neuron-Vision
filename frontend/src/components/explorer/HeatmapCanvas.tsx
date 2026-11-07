'use client';

import { useEffect, useRef } from 'react';
import { heatColor, normalizeGrid } from '@/lib/explorer/heat-color';

/** What the heat map is drawn over: the drawn digit's pixels (0..1, 28x28) or an image URL. */
export type HeatmapBase = { kind: 'pixels'; pixels: number[] } | { kind: 'image'; src: string };

interface HeatmapCanvasProps {
    base: HeatmapBase | null;
    grid: number[][];
    label: string;
}

const SIZE = 224;

function drawBase(ctx: CanvasRenderingContext2D, base: HeatmapBase, done: () => void): void {
    if (base.kind === 'pixels') {
        const tmp = document.createElement('canvas');
        tmp.width = tmp.height = 28;
        const tctx = tmp.getContext('2d')!;
        const data = tctx.createImageData(28, 28);
        base.pixels.forEach((v, i) => {
            const g = Math.round(v * 255);
            data.data.set([g, g, g, 255], i * 4);
        });
        tctx.putImageData(data, 0, 0);
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(tmp, 0, 0, SIZE, SIZE);
        done();
    } else {
        const img = new Image();
        img.onload = () => {
            ctx.imageSmoothingEnabled = true;
            ctx.drawImage(img, 0, 0, SIZE, SIZE);
            done();
        };
        img.src = base.src;
    }
}

/** Draws the input and a colour overlay of `grid`; an honest, measured heat map (no smoothing beyond upscaling). */
export default function HeatmapCanvas({ base, grid, label }: HeatmapCanvasProps) {
    const ref = useRef<HTMLCanvasElement>(null);

    useEffect(() => {
        const canvas = ref.current;
        const ctx = canvas?.getContext('2d');
        if (!canvas || !ctx) return;
        ctx.fillStyle = '#000';
        ctx.fillRect(0, 0, SIZE, SIZE);
        let cancelled = false;

        const overlay = () => {
            if (cancelled) return;
            const rows = grid.length;
            const cols = grid[0]?.length ?? 0;
            const tmp = document.createElement('canvas');
            tmp.width = cols;
            tmp.height = rows;
            const tctx = tmp.getContext('2d')!;
            const data = tctx.createImageData(cols, rows);
            normalizeGrid(grid).forEach((row, y) =>
                row.forEach((v, x) => {
                    const { rgb, alpha } = heatColor(v);
                    data.data.set([...rgb, Math.round(alpha * 255)], (y * cols + x) * 4);
                })
            );
            tctx.putImageData(data, 0, 0);
            ctx.imageSmoothingEnabled = true;
            ctx.drawImage(tmp, 0, 0, SIZE, SIZE);
        };
        if (base) drawBase(ctx, base, overlay);
        else overlay();
        return () => {
            cancelled = true;
        };
    }, [base, grid]);

    return (
        <canvas
            ref={ref}
            width={SIZE}
            height={SIZE}
            role="img"
            aria-label={label}
            className="aspect-square w-full max-w-[260px] rounded-xl border border-white/10 bg-black"
        />
    );
}
