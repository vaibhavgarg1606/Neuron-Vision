export type RGB = [number, number, number];

const CYAN: RGB = [34, 211, 238];
const AMBER: RGB = [250, 204, 21];
const RED: RGB = [239, 68, 68];

const mix = (a: RGB, b: RGB, t: number): RGB => [0, 1, 2].map((i) => Math.round(a[i] + (b[i] - a[i]) * t)) as RGB;

/** Maps a normalised value (0..1) to a colour and opacity: transparent at 0, cyan -> amber -> red as it grows. */
export function heatColor(t: number): { rgb: RGB; alpha: number } {
    const v = Math.min(1, Math.max(0, t));
    const rgb = v < 0.5 ? mix(CYAN, AMBER, v / 0.5) : mix(AMBER, RED, (v - 0.5) / 0.5);
    return { rgb, alpha: Math.min(0.85, v * 1.2) };
}

/** Scales a grid to 0..1 by its largest positive value (negative values, i.e. "hiding helps", are dropped). */
export function normalizeGrid(grid: number[][]): number[][] {
    let max = 0;
    for (const row of grid) for (const v of row) if (v > max) max = v;
    return grid.map((row) => row.map((v) => (max > 0 && v > 0 ? v / max : 0)));
}
