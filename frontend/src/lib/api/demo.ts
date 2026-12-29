export const liteMode = process.env.NEXT_PUBLIC_DEPLOYMENT_MODE === 'lite';
export const samples = { clock: 'Analog clock', basketball: 'Basketball' } as const;
export type Sample = keyof typeof samples;

export function demoFolder(id: string) {
    if (!liteMode) return null;
    const sample = Object.keys(samples).find(name => id === `demo-${name}`);
    return sample ? `/vgg-demo/${sample}` : null;
}

export async function demoJson<T>(path: string, signal?: AbortSignal): Promise<T> {
    const response = await fetch(path, { signal });
    if (!response.ok) throw new Error(`Could not load this recorded example (${response.status}). Please retry.`);
    return response.json();
}
