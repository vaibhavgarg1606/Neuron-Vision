'use client';

import { useState } from 'react';
import { RotateCcw, ScanSearch } from 'lucide-react';
import DrawingCanvas from '@/components/DrawingCanvas';
import ModelExplorer from '@/components/explorer/ModelExplorer';

function DrawInput({ analyze, busy }: { analyze: (pixels: number[]) => void; busy: boolean }) {
    const [pixels, setPixels] = useState<number[] | null>(null);
    return (
        <div className="space-y-4">
            <DrawingCanvas onDraw={(values) => setPixels(values.some(Boolean) ? values : null)} />
            <button
                onClick={() => pixels && analyze(pixels)}
                disabled={busy || !pixels}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-500 py-3 font-bold text-black transition-colors hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
                {busy ? <RotateCcw className="h-4 w-4 animate-spin" /> : <ScanSearch className="h-4 w-4" />}
                {busy ? 'Predicting...' : 'Predict'}
            </button>
        </div>
    );
}

export default function MnistPage() {
    return (
        <ModelExplorer
            model="mnist"
            title="MNIST CNN"
            description="Draw a digit and watch a small convolutional network classify it. Explore its two convolution stages, the feature maps they produce, and which parts of your drawing the prediction depends on."
            renderInput={({ analyze, busy }) => <DrawInput analyze={analyze} busy={busy} />}
        />
    );
}
