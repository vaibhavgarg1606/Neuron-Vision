'use client';

import { useState } from 'react';
import Image from 'next/image';
import { liteMode, samples, type Sample } from '@/lib/api/demo';
import { Box, RotateCcw } from 'lucide-react';
import ImageUpload from '@/components/ImageUpload';
import ModelExplorer from '@/components/explorer/ModelExplorer';

function UploadInput({ analyze, busy }: { analyze: (file: File) => void; busy: boolean }) {
    const [file, setFile] = useState<File | null>(null);
    return (
        <div className="space-y-4">
            <ImageUpload onImageSelect={setFile} />
            <button
                onClick={() => file && analyze(file)}
                disabled={busy || !file}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-500 py-3 font-bold text-black transition-colors hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
                {busy ? <RotateCcw className="h-4 w-4 animate-spin" /> : <Box className="h-4 w-4" />}
                {busy ? 'Predicting...' : 'Predict'}
            </button>
        </div>
    );
}

function DemoInput({ analyze, busy }: { analyze: (sample: Sample) => void; busy: boolean }) {
    const [selected, setSelected] = useState<Sample | null>(null);
    return (
        <div className="space-y-3">
            <p className="text-xs font-medium uppercase tracking-wider text-cyan-300">Precomputed examples</p>
            <div className="grid grid-cols-2 gap-2">
                {(Object.keys(samples) as Sample[]).map(sample => (
                    <button key={sample} disabled={busy} aria-pressed={selected === sample}
                        className="rounded-xl border border-white/15 p-2 text-sm hover:border-cyan-300 aria-pressed:border-cyan-400 aria-pressed:bg-cyan-400/10"
                        onClick={() => { setSelected(sample); analyze(sample); }}>
                        <Image src={`/vgg-demo/${sample}/input.png`} alt="" width={224} height={224} unoptimized className="mb-2 w-full rounded-lg" />
                        {samples[sample]}
                    </button>
                ))}
            </div>
            <p className="text-xs text-gray-400">Select an example to load its results. The basketball is a misclassification: compare the top five classes in Grad-CAM.</p>
        </div>
    );
}

export default function VoxelStackPage() {
    if (liteMode) return (
        <ModelExplorer model="vgg16" title="VGG16 demo"
            description="Explore recorded VGG16 predictions, all 16 layers, up to 16 maps per layer and final-layer Grad-CAM. Custom uploads are available in the full version."
            renderInput={ctx => <DemoInput {...ctx} />}
        />
    );
    return (
        <ModelExplorer
            model="vgg16"
            title="VGG16"
            description="Upload an image to see how a pretrained VGG16 classifies it. Step through its 13 convolutional and 3 fully connected layers, inspect real feature maps, and see Grad-CAM for any of the top predictions."
            renderInput={({ analyze, busy }) => <UploadInput analyze={analyze} busy={busy} />}
        />
    );
}
