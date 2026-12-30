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
            <p className="text-sm text-white/70">Choose a photograph</p>
            <div className="grid grid-cols-4 gap-2 sm:grid-cols-6 lg:grid-cols-4">
                {(Object.keys(samples) as Sample[]).map(sample => (
                    <button key={sample} disabled={busy} aria-pressed={selected === sample}
                        title={samples[sample].label}
                        className="overflow-hidden rounded-md ring-white/90 ring-offset-2 ring-offset-black transition-opacity hover:opacity-80 aria-pressed:ring-2"
                        onClick={() => { setSelected(sample); analyze(sample); }}>
                        <Image src={`/vgg-demo/${sample}/input.png`} alt={samples[sample].label} width={224} height={224} unoptimized className="aspect-square w-full" />
                    </button>
                ))}
            </div>
            {selected && (
                <figure className="mx-auto max-w-56 pt-2">
                    <Image src={`/vgg-demo/${selected}/input.png`} alt={samples[selected].label} width={224} height={224} unoptimized className="w-full rounded-lg" />
                    <figcaption className="mt-2 flex justify-between gap-2 text-xs text-white/70">
                        {samples[selected].label}
                        <a className="underline underline-offset-2" href={`https://images.unsplash.com/photo-${samples[selected].photo}`} target="_blank" rel="noreferrer">Unsplash</a>
                    </figcaption>
                </figure>
            )}
        </div>
    );
}

export default function VoxelStackPage() {
    if (liteMode) return (
        <ModelExplorer model="vgg16" title="VGG16"
            description="Select a photo to explore its precomputed prediction, feature maps and Grad-CAM for the top five classes. Custom uploads are available in the full version."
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
