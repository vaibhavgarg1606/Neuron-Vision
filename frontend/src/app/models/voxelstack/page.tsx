'use client';

import { useState } from 'react';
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

export default function VoxelStackPage() {
    return (
        <ModelExplorer
            model="vgg16"
            title="VGG16"
            description="Upload an image to see how a pretrained VGG16 classifies it. Step through its 13 convolutional and 3 fully connected layers, inspect real feature maps, and see Grad-CAM for any of the top predictions."
            renderInput={({ analyze, busy }) => <UploadInput analyze={analyze} busy={busy} />}
        />
    );
}
