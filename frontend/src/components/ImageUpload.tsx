'use client';

import { useState, useRef, useEffect } from 'react';
import { Upload, X } from 'lucide-react';
import Image from 'next/image';
import { cn } from '@/lib/utils';
import { MAX_UPLOAD_LABEL, validateImageFile } from '@/lib/upload-limits';

interface ImageUploadProps {
    onImageSelect: (file: File | null) => void;
    className?: string;
}

export default function ImageUpload({ onImageSelect, className }: ImageUploadProps) {
    const [preview, setPreview] = useState<string | null>(null);
    const [isDragging, setIsDragging] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const fileInputRef = useRef<HTMLInputElement>(null);

    // The preview is an object URL (no Base64); revoke it when replaced or on unmount.
    useEffect(() => {
        return () => {
            if (preview) URL.revokeObjectURL(preview);
        };
    }, [preview]);

    const handleFile = (file: File) => {
        const problem = validateImageFile(file);
        if (problem) {
            setError(problem);
            if (fileInputRef.current) fileInputRef.current.value = '';
            return;
        }

        setError(null);
        setPreview(URL.createObjectURL(file));
        onImageSelect(file);
    };

    const handleDrop = (e: React.DragEvent) => {
        e.preventDefault();
        setIsDragging(false);

        const file = e.dataTransfer.files[0];
        if (file) handleFile(file);
    };

    const handleDragOver = (e: React.DragEvent) => {
        e.preventDefault();
        setIsDragging(true);
    };

    const handleDragLeave = () => {
        setIsDragging(false);
    };

    const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0];
        if (file) handleFile(file);
    };

    const clearImage = () => {
        setPreview(null);
        onImageSelect(null);
        if (fileInputRef.current) {
            fileInputRef.current.value = '';
        }
    };

    return (
        <div className={cn("relative", className)}>
            {preview ? (
                <div className="relative rounded-xl overflow-hidden border border-white/10 bg-black/50">
                    <Image
                        unoptimized
                        width={320}
                        height={320}
                        src={preview}
                        alt="Preview"
                        className="h-auto w-full max-h-80 object-contain"
                    />
                    <button
                        onClick={clearImage}
                        aria-label="Remove image"
                        className="absolute top-2 right-2 p-2 rounded-full bg-black/50 hover:bg-black/70 text-white transition-colors"
                    >
                        <X className="w-4 h-4" />
                    </button>
                </div>
            ) : (
                <button
                    type="button"
                    onDrop={handleDrop}
                    onDragOver={handleDragOver}
                    onDragLeave={handleDragLeave}
                    onClick={() => fileInputRef.current?.click()}
                    className={cn(
                        "w-full rounded-xl border-2 border-dashed transition-all cursor-pointer flex flex-col items-center justify-center gap-3 p-6",
                        isDragging
                            ? "border-cyan-400 bg-cyan-400/10"
                            : "border-white/10 hover:border-white/20 bg-white/5"
                    )}
                >
                    <div className="w-12 h-12 rounded-full bg-white/10 flex items-center justify-center">
                        <Upload className="w-6 h-6 text-gray-400" />
                    </div>
                    <div className="text-center">
                        <p className="text-sm text-white mb-1">Drop image here or click to upload</p>
                        <p className="text-xs text-gray-500">PNG, JPG up to {MAX_UPLOAD_LABEL}</p>
                    </div>
                </button>
            )}
            {error && <p role="alert" className="mt-2 text-sm text-red-300">{error}</p>}
            <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleFileInput}
                className="hidden"
            />
        </div>
    );
}
