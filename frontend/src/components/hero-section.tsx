"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { ScanEye } from "lucide-react";
import { GlassPanel } from "@/components/ui/glass-panel";
import { Button } from "@/components/ui/button";
import { WebGLGuard } from "@/components/ui/webgl-guard";
import { liteMode } from "@/lib/api/demo";

const DotShaderBackground = dynamic(
  () =>
    import("@/components/ui/dot-shader-background").then(
      (mod) => mod.DotScreenShader
    ),
  { ssr: false }
);

type Stat = {
  label: string;
  value: string;
};

type HeroSectionProps = {
  stats: Stat[];
};

export function HeroSection({ stats }: HeroSectionProps) {
  return (
    <section className="relative isolate flex min-h-[85vh] items-center justify-center overflow-hidden px-4 py-24 sm:px-6">
      <div className="absolute inset-0">
        <WebGLGuard decorative><DotShaderBackground /></WebGLGuard>
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-black/35 via-black/65 to-[#050505]" />
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_top,rgba(255,255,255,0.12),transparent_50%)]" />
      </div>

      <div className="relative z-10 mx-auto flex w-full max-w-5xl flex-col items-center text-center pointer-events-none">
        <GlassPanel className="w-full max-w-4xl rounded-[32px] p-6 sm:p-10">
          <p className="mb-6 inline-flex items-center gap-3 rounded-full border border-white/15 bg-white/5 px-5 py-2 text-xs uppercase tracking-[0.4em] text-white/70">
            <ScanEye className="h-4 w-4 text-cyan-300" />
            NeuroVision · Neural network explorer
          </p>
          <h1 className="text-4xl font-light leading-tight tracking-tight text-white sm:text-5xl lg:text-6xl">
            See how neural networks process an input
          </h1>
          <p className="mt-6 text-lg text-white/75 sm:text-xl">
            {liteMode ? "Draw a digit for live MNIST inference or explore recorded VGG16 examples." : "Draw a digit or upload an image."} Explore real architecture, feature maps and explanations, layer by layer.
          </p>
          <div className="mt-10 flex flex-wrap justify-center gap-4">
            <Button asChild size="lg" className="pointer-events-auto rounded-full border border-cyan-300/40 bg-cyan-400/15 text-cyan-100 hover:bg-cyan-400/25">
              <Link href="/selection">Explore models</Link>
            </Button>
            <Button asChild variant="ghost" size="lg" className="pointer-events-auto rounded-full border border-white/20 bg-white/5 hover:bg-white/15 hover:border-white/40">
              <Link href="/models/mnist">Try MNIST</Link>
            </Button>
          </div>
        </GlassPanel>

        <div className="mt-10 grid w-full gap-4 sm:grid-cols-3">
          {stats.map((stat) => (
            <GlassPanel
              key={stat.label}
              intensity="low"
              className="px-6 py-5 text-left"
            >
              <p className="text-xs uppercase tracking-[0.3em] text-white/55">
                {stat.label}
              </p>
              <p className="mt-2 text-2xl font-semibold text-white">
                {stat.value}
              </p>
            </GlassPanel>
          ))}
        </div>
      </div>
    </section>
  );
}

