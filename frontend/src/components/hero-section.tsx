"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { ShieldCheck } from "lucide-react";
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
    <section className="relative isolate overflow-hidden px-4 pb-14 pt-1 sm:px-6 sm:pb-20">
      <div className="absolute inset-0">
        <WebGLGuard decorative><DotShaderBackground /></WebGLGuard>
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-black/35 via-black/65 to-[#050505]" />
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_top,rgba(255,255,255,0.12),transparent_50%)]" />
      </div>

      <div className="relative z-10 mx-auto flex w-full max-w-5xl flex-col items-center text-center pointer-events-none">
        <GlassPanel initial={false} data-testid="hero-panel" className="w-full max-w-4xl rounded-[32px] p-5 sm:p-10">
          <p className="mb-6 inline-flex items-center gap-3 rounded-full border border-white/15 bg-white/5 px-4 py-2 text-xs uppercase tracking-[0.2em] text-white/70 sm:px-5 sm:tracking-[0.4em]">
            <ShieldCheck className="h-4 w-4 shrink-0 text-white" />
            NeuroVision <span className="hidden sm:inline">· Model Visualization Toolkit</span>
          </p>
          <h1 className="text-balance text-3xl font-light leading-tight tracking-tight text-white min-[375px]:text-4xl sm:text-6xl lg:text-7xl">
            Visualize and Analyze Machine Learning Models
          </h1>
          <p className="mx-auto mt-6 max-w-2xl text-base text-white/75 sm:text-xl">
            {liteMode ? "Draw a digit or choose a photograph." : "Draw a digit or upload an image."} Follow it through the network to see which layers respond and what shapes the prediction.
          </p>
          <div className="mt-7 flex flex-wrap justify-center gap-3 sm:mt-10 sm:gap-4">
            <Button asChild variant="outline" size="lg" className="pointer-events-auto rounded-full border-white/30 bg-white/10 hover:border-white/50 hover:bg-white/15 focus-visible:ring-white/50">
              <Link href="/selection">View Models</Link>
            </Button>
            <Button asChild variant="outline" size="lg" className="pointer-events-auto rounded-full bg-white/5 hover:border-white/40 focus-visible:ring-white/50">
              <Link href="/models/mnist">Open Playground</Link>
            </Button>
          </div>
        </GlassPanel>

        <div className="mt-6 grid w-full grid-cols-2 gap-3 sm:mt-10 sm:gap-4 lg:grid-cols-4">
          {stats.map((stat) => (
            <GlassPanel
              key={stat.label}
              intensity="low"
              className="min-w-0 px-4 py-4 text-left sm:px-6 sm:py-5"
            >
              <p className="text-[10px] uppercase tracking-[0.15em] text-white/55 sm:text-xs sm:tracking-[0.3em]">
                {stat.label}
              </p>
              <p className="mt-2 text-lg font-semibold text-white sm:text-2xl">
                {stat.value}
              </p>
            </GlassPanel>
          ))}
        </div>
      </div>
    </section>
  );
}
