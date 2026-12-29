"use client";

import { useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowLeft, Clock, Search, X } from "lucide-react";
import {
  categoryOrder,
  modelCatalog,
  type ModelCategory,
} from "@/data/model-catalog";
import { GlassPanel } from "@/components/ui/glass-panel";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card } from "@/components/ui/card";
import { BlobVisual } from "@/components/visuals/blob-visual";
import { GridVisual } from "@/components/visuals/grid-visual";
import { ConstellationVisual } from "@/components/visuals/constellation-visual";
import { HelixVisual } from "@/components/visuals/helix-visual";
import { DualSphereVisual } from "@/components/visuals/dual-sphere-visual";
import { HyperplaneVisual } from "@/components/visuals/hyperplane-visual";
import { TreeVisual } from "@/components/visuals/tree-visual";
import { DataPlaneVisual } from "@/components/visuals/data-plane-visual";
import { CompassVisual } from "@/components/visuals/compass-visual";

type ModelHubProps = {
  onClose?: () => void;
  variant?: "overlay" | "page";
  backHref?: string;
  backLabel?: string;
};

export function ModelHub({
  onClose,
  variant = "overlay",
  backHref,
  backLabel = "Back to labs",
}: ModelHubProps) {
  const router = useRouter();
  const [activeCategory, setActiveCategory] = useState<ModelCategory>("Vision");
  const [search, setSearch] = useState("");

  const filteredModels = modelCatalog[activeCategory].filter((model) =>
    model.name.toLowerCase().includes(search.toLowerCase()) ||
    model.subtitle.toLowerCase().includes(search.toLowerCase()) ||
    model.type.toLowerCase().includes(search.toLowerCase())
  );

  const isOverlay = variant === "overlay";

  return (
    <div
      className={
        isOverlay
          ? "fixed inset-0 z-50 flex items-center justify-center bg-black/80 px-4 py-8 backdrop-blur-2xl"
          : "w-full"
      }
    >
      <GlassPanel
        intensity="high"
        className={isOverlay ? "relative max-h-full w-full max-w-6xl overflow-y-auto bg-[#070707] p-5 sm:p-10" : "border-0 bg-transparent shadow-none backdrop-blur-none"}
      >
        {isOverlay && onClose && (
          <Button
            variant="ghost"
            size="icon"
            onClick={onClose}
            className="absolute right-6 top-6 rounded-full border border-white/20 bg-white/5 text-white/70 hover:text-white"
            aria-label="Close model hub"
          >
            <X className="h-5 w-5" />
          </Button>
        )}

        {!isOverlay && (backHref || onClose) && (
          <div className="mb-6 flex items-center justify-between">
            {backHref ? (
              <Link href={backHref}>
                <Button variant="outline" className="gap-2 rounded-full border-white/15 text-white/70 hover:text-white">
                  <ArrowLeft className="h-4 w-4" />
                  {backLabel}
                </Button>
              </Link>
            ) : onClose ? (
              <Button
                variant="outline"
                onClick={onClose}
                className="gap-2 rounded-full border-white/15 text-white/70 hover:text-white"
              >
                <ArrowLeft className="h-4 w-4" />
                {backLabel}
              </Button>
            ) : null}
            <span className="text-xs uppercase tracking-[0.4em] text-white/40">
              Selection Hub
            </span>
          </div>
        )}
        <div className="flex flex-col gap-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap gap-1">
              {categoryOrder.map(category => (
                <button key={category} aria-pressed={activeCategory === category}
                  onClick={() => setActiveCategory(category)}
                  className="rounded-md border border-transparent px-3 py-2 text-sm text-white/60 hover:text-white aria-pressed:border-white/35 aria-pressed:bg-black aria-pressed:text-white">
                  {category}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-3">
              <div className="relative">
                <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-white/60" />
                <Input
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="Search models"
                  aria-label="Search models"
                  className="w-full rounded-lg pl-10 sm:w-64"
                />
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
            {filteredModels.length === 0 ? (
                <div className="col-span-full rounded-xl border border-white/10 p-10 text-center text-white/60">
                No models match the query.
              </div>
            ) : (
                filteredModels.map((model) => {
                  const isPlanned = model.status === "planned";
                  return (
                <Card
                  key={model.name}
                      hoverEffect={false}
                      className="flex flex-col rounded-xl border-white/15 bg-white/[0.025] p-5 shadow-none"
                >
                  <div className="mb-5 flex h-32 items-center justify-center overflow-hidden rounded-lg bg-black grayscale">
                    {model.slug === "voxelstack" && (
                      <div className="flex gap-1">
                        <Image src="/vgg-demo/panda/input.png" alt="" width={128} height={128} unoptimized />
                        <Image src="/vgg-demo/panda/preview.png" alt="" width={128} height={128} unoptimized />
                      </div>
                    )}
                    {model.slug === "mnist" && (
                      <svg viewBox="0 0 280 120" aria-hidden="true" className="h-full">
                        <path d="M22 32 Q54 22 80 28 L38 99 M130 43 L151 24 L138 98 M215 26 C190 49 189 80 251 67 M243 29 L230 98" stroke="white" strokeWidth="9" strokeLinecap="round" strokeLinejoin="round" fill="none" />
                      </svg>
                    )}
                    {model.name === "LatentMorph" && <BlobVisual />}
                    {model.name === "PatchFlow" && <GridVisual />}
                    {model.name === "Attentio Core" && <ConstellationVisual />}
                    {model.name === "ChronoCoil" && <HelixVisual />}
                    {model.name === "TransFlow" && <DualSphereVisual />}
                    {model.name === "HyperSector" && <HyperplaneVisual />}
                    {model.name === "FractalLogic" && <TreeVisual />}
                    {model.name === "SimpleFit" && <DataPlaneVisual />}
                    {model.name === "GridWalker" && <CompassVisual />}
                  </div>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="text-xs font-mono text-white/60">
                    {model.type}
                  </p>
                        {isPlanned && (
                          <span className="inline-flex items-center gap-1 rounded-full border border-white/15 bg-white/5 px-3 py-1 text-[10px] uppercase tracking-[0.25em] text-white/70">
                            <Clock className="h-3 w-3" />
                            Planned
                          </span>
                        )}
                      </div>
                  <h4 className="mt-3 text-2xl font-semibold text-white">
                    {model.name}
                  </h4>
                  <p className="text-sm text-white/55">{model.subtitle}</p>
                      <p className="mt-3 flex-1 text-sm leading-relaxed text-white/65">
                        {model.description}
                      </p>
                  <Button
                    variant="glass"
                        disabled={isPlanned}
                    onClick={() => {
                          if (!isPlanned) {
                      router.push(`/models/${model.slug}`);
                          }
                    }}
                        className={`mt-6 w-full rounded-lg transition ${
                          isPlanned
                            ? "cursor-default bg-white/5 text-white/60 hover:bg-white/5"
                            : "border-white/35 bg-black hover:border-white hover:bg-black"
                        }`}
                      >
                        {isPlanned ? "Planned" : "Explore"}
                  </Button>
                </Card>
                  );
                })
            )}
          </div>
        </div>
      </GlassPanel>
    </div>
  );
}

