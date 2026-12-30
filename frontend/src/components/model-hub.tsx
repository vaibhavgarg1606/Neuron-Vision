"use client";

import { useEffect, useRef, useState } from "react";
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

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [canScrollLeft, setCanScrollLeft] = useState(false);
  const [canScrollRight, setCanScrollRight] = useState(false);

  const updateScrollButtons = () => {
    const el = scrollRef.current;
    if (!el) return;
    setCanScrollLeft(el.scrollLeft > 0);
    setCanScrollRight(el.scrollLeft + el.clientWidth < el.scrollWidth - 1);
  };

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollLeft = 0;
    updateScrollButtons();
    const observer = new ResizeObserver(updateScrollButtons);
    observer.observe(el);
    return () => observer.disconnect();
  }, [activeCategory, search]);

  const scrollByAmount = (direction: "left" | "right") => {
    const el = scrollRef.current;
    if (!el) return;
    const step = (el.firstElementChild?.getBoundingClientRect().width ?? el.clientWidth) + parseFloat(getComputedStyle(el).columnGap);
    const amount = direction === "left" ? -step : step;
    el.scrollBy({ left: amount, behavior: "smooth" });
  };

  return (
    <div
      className={
        isOverlay
          ? "fixed inset-0 z-50 flex items-center justify-center bg-black/80 px-4 py-8 backdrop-blur-2xl"
          : "mx-auto w-full max-w-6xl px-6 pb-20"
      }
    >
      <GlassPanel
        intensity="high"
        className={`relative bg-[#070707]/90 p-5 sm:p-10 ${isOverlay ? "w-full max-w-6xl" : "w-full"
          }`}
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
            <div>
              <p className="text-xs uppercase tracking-[0.35em] text-white/50">
                Models by modality
              </p>
            </div>
            <div className="flex items-center gap-3">
              <div className="relative">
                <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-white/60" />
                <Input
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder="Search models"
                  aria-label="Search models"
                  className="w-full pl-10 sm:w-64"
                />
              </div>
            </div>
          </div>

          <div className="flex flex-wrap gap-3">
            {categoryOrder.map((category) => (
              <button
                key={category}
                onClick={() => setActiveCategory(category)}
                aria-pressed={activeCategory === category}
                className={`rounded-full px-5 py-2 text-sm uppercase tracking-[0.2em] transition ${activeCategory === category
                    ? "border border-white bg-white text-black"
                    : "border border-white/20 text-white/60 hover:text-white"
                  }`}
              >
                {category}
              </button>
            ))}
          </div>

          <div className="relative">
            {canScrollLeft && (
              <button
                onClick={() => scrollByAmount("left")}
                className="absolute left-0 top-16 z-20 -translate-y-1/2 rounded-full border border-white/20 bg-black/60 px-3 py-2 text-xs text-white/70 shadow-lg backdrop-blur hover:text-white"
                aria-label="Scroll left"
              >
                ‹
              </button>
            )}
            {canScrollRight && (
              <button
                onClick={() => scrollByAmount("right")}
                className="absolute right-0 top-16 z-20 -translate-y-1/2 rounded-full border border-white/20 bg-black/60 px-3 py-2 text-xs text-white/70 shadow-lg backdrop-blur hover:text-white"
                aria-label="Scroll right"
              >
                ›
              </button>
            )}

            <div
              ref={scrollRef}
              onScroll={updateScrollButtons}
              className="flex snap-x snap-mandatory gap-6 overflow-x-auto overflow-y-hidden pb-2 scrollbar-none"
            >
            {filteredModels.length === 0 ? (
                <div className="min-w-full rounded-2xl border border-white/10 bg-white/5 p-10 text-center text-white/60">
                No models match the query.
              </div>
            ) : (
                filteredModels.map((model) => {
                  const isPlanned = model.status === "planned";
                  return (
                <Card
                  key={model.name}
                      className="group relative flex flex-none basis-full snap-start flex-col wrap-anywhere bg-gradient-to-b from-white/5 to-white/0 p-4 sm:basis-[calc((100%-1.5rem)/2)] sm:p-6 lg:basis-[calc((100%-3rem)/3)]"
                >
                  <div className="mb-4 h-24 rounded-2xl border border-white/10 bg-gradient-to-br from-white/5 to-transparent transition duration-500 group-hover:rotate-1 group-hover:scale-105">
                    {model.slug === "voxelstack" && (
                      <svg viewBox="0 0 280 120" aria-hidden="true" className="h-full w-full" stroke="white">
                        <path d="M28 24 250 51 M28 96 250 69 M28 60 H250" strokeOpacity=".35" strokeDasharray="3 4" />
                        {[2, 2, 3, 3, 3].map((count, block) => {
                          const size = 76 - block * 12;
                          return (
                            <g key={block} transform={`translate(${28 + block * 44} 60) skewY(-18)`}>
                              {Array.from({ length: count }, (_, i) => (
                                <rect key={i} x={i * 6} y={-size / 2} width={size * 0.36} height={size}
                                  rx="2" fill={i === count - 1 ? "#383838" : "#161616"} strokeOpacity={i === count - 1 ? 0.95 : 0.55} />
                              ))}
                            </g>
                          );
                        })}
                        <path d="M237 48v24 M244 50v20 M251 54v12" strokeWidth="3" strokeLinecap="round" />
                      </svg>
                    )}
                    {model.slug === "mnist" && (
                      <svg viewBox="0 0 280 120" aria-hidden="true" className="h-full w-full">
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
                  <p className="text-xs uppercase tracking-[0.3em] text-white/45">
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
                      <p className="mt-3 flex-1 text-sm text-white/60">
                        {model.description}
                      </p>
                  <Button
                    variant="outline"
                    disabled={isPlanned}
                    onClick={() => router.push(`/models/${model.slug}`)}
                    className={`mt-6 w-full transition ${
                      isPlanned
                        ? "cursor-default bg-white/5 text-white/60"
                        : "bg-white/5 hover:border-white/40 focus-visible:ring-white/50"
                    }`}
                  >
                    {isPlanned ? "Planned" : "Launch"}
                  </Button>
                </Card>
                  );
                })
            )}
            </div>
          </div>
        </div>
      </GlassPanel>
    </div>
  );
}

