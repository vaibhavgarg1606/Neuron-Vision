import Link from "next/link";
import { ArrowUpRight } from "lucide-react";
import { HeroSection } from "@/components/hero-section";
import { highlights } from "@/data/home-data";
import { availableModels } from "@/data/model-catalog";
import { liteMode, samples } from "@/lib/api/demo";
import { Card } from "@/components/ui/card";

export function HomeContent() {
  const models = availableModels();
  const stats = [
    { label: "Models", value: `${models.length} available` },
    { label: "Views", value: "2D & 3D" },
    { label: "MNIST", value: "Live input" },
    { label: "VGG16", value: liteMode ? `${Object.keys(samples).length} photos` : "Upload" },
  ];
  return (
    <main className="pb-20 text-white">
      <HeroSection stats={stats} />
      <section className="mx-auto max-w-6xl px-4 sm:px-6">
        <p className="text-center text-xs uppercase tracking-[0.4em] text-white/50">Core features</p>
        <h2 className="mt-4 text-center text-3xl font-semibold tracking-tight sm:text-4xl">Explore NeuroVision</h2>
        <div className="mt-9 grid gap-6 md:grid-cols-3">
          {highlights.map(item => (
            <Card key={item.title} hoverEffect={false} className="bg-[#0b0b0b] lg:p-8">
              <item.icon size={36} strokeWidth={1.5} />
              <h3 className="mt-6 text-xl font-semibold lg:text-2xl">{item.title}</h3>
              <p className="mt-3 text-white/65">{item.description}</p>
            </Card>
          ))}
        </div>
      </section>
      <section className="mx-auto mt-16 max-w-6xl px-4 sm:px-6">
        <p className="text-center text-xs uppercase tracking-[0.4em] text-white/50">Datasets &amp; experiments</p>
        <h2 className="mt-4 text-center text-3xl font-semibold tracking-tight sm:text-4xl">Hands-on labs</h2>
        <div className="mt-9 grid gap-6 md:grid-cols-2">
          {models.map(model => (
            <Link key={model.slug} href={`/models/${model.slug}`}
              className="group rounded-3xl border border-white/10 bg-[#0b0b0b] p-6 transition-colors hover:border-white/40 lg:p-8">
              <div className="flex items-center justify-between">
                <h3 className="text-xl font-medium">{model.name}</h3>
                <ArrowUpRight size={20} className="text-white/50 group-hover:text-white" />
              </div>
              <p className="mt-2 text-sm leading-relaxed text-white/65">{model.description}</p>
            </Link>
          ))}
        </div>
      </section>
    </main>
  );
}
