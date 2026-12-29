import Link from "next/link";
import { ArrowUpRight } from "lucide-react";
import { HeroSection } from "@/components/hero-section";
import { highlights } from "@/data/home-data";
import { availableModels } from "@/data/model-catalog";

export function HomeContent() {
  return (
    <main className="mx-auto max-w-6xl px-4 pb-16 sm:px-6">
      <HeroSection />
      <section className="py-8">
        <h2 className="text-2xl font-medium tracking-tight">Models</h2>
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          {availableModels().map(model => (
            <Link key={model.slug} href={`/models/${model.slug}`}
              className="group rounded-xl border border-white/15 bg-white/[0.025] p-5 transition-colors hover:border-white/40">
              <div className="flex items-center justify-between">
                <h3 className="text-xl font-medium">{model.name}</h3>
                <ArrowUpRight size={20} className="text-white/50 group-hover:text-white" />
              </div>
              <p className="mt-2 text-sm leading-relaxed text-white/65">{model.description}</p>
            </Link>
          ))}
        </div>
      </section>
      <section aria-label="Explorer features" className="grid gap-6 border-t border-white/15 pt-7 md:grid-cols-3">
        {highlights.map(item => (
          <div key={item.title}>
            <h2 className="flex items-center gap-2 font-medium"><item.icon size={18} />{item.title}</h2>
            <p className="mt-2 text-sm leading-relaxed text-white/60">{item.description}</p>
          </div>
        ))}
      </section>
    </main>
  );
}
