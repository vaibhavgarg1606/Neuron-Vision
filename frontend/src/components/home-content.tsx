import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { HeroSection } from "@/components/hero-section";
import { highlights } from "@/data/home-data";
import { availableModels, plannedModels } from "@/data/model-catalog";

type HomeContentProps = {
  showHero?: boolean;
};

export function HomeContent({ showHero = true }: HomeContentProps) {
  const available = availableModels();
  const planned = plannedModels();
  const stats = [
    { label: "Interactive models", value: String(available.length) },
    { label: "Architecture views", value: "2D & 3D" },
    { label: "Insights", value: "3 methods" },
  ];

  return (
    <div className="min-h-screen bg-[#050505] text-white">
      {showHero && <HeroSection stats={stats} />}

      <section className="px-6 py-20">
        <div className="mx-auto max-w-6xl">
          <p className="text-xs uppercase tracking-[0.4em] text-cyan-300/70">
            What you can do
          </p>
          <h2 className="mt-3 max-w-2xl text-3xl font-semibold tracking-tight sm:text-4xl">
            Look inside a network instead of trusting its output.
          </h2>
          <div className="mt-12 grid gap-10 md:grid-cols-3">
            {highlights.map((item) => (
              <div key={item.title} className="group border-t border-white/10 pt-6 transition-colors hover:border-cyan-400/50">
                <item.icon className="h-7 w-7 text-cyan-300 transition-transform duration-300 group-hover:scale-110" />
                <h3 className="mt-5 text-xl font-semibold">{item.title}</h3>
                <p className="mt-2 text-white/60">{item.description}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="px-6 pb-24">
        <div className="mx-auto max-w-6xl">
          <p className="text-xs uppercase tracking-[0.4em] text-cyan-300/70">
            Models
          </p>
          <div className="mt-6 grid gap-4 md:grid-cols-2">
            {available.map((model) => (
              <Link
                key={model.slug}
                href={`/models/${model.slug}`}
                className="group flex items-center justify-between gap-6 rounded-3xl border border-white/10 bg-white/[0.03] p-8 transition-all duration-300 hover:-translate-y-0.5 hover:border-cyan-400/40 hover:bg-white/[0.06] hover:shadow-[0_0_40px_rgba(34,211,238,0.08)]"
              >
                <div>
                  <p className="text-xs uppercase tracking-[0.3em] text-white/45">
                    {model.type}
                  </p>
                  <h3 className="mt-2 text-2xl font-semibold">{model.name}</h3>
                  <p className="mt-2 text-white/60">{model.description}</p>
                </div>
                <ArrowRight className="h-6 w-6 shrink-0 text-white/40 transition-all group-hover:translate-x-1 group-hover:text-cyan-300" />
              </Link>
            ))}
          </div>
          <p className="mt-6 text-sm text-white/45">
            Planned, not yet implemented:{" "}
            {planned.map((model) => model.name).join(", ")}.{" "}
            <Link href="/selection" className="text-white/70 underline-offset-4 hover:text-white hover:underline">
              See the full list
            </Link>
          </p>
        </div>
      </section>
    </div>
  );
}
