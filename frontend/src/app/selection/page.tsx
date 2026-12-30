import { ModelHub } from "@/components/model-hub";
import { availableModels } from "@/data/model-catalog";

export default function SelectionPage() {
  return (
    <main className="relative pb-16 text-white">
      <div className="pointer-events-none absolute inset-x-0 top-0 h-64 bg-gradient-to-b from-white/10 to-transparent blur-3xl" />
      <header className="relative mx-auto flex max-w-6xl flex-wrap items-end justify-between gap-6 px-6 pb-8 pt-4">
        <div className="space-y-4">
          <p className="text-xs uppercase tracking-[0.32em] text-white/55">NeuroVision model library</p>
          <h1 className="text-4xl font-semibold tracking-tight sm:text-5xl">Choose a model to explore</h1>
          <p className="max-w-2xl text-white/70 sm:text-lg">Start with MNIST or VGG16. Models marked as planned aren&apos;t available yet.</p>
        </div>
        <div className="hidden rounded-3xl border border-white/15 bg-white/5 px-6 py-4 lg:block">
          <p className="text-xs uppercase tracking-[0.3em] text-white/60">Available now</p>
          <p className="mt-2 text-3xl font-semibold">{availableModels().length} models</p>
        </div>
      </header>
      <ModelHub variant="page" />
    </main>
  );
}
