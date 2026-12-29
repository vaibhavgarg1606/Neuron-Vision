"use client";

import { useRouter } from "next/navigation";
import { ArrowLeft } from "lucide-react";
import { ModelHub } from "@/components/model-hub";

export default function SelectionPage() {
  const router = useRouter();

  return (
    <main className="relative min-h-screen bg-background text-white">
      <div className="pointer-events-none absolute inset-x-0 top-0 h-64 bg-gradient-to-b from-white/10 to-transparent blur-3xl" />
      <div className="relative mx-auto max-w-6xl px-4 sm:px-6 pt-8 pb-6 space-y-8">
        <button
          onClick={() => router.push("/demo")}
          className="inline-flex items-center gap-2 rounded-full border border-white/15 px-4 py-2 text-sm text-white/70 transition hover:text-white"
        >
          <ArrowLeft className="h-4 w-4" />
          Home
        </button>
        <div className="space-y-5">
          <div className="space-y-3">
            <h1 className="text-4xl font-semibold sm:text-5xl">
              Choose a model to explore
            </h1>
            <p className="max-w-2xl text-lg text-white/70">
              Two vision models are interactive today. The others are planned and
              cannot be launched yet.
            </p>
          </div>
        </div>
      </div>

      <div className="relative z-10 pb-24">
        <ModelHub variant="page" />
      </div>
    </main>
  );
}


