import Image from "next/image";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { liteMode } from "@/lib/api/demo";

export function HeroSection() {
  return (
    <section className="grid gap-8 border-b border-white/15 py-6 sm:py-9 lg:grid-cols-2 lg:gap-14">
      <div>
        <h1 className="text-balance text-4xl font-medium leading-[1.05] tracking-[-0.05em] sm:text-5xl lg:text-6xl">
          Inside a neural network
        </h1>
        <p className="mt-5 max-w-lg text-base leading-relaxed text-white/65 sm:text-lg">
          {liteMode ? "Draw a digit or choose a photograph." : "Draw a digit or upload a photograph."} Follow the input through each layer to see what shaped the prediction.
        </p>
        <div className="mt-6 flex flex-wrap items-center gap-5 text-sm font-medium">
          <Link href="/selection" className="inline-flex items-center gap-3 rounded-lg border border-white/40 bg-black px-4 py-3 text-white hover:border-white">
            Explore models <ArrowRight size={16} />
          </Link>
          <Link href="/models/mnist" className="py-2 text-white/75 underline-offset-4 hover:text-white hover:underline">Try MNIST</Link>
        </div>
      </div>
      <figure className="grid max-w-xl grid-cols-2 gap-x-2 gap-y-3">
        <Image src="/vgg-demo/panda/input.png" width={224} height={224} alt="Giant panda" priority unoptimized className="w-full rounded-l-lg grayscale" />
        <Image src="/vgg-demo/panda/preview.png" width={452} height={452} alt="Four VGG16 activation maps of the same panda" priority unoptimized className="w-full rounded-r-lg" />
        <figcaption className="col-span-2 flex justify-between gap-3 font-mono text-xs text-white/55">
          <span>VGG16 / Input</span><span>Feature maps</span>
        </figcaption>
      </figure>
    </section>
  );
}
