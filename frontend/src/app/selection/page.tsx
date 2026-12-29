import { ModelHub } from "@/components/model-hub";

export default function SelectionPage() {
  return (
    <main className="mx-auto max-w-6xl px-4 pb-16 pt-6 sm:px-6 sm:pt-9">
      <h1 className="mb-6 text-4xl font-medium tracking-tight">Models</h1>
      <ModelHub variant="page" />
    </main>
  );
}
