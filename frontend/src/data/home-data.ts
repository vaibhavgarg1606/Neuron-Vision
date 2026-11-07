import { Eye, Layers3, SearchCheck } from "lucide-react";

export const highlights = [
  {
    title: "Real architecture",
    description:
      "Layer sequence, shapes and channel counts are read from the PyTorch model itself and shown in 2D or 3D.",
    icon: Layers3,
  },
  {
    title: "Real feature maps",
    description:
      "Select a layer to load its actual activations for your input. Nothing is pre-rendered.",
    icon: Eye,
  },
  {
    title: "Measured explanations",
    description:
      "Active-channel analysis, occlusion sensitivity and Grad-CAM, summarised in plain language from the numbers. No language models.",
    icon: SearchCheck,
  },
];
