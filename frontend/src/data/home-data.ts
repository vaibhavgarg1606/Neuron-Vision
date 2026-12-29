import { Eye, Layers3, SearchCheck } from "lucide-react";

export const highlights = [
  {
    title: "Architecture",
    description:
      "Switch between 2D and 3D to compare layer shapes and channel counts.",
    icon: Layers3,
  },
  {
    title: "Feature maps",
    description:
      "Select a layer to see which edges, textures and patterns activate its channels.",
    icon: Eye,
  },
  {
    title: "Explanations",
    description:
      "Use occlusion on digits and Grad-CAM on photographs to see which regions affect the result.",
    icon: SearchCheck,
  },
];
