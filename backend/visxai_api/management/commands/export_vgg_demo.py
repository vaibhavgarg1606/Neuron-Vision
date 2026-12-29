"""Generate self-contained VGG16 samples using the same services as the live API."""
import base64
import json
from io import BytesIO
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from PIL import Image, ImageOps

from ...api.analysis_views import analysis_service, insights_service


def write(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")


class Command(BaseCommand):
    help = "Export VGG16 demo assets to the Next.js public directory (full mode only)."

    def add_arguments(self, parser):
        parser.add_argument("--photos", type=Path, help="Directory of square Unsplash JPEGs named <photo-id>.jpg")

    def handle(self, *args, **options):
        if settings.DEPLOYMENT_MODE != "full":
            raise CommandError("Run the exporter in full mode with torchvision installed.")
        root = settings.BASE_DIR.parent / "frontend" / "public" / "vgg-demo"
        root.mkdir(parents=True, exist_ok=True)
        write(root / "architecture.json", analysis_service.architecture("vgg16"))
        samples = json.loads((root.parents[1] / "src/data/vgg-samples.json").read_text(encoding="utf-8"))
        for name, sample in samples.items():
            folder = root / name
            folder.mkdir(exist_ok=True)
            path = folder / "input.png"
            if options["photos"]:
                with Image.open(options["photos"] / f"{sample['photo']}.jpg") as photo:
                    resized = ImageOps.fit(photo.convert("RGB"), (256, 256), Image.Resampling.BILINEAR)
                    resized.crop((16, 16, 240, 240)).save(path)
            # The ImageNet transform center-crops 256 to 224. Preserve the exact pixels shown under Grad-CAM.
            with Image.open(path) as crop:
                image = ImageOps.expand(crop.convert("RGB"), border=16)
            summary = analysis_service.create("vgg16", image, "export")
            key = summary["analysis_id"]
            if name == "panda":
                preview = Image.new("L", (452, 452))
                for index, (layer, channel) in enumerate(((1, 7), (2, 2), (3, 3), (6, 0))):
                    raw = analysis_service.render_channel(key, "export", f"conv_{layer}", channel)
                    with Image.open(BytesIO(raw)) as feature:
                        preview.paste(feature.resize((224, 224)), (index % 2 * 228, index // 2 * 228))
                preview.save(folder / "preview.png")
            demo_id = f"demo-{name}"
            summary.update(analysis_id=demo_id, expires_in_seconds=0)
            overview = insights_service.overview(key, "export")
            write(folder / "overview.json", dict(overview, analysis_id=demo_id))
            last_conv = next(layer["layer_id"] for layer in reversed(summary["layers"]) if layer["gradcam_eligible"])
            for layer in summary["layers"]:
                lid = layer["layer_id"]
                layer["gradcam_eligible"] = lid == last_conv
                insights = insights_service.layer(key, "export", lid)
                write(folder / f"{lid}-insights.json", dict(insights, analysis_id=demo_id))
                page = analysis_service.list_feature_maps(key, "export", lid, 0, 16)
                page.update(analysis_id=demo_id, next_offset=None, previews={})
                for item in page["feature_maps"]:
                    item["image_url"] = self.png(key, lid, item["channel"])
                for order in insights["stats"]["ranking"].values():
                    for channel in order[:8]:
                        if channel >= 16:
                            page["previews"][channel] = self.png(key, lid, channel)
                write(folder / f"{lid}-maps.json", page)
            for prediction in summary["prediction"]["probabilities"][:5]:
                idx = prediction["class_idx"]
                cam = insights_service.gradcam(key, "export", last_conv, idx)
                write(folder / f"{last_conv}-{idx}.json", dict(cam, analysis_id=demo_id))
            write(folder / "summary.json", summary)
            analysis_service.delete(key, "export")
            self.stdout.write(f"{name}: {summary['prediction']['top_class']}")

    @staticmethod
    def png(key, lid, channel):
        raw = analysis_service.render_channel(key, "export", lid, channel)
        return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
