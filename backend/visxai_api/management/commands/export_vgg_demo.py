"""Generate self-contained VGG16 samples using the same services as the live API."""
import base64
import json
import math

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from PIL import Image, ImageDraw

from ...api.analysis_views import analysis_service, insights_service


def sample_image(name):
    image = Image.new("RGB", (512, 512), "#213243")
    draw = ImageDraw.Draw(image)
    bounds = (56, 56, 456, 456)
    if name == "clock":
        draw.ellipse(bounds, "#f5eee1", "#111827", 16)
        for tick in range(60):
            angle = tick * math.pi / 30
            draw.line([(256 + r * math.cos(angle), 256 + r * math.sin(angle))
                       for r in (155 if tick % 5 == 0 else 170, 178)], "#111827", 6 if tick % 5 == 0 else 2)
        draw.line([(168, 203), (256, 256), (378, 183)], "#111827", 14)
        draw.line([(256, 256), (286, 399)], "#e63946", 5)
        draw.ellipse((246, 246, 266, 266), "#e63946")
    else:
        draw.ellipse(bounds, "#eb762c", "#1e1612", 8)
        draw.line((56, 256, 456, 256), "#1e1612", 9)
        draw.line((256, 56, 256, 456), "#1e1612", 9)
        draw.arc((-125, 64, 188, 448), -64, 64, "#1e1612", 9)
        draw.arc((324, 64, 637, 448), 116, 244, "#1e1612", 9)
        image = image.rotate(24, fillcolor="#213243")
    return image.resize((256, 256), Image.Resampling.LANCZOS)


def write(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")


class Command(BaseCommand):
    help = "Export VGG16 demo assets to the Next.js public directory (full mode only)."

    def handle(self, *args, **options):
        if settings.DEPLOYMENT_MODE != "full":
            raise CommandError("Run the exporter in full mode with torchvision installed.")
        root = settings.BASE_DIR.parent / "frontend" / "public" / "vgg-demo"
        root.mkdir(parents=True, exist_ok=True)
        write(root / "architecture.json", analysis_service.architecture("vgg16"))
        for name in ("clock", "basketball"):
            folder = root / name
            folder.mkdir(exist_ok=True)
            image = sample_image(name)
            image.crop((16, 16, 240, 240)).save(folder / "input.png")
            summary = analysis_service.create("vgg16", image, "export")
            key = summary["analysis_id"]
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
