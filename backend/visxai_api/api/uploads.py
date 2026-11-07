"""Validation and decoding of image uploads (multipart/form-data)."""
from typing import Any

from django.core.files.uploadedfile import UploadedFile
from PIL import Image, UnidentifiedImageError

from ..infrastructure import config
from .errors import ClientError

ALLOWED_FORMATS = frozenset({"PNG", "JPEG", "WEBP", "GIF", "BMP"})

# Multipart framing (boundaries, field headers, small text fields) on top of the file itself.
_MULTIPART_OVERHEAD_BYTES = 64 * 1024


class UploadError(ClientError):
    """Client-side upload problem (size, type, decoding)."""


def is_multipart(request: Any) -> bool:
    return (request.content_type or "").lower().startswith("multipart/")


def read_uploaded_image(request: Any, field: str = "image") -> Image.Image:
    """Validate the uploaded file in `field` and return it decoded as an RGB image.

    Checks, in order: declared body size, presence, file size, MIME type, real image format (Pillow sniffing,
    not the client's claim), pixel count, and that the data decodes.
    """
    max_bytes = config.upload_max_bytes()

    declared = request.META.get("CONTENT_LENGTH", "")
    if str(declared).isdigit() and int(declared) > max_bytes + _MULTIPART_OVERHEAD_BYTES:
        raise UploadError(f"Upload too large (limit {max_bytes // (1024 * 1024)} MB).", 413)

    upload = request.data.get(field)
    if not isinstance(upload, UploadedFile):
        raise UploadError(f"Missing '{field}' file field.", 400)
    if upload.size > max_bytes:
        raise UploadError(f"Upload too large (limit {max_bytes // (1024 * 1024)} MB).", 413)

    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if not content_type.startswith("image/"):
        raise UploadError("Unsupported file type: expected an image.", 415)

    try:
        image = Image.open(upload)
        if image.format not in ALLOWED_FORMATS:
            raise UploadError("Unsupported image format (use PNG, JPEG, WebP, GIF or BMP).", 415)
        width, height = image.size
        if width * height > config.upload_max_pixels():
            raise UploadError("Image dimensions too large.", 413)
        image.load()
        return image.convert("RGB")
    except UploadError:
        raise
    except Image.DecompressionBombError:
        raise UploadError("Image dimensions too large.", 413)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise UploadError("Could not decode image.", 400)


def extract_payload(request: Any) -> Any:
    """Request payload for the legacy `/api/models/...` routes.

    JSON requests return `request.data` untouched. Multipart requests return a plain dict of the form fields with
    `image` replaced by the validated, decoded image, which the adapters accept in place of a Base64 string.
    """
    if not is_multipart(request):
        return request.data
    payload = {key: value for key, value in request.data.items() if key != "image"}
    if "image" in request.data:
        payload["image"] = read_uploaded_image(request)
    return payload
