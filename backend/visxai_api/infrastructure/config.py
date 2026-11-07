"""Filesystem locations and tunable limits for the model layer. Resolved lazily so importing this module needs no Django setup."""
import os

from django.conf import settings

_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MIB = 1024 * 1024


def mnist_weights_path() -> str:
    """Location of the trained MNIST weights written by `manage.py train_mnist`."""
    return os.path.join(settings.BASE_DIR, 'saved_models', 'mnist_cnn.pth')


def imagenet_labels_path() -> str:
    """Location of the ImageNet class-index -> synonyms JSON."""
    return os.path.join(_PACKAGE_DIR, 'imagenet_classes.json')


# --- Analysis store (in-memory, per process). Override any value with the matching NV_* Django setting. ---

def analysis_ttl_seconds() -> int:
    """Idle lifetime of an analysis; every access renews it."""
    return int(getattr(settings, 'NV_ANALYSIS_TTL_SECONDS', 900))


def analysis_max_total_bytes() -> int:
    """Upper bound for activation tensors held across all analyses."""
    return int(getattr(settings, 'NV_ANALYSIS_MAX_TOTAL_BYTES', 512 * MIB))


def analysis_max_count() -> int:
    return int(getattr(settings, 'NV_ANALYSIS_MAX_COUNT', 32))


def analysis_max_per_owner() -> int:
    return int(getattr(settings, 'NV_ANALYSIS_MAX_PER_OWNER', 4))


def analysis_reaper_interval_seconds() -> float:
    return float(getattr(settings, 'NV_ANALYSIS_REAPER_INTERVAL_SECONDS', 60))


# --- Uploads ---

def upload_max_bytes() -> int:
    return int(getattr(settings, 'NV_UPLOAD_MAX_BYTES', 10 * MIB))


def upload_max_pixels() -> int:
    """Decoded-size guard against decompression bombs."""
    return int(getattr(settings, 'NV_UPLOAD_MAX_PIXELS', 50_000_000))


# --- Anonymous ownership ---

def owner_cookie_name() -> str:
    return str(getattr(settings, 'NV_OWNER_COOKIE_NAME', 'nv_owner'))


def owner_cookie_path() -> str:
    """Must cover the path the browser uses: `/` also works behind the Next.js `/backend` proxy."""
    return str(getattr(settings, 'NV_OWNER_COOKIE_PATH', '/'))
