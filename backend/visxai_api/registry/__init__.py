"""Model registry: registration and lookup of adapters by (case-insensitive) name."""
from .registry import ModelRegistry

# Process-wide registry, populated once at startup by `bootstrap.register_default_models`.
default_registry = ModelRegistry()

__all__ = ["ModelRegistry", "default_registry"]
