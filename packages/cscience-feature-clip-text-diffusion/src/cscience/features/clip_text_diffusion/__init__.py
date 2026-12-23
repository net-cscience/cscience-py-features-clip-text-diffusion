"""Gradient-guided OpenCLIP query reconstruction."""

from .connector import ClipTextDiffusionConnector
from .contracts import (
    CHECKPOINTS,
    ClipTextDiffusionConfig,
    DecodeOptions,
    DecodeResult,
    Edit,
    EmbeddingSpace,
)
from .datatypes import ClipTextDiffusionConversionProvider
from .feature import ClipTextDiffusionFeature

__all__ = [
    "CHECKPOINTS",
    "ClipTextDiffusionConfig",
    "ClipTextDiffusionConnector",
    "ClipTextDiffusionConversionProvider",
    "ClipTextDiffusionFeature",
    "DecodeOptions",
    "DecodeResult",
    "Edit",
    "EmbeddingSpace",
    "register",
]


def register(registry) -> None:
    """Register the provider class with a named Core feature registry."""
    registry.register("clip_text_diffusion", ClipTextDiffusionConversionProvider)
