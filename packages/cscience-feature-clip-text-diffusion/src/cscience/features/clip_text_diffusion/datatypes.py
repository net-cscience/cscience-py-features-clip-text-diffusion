"""Typed Core boundaries. Converters never retain a particular model or device."""

import torch
from cscience.features.api.conversion.conversion_provider_base import ConversionProviderBase
from cscience.features.api.conversion.converter import Converter
from cscience.features.api.datatypes.base.datatype_base import DatatypeBase
from cscience.features.api.datatypes.base.structural.batch_base import BatchBase
from cscience.features.api.datatypes.base.structural.embedding_base import EmbeddingBase
from cscience.features.api.datatypes.base.structural.vector_batch_base import VectorBatchBase
from cscience.features.api.datatypes.primitives_vectors.float_vector import FloatVector
from cscience.features.api.datatypes.primitives_vectors_batch.float_vector_batch import (
    FloatVectorBatch,
)
from torch import Tensor

from .contracts import DecodeResult


class DiffusionDatatype[T](DatatypeBase[T]):
    namespace = "clip_text_diffusion"


class Targets(VectorBatchBase[Tensor], EmbeddingBase, DiffusionDatatype[dict[int, Tensor]]):
    """A batch of unit vectors in Core's canonical source order."""

    def __init__(self, data: dict[int, Tensor]) -> None:
        self._validate_vector_batch_mapping(data)
        super().__init__(data)

    @classmethod
    def from_batch(cls, batch: FloatVectorBatch) -> "Targets":
        # Normalize in float64 before casting, including very small input magnitudes.
        matrix = torch.tensor(batch.ordered_values(), dtype=torch.float64)
        scale = matrix.abs().amax(dim=1, keepdim=True)
        if not torch.isfinite(scale).all() or (scale == 0).any():
            raise ValueError("Targets must contain finite, nonzero vectors.")
        unit = torch.nn.functional.normalize(matrix / scale, dim=1).float()
        return cls(dict(zip(batch.ordered_keys(), unit.unbind(), strict=True)))

    @classmethod
    def from_vector(cls, vector: FloatVector) -> "Targets":
        return cls.from_batch(FloatVectorBatch({0: vector.data()}))


class Decoded(DiffusionDatatype[DecodeResult]):
    """One decoded query."""


class DecodedBatch(BatchBase[DecodeResult], DiffusionDatatype[dict[int, DecodeResult]]):
    def __init__(self, data: dict[int, DecodeResult]) -> None:
        self._validate_batch_mapping(data)
        super().__init__(data)

    def single(self) -> Decoded:
        if self.batch_size() != 1:
            raise ValueError("Expected exactly one decoded query.")
        return Decoded(self.ordered_values()[0])


class ClipTextDiffusionConversionProvider(ConversionProviderBase):
    def register_converters(self) -> list[Converter]:
        return [
            Converter("diffusion_target", self._feature, Targets.from_vector, FloatVector, Targets),
            Converter(
                "diffusion_targets", self._feature, Targets.from_batch, FloatVectorBatch, Targets
            ),
            Converter(
                "diffusion_single", self._feature, DecodedBatch.single, DecodedBatch, Decoded
            ),
            Converter("diffusion_batch", self._feature, lambda x: x, DecodedBatch, DecodedBatch),
        ]
