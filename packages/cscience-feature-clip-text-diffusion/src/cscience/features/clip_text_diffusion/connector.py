"""Public connector for stored OpenCLIP embeddings."""

from functools import partial

from cscience.features.api.connector.connector_base import ConnectorBase
from cscience.features.api.connector.function_connector import FunctionConnector
from cscience.features.api.datatypes.primitives_vectors.float_vector import FloatVector
from cscience.features.api.datatypes.primitives_vectors_batch.float_vector_batch import (
    FloatVectorBatch,
)
from cscience.features.api.feature.feature_info import FeatureInfo
from cscience.features.api.feature.service_info import ServiceInfo

from .contracts import ClipTextDiffusionConfig, DecodeOptions, DecodeResult, EmbeddingSpace
from .datatypes import ClipTextDiffusionConversionProvider, Decoded, DecodedBatch, Targets
from .feature import ClipTextDiffusionFeature


class ClipTextDiffusionConnector(ConnectorBase):
    def __init__(self, config: ClipTextDiffusionConfig | None = None) -> None:
        self.feature = ClipTextDiffusionFeature.get_instance(
            config or ClipTextDiffusionConfig.load_defaults()
        )
        super().__init__(ClipTextDiffusionConversionProvider(self.feature))

    def _operation(self, source, destination, options, space) -> FunctionConnector:
        return FunctionConnector(
            feature=self.feature,
            function=partial(
                self.feature.decode_batch, options=options or DecodeOptions(), space=space
            ),
            input_type=source,
            input_feature_type=Targets,
            output_feature_type=DecodedBatch,
            output_type=destination,
        )

    def decode(
        self,
        vector: list[float],
        *,
        options: DecodeOptions | None = None,
        space: EmbeddingSpace | None = None,
    ) -> DecodeResult:
        """Decode one vector, optionally verifying its checkpoint metadata."""
        operation = self._operation(FloatVector, Decoded, options, space)
        return operation(FloatVector(vector)).data()

    def decode_batch(
        self,
        vectors: dict[int, list[float]] | list[list[float]],
        *,
        options: DecodeOptions | None = None,
        space: EmbeddingSpace | None = None,
    ) -> dict[int, DecodeResult]:
        """Decode a keyed batch or list with the same initial settings for each target."""
        batch = FloatVectorBatch(dict(enumerate(vectors)) if isinstance(vectors, list) else vectors)
        operation = self._operation(FloatVectorBatch, DecodedBatch, options, space)
        return operation(batch).data()

    def get_feature_info(self) -> FeatureInfo:
        return self.feature.get_feature_info()

    @classmethod
    def get_service_info(cls) -> ServiceInfo:
        return ServiceInfo.from_connector(
            connector_type=cls,
            identifier="clip_text_diffusion",
            name="CLIP Text Diffusion",
            description="Search for reusable text from OpenCLIP vectors.",
        )
