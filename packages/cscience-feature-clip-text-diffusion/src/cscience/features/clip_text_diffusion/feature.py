"""Core feature lifecycle and keyed decoding."""

from typing import Self

import torch
from cscience.features.api.feature.feature_base import FeatureBase
from cscience.features.api.feature.feature_info import FeatureInfo

from .contracts import ClipTextDiffusionConfig, DecodeOptions, EmbeddingSpace
from .datatypes import DecodedBatch, Targets
from .encoder import OpenClipEncoder
from .search import optimize


class ClipTextDiffusionFeature(FeatureBase["ClipTextDiffusionFeature", ClipTextDiffusionConfig]):
    @classmethod
    def get_instance(cls, config: ClipTextDiffusionConfig, init_if_missing: bool = True) -> Self:
        if config.namespace == "core":
            raise ValueError("The namespace 'core' is reserved.")
        # Core caches globally by namespace alone, even across feature classes.
        instance = super().get_instance(config.model_copy(deep=True), init_if_missing)
        if not isinstance(instance, cls) or instance._settings != config.model_dump():
            raise ValueError(
                f"Namespace {config.namespace!r} already has a different configuration."
            )
        return instance

    @torch.inference_mode(False)
    def _initialize(self, config: ClipTextDiffusionConfig) -> None:
        self._settings = config.model_dump()
        self._space = config.space
        self._encoder = OpenClipEncoder.load(config)

    @torch.inference_mode(False)
    def decode_batch(
        self, targets: Targets, *, options: DecodeOptions, space: EmbeddingSpace | None
    ) -> DecodedBatch:
        if space is not None and space != self._space:
            raise ValueError(f"Target space {space} does not match {self._space}.")
        targets.assert_length(self._encoder.dimension)
        return DecodedBatch(
            {
                key: optimize(self._encoder, vector.to(self._encoder.device, copy=True), options)
                for key, vector in targets.ordered_items()
            }
        )

    def get_feature_info(self) -> FeatureInfo:
        return FeatureInfo(
            namespace=self.config.namespace,
            feature_type=type(self).__name__,
            model_name=self._space.model_name,
            device=str(self._encoder.device),
            configuration=self._settings.copy(),
        )
