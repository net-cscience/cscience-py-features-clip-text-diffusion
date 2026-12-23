"""Public configuration, provenance and search results."""

from dataclasses import dataclass
from typing import Literal, Self

from cscience.features.api.config.config_base import ConfigBase
from pydantic import BaseModel, ConfigDict, Field, model_validator

CHECKPOINTS = {
    "ViT-B-32": "openai",
    "xlm-roberta-base-ViT-B-32": "laion5b_s13b_b90k",
}


@dataclass(frozen=True, slots=True)
class EmbeddingSpace:
    model_name: str
    pretrained: str


class ClipTextDiffusionConfig(ConfigBase):
    """Bind one Core namespace to one OpenCLIP model and device."""

    @classmethod
    def _default_namespace(cls) -> str:
        return "clip_text_diffusion"

    model_name: str = "ViT-B-32"
    pretrained: str = "openai"
    preferred_device: str = Field(default="cuda", pattern=r"^(cpu|cuda(:[0-9]+)?)$")
    force_device: bool = False

    @property
    def space(self) -> EmbeddingSpace:
        return EmbeddingSpace(self.model_name, self.pretrained)

    @model_validator(mode="after")
    def _check_pair(self) -> Self:
        if CHECKPOINTS.get(self.model_name) != self.pretrained:
            raise ValueError(f"Unsupported OpenCLIP checkpoint {self.space}")
        return self


class DecodeOptions(BaseModel):
    """Per-call settings. Explicit starts determine their own editable length."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    initial_text: str | None = None
    initial_token_ids: tuple[int, ...] | None = None
    length: int = Field(default=8, gt=0)
    seed: int = 0
    steps: int = Field(default=25, ge=0)
    candidates: int = Field(default=32, gt=0)
    vocab_chunk_size: int = Field(default=8192, gt=0)
    batch_size: int = Field(default=32, gt=0)
    method: Literal["gradient", "random"] = "gradient"
    stop_on_plateau: bool = True
    trace: bool = False

    @model_validator(mode="after")
    def _check_start(self) -> Self:
        if self.initial_text is not None and self.initial_token_ids is not None:
            raise ValueError("Choose either initial_text or initial_token_ids.")
        return self


@dataclass(frozen=True, slots=True)
class Edit:
    """Best proposal per step. Position is zero-based within the content."""

    step: int
    position: int
    old_id: int
    new_id: int
    predicted_gain: float | None
    measured_gain: float
    accepted: bool
    raw_score: float
    score: float | None
    evaluations: int
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class DecodeResult:
    """Scores refer to the returned string and the best raw content IDs separately."""

    text: str | None
    score: float | None
    raw_token_ids: tuple[int, ...]
    raw_score: float
    initial_token_ids: tuple[int, ...]
    initial_raw_score: float
    initial_score: float | None
    iterations: int
    stop_reason: Literal["budget", "plateau", "exhausted"]
    evaluations: int
    conversion_failures: int
    retokenized_changes: int
    trace: tuple[Edit, ...]
