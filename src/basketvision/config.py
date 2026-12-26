"""Validated YAML configuration for model selection and detector inference."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from basketvision.errors import BasketVisionError

DEFAULT_MODELS_CONFIG = Path("configs/models.yaml")


class ConfigError(BasketVisionError):
    """Raised when a configuration file is missing, malformed, or inconsistent."""


class Device(StrEnum):
    """Compute devices allowed on the Apple Silicon target; CUDA is excluded."""

    MPS = "mps"
    CPU = "cpu"


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class LicenseRecord(StrictConfig):
    code: str = Field(min_length=1)
    weights: str = Field(min_length=1)
    commercial_use: Literal["permitted", "restricted", "unknown"]
    notes: str = ""


class ApprovalRecord(StrictConfig):
    decision: str = Field(pattern=r"^D\d{3}$")
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")


class WeightsSource(StrictConfig):
    filename: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    url: str = Field(pattern=r"^https://")
    md5: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    size_bytes: int | None = Field(default=None, gt=0)
    # Roboflow packages only: provider model ID ("project/version") and the
    # pinned package ID that `models fetch` downloads with inference-models.
    provider_model_id: str | None = None
    provider_package_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class InferenceSettings(StrictConfig):
    device_priority: list[Device] = Field(min_length=1)
    # Exploratory recall-oriented floor, recorded with every run; not a tuned
    # operating point and not a calibrated probability.
    min_detection_confidence: float = Field(gt=0, lt=1)
    classes: list[str] = Field(min_length=1)
    # Boxes at or above this score count as confident ball evidence; those
    # between the floor and this value are candidates needing temporal
    # confirmation (D015). Recorded with every run; not a probability.
    confident_detection_confidence: float | None = Field(default=None, gt=0, lt=1)
    # Model input (height, width); None keeps the variant's native square size.
    input_shape: tuple[int, int] | None = None

    @model_validator(mode="after")
    def input_shape_is_positive(self) -> InferenceSettings:
        if self.input_shape is not None and min(self.input_shape) <= 0:
            raise ValueError("input_shape must contain positive integers")
        if (
            self.confident_detection_confidence is not None
            and self.confident_detection_confidence < self.min_detection_confidence
        ):
            raise ValueError(
                "confident_detection_confidence must not be below "
                "min_detection_confidence"
            )
        return self


class ModelEntry(StrictConfig):
    adapter: str = Field(min_length=1)
    variant: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    package: str | None = None
    approved: bool
    approval: ApprovalRecord | None = None
    license: LicenseRecord
    weights: WeightsSource
    inference: InferenceSettings

    @model_validator(mode="after")
    def approval_requires_record(self) -> ModelEntry:
        if self.approved and self.approval is None:
            raise ValueError("approved models must reference an approval decision")
        return self


class EncoderEntry(StrictConfig):
    """An appearance encoder: same acquisition rules as a detector, no classes."""

    variant: str = Field(min_length=1)  # architecture name in the `reid` package
    revision: str = Field(min_length=1)
    package: str | None = None
    approved: bool
    approval: ApprovalRecord | None = None
    license: LicenseRecord
    weights: WeightsSource
    device_priority: list[Device] = Field(min_length=1)

    @model_validator(mode="after")
    def approval_requires_record(self) -> EncoderEntry:
        if self.approved and self.approval is None:
            raise ValueError("approved encoders must reference an approval decision")
        return self


class ModelsConfig(StrictConfig):
    schema_version: Literal["1.0"]
    active_detector: str
    cache_dir: Path
    models: dict[str, ModelEntry] = Field(min_length=1)
    encoders: dict[str, EncoderEntry] = Field(default_factory=dict)

    @model_validator(mode="after")
    def active_detector_exists(self) -> ModelsConfig:
        if self.active_detector not in self.models:
            raise ValueError(
                f"active_detector '{self.active_detector}' is not defined in models"
            )
        if shared := self.models.keys() & self.encoders.keys():
            raise ValueError(f"keys used twice: {sorted(shared)}")
        for key in (*self.models, *self.encoders):
            if not Path(key).name == key or key in {".", ".."}:
                raise ValueError(f"model key '{key}' is not a safe directory name")
        return self

    def encoder(self, key: str) -> EncoderEntry:
        try:
            return self.encoders[key]
        except KeyError as exc:
            known = ", ".join(sorted(self.encoders)) or "none"
            raise ConfigError(
                f"Encoder '{key}' is not defined in the configuration (known: {known})."
            ) from exc

    def entry(self, model_key: str | None = None) -> tuple[str, ModelEntry]:
        key = model_key or self.active_detector
        try:
            return key, self.models[key]
        except KeyError as exc:
            known = ", ".join(sorted(self.models))
            raise ConfigError(
                f"Model '{key}' is not defined in the configuration (known: {known})."
            ) from exc


def load_models_config(path: str | Path = DEFAULT_MODELS_CONFIG) -> ModelsConfig:
    """Load and validate a models YAML file, failing fast on any problem."""
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(
            f"Unable to read model configuration '{config_path}': {exc}"
        ) from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in '{config_path}': {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError(f"Model configuration '{config_path}' must be a mapping.")
    try:
        return ModelsConfig.model_validate(payload)
    except ValidationError as exc:
        raise ConfigError(
            f"Invalid model configuration '{config_path}': {exc}"
        ) from exc
