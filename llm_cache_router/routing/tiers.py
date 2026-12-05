from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, field_validator

from llm_cache_router.routing.complexity import (
    ComplexityClassifier,
    ComplexityLevel,
    ComplexityResult,
)

if TYPE_CHECKING:
    from llm_cache_router.models import Message

AUTO_ROUTING_MODEL = "inferroute/auto"
ROUTING_POLICY_VERSION = "2b.1"

_ENV_SIMPLE_MODEL = "INFERROUTE_SIMPLE_MODEL"
_ENV_MODERATE_MODEL = "INFERROUTE_MODERATE_MODEL"
_ENV_COMPLEX_MODEL = "INFERROUTE_COMPLEX_MODEL"


class AutoRoutingError(ValueError):
    """Base error raised when automatic complexity-based routing cannot be resolved."""


class AutoRoutingConfigError(AutoRoutingError):
    """Raised when model tier configuration is missing, malformed, or invalid."""


class AutoRoutingNotConfiguredError(AutoRoutingError):
    """Raised when 'inferroute/auto' is requested without configured model tiers."""


class ModelTier(StrEnum):
    """Logical routing tiers mapped from query complexity levels."""

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


_COMPLEXITY_TO_TIER: dict[ComplexityLevel, ModelTier] = {
    ComplexityLevel.SIMPLE: ModelTier.SIMPLE,
    ComplexityLevel.MODERATE: ModelTier.MODERATE,
    ComplexityLevel.COMPLEX: ModelTier.COMPLEX,
}


def _validate_provider_model_target(value: str, field_label: str) -> str:
    cleaned = value.strip()
    if not cleaned or "/" not in cleaned:
        raise ValueError(f"{field_label} must use '<provider>/<model>' format (got {value!r})")
    provider_name, model_name = cleaned.split("/", 1)
    if not provider_name.strip() or not model_name.strip():
        raise ValueError(
            f"{field_label} must specify both non-empty provider and model in '<provider>/<model>' format"
        )
    return f"{provider_name.strip()}/{model_name.strip()}"


class ModelTierConfig(BaseModel):
    """Explicit provider/model assignments for SIMPLE, MODERATE, and COMPLEX tiers."""

    simple_model: str = Field(..., min_length=1)
    moderate_model: str = Field(..., min_length=1)
    complex_model: str = Field(..., min_length=1)

    @field_validator("simple_model", "moderate_model", "complex_model")
    @classmethod
    def _validate_target_format(cls, value: str, info: Any) -> str:
        return _validate_provider_model_target(value, str(info.field_name or "model_target"))

    def target_for_tier(self, tier: ModelTier) -> str:
        if tier == ModelTier.SIMPLE:
            return self.simple_model
        if tier == ModelTier.MODERATE:
            return self.moderate_model
        return self.complex_model

    def split_target(self, tier: ModelTier) -> tuple[str, str]:
        provider_name, model_name = self.target_for_tier(tier).split("/", 1)
        return provider_name, model_name

    def validate_against_providers(
        self, providers: Mapping[str, Mapping[str, Any]] | None = None
    ) -> None:
        """Verify all configured tier targets match registered providers and configured models."""
        import llm_cache_router.providers  # noqa: F401
        from llm_cache_router.providers.registry import registered_providers

        known_providers = set(registered_providers())
        for tier in (ModelTier.SIMPLE, ModelTier.MODERATE, ModelTier.COMPLEX):
            provider_name, model_name = self.split_target(tier)
            if provider_name not in known_providers:
                raise AutoRoutingConfigError(
                    f"Tier '{tier.value}' targets unsupported provider '{provider_name}'. "
                    f"Registered providers: {sorted(known_providers)}"
                )
            if providers is not None:
                if provider_name not in providers:
                    raise AutoRoutingConfigError(
                        f"Tier '{tier.value}' targets provider '{provider_name}', "
                        "which is not configured in router providers"
                    )
                configured_models = [str(m) for m in providers[provider_name].get("models", [])]
                if model_name not in configured_models:
                    raise AutoRoutingConfigError(
                        f"Tier '{tier.value}' targets model '{model_name}' for provider "
                        f"'{provider_name}', which is not registered in configured models "
                        f"{configured_models}"
                    )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ModelTierConfig:
        """Load ModelTierConfig from environment variables; raises if any tier is missing."""
        source = os.environ if env is None else env
        raw_values = {
            _ENV_SIMPLE_MODEL: source.get(_ENV_SIMPLE_MODEL, "").strip(),
            _ENV_MODERATE_MODEL: source.get(_ENV_MODERATE_MODEL, "").strip(),
            _ENV_COMPLEX_MODEL: source.get(_ENV_COMPLEX_MODEL, "").strip(),
        }
        missing = [env_key for env_key, val in raw_values.items() if not val]
        if missing:
            raise AutoRoutingConfigError(
                "Incomplete automatic model tier configuration; missing environment variable(s): "
                f"{', '.join(missing)}"
            )
        return cls(
            simple_model=raw_values[_ENV_SIMPLE_MODEL],
            moderate_model=raw_values[_ENV_MODERATE_MODEL],
            complex_model=raw_values[_ENV_COMPLEX_MODEL],
        )


def optional_model_tiers_from_env(env: Mapping[str, str] | None = None) -> ModelTierConfig | None:
    """Return ModelTierConfig when all tier env vars are set, None if all unset, error if partial."""
    source = os.environ if env is None else env
    raw_values = {
        _ENV_SIMPLE_MODEL: source.get(_ENV_SIMPLE_MODEL, "").strip(),
        _ENV_MODERATE_MODEL: source.get(_ENV_MODERATE_MODEL, "").strip(),
        _ENV_COMPLEX_MODEL: source.get(_ENV_COMPLEX_MODEL, "").strip(),
    }
    present_count = sum(1 for val in raw_values.values() if val)
    if present_count == 0:
        return None
    return ModelTierConfig.from_env(source)


class RoutingDecision(BaseModel):
    """Structured explanation of an automatic tier routing selection."""

    requested_model: str
    resolved_model: str
    selected_provider: str
    provider_model_key: str
    complexity_score: int = Field(..., ge=0, le=100)
    complexity_level: ComplexityLevel
    selected_tier: ModelTier
    classifier_version: str
    routing_policy_version: str = ROUTING_POLICY_VERSION
    reasons: list[str] = Field(default_factory=list)


class TierRoutingPolicy:
    """Maps ComplexityResult decisions to configured provider/model tier targets."""

    def __init__(
        self,
        tiers: ModelTierConfig,
        *,
        classifier: ComplexityClassifier | None = None,
        providers: Mapping[str, Mapping[str, Any]] | None = None,
        policy_version: str = ROUTING_POLICY_VERSION,
    ) -> None:
        tiers.validate_against_providers(providers)
        self.tiers = tiers
        self.classifier = classifier or ComplexityClassifier()
        self.policy_version = policy_version

    def resolve_complexity(
        self,
        result: ComplexityResult,
        *,
        requested_model: str = AUTO_ROUTING_MODEL,
    ) -> RoutingDecision:
        """Convert an already-computed ComplexityResult into a concrete RoutingDecision."""
        tier = _COMPLEXITY_TO_TIER[result.level]
        provider_name, model_name = self.tiers.split_target(tier)
        return RoutingDecision(
            requested_model=requested_model,
            resolved_model=model_name,
            selected_provider=provider_name,
            provider_model_key=f"{provider_name}/{model_name}",
            complexity_score=result.score,
            complexity_level=result.level,
            selected_tier=tier,
            classifier_version=result.classifier_version,
            routing_policy_version=self.policy_version,
            reasons=list(result.reasons),
        )

    def decide(
        self,
        messages: Sequence[Message] | Any,
        *,
        requested_model: str = AUTO_ROUTING_MODEL,
    ) -> RoutingDecision:
        """Classify messages once and return the resolved RoutingDecision."""
        complexity_result = self.classifier.classify(messages)
        return self.resolve_complexity(complexity_result, requested_model=requested_model)
