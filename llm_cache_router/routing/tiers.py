from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, field_validator

from llm_cache_router.cost.estimator import RequestCostEstimator
from llm_cache_router.pricing.manager import PricingManager, get_pricing_manager
from llm_cache_router.routing.complexity import (
    ComplexityClassifier,
    ComplexityLevel,
    ComplexityResult,
)

if TYPE_CHECKING:
    from llm_cache_router.models import Message

AUTO_ROUTING_MODEL = "inferroute/auto"
ROUTING_POLICY_VERSION = "2c.1"

_ENV_SIMPLE_MODEL = "INFERROUTE_SIMPLE_MODEL"
_ENV_MODERATE_MODEL = "INFERROUTE_MODERATE_MODEL"
_ENV_COMPLEX_MODEL = "INFERROUTE_COMPLEX_MODEL"
_ENV_SIMPLE_FALLBACKS = "INFERROUTE_SIMPLE_FALLBACK_MODELS"
_ENV_MODERATE_FALLBACKS = "INFERROUTE_MODERATE_FALLBACK_MODELS"
_ENV_COMPLEX_FALLBACKS = "INFERROUTE_COMPLEX_FALLBACK_MODELS"
_ENV_SELECTION_POLICY = "INFERROUTE_SELECTION_POLICY"
_ENV_UNKNOWN_PRICING_POLICY = "INFERROUTE_UNKNOWN_PRICING_POLICY"


class AutoRoutingError(ValueError):
    """Base error raised when automatic complexity-based routing cannot be resolved."""


class AutoRoutingConfigError(AutoRoutingError):
    """Raised when model tier or cost policy configuration is missing, malformed, or invalid."""


class AutoRoutingNotConfiguredError(AutoRoutingError):
    """Raised when 'inferroute/auto' is requested without configured model tiers."""


class ModelTier(StrEnum):
    """Logical routing tiers mapped from query complexity levels."""

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class TierSelectionPolicy(StrEnum):
    """Candidate selection strategy within a resolved complexity tier."""

    PRIMARY = "primary"
    PRIMARY_FIRST = "primary_first"
    LOWEST_ESTIMATED_COST = "lowest_estimated_cost"


class UnknownPricingPolicy(StrEnum):
    """Handling for eligible candidates whose pricing is missing or untrusted."""

    PREFER_PRIMARY = "prefer_primary"
    EXCLUDE_UNKNOWN = "exclude_unknown"
    ERROR_ON_UNKNOWN = "error_on_unknown"


_COMPLEXITY_TO_TIER: dict[ComplexityLevel, ModelTier] = {
    ComplexityLevel.SIMPLE: ModelTier.SIMPLE,
    ComplexityLevel.MODERATE: ModelTier.MODERATE,
    ComplexityLevel.COMPLEX: ModelTier.COMPLEX,
}


def _split_csv_env(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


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
    """Explicit provider/model assignments and policies for SIMPLE, MODERATE, and COMPLEX tiers."""

    simple_model: str = Field(..., min_length=1)
    simple_fallback_models: list[str] = Field(default_factory=list)
    moderate_model: str = Field(..., min_length=1)
    moderate_fallback_models: list[str] = Field(default_factory=list)
    complex_model: str = Field(..., min_length=1)
    complex_fallback_models: list[str] = Field(default_factory=list)
    selection_policy: TierSelectionPolicy = TierSelectionPolicy.PRIMARY
    unknown_pricing_policy: UnknownPricingPolicy = UnknownPricingPolicy.PREFER_PRIMARY

    @field_validator("simple_model", "moderate_model", "complex_model")
    @classmethod
    def _validate_target_format(cls, value: str, info: Any) -> str:
        return _validate_provider_model_target(value, str(info.field_name or "model_target"))

    @field_validator(
        "simple_fallback_models", "moderate_fallback_models", "complex_fallback_models"
    )
    @classmethod
    def _validate_fallback_targets(cls, values: list[str], info: Any) -> list[str]:
        label = str(info.field_name or "fallback_models")
        return [_validate_provider_model_target(item, label) for item in values]

    def target_for_tier(self, tier: ModelTier) -> str:
        if tier == ModelTier.SIMPLE:
            return self.simple_model
        if tier == ModelTier.MODERATE:
            return self.moderate_model
        return self.complex_model

    def fallbacks_for_tier(self, tier: ModelTier) -> list[str]:
        if tier == ModelTier.SIMPLE:
            return list(self.simple_fallback_models)
        if tier == ModelTier.MODERATE:
            return list(self.moderate_fallback_models)
        return list(self.complex_fallback_models)

    def candidates_for_tier(self, tier: ModelTier) -> list[str]:
        """Return deduplicated ordered candidates `[primary, *fallbacks]` strictly within one tier."""
        raw = [self.target_for_tier(tier), *self.fallbacks_for_tier(tier)]
        return list(dict.fromkeys(raw))

    def split_target(self, tier: ModelTier) -> tuple[str, str]:
        return self.split_key(self.target_for_tier(tier))

    @staticmethod
    def split_key(provider_model_key: str) -> tuple[str, str]:
        provider_name, model_name = provider_model_key.split("/", 1)
        return provider_name, model_name

    def validate_against_providers(
        self, providers: Mapping[str, Mapping[str, Any]] | None = None
    ) -> None:
        """Verify all primary and fallback tier targets match registered providers and models."""
        import llm_cache_router.providers  # noqa: F401
        from llm_cache_router.providers.registry import registered_providers

        known_providers = set(registered_providers())
        for tier in (ModelTier.SIMPLE, ModelTier.MODERATE, ModelTier.COMPLEX):
            for candidate_key in self.candidates_for_tier(tier):
                provider_name, model_name = self.split_key(candidate_key)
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
        """Load ModelTierConfig from environment variables; raises if any required tier is missing."""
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

        selection_raw = (
            source.get(_ENV_SELECTION_POLICY, TierSelectionPolicy.PRIMARY.value).strip()
            or TierSelectionPolicy.PRIMARY.value
        )
        unknown_raw = (
            source.get(
                _ENV_UNKNOWN_PRICING_POLICY, UnknownPricingPolicy.PREFER_PRIMARY.value
            ).strip()
            or UnknownPricingPolicy.PREFER_PRIMARY.value
        )
        try:
            selection_policy = TierSelectionPolicy(selection_raw)
        except ValueError as exc:
            raise AutoRoutingConfigError(
                f"Invalid {_ENV_SELECTION_POLICY}={selection_raw!r}"
            ) from exc
        try:
            unknown_policy = UnknownPricingPolicy(unknown_raw)
        except ValueError as exc:
            raise AutoRoutingConfigError(
                f"Invalid {_ENV_UNKNOWN_PRICING_POLICY}={unknown_raw!r}"
            ) from exc

        return cls(
            simple_model=raw_values[_ENV_SIMPLE_MODEL],
            simple_fallback_models=_split_csv_env(source.get(_ENV_SIMPLE_FALLBACKS)),
            moderate_model=raw_values[_ENV_MODERATE_MODEL],
            moderate_fallback_models=_split_csv_env(source.get(_ENV_MODERATE_FALLBACKS)),
            complex_model=raw_values[_ENV_COMPLEX_MODEL],
            complex_fallback_models=_split_csv_env(source.get(_ENV_COMPLEX_FALLBACKS)),
            selection_policy=selection_policy,
            unknown_pricing_policy=unknown_policy,
        )


def optional_model_tiers_from_env(env: Mapping[str, str] | None = None) -> ModelTierConfig | None:
    """Return ModelTierConfig when tier env vars are set, None if all unset, error if partial."""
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


class CandidateCostEstimate(BaseModel):
    """Per-candidate cost evaluation recorded alongside a tier routing decision."""

    provider: str
    model: str
    provider_model_key: str
    is_primary: bool
    pricing_known: bool
    pricing_is_stale: bool = False
    pricing_verified_free: bool = False
    estimated_input_tokens: int = Field(default=0, ge=0)
    estimated_output_tokens: int = Field(default=0, ge=0)
    estimated_total_cost_usd: float | None = None
    conservative_max_total_cost_usd: float | None = None
    is_approximate: bool = True


class RoutingDecision(BaseModel):
    """Structured explanation of an automatic tier and cost-aware routing selection."""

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
    selection_policy: TierSelectionPolicy = TierSelectionPolicy.PRIMARY
    unknown_pricing_policy: UnknownPricingPolicy = UnknownPricingPolicy.PREFER_PRIMARY
    available_candidates: list[str] = Field(default_factory=list)
    ordered_candidates: list[str] = Field(default_factory=list)
    candidate_estimates: list[CandidateCostEstimate] = Field(default_factory=list)
    selected_estimated_cost_usd: float | None = None
    pricing_status: str = "unknown"
    cost_optimal_selection: bool = False
    fallback_used: bool = False
    attempted_models: list[str] = Field(default_factory=list)


class TierRoutingPolicy:
    """Maps ComplexityResult decisions to ordered same-tier provider/model candidates."""

    def __init__(
        self,
        tiers: ModelTierConfig,
        *,
        classifier: ComplexityClassifier | None = None,
        providers: Mapping[str, Mapping[str, Any]] | None = None,
        pricing_manager: PricingManager | None = None,
        cost_estimator: RequestCostEstimator | None = None,
        policy_version: str = ROUTING_POLICY_VERSION,
    ) -> None:
        tiers.validate_against_providers(providers)
        self.tiers = tiers
        self.classifier = classifier or ComplexityClassifier()
        self._pricing_manager = pricing_manager or get_pricing_manager()
        self._estimator = cost_estimator or RequestCostEstimator(
            pricing_manager=self._pricing_manager
        )
        self.policy_version = policy_version

    def _estimate_candidate(
        self,
        candidate_key: str,
        *,
        is_primary: bool,
        messages: Sequence[Message] | None,
        max_tokens: int | None,
        max_completion_tokens: int | None,
        tools: list[dict[str, Any]] | None,
        response_format: dict[str, Any] | str | None,
    ) -> CandidateCostEstimate:
        provider_name, model_name = ModelTierConfig.split_key(candidate_key)
        catalog_status = self._pricing_manager.catalog_status()
        pricing_entry = (
            self._pricing_manager.get_model_pricing(candidate_key)
            if catalog_status.trusted_remote
            else None
        )
        if messages is not None:
            estimate = self._estimator.estimate_request(
                model_key=candidate_key,
                messages=messages,
                max_tokens=max_tokens,
                max_completion_tokens=max_completion_tokens,
                tools=tools,
                response_format=response_format,
            )
            pricing_known = bool(estimate.pricing_known and catalog_status.trusted_remote)
            return CandidateCostEstimate(
                provider=provider_name,
                model=model_name,
                provider_model_key=candidate_key,
                is_primary=is_primary,
                pricing_known=pricing_known,
                pricing_is_stale=estimate.pricing_is_stale,
                pricing_verified_free=bool(pricing_entry.is_free) if pricing_entry else False,
                estimated_input_tokens=estimate.estimated_input_tokens,
                estimated_output_tokens=estimate.estimated_output_tokens,
                estimated_total_cost_usd=(
                    estimate.estimated_total_cost_usd if pricing_known else None
                ),
                conservative_max_total_cost_usd=(
                    estimate.conservative_max_total_cost_usd if pricing_known else None
                ),
                is_approximate=estimate.is_approximate,
            )

        # Fallback when resolve_complexity() is called directly with no message sequence
        return CandidateCostEstimate(
            provider=provider_name,
            model=model_name,
            provider_model_key=candidate_key,
            is_primary=is_primary,
            pricing_known=pricing_entry is not None,
            pricing_is_stale=catalog_status.is_stale,
            pricing_verified_free=bool(pricing_entry.is_free) if pricing_entry else False,
            estimated_total_cost_usd=None,
            conservative_max_total_cost_usd=None,
            is_approximate=True,
        )

    @staticmethod
    def pricing_status_for_candidate(candidate: CandidateCostEstimate | None) -> str:
        if candidate is None or not candidate.pricing_known:
            return "unknown"
        if candidate.pricing_is_stale:
            return "stale"
        if candidate.pricing_verified_free:
            return "verified_free"
        return "verified"

    def _order_candidates(
        self,
        *,
        tier: ModelTier,
        available: list[str],
        estimates: list[CandidateCostEstimate],
    ) -> tuple[list[str], bool]:
        policy = self.tiers.selection_policy
        if policy == TierSelectionPolicy.PRIMARY:
            return [available[0]], False
        if policy == TierSelectionPolicy.PRIMARY_FIRST:
            return list(available), False

        # TierSelectionPolicy.LOWEST_ESTIMATED_COST
        unknown_policy = self.tiers.unknown_pricing_policy
        unknown_items = [item for item in estimates if not item.pricing_known]

        if unknown_policy == UnknownPricingPolicy.ERROR_ON_UNKNOWN and unknown_items:
            keys = [item.provider_model_key for item in unknown_items]
            raise AutoRoutingConfigError(
                f"Cannot select lowest_estimated_cost in tier '{tier.value}' with "
                f"unknown_pricing_policy='error_on_unknown'; unknown pricing for: {keys}"
            )

        if unknown_policy == UnknownPricingPolicy.EXCLUDE_UNKNOWN:
            known_items = [item for item in estimates if item.pricing_known]
            if not known_items:
                raise AutoRoutingConfigError(
                    f"No candidates with known trusted pricing remain in tier '{tier.value}' "
                    "under unknown_pricing_policy='exclude_unknown'"
                )
            ranked = sorted(
                known_items,
                key=lambda item: (
                    item.estimated_total_cost_usd
                    if item.estimated_total_cost_usd is not None
                    else 0.0
                ),
            )
            return [item.provider_model_key for item in ranked], True

        # UnknownPricingPolicy.PREFER_PRIMARY
        primary_estimate = estimates[0]
        if not primary_estimate.pricing_known:
            # Primary pricing unknown -> preserve primary deterministically and never claim optimality.
            return list(available), False

        known_items = [item for item in estimates if item.pricing_known]
        ranked_known = sorted(
            known_items,
            key=lambda item: (
                item.estimated_total_cost_usd if item.estimated_total_cost_usd is not None else 0.0
            ),
        )
        ordered = [item.provider_model_key for item in ranked_known] + [
            item.provider_model_key for item in unknown_items
        ]
        cost_optimal = len(unknown_items) == 0
        return ordered, cost_optimal

    def resolve_complexity(
        self,
        result: ComplexityResult,
        *,
        requested_model: str = AUTO_ROUTING_MODEL,
        messages: Sequence[Message] | None = None,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | str | None = None,
    ) -> RoutingDecision:
        """Convert ComplexityResult into ordered same-tier candidate targets and cost metadata."""
        tier = _COMPLEXITY_TO_TIER[result.level]
        available = self.tiers.candidates_for_tier(tier)
        estimates = [
            self._estimate_candidate(
                key,
                is_primary=(idx == 0),
                messages=messages,
                max_tokens=max_tokens,
                max_completion_tokens=max_completion_tokens,
                tools=tools,
                response_format=response_format,
            )
            for idx, key in enumerate(available)
        ]
        ordered, cost_optimal = self._order_candidates(
            tier=tier,
            available=available,
            estimates=estimates,
        )
        selected_key = ordered[0]
        estimate_by_key = {item.provider_model_key: item for item in estimates}
        selected_est = estimate_by_key[selected_key]
        provider_name, model_name = ModelTierConfig.split_key(selected_key)

        return RoutingDecision(
            requested_model=requested_model,
            resolved_model=model_name,
            selected_provider=provider_name,
            provider_model_key=selected_key,
            complexity_score=result.score,
            complexity_level=result.level,
            selected_tier=tier,
            classifier_version=result.classifier_version,
            routing_policy_version=self.policy_version,
            reasons=list(result.reasons),
            selection_policy=self.tiers.selection_policy,
            unknown_pricing_policy=self.tiers.unknown_pricing_policy,
            available_candidates=available,
            ordered_candidates=ordered,
            candidate_estimates=estimates,
            selected_estimated_cost_usd=selected_est.estimated_total_cost_usd,
            pricing_status=self.pricing_status_for_candidate(selected_est),
            cost_optimal_selection=cost_optimal,
            fallback_used=False,
            attempted_models=[selected_key],
        )

    def decide(
        self,
        messages: Sequence[Message] | Any,
        *,
        requested_model: str = AUTO_ROUTING_MODEL,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | str | None = None,
    ) -> RoutingDecision:
        """Classify messages once and return the resolved RoutingDecision."""
        complexity_result = self.classifier.classify(messages)
        msg_seq = (
            messages
            if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes))
            else None
        )
        return self.resolve_complexity(
            complexity_result,
            requested_model=requested_model,
            messages=msg_seq,
            max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens,
            tools=tools,
            response_format=response_format,
        )
