from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from llm_cache_router.pricing.manager import PricingManager, get_pricing_manager
from llm_cache_router.pricing.models import ModelPricing

if TYPE_CHECKING:
    from llm_cache_router.models import Message


def compute_token_cost_usd(
    pricing: ModelPricing,
    *,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> tuple[float, float]:
    """Return ``(input_cost_usd, output_cost_usd)`` without double-counting cached input tokens."""
    safe_input = max(0, int(input_tokens))
    safe_output = max(0, int(output_tokens))
    billable_cached = min(max(0, int(cached_input_tokens)), safe_input)
    non_cached_input = safe_input - billable_cached

    cached_rate = (
        pricing.cached_input_price_per_million_tokens
        if pricing.cached_input_price_per_million_tokens is not None
        else pricing.input_price_per_million_tokens
    )
    input_cost = (non_cached_input / 1_000_000) * pricing.input_price_per_million_tokens + (
        billable_cached / 1_000_000
    ) * cached_rate
    output_cost = (safe_output / 1_000_000) * pricing.output_price_per_million_tokens
    return input_cost, output_cost


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
            elif isinstance(item, str) and item:
                parts.append(item)
        return " ".join(parts)
    if content is None:
        return ""
    return str(content)


class EstimatorConfig(BaseModel):
    """Configuration for lightweight offline token and cost estimation."""

    default_expected_output_tokens: int = Field(default=512, ge=1)
    model_expected_output_tokens: dict[str, int] = Field(default_factory=dict)
    chars_per_token: float = Field(default=4.0, gt=0.0)
    per_message_overhead_tokens: int = Field(default=4, ge=0)


class CostEstimate(BaseModel):
    """Structured pre-execution request cost estimate."""

    model_key: str
    estimated_input_tokens: int = Field(..., ge=0)
    estimated_output_tokens: int = Field(..., ge=0)
    max_output_tokens_limit: int | None = None
    is_approximate: bool = True
    pricing_known: bool
    pricing_source: str | None = None
    pricing_is_stale: bool = False
    estimated_input_cost_usd: float | None = None
    estimated_output_cost_usd: float | None = None
    estimated_total_cost_usd: float | None = None
    conservative_max_output_cost_usd: float | None = None
    conservative_max_total_cost_usd: float | None = None
    cached_input_tokens_assumed: int = Field(default=0, ge=0)


class RequestCostEstimator:
    """Estimates pre-call tokens and USD cost from messages, params, and pricing catalog."""

    def __init__(
        self,
        pricing_manager: PricingManager | None = None,
        config: EstimatorConfig | None = None,
    ) -> None:
        self._pricing = pricing_manager or get_pricing_manager()
        self.config = config or EstimatorConfig()

    def estimate_input_tokens(
        self,
        messages: Sequence[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | str | None = None,
    ) -> tuple[int, bool]:
        """Return ``(estimated_tokens, is_approximate)`` cleanly without heavy tokenizers."""
        total_tokens = 0
        has_content = False

        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "user"))
            text = _extract_message_text(msg.get("content"))
            name = msg.get("name")
            tool_calls = msg.get("tool_calls")

            msg_chars = len(role) + len(text)
            if isinstance(name, str):
                msg_chars += len(name)
            if tool_calls:
                msg_chars += len(json.dumps(tool_calls, sort_keys=True, ensure_ascii=False))
            if msg_chars > 0:
                has_content = True
            total_tokens += self.config.per_message_overhead_tokens + math.ceil(
                msg_chars / self.config.chars_per_token
            )

        if tools:
            has_content = True
            tools_serialized = json.dumps(tools, sort_keys=True, ensure_ascii=False)
            total_tokens += math.ceil(len(tools_serialized) / self.config.chars_per_token)

        if response_format is not None:
            has_content = True
            fmt_serialized = (
                response_format
                if isinstance(response_format, str)
                else json.dumps(response_format, sort_keys=True, ensure_ascii=False)
            )
            total_tokens += math.ceil(len(fmt_serialized) / self.config.chars_per_token)

        if not has_content:
            return 0, True
        return max(1, total_tokens), True

    def estimate_output_tokens(
        self,
        model_key: str,
        *,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
    ) -> tuple[int, int | None]:
        """Return ``(expected_output_tokens, max_output_tokens_limit)``."""
        limit = max_completion_tokens if max_completion_tokens is not None else max_tokens
        expected_base = self.config.model_expected_output_tokens.get(
            model_key, self.config.default_expected_output_tokens
        )
        expected = min(expected_base, limit) if limit is not None else expected_base
        return max(0, expected), limit

    def estimate_request(
        self,
        *,
        model_key: str,
        messages: Sequence[Message],
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | str | None = None,
        assumed_cached_input_tokens: int = 0,
    ) -> CostEstimate:
        """Compute pre-execution cost estimate; returns None costs when pricing is unknown."""
        estimated_in, is_approx = self.estimate_input_tokens(
            messages, tools=tools, response_format=response_format
        )
        expected_out, max_limit = self.estimate_output_tokens(
            model_key,
            max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens,
        )
        status = self._pricing.catalog_status()
        pricing = self._pricing.get_model_pricing(model_key)

        if pricing is None:
            return CostEstimate(
                model_key=model_key,
                estimated_input_tokens=estimated_in,
                estimated_output_tokens=expected_out,
                max_output_tokens_limit=max_limit,
                is_approximate=is_approx,
                pricing_known=False,
                pricing_source=None,
                pricing_is_stale=status.is_stale,
                cached_input_tokens_assumed=min(max(0, assumed_cached_input_tokens), estimated_in),
            )

        billable_cached = min(max(0, assumed_cached_input_tokens), estimated_in)
        in_cost, out_cost = compute_token_cost_usd(
            pricing,
            input_tokens=estimated_in,
            output_tokens=expected_out,
            cached_input_tokens=billable_cached,
        )
        total_cost = in_cost + out_cost

        max_out_cost: float | None = None
        max_total_cost: float | None = None
        if max_limit is not None:
            _, max_out_cost = compute_token_cost_usd(
                pricing,
                input_tokens=estimated_in,
                output_tokens=max_limit,
                cached_input_tokens=billable_cached,
            )
            max_total_cost = in_cost + max_out_cost

        return CostEstimate(
            model_key=model_key,
            estimated_input_tokens=estimated_in,
            estimated_output_tokens=expected_out,
            max_output_tokens_limit=max_limit,
            is_approximate=is_approx,
            pricing_known=True,
            pricing_source=pricing.source_url or status.source,
            pricing_is_stale=status.is_stale,
            estimated_input_cost_usd=in_cost,
            estimated_output_cost_usd=out_cost,
            estimated_total_cost_usd=total_cost,
            conservative_max_output_cost_usd=max_out_cost,
            conservative_max_total_cost_usd=max_total_cost,
            cached_input_tokens_assumed=billable_cached,
        )
