from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ModelPricing(BaseModel):
    """Structured per-million-token pricing metadata for a provider/model pair."""

    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    input_price_per_million_tokens: float = Field(..., ge=0.0)
    output_price_per_million_tokens: float = Field(..., ge=0.0)
    cached_input_price_per_million_tokens: float | None = Field(default=None, ge=0.0)
    currency: Literal["USD"] = "USD"
    source_url: str | None = None
    effective_date: str | None = None
    last_verified_at: str | None = None
    verified_free: bool = False

    @model_validator(mode="after")
    def _validate_pricing_values(self) -> ModelPricing:
        for field_name in (
            "input_price_per_million_tokens",
            "output_price_per_million_tokens",
            "cached_input_price_per_million_tokens",
        ):
            val = getattr(self, field_name)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{field_name} must be a finite non-negative number")

        if self.verified_free and (
            self.input_price_per_million_tokens != 0.0
            or self.output_price_per_million_tokens != 0.0
            or (
                self.cached_input_price_per_million_tokens is not None
                and self.cached_input_price_per_million_tokens != 0.0
            )
        ):
            raise ValueError("verified_free=True requires all token prices to equal 0.0")

        if (
            self.input_price_per_million_tokens == 0.0
            and self.output_price_per_million_tokens == 0.0
            and not self.verified_free
        ):
            self.verified_free = True
        return self

    @property
    def model_key(self) -> str:
        return f"{self.provider}/{self.model}"

    @property
    def is_free(self) -> bool:
        return (
            self.verified_free
            and self.input_price_per_million_tokens == 0.0
            and self.output_price_per_million_tokens == 0.0
        )


class PricingCatalogStatus(BaseModel):
    """Freshness and provenance status of the active pricing catalog."""

    source: Literal["bundled", "remote", "override"]
    ttl_seconds: int
    loaded_at_ts: float | None = None
    last_verified_at: str | None = None
    is_stale: bool = False
    trusted_remote: bool = True
    model_count: int = 0
