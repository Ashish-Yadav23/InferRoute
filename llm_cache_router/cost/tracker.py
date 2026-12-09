from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from llm_cache_router.cost.estimator import compute_token_cost_usd
from llm_cache_router.pricing.manager import PricingManager, get_pricing_manager

if TYPE_CHECKING:
    from llm_cache_router.models import TokenUsage


class BudgetExceededError(RuntimeError):
    pass


class CostTracker:
    def __init__(
        self,
        budget: dict | None = None,
        *,
        pricing_manager: PricingManager | None = None,
    ) -> None:
        self.budget = budget or {}
        self._pricing_manager = pricing_manager
        self._daily_spend = 0.0
        self._monthly_spend = 0.0
        self._total_spend = 0.0
        self._failed_attempt_spend = 0.0
        self._failed_attempt_count = 0
        self._unknown_pricing_count = 0
        self._reset_at = datetime.now(UTC).date()
        self._month_reset_at = datetime.now(UTC).strftime("%Y-%m")
        self._lock = asyncio.Lock()

    async def record(self, provider: str, model: str, usage: TokenUsage) -> float:
        return await self._record_async(provider, model, usage)

    async def record_failed_attempt(self, provider: str, model: str, usage: TokenUsage) -> float:
        """Record actual reported cost from a failed provider attempt without masking its error."""
        return await self._record_failed_async(provider, model, usage)

    def __getattribute__(self, name: str):  # noqa: ANN204
        if name == "record":
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return object.__getattribute__(self, "_record_sync")
        return object.__getattribute__(self, name)

    async def _record_async(self, provider: str, model: str, usage: TokenUsage) -> float:
        async with self._lock:
            self._check_reset()
            cost, known = self._calculate_with_known(provider, model, usage)
            if not known:
                self._unknown_pricing_count += 1
            self._daily_spend += cost
            self._monthly_spend += cost
            self._total_spend += cost

            daily_limit = self.budget.get("daily_usd")
            if daily_limit is not None and self._daily_spend > float(daily_limit):
                raise BudgetExceededError(
                    f"Daily budget ${daily_limit} exceeded. Spent: ${self._daily_spend:.6f}"
                )
            monthly_limit = self.budget.get("monthly_usd")
            if monthly_limit is not None and self._monthly_spend > float(monthly_limit):
                raise BudgetExceededError(
                    f"Monthly budget ${monthly_limit} exceeded. Spent: ${self._monthly_spend:.6f}"
                )
            return cost

    async def _record_failed_async(self, provider: str, model: str, usage: TokenUsage) -> float:
        async with self._lock:
            self._check_reset()
            cost, known = self._calculate_with_known(provider, model, usage)
            if not known:
                self._unknown_pricing_count += 1
            self._failed_attempt_count += 1
            self._failed_attempt_spend += cost
            self._daily_spend += cost
            self._monthly_spend += cost
            self._total_spend += cost
            return cost

    def _record_sync(self, provider: str, model: str, usage: TokenUsage) -> float:
        return asyncio.run(self._record_async(provider, model, usage))

    def stats(self) -> dict[str, float | int | None]:
        daily_limit = self.budget.get("daily_usd")
        monthly_limit = self.budget.get("monthly_usd")
        remaining = None
        monthly_remaining = None
        if daily_limit is not None:
            remaining = max(0.0, float(daily_limit) - self._daily_spend)
        if monthly_limit is not None:
            monthly_remaining = max(0.0, float(monthly_limit) - self._monthly_spend)
        return {
            "daily_spend_usd": round(self._daily_spend, 6),
            "monthly_spend_usd": round(self._monthly_spend, 6),
            "total_spend_usd": round(self._total_spend, 6),
            "failed_attempt_spend_usd": round(self._failed_attempt_spend, 6),
            "failed_attempt_count": self._failed_attempt_count,
            "unknown_pricing_count": self._unknown_pricing_count,
            "budget_remaining_usd": round(remaining, 6) if remaining is not None else None,
            "monthly_budget_remaining_usd": (
                round(monthly_remaining, 6) if monthly_remaining is not None else None
            ),
        }

    def _check_reset(self) -> None:
        today = datetime.now(UTC).date()
        if today != self._reset_at:
            self._daily_spend = 0.0
            self._reset_at = today
        current_month = datetime.now(UTC).strftime("%Y-%m")
        if current_month != self._month_reset_at:
            self._monthly_spend = 0.0
            self._month_reset_at = current_month

    def _calculate_with_known(
        self, provider: str, model: str, usage: TokenUsage
    ) -> tuple[float, bool]:
        key = f"{provider}/{model}"
        manager = self._pricing_manager or get_pricing_manager()
        pricing = manager.get_model_pricing(key)
        if pricing is None:
            return 0.0, False
        in_cost, out_cost = compute_token_cost_usd(
            pricing,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
        )
        return in_cost + out_cost, True

    @staticmethod
    def _calculate(provider: str, model: str, usage: TokenUsage) -> float:
        key = f"{provider}/{model}"
        pricing = get_pricing_manager().get_model_pricing(key)
        if pricing is None:
            return 0.0
        in_cost, out_cost = compute_token_cost_usd(
            pricing,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
        )
        return in_cost + out_cost
