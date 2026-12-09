from __future__ import annotations

from datetime import date, timedelta

import pytest

from llm_cache_router.cost import CostTracker, EstimatorConfig, RequestCostEstimator
from llm_cache_router.cost.estimator import compute_token_cost_usd
from llm_cache_router.models import TokenUsage
from llm_cache_router.pricing.manager import PricingManager
from llm_cache_router.pricing.models import ModelPricing


class TestCostArithmeticAndEstimation:
    def test_input_output_and_cached_token_cost_arithmetic_without_double_counting(self) -> None:
        pricing = ModelPricing(
            provider="openai",
            model="gpt-4o-mini",
            input_price_per_million_tokens=0.15,
            output_price_per_million_tokens=0.60,
            cached_input_price_per_million_tokens=0.075,
        )
        # 1,000 total input tokens (400 cached, 600 non-cached), 500 output tokens
        in_cost, out_cost = compute_token_cost_usd(
            pricing,
            input_tokens=1_000,
            output_tokens=500,
            cached_input_tokens=400,
        )
        expected_in = (600 / 1_000_000) * 0.15 + (400 / 1_000_000) * 0.075
        expected_out = (500 / 1_000_000) * 0.60
        assert in_cost == pytest.approx(expected_in, rel=1e-9)
        assert out_cost == pytest.approx(expected_out, rel=1e-9)

        # Clamped if cached_input_tokens > input_tokens (never negative non-cached input)
        in_clamped, _ = compute_token_cost_usd(
            pricing,
            input_tokens=100,
            output_tokens=0,
            cached_input_tokens=250,
        )
        assert in_clamped == pytest.approx((100 / 1_000_000) * 0.075, rel=1e-9)

    def test_expected_output_clamped_to_request_limit_and_conservative_max_exposed(self) -> None:
        manager = PricingManager()
        estimator = RequestCostEstimator(
            pricing_manager=manager,
            config=EstimatorConfig(
                default_expected_output_tokens=400,
                model_expected_output_tokens={"openai/gpt-4o": 600},
            ),
        )
        msgs = [{"role": "user", "content": "Explain distributed systems."}]

        # No max_tokens -> uses configured expected output (600) and no conservative max
        no_limit = estimator.estimate_request(model_key="openai/gpt-4o", messages=msgs)
        assert no_limit.is_approximate is True
        assert no_limit.pricing_known is True
        assert no_limit.estimated_output_tokens == 600
        assert no_limit.max_output_tokens_limit is None
        assert no_limit.conservative_max_total_cost_usd is None
        assert no_limit.estimated_total_cost_usd is not None

        # Lower max_tokens clamps expected output; higher max_tokens leaves expected intact
        low_limit = estimator.estimate_request(
            model_key="openai/gpt-4o", messages=msgs, max_tokens=200
        )
        assert low_limit.estimated_output_tokens == 200
        assert low_limit.max_output_tokens_limit == 200
        assert low_limit.conservative_max_total_cost_usd == pytest.approx(
            low_limit.estimated_total_cost_usd, rel=1e-9
        )

        high_limit = estimator.estimate_request(
            model_key="openai/gpt-4o", messages=msgs, max_completion_tokens=2000
        )
        assert high_limit.estimated_output_tokens == 600
        assert high_limit.max_output_tokens_limit == 2000
        assert high_limit.conservative_max_total_cost_usd is not None
        assert high_limit.conservative_max_total_cost_usd > high_limit.estimated_total_cost_usd  # type: ignore[operator]

    def test_unknown_pricing_never_becomes_zero_while_free_model_is_zero(self) -> None:
        manager = PricingManager()
        estimator = RequestCostEstimator(pricing_manager=manager)
        msgs = [{"role": "user", "content": "Hello world"}]

        unknown = estimator.estimate_request(
            model_key="custom/unknown-model", messages=msgs, max_tokens=500
        )
        assert unknown.pricing_known is False
        assert unknown.estimated_input_cost_usd is None
        assert unknown.estimated_output_cost_usd is None
        assert unknown.estimated_total_cost_usd is None
        assert unknown.conservative_max_output_cost_usd is None
        assert unknown.conservative_max_total_cost_usd is None

        free = estimator.estimate_request(
            model_key="ollama/llama3.2", messages=msgs, max_tokens=500
        )
        assert free.pricing_known is True
        assert free.estimated_total_cost_usd == 0.0
        assert free.conservative_max_total_cost_usd == 0.0

    def test_stale_pricing_reflected_in_estimate(self) -> None:
        stale_date = (date.today() - timedelta(days=90)).isoformat()
        manager = PricingManager(
            stale_after_days=7,
            pricing_override={
                "openai/gpt-4o-mini": {
                    "input": 0.15,
                    "output": 0.60,
                    "last_verified_at": stale_date,
                }
            },
        )
        manager._catalog_verified_at = stale_date  # noqa: SLF001
        estimator = RequestCostEstimator(pricing_manager=manager)
        estimate = estimator.estimate_request(
            model_key="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "What is HTTP?"}],
        )
        assert estimate.pricing_known is True
        assert estimate.pricing_is_stale is True


class TestCostTrackerAccounting:
    async def test_tracker_records_cached_tokens_and_separates_failed_attempts(self) -> None:
        manager = PricingManager()
        tracker = CostTracker(pricing_manager=manager)

        ok_cost = await tracker.record(
            "openai",
            "gpt-4o-mini",
            TokenUsage(input_tokens=1000, output_tokens=500, cached_input_tokens=400),
        )
        expected_ok = (
            (600 / 1_000_000) * 0.15 + (400 / 1_000_000) * 0.075 + (500 / 1_000_000) * 0.60
        )
        assert ok_cost == pytest.approx(expected_ok, rel=1e-9)

        failed_cost = await tracker.record_failed_attempt(
            "anthropic",
            "claude-3-5-sonnet",
            TokenUsage(input_tokens=1000, output_tokens=100),
        )
        expected_fail = (1000 / 1_000_000) * 3.0 + (100 / 1_000_000) * 15.0
        assert failed_cost == pytest.approx(expected_fail, rel=1e-9)

        stats = tracker.stats()
        assert stats["failed_attempt_count"] == 1
        assert stats["failed_attempt_spend_usd"] == pytest.approx(expected_fail, rel=1e-6)
        assert stats["total_spend_usd"] == pytest.approx(expected_ok + expected_fail, rel=1e-6)

    async def test_tracker_tracks_unknown_pricing_count_without_inventing_cost(self) -> None:
        tracker = CostTracker(pricing_manager=PricingManager())
        cost = await tracker.record(
            "custom", "unpriced-model", TokenUsage(input_tokens=500, output_tokens=200)
        )
        assert cost == 0.0
        assert tracker.stats()["unknown_pricing_count"] == 1
