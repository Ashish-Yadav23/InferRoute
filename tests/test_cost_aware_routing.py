from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_cache_router.cost.tracker import BudgetExceededError
from llm_cache_router.gateway import GatewayConfig, create_app
from llm_cache_router.models import CacheConfig, LLMResponse, LLMStreamChunk, Message, TokenUsage
from llm_cache_router.pricing.manager import PricingManager
from llm_cache_router.providers.base import LLMProvider, ProviderConfig, ProviderError
from llm_cache_router.retry import RetryConfig, with_retry
from llm_cache_router.router import LLMRouter
from llm_cache_router.routing import (
    AUTO_ROUTING_MODEL,
    AutoRoutingConfigError,
    ComplexityLevel,
    ComplexityResult,
    ModelTier,
    ModelTierConfig,
    TierRoutingPolicy,
    TierSelectionPolicy,
    UnknownPricingPolicy,
)


class _ScriptedProvider(LLMProvider):
    """Offline scripted provider supporting retryable/non-retryable errors and stream scenarios."""

    def __init__(
        self,
        name: str,
        *,
        outcomes: list[LLMResponse | Exception] | None = None,
        stream_scripts: list[list[LLMStreamChunk | Exception]] | None = None,
        retry_attempts: int = 1,
    ) -> None:
        super().__init__(
            ProviderConfig(
                name=name,
                api_key=f"secret-{name}",
                retry=RetryConfig(
                    attempts=retry_attempts, base_delay_sec=0.0, max_delay_sec=0.0, jitter=False
                ),
            )
        )
        self.outcomes = list(outcomes or [])
        self.stream_scripts = list(stream_scripts or [])
        self.complete_calls: list[str] = []
        self.stream_calls: list[str] = []

    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        del messages, temperature, max_tokens, kwargs

        async def _call() -> LLMResponse:
            self.complete_calls.append(model)
            if not self.outcomes:
                return LLMResponse(
                    content=f"{self.config.name}:{model}:ok",
                    provider_used=self.config.name,
                    model_used=model,
                    input_tokens=100,
                    output_tokens=20,
                    latency_ms=5,
                )
            nxt = self.outcomes.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        return await with_retry(
            _call, config=self.config.retry, operation_name=f"{self.config.name}/{model}"
        )

    async def stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        del messages, temperature, max_tokens, kwargs
        self.stream_calls.append(model)
        if not self.stream_scripts:
            yield LLMStreamChunk(
                delta=f"{self.config.name}:{model}:stream",
                provider_used=self.config.name,
                model_used=model,
                is_final=True,
                input_tokens=80,
                output_tokens=15,
            )
            return

        script = self.stream_scripts.pop(0)
        for item in script:
            if isinstance(item, Exception):
                raise item
            yield item


def _providers_cfg() -> dict[str, dict[str, Any]]:
    return {
        "openai": {"api_key": "sk-secret-openai", "models": ["gpt-4o", "gpt-4o-mini"]},
        "anthropic": {
            "api_key": "sk-secret-ant",
            "models": ["claude-3-5-sonnet", "claude-haiku"],
        },
        "ollama": {"base_url": "http://localhost:11434", "models": ["llama3.2", "custom-local"]},
    }


def _simple_msgs() -> list[Message]:
    return [{"role": "user", "content": "What is HTTP?"}]


def _complex_msgs() -> list[Message]:
    return [
        {
            "role": "user",
            "content": (
                "Design a multi-region distributed rate limiter supporting high availability, "
                "consensus trade-offs, backpressure, circuit breaking, and sub-10ms P99 latency."
            ),
        }
    ]


class TestSelectionAndUnknownPricingPolicies:
    def test_selection_policies_and_tie_breaker(self) -> None:
        pricing = PricingManager(
            pricing_override={
                "openai/gpt-4o": {"input": 2.5, "output": 10.0},
                "openai/gpt-4o-mini": {"input": 0.15, "output": 0.60},
                "anthropic/claude-haiku": {"input": 0.25, "output": 1.25},
                "anthropic/claude-3-5-sonnet": {"input": 3.0, "output": 15.0},
            }
        )
        providers = _providers_cfg()
        msgs = _simple_msgs()

        # primary -> always [primary] only
        tiers_primary = ModelTierConfig(
            simple_model="anthropic/claude-haiku",
            simple_fallback_models=["openai/gpt-4o-mini"],
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
            selection_policy=TierSelectionPolicy.PRIMARY,
        )
        d_primary = TierRoutingPolicy(
            tiers_primary, providers=providers, pricing_manager=pricing
        ).decide(msgs)
        assert d_primary.ordered_candidates == ["anthropic/claude-haiku"]
        assert d_primary.cost_optimal_selection is False

        # primary_first -> keeps primary first, fallbacks ready
        tiers_pf = tiers_primary.model_copy(
            update={"selection_policy": TierSelectionPolicy.PRIMARY_FIRST}
        )
        d_pf = TierRoutingPolicy(tiers_pf, providers=providers, pricing_manager=pricing).decide(
            msgs
        )
        assert d_pf.ordered_candidates == ["anthropic/claude-haiku", "openai/gpt-4o-mini"]
        assert d_pf.cost_optimal_selection is False

        # lowest_estimated_cost -> picks cheaper gpt-4o-mini over claude-haiku within tier
        tiers_cost = tiers_primary.model_copy(
            update={"selection_policy": TierSelectionPolicy.LOWEST_ESTIMATED_COST}
        )
        d_cost = TierRoutingPolicy(tiers_cost, providers=providers, pricing_manager=pricing).decide(
            msgs
        )
        assert d_cost.provider_model_key == "openai/gpt-4o-mini"
        assert d_cost.ordered_candidates == ["openai/gpt-4o-mini", "anthropic/claude-haiku"]
        assert d_cost.cost_optimal_selection is True
        assert d_cost.selected_estimated_cost_usd is not None
        assert len(d_cost.candidate_estimates) == 2

        # Exact cost tie -> preserves configured order
        tie_pricing = PricingManager(
            pricing_override={
                "openai/gpt-4o-mini": {"input": 1.0, "output": 2.0},
                "anthropic/claude-haiku": {"input": 1.0, "output": 2.0},
            }
        )
        d_tie = TierRoutingPolicy(
            tiers_cost, providers=providers, pricing_manager=tie_pricing
        ).decide(msgs)
        assert d_tie.ordered_candidates == ["anthropic/claude-haiku", "openai/gpt-4o-mini"]

    def test_unknown_pricing_policies_and_verified_free_distinction(self) -> None:
        # 'ollama/custom-local' is NOT in catalog -> unknown; 'ollama/llama3.2' IS $0.00 verified free
        pricing = PricingManager()
        assert pricing.get_model_pricing("ollama/custom-local") is None
        assert pricing.get_model_pricing("ollama/llama3.2") is not None

        providers = _providers_cfg()
        msgs = _simple_msgs()

        # 1) prefer_primary when primary price is unknown -> deterministic primary, not cost optimal
        tiers_unknown_primary = ModelTierConfig(
            simple_model="ollama/custom-local",
            simple_fallback_models=["openai/gpt-4o-mini"],
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
            selection_policy=TierSelectionPolicy.LOWEST_ESTIMATED_COST,
            unknown_pricing_policy=UnknownPricingPolicy.PREFER_PRIMARY,
        )
        d_pref = TierRoutingPolicy(
            tiers_unknown_primary, providers=providers, pricing_manager=pricing
        ).decide(msgs)
        assert d_pref.provider_model_key == "ollama/custom-local"
        assert d_pref.ordered_candidates == ["ollama/custom-local", "openai/gpt-4o-mini"]
        assert d_pref.cost_optimal_selection is False
        assert d_pref.pricing_status == "unknown"
        assert d_pref.selected_estimated_cost_usd is None

        # 2) prefer_primary when primary known and fallback unknown -> never ranks unknown as $0.00!
        tiers_unknown_fb = ModelTierConfig(
            simple_model="openai/gpt-4o-mini",
            simple_fallback_models=["ollama/custom-local"],
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
            selection_policy=TierSelectionPolicy.LOWEST_ESTIMATED_COST,
            unknown_pricing_policy=UnknownPricingPolicy.PREFER_PRIMARY,
        )
        d_pref_fb = TierRoutingPolicy(
            tiers_unknown_fb, providers=providers, pricing_manager=pricing
        ).decide(msgs)
        assert d_pref_fb.provider_model_key == "openai/gpt-4o-mini"
        assert d_pref_fb.ordered_candidates == ["openai/gpt-4o-mini", "ollama/custom-local"]
        assert d_pref_fb.cost_optimal_selection is False

        # 3) exclude_unknown -> strips unknown candidate and picks verified known/free candidate
        tiers_exclude = tiers_unknown_primary.model_copy(
            update={"unknown_pricing_policy": UnknownPricingPolicy.EXCLUDE_UNKNOWN}
        )
        d_excl = TierRoutingPolicy(
            tiers_exclude, providers=providers, pricing_manager=pricing
        ).decide(msgs)
        assert d_excl.ordered_candidates == ["openai/gpt-4o-mini"]
        assert d_excl.provider_model_key == "openai/gpt-4o-mini"
        assert d_excl.cost_optimal_selection is True

        # exclude_unknown with NO known candidates fails clearly
        tiers_all_unknown = ModelTierConfig(
            simple_model="ollama/custom-local",
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
            selection_policy=TierSelectionPolicy.LOWEST_ESTIMATED_COST,
            unknown_pricing_policy=UnknownPricingPolicy.EXCLUDE_UNKNOWN,
        )
        with pytest.raises(AutoRoutingConfigError, match="exclude_unknown"):
            TierRoutingPolicy(
                tiers_all_unknown, providers=providers, pricing_manager=pricing
            ).decide(msgs)

        # 4) error_on_unknown -> rejects when any candidate in selected tier has unknown price
        tiers_err = tiers_unknown_primary.model_copy(
            update={"unknown_pricing_policy": UnknownPricingPolicy.ERROR_ON_UNKNOWN}
        )
        with pytest.raises(AutoRoutingConfigError, match="error_on_unknown"):
            TierRoutingPolicy(tiers_err, providers=providers, pricing_manager=pricing).decide(msgs)

        # 5) Verified free ollama/llama3.2 legitimately wins cost comparison cleanly
        tiers_free = ModelTierConfig(
            simple_model="openai/gpt-4o-mini",
            simple_fallback_models=["ollama/llama3.2"],
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
            selection_policy=TierSelectionPolicy.LOWEST_ESTIMATED_COST,
            unknown_pricing_policy=UnknownPricingPolicy.ERROR_ON_UNKNOWN,
        )
        d_free = TierRoutingPolicy(tiers_free, providers=providers, pricing_manager=pricing).decide(
            msgs
        )
        assert d_free.provider_model_key == "ollama/llama3.2"
        assert d_free.selected_estimated_cost_usd == 0.0
        assert d_free.pricing_status == "verified_free"
        assert d_free.cost_optimal_selection is True

    def test_cross_tier_isolation_strictly_enforced(self) -> None:
        pricing = PricingManager()
        tiers = ModelTierConfig(
            simple_model="ollama/llama3.2",  # $0.00
            moderate_model="openai/gpt-4o-mini",
            complex_model="anthropic/claude-3-5-sonnet",
            complex_fallback_models=["openai/gpt-4o"],
            selection_policy=TierSelectionPolicy.LOWEST_ESTIMATED_COST,
        )
        policy = TierRoutingPolicy(tiers, providers=_providers_cfg(), pricing_manager=pricing)
        complex_result = ComplexityResult(
            score=85, level=ComplexityLevel.COMPLEX, reasons=["architecture"]
        )
        decision = policy.resolve_complexity(complex_result, messages=_complex_msgs())

        # Must choose openai/gpt-4o (cheapest inside COMPLEX tier), NEVER simple ollama/llama3.2!
        assert decision.selected_tier == ModelTier.COMPLEX
        assert decision.provider_model_key == "openai/gpt-4o"
        assert "ollama/llama3.2" not in decision.available_candidates
        assert set(decision.available_candidates) == {
            "anthropic/claude-3-5-sonnet",
            "openai/gpt-4o",
        }


class TestSameTierFallbackAndCacheConsistency:
    async def test_same_tier_fallback_on_429_5xx_and_timeout_respects_no_nested_retries(
        self,
    ) -> None:
        tiers = ModelTierConfig(
            simple_model="openai/gpt-4o-mini",
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
            complex_fallback_models=["openai/gpt-4o"],
            selection_policy=TierSelectionPolicy.PRIMARY_FIRST,
        )
        router = LLMRouter(
            providers=_providers_cfg(),
            cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
            model_tiers=tiers,
        )
        # Candidate 1 exhausts its 2 retries on 429; router switches once to fallback Candidate 2.
        ant_stub = _ScriptedProvider(
            "anthropic",
            outcomes=[
                ProviderError("rate limited 1", status_code=429),
                ProviderError(
                    "rate limited 2",
                    status_code=429,
                    usage=TokenUsage(input_tokens=500, output_tokens=0),
                ),
            ],
            retry_attempts=2,
        )
        openai_stub = _ScriptedProvider("openai")
        router._providers["anthropic"] = ant_stub  # noqa: SLF001
        router._providers["openai"] = openai_stub  # noqa: SLF001

        resp = await router.complete(_complex_msgs(), model=AUTO_ROUTING_MODEL)
        assert ant_stub.complete_calls == ["claude-3-5-sonnet", "claude-3-5-sonnet"]
        assert openai_stub.complete_calls == ["gpt-4o"]
        assert resp.provider_used == "openai"
        assert resp.model_used == "gpt-4o"
        assert resp.routing_decision is not None
        assert resp.routing_decision.fallback_used is True
        assert resp.routing_decision.attempted_models == [
            "anthropic/claude-3-5-sonnet",
            "openai/gpt-4o",
        ]
        # Failed attempt token usage recorded in failed_attempt_cost_usd
        expected_failed = (500 / 1_000_000) * 3.0
        assert router.stats().failed_attempt_cost_usd == pytest.approx(expected_failed, rel=1e-6)

    @pytest.mark.parametrize(
        "fatal_exc",
        [
            ProviderError("bad key", status_code=401),
            ProviderError("forbidden", status_code=403),
            ProviderError("bad request", status_code=400),
            ProviderError("missing model", status_code=404),
            ProviderError("Gemini prompt blocked: SAFETY", retryable=False),
            BudgetExceededError("daily limit hit"),
        ],
    )
    async def test_non_retryable_safety_and_budget_errors_never_fallback(
        self, fatal_exc: Exception
    ) -> None:
        tiers = ModelTierConfig(
            simple_model="openai/gpt-4o-mini",
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
            complex_fallback_models=["openai/gpt-4o"],
            selection_policy=TierSelectionPolicy.PRIMARY_FIRST,
        )
        router = LLMRouter(
            providers=_providers_cfg(),
            cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
            model_tiers=tiers,
        )
        ant_stub = _ScriptedProvider("anthropic", outcomes=[fatal_exc])
        openai_stub = _ScriptedProvider("openai")
        router._providers["anthropic"] = ant_stub  # noqa: SLF001
        router._providers["openai"] = openai_stub  # noqa: SLF001

        with pytest.raises(type(fatal_exc)):
            await router.complete(_complex_msgs(), model=AUTO_ROUTING_MODEL)

        assert ant_stub.complete_calls == ["claude-3-5-sonnet"]
        assert openai_stub.complete_calls == []

    async def test_all_same_tier_candidates_failing_preserves_original_exception_and_no_cross_tier(
        self,
    ) -> None:
        tiers = ModelTierConfig(
            simple_model="ollama/llama3.2",
            moderate_model="openai/gpt-4o-mini",
            complex_model="anthropic/claude-3-5-sonnet",
            complex_fallback_models=["openai/gpt-4o"],
            selection_policy=TierSelectionPolicy.PRIMARY_FIRST,
        )
        router = LLMRouter(
            providers=_providers_cfg(),
            cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
            model_tiers=tiers,
        )
        original_timeout = httpx.ReadTimeout("upstream timed out")
        ant_stub = _ScriptedProvider(
            "anthropic", outcomes=[ProviderError("503 down", status_code=503)]
        )
        openai_stub = _ScriptedProvider("openai", outcomes=[original_timeout])
        ollama_stub = _ScriptedProvider("ollama")
        router._providers["anthropic"] = ant_stub  # noqa: SLF001
        router._providers["openai"] = openai_stub  # noqa: SLF001
        router._providers["ollama"] = ollama_stub  # noqa: SLF001

        with pytest.raises(httpx.ReadTimeout) as exc_info:
            await router.complete(_complex_msgs(), model=AUTO_ROUTING_MODEL)

        assert exc_info.value is original_timeout
        assert ollama_stub.complete_calls == []

    async def test_fallback_checks_and_stores_cache_under_actual_model_used(self) -> None:
        tiers = ModelTierConfig(
            simple_model="anthropic/claude-haiku",
            simple_fallback_models=["openai/gpt-4o-mini"],
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
            selection_policy=TierSelectionPolicy.PRIMARY_FIRST,
        )
        router = LLMRouter(
            providers=_providers_cfg(),
            cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
            model_tiers=tiers,
        )
        # Populate fallback candidate's cache directly beforehand (explicit gpt-4o-mini call)
        openai_stub = _ScriptedProvider("openai")
        ant_stub = _ScriptedProvider(
            "anthropic", outcomes=[ProviderError("service unavailable", status_code=503)]
        )
        router._providers["openai"] = openai_stub  # noqa: SLF001
        router._providers["anthropic"] = ant_stub  # noqa: SLF001

        msgs = _simple_msgs()
        await router.complete(msgs, model="gpt-4o-mini")
        assert openai_stub.complete_calls == ["gpt-4o-mini"]

        # Auto-routing tries primary claude-haiku -> 503 -> checks gpt-4o-mini cache BEFORE calling openai!
        fallback_hit = await router.complete(msgs, model=AUTO_ROUTING_MODEL)
        assert fallback_hit.cache_hit is True
        assert fallback_hit.model_used == "gpt-4o-mini"
        assert fallback_hit.provider_used == "openai"
        assert fallback_hit.routing_decision is not None
        assert fallback_hit.routing_decision.fallback_used is True
        assert openai_stub.complete_calls == ["gpt-4o-mini"]  # NOT called a second time!

    async def test_streaming_fallback_before_first_chunk_vs_no_fallback_after_first_chunk(
        self,
    ) -> None:
        tiers = ModelTierConfig(
            simple_model="openai/gpt-4o-mini",
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
            complex_fallback_models=["openai/gpt-4o"],
            selection_policy=TierSelectionPolicy.PRIMARY_FIRST,
        )
        router = LLMRouter(
            providers=_providers_cfg(),
            cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
            model_tiers=tiers,
        )

        # Case 1: Primary fails BEFORE first chunk -> fallback succeeds seamlessly
        ant_stub = _ScriptedProvider(
            "anthropic",
            stream_scripts=[
                [
                    ProviderError(
                        "503 overload",
                        status_code=503,
                        usage=TokenUsage(input_tokens=200, output_tokens=0),
                    )
                ],
                [
                    LLMStreamChunk(
                        delta="partial-chunk ",
                        provider_used="anthropic",
                        model_used="claude-3-5-sonnet",
                        is_final=False,
                        input_tokens=300,
                        output_tokens=20,
                    ),
                    ProviderError("mid-stream disconnect", status_code=502),
                ],
            ],
        )
        openai_stub = _ScriptedProvider("openai")
        router._providers["anthropic"] = ant_stub  # noqa: SLF001
        router._providers["openai"] = openai_stub  # noqa: SLF001

        pre_chunks = [c async for c in router.stream(_complex_msgs(), model=AUTO_ROUTING_MODEL)]
        assert pre_chunks[0].model_used == "gpt-4o"
        assert pre_chunks[0].routing_decision is not None
        assert pre_chunks[0].routing_decision.fallback_used is True
        assert openai_stub.stream_calls == ["gpt-4o"]

        # Clear cache so second scenario executes live stream on primary
        await router.clear_cache()

        # Case 2: Primary yields one chunk THEN fails mid-stream -> error propagates, NO fallback!
        received: list[LLMStreamChunk] = []
        with pytest.raises(ProviderError, match="mid-stream disconnect"):
            async for chunk in router.stream(_complex_msgs(), model=AUTO_ROUTING_MODEL):
                received.append(chunk)

        assert len(received) == 1
        assert received[0].delta == "partial-chunk "
        assert openai_stub.stream_calls == ["gpt-4o"]  # Still 1 call; never fell back mid-stream
        # Both pre-chunk failed usage (200 in) and mid-stream partial usage (300 in, 20 out) accounted
        stats = router.stats()
        expected_fail = ((200 / 1_000_000) * 3.0) + (
            (300 / 1_000_000) * 3.0 + (20 / 1_000_000) * 15.0
        )
        assert stats.failed_attempt_cost_usd == pytest.approx(expected_fail, rel=1e-6)


class TestPhase2CGatewayAndEnvConfig:
    def test_env_config_loads_fallbacks_and_cost_policies(self) -> None:
        env = {
            "OPENAI_API_KEY": "sk-secret-openai",
            "OPENAI_MODELS": "gpt-4o-mini,gpt-4o",
            "ANTHROPIC_API_KEY": "sk-secret-ant",
            "ANTHROPIC_MODELS": "claude-3-5-sonnet,claude-haiku",
            "EMBEDDING_MODEL": "hash",
            "INFERROUTE_SIMPLE_MODEL": "anthropic/claude-haiku",
            "INFERROUTE_SIMPLE_FALLBACK_MODELS": "openai/gpt-4o-mini",
            "INFERROUTE_MODERATE_MODEL": "openai/gpt-4o",
            "INFERROUTE_COMPLEX_MODEL": "anthropic/claude-3-5-sonnet",
            "INFERROUTE_COMPLEX_FALLBACK_MODELS": "openai/gpt-4o",
            "INFERROUTE_SELECTION_POLICY": "lowest_estimated_cost",
            "INFERROUTE_UNKNOWN_PRICING_POLICY": "exclude_unknown",
        }
        cfg = GatewayConfig.from_env(env)
        assert cfg.model_tiers is not None
        assert cfg.model_tiers.simple_fallback_models == ["openai/gpt-4o-mini"]
        assert cfg.model_tiers.selection_policy == TierSelectionPolicy.LOWEST_ESTIMATED_COST
        assert cfg.model_tiers.unknown_pricing_policy == UnknownPricingPolicy.EXCLUDE_UNKNOWN

    def test_gateway_headers_include_cost_policy_status_fallback_and_omit_unknown_cost(
        self,
    ) -> None:
        tiers = ModelTierConfig(
            simple_model="ollama/custom-local",
            simple_fallback_models=["openai/gpt-4o-mini"],
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
            complex_fallback_models=["openai/gpt-4o"],
            selection_policy=TierSelectionPolicy.PRIMARY_FIRST,
        )
        router = LLMRouter(
            providers=_providers_cfg(),
            cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
            model_tiers=tiers,
        )
        # Unknown-priced primary succeeds -> X-InferRoute-Estimated-Cost-USD must be OMITTED
        router._providers["ollama"] = _ScriptedProvider("ollama")  # noqa: SLF001
        # Complex primary fails pre-first-chunk -> falls back to gpt-4o
        router._providers["anthropic"] = _ScriptedProvider(  # noqa: SLF001
            "anthropic",
            stream_scripts=[[ProviderError("503 unavailable", status_code=503)]],
        )
        router._providers["openai"] = _ScriptedProvider("openai")  # noqa: SLF001

        client = TestClient(create_app(router, enable_metrics=False))

        unknown_resp = client.post(
            "/v1/chat/completions",
            json={"model": AUTO_ROUTING_MODEL, "messages": _simple_msgs()},
        )
        assert unknown_resp.status_code == 200
        assert unknown_resp.headers["x-inferroute-selection-policy"] == "primary_first"
        assert unknown_resp.headers["x-inferroute-pricing-status"] == "unknown"
        assert unknown_resp.headers["x-inferroute-fallback-used"] == "false"
        assert unknown_resp.headers["x-inferroute-selected-tier"] == "simple"
        assert "x-inferroute-estimated-cost-usd" not in unknown_resp.headers

        # Streaming complex request with pre-chunk fallback -> headers finalized before stream begins!
        stream_resp = client.post(
            "/v1/chat/completions",
            json={"model": AUTO_ROUTING_MODEL, "stream": True, "messages": _complex_msgs()},
        )
        assert stream_resp.status_code == 200
        assert stream_resp.headers["x-inferroute-selected-model"] == "gpt-4o"
        assert stream_resp.headers["x-inferroute-selection-policy"] == "primary_first"
        assert stream_resp.headers["x-inferroute-pricing-status"] == "verified"
        assert stream_resp.headers["x-inferroute-fallback-used"] == "true"
        assert float(stream_resp.headers["x-inferroute-estimated-cost-usd"]) > 0.0
