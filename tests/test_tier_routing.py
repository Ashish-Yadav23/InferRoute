from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from llm_cache_router.gateway import GatewayConfig, build_router_from_env, create_app
from llm_cache_router.models import (
    CacheConfig,
    LLMResponse,
    LLMStreamChunk,
    Message,
    RoutingStrategy,
)
from llm_cache_router.providers.base import LLMProvider, ProviderConfig
from llm_cache_router.router import LLMRouter
from llm_cache_router.routing import (
    AUTO_ROUTING_MODEL,
    CLASSIFIER_VERSION,
    ROUTING_POLICY_VERSION,
    AutoRoutingConfigError,
    AutoRoutingNotConfiguredError,
    ComplexityClassifier,
    ComplexityConfig,
    ComplexityLevel,
    ComplexityResult,
    ModelTier,
    ModelTierConfig,
    RoutingDecision,
    TierRoutingPolicy,
)


class _MultiModelStubProvider(LLMProvider):
    """Offline stub provider recording calls without network I/O."""

    def __init__(self, provider_name: str, *, stream_text: str | None = None) -> None:
        super().__init__(ProviderConfig(name=provider_name, api_key=f"secret-{provider_name}-key"))
        self.provider_name = provider_name
        self.stream_text = stream_text
        self.complete_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.complete_calls.append(
            {
                "messages": messages,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "kwargs": kwargs,
            }
        )
        return LLMResponse(
            content=f"{self.provider_name}:{model}:ok",
            provider_used=self.provider_name,
            model_used=model,
            input_tokens=20,
            output_tokens=10,
            latency_ms=12,
        )

    async def stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        self.stream_calls.append(
            {
                "messages": messages,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "kwargs": kwargs,
            }
        )
        first_piece = self.stream_text or f"{self.provider_name}:{model}:"
        yield LLMStreamChunk(
            delta=first_piece,
            provider_used=self.provider_name,
            model_used=model,
            is_final=False,
        )
        yield LLMStreamChunk(
            delta="streamed",
            provider_used=self.provider_name,
            model_used=model,
            is_final=True,
            finish_reason="stop",
            input_tokens=15,
            output_tokens=8,
        )


class _ConstantEncoder:
    """Encoder returning identical 1D unit vectors to test cross-model cache isolation strictly."""

    dimension = 8

    def encode(self, text: str) -> np.ndarray:
        del text
        vec = np.zeros(self.dimension, dtype=np.float32)
        vec[0] = 1.0
        return vec


def _tier_config() -> ModelTierConfig:
    return ModelTierConfig(
        simple_model="openai/gpt-4o-mini",
        moderate_model="openai/gpt-4o",
        complex_model="anthropic/claude-3-5-sonnet",
    )


def _provider_settings() -> dict[str, dict[str, Any]]:
    return {
        "openai": {"api_key": "sk-secret-openai-1234", "models": ["gpt-4o-mini", "gpt-4o"]},
        "anthropic": {
            "api_key": "sk-ant-secret-5678",
            "models": ["claude-3-5-sonnet", "claude-haiku"],
        },
    }


def _make_stubbed_router(
    *,
    with_tiers: bool = True,
    strategy: RoutingStrategy = RoutingStrategy.CHEAPEST_FIRST,
    cache_config: CacheConfig | None = None,
) -> tuple[LLMRouter, _MultiModelStubProvider, _MultiModelStubProvider]:
    router = LLMRouter(
        providers=_provider_settings(),
        cache=cache_config
        or CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
        strategy=strategy,
        model_tiers=_tier_config() if with_tiers else None,
    )
    openai_stub = _MultiModelStubProvider("openai")
    anthropic_stub = _MultiModelStubProvider("anthropic")
    router._providers["openai"] = openai_stub  # noqa: SLF001
    router._providers["anthropic"] = anthropic_stub  # noqa: SLF001
    return router, openai_stub, anthropic_stub


class TestTierMappingAndValidation:
    @pytest.mark.parametrize(
        ("score", "level", "expected_tier", "expected_provider", "expected_model"),
        [
            (0, ComplexityLevel.SIMPLE, ModelTier.SIMPLE, "openai", "gpt-4o-mini"),
            (30, ComplexityLevel.SIMPLE, ModelTier.SIMPLE, "openai", "gpt-4o-mini"),
            (31, ComplexityLevel.MODERATE, ModelTier.MODERATE, "openai", "gpt-4o"),
            (65, ComplexityLevel.MODERATE, ModelTier.MODERATE, "openai", "gpt-4o"),
            (66, ComplexityLevel.COMPLEX, ModelTier.COMPLEX, "anthropic", "claude-3-5-sonnet"),
            (100, ComplexityLevel.COMPLEX, ModelTier.COMPLEX, "anthropic", "claude-3-5-sonnet"),
        ],
    )
    def test_complexity_levels_and_boundaries_map_to_expected_tiers(
        self,
        score: int,
        level: ComplexityLevel,
        expected_tier: ModelTier,
        expected_provider: str,
        expected_model: str,
    ) -> None:
        policy = TierRoutingPolicy(_tier_config(), providers=_provider_settings())
        result = ComplexityResult(
            score=score,
            level=level,
            reasons=["boundary_test"],
            classifier_version=CLASSIFIER_VERSION,
        )
        decision = policy.resolve_complexity(result)

        assert isinstance(decision, RoutingDecision)
        assert decision.requested_model == AUTO_ROUTING_MODEL
        assert decision.selected_tier == expected_tier
        assert decision.selected_provider == expected_provider
        assert decision.resolved_model == expected_model
        assert decision.provider_model_key == f"{expected_provider}/{expected_model}"
        assert decision.complexity_score == score
        assert decision.complexity_level == level
        assert decision.classifier_version == CLASSIFIER_VERSION
        assert decision.routing_policy_version == ROUTING_POLICY_VERSION

    @pytest.mark.parametrize(
        "kwargs",
        [
            {
                "simple_model": "gpt-4o-mini",
                "moderate_model": "openai/gpt-4o",
                "complex_model": "anthropic/claude-3-5-sonnet",
            },
            {
                "simple_model": "openai/",
                "moderate_model": "openai/gpt-4o",
                "complex_model": "anthropic/claude-3-5-sonnet",
            },
            {
                "simple_model": "/gpt-4o-mini",
                "moderate_model": "openai/gpt-4o",
                "complex_model": "anthropic/claude-3-5-sonnet",
            },
        ],
    )
    def test_malformed_tier_target_format_rejected(self, kwargs: dict[str, str]) -> None:
        with pytest.raises(ValidationError):
            ModelTierConfig(**kwargs)

    def test_unsupported_unconfigured_or_unregistered_tier_targets_rejected(self) -> None:
        bad_provider = ModelTierConfig(
            simple_model="unknown_vendor/tiny",
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
        )
        with pytest.raises(AutoRoutingConfigError, match="unsupported provider"):
            TierRoutingPolicy(bad_provider, providers=_provider_settings())

        missing_provider = ModelTierConfig(
            simple_model="openai/gpt-4o-mini",
            moderate_model="gemini/gemini-1.5-flash",
            complex_model="anthropic/claude-3-5-sonnet",
        )
        with pytest.raises(AutoRoutingConfigError, match="not configured"):
            TierRoutingPolicy(missing_provider, providers=_provider_settings())

        unregistered_model = ModelTierConfig(
            simple_model="openai/gpt-4o-mini",
            moderate_model="openai/gpt-4.1-nonexistent",
            complex_model="anthropic/claude-3-5-sonnet",
        )
        with pytest.raises(AutoRoutingConfigError, match="not registered in configured models"):
            TierRoutingPolicy(unregistered_model, providers=_provider_settings())

    def test_environment_configuration_loading(self) -> None:
        env = {
            "OPENAI_API_KEY": "sk-secret-openai-999",
            "OPENAI_MODELS": "gpt-4o-mini,gpt-4o",
            "ANTHROPIC_API_KEY": "sk-ant-secret-999",
            "ANTHROPIC_MODELS": "claude-3-5-sonnet",
            "EMBEDDING_MODEL": "hash",
            "INFERROUTE_SIMPLE_MODEL": "openai/gpt-4o-mini",
            "INFERROUTE_MODERATE_MODEL": "openai/gpt-4o",
            "INFERROUTE_COMPLEX_MODEL": "anthropic/claude-3-5-sonnet",
        }
        cfg = GatewayConfig.from_env(env)
        assert cfg.model_tiers == _tier_config()

        router = build_router_from_env(env)
        assert router.auto_routing_enabled is True
        assert any(m["id"] == AUTO_ROUTING_MODEL for m in router.configured_models())

    def test_environment_partial_or_invalid_tier_config_fails_clearly(self) -> None:
        partial_env = {
            "OPENAI_API_KEY": "sk-secret-openai-999",
            "OPENAI_MODELS": "gpt-4o-mini,gpt-4o",
            "INFERROUTE_SIMPLE_MODEL": "openai/gpt-4o-mini",
        }
        with pytest.raises(AutoRoutingConfigError, match="INFERROUTE_MODERATE_MODEL"):
            GatewayConfig.from_env(partial_env)

        unset_env = {
            "OPENAI_API_KEY": "sk-secret-openai-999",
            "OPENAI_MODELS": "gpt-4o-mini,gpt-4o",
        }
        cfg_without_tiers = GatewayConfig.from_env(unset_env)
        assert cfg_without_tiers.model_tiers is None


class TestRouterAutoAndExplicitRouting:
    async def test_auto_routing_routes_simple_moderate_and_complex_queries(self) -> None:
        router, openai_stub, anthropic_stub = _make_stubbed_router()

        simple_resp = await router.complete(
            [{"role": "user", "content": "What is HTTP?"}],
            model=AUTO_ROUTING_MODEL,
            temperature=0.2,
            max_tokens=150,
            seed=42,
        )
        assert simple_resp.provider_used == "openai"
        assert simple_resp.model_used == "gpt-4o-mini"
        assert simple_resp.routing_decision is not None
        assert simple_resp.routing_decision.selected_tier == ModelTier.SIMPLE
        assert simple_resp.routing_decision.complexity_level == ComplexityLevel.SIMPLE
        assert openai_stub.complete_calls[0]["max_tokens"] == 150
        assert openai_stub.complete_calls[0]["kwargs"]["seed"] == 42

        moderate_resp = await router.complete(
            [
                {
                    "role": "user",
                    "content": (
                        "Write a Python function that parses a CSV file, handles missing "
                        "values, and returns summary statistics."
                    ),
                }
            ],
            model=AUTO_ROUTING_MODEL,
        )
        assert moderate_resp.provider_used == "openai"
        assert moderate_resp.model_used == "gpt-4o"
        assert moderate_resp.routing_decision is not None
        assert moderate_resp.routing_decision.selected_tier == ModelTier.MODERATE
        assert moderate_resp.routing_decision.complexity_level == ComplexityLevel.MODERATE

        complex_resp = await router.complete(
            [
                {
                    "role": "user",
                    "content": (
                        "Design a multi-region distributed rate limiter and LLM gateway "
                        "supporting high availability, consensus or eventual consistency "
                        "trade-offs, backpressure, circuit breaking, and sub-10ms P99 latency."
                    ),
                }
            ],
            model=AUTO_ROUTING_MODEL,
        )
        assert complex_resp.provider_used == "anthropic"
        assert complex_resp.model_used == "claude-3-5-sonnet"
        assert complex_resp.routing_decision is not None
        assert complex_resp.routing_decision.selected_tier == ModelTier.COMPLEX
        assert complex_resp.routing_decision.complexity_level == ComplexityLevel.COMPLEX
        assert len(openai_stub.complete_calls) == 2
        assert len(anthropic_stub.complete_calls) == 1

    async def test_auto_routing_with_fallback_strategy_still_respects_resolved_tier(self) -> None:
        router, _, anthropic_stub = _make_stubbed_router(strategy=RoutingStrategy.FALLBACK_CHAIN)
        complex_resp = await router.complete(
            [
                {
                    "role": "user",
                    "content": (
                        "Debug this C++ multithreaded std::shared_ptr race condition causing "
                        "a segfault under lock-free reads; analyze memory ordering "
                        "(memory_order_acquire/release), undefined behavior, and deadlocks."
                    ),
                }
            ],
            model=AUTO_ROUTING_MODEL,
        )
        assert complex_resp.provider_used == "anthropic"
        assert complex_resp.model_used == "claude-3-5-sonnet"
        assert len(anthropic_stub.complete_calls) == 1

    async def test_explicit_model_bypasses_complexity_classifier(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        router, openai_stub, _ = _make_stubbed_router()

        def _fail_if_called(self: ComplexityClassifier, messages: Any) -> ComplexityResult:
            raise AssertionError("ComplexityClassifier must not run for explicit model requests")

        monkeypatch.setattr(ComplexityClassifier, "classify", _fail_if_called)

        resp = await router.complete(
            [{"role": "user", "content": "What is HTTP?"}],
            model="gpt-4o",
        )
        assert resp.provider_used == "openai"
        assert resp.model_used == "gpt-4o"
        assert resp.routing_decision is None
        assert len(openai_stub.complete_calls) == 1

        chunks = [
            chunk
            async for chunk in router.stream(
                [{"role": "user", "content": "Stream explicit test."}],
                model="gpt-4o-mini",
            )
        ]
        assert chunks[-1].model_used == "gpt-4o-mini"
        assert all(chunk.routing_decision is None for chunk in chunks)

    async def test_auto_routing_classifies_once_per_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        router, _, _ = _make_stubbed_router()
        classify_calls = 0
        original = ComplexityClassifier.classify

        def _counting_classify(self: ComplexityClassifier, messages: Any) -> ComplexityResult:
            nonlocal classify_calls
            classify_calls += 1
            return original(self, messages)

        monkeypatch.setattr(ComplexityClassifier, "classify", _counting_classify)

        await router.complete(
            [{"role": "user", "content": "What is HTTP?"}], model=AUTO_ROUTING_MODEL
        )
        assert classify_calls == 1

        _ = [
            c
            async for c in router.stream(
                [{"role": "user", "content": "What is DNS resolution?"}],
                model=AUTO_ROUTING_MODEL,
            )
        ]
        assert classify_calls == 2

    async def test_auto_routing_unconfigured_raises_clear_error(self) -> None:
        router, openai_stub, anthropic_stub = _make_stubbed_router(with_tiers=False)

        with pytest.raises(AutoRoutingNotConfiguredError, match="not configured"):
            await router.complete(
                [{"role": "user", "content": "What is HTTP?"}],
                model=AUTO_ROUTING_MODEL,
            )

        with pytest.raises(AutoRoutingNotConfiguredError, match="not configured"):
            async for _ in router.stream(
                [{"role": "user", "content": "What is HTTP?"}],
                model=AUTO_ROUTING_MODEL,
            ):
                pass

        assert len(openai_stub.complete_calls) == 0
        assert len(anthropic_stub.complete_calls) == 0

    async def test_auto_routing_streaming_miss_and_cache_hit(self) -> None:
        router, _, anthropic_stub = _make_stubbed_router()
        prompt = [
            {
                "role": "user",
                "content": (
                    "Debug this C++ std::atomic lock-free race condition causing a segfault "
                    "and analyze memory_order_acquire semantics and deadlocks."
                ),
            }
        ]

        miss_chunks = [chunk async for chunk in router.stream(prompt, model=AUTO_ROUTING_MODEL)]
        assert len(anthropic_stub.stream_calls) == 1
        assert all(chunk.model_used == "claude-3-5-sonnet" for chunk in miss_chunks)
        assert all(chunk.provider_used == "anthropic" for chunk in miss_chunks)
        assert miss_chunks[0].routing_decision is not None
        assert miss_chunks[0].routing_decision.selected_tier == ModelTier.COMPLEX
        assert miss_chunks[-1].is_final is True

        hit_chunks = [chunk async for chunk in router.stream(prompt, model=AUTO_ROUTING_MODEL)]
        assert len(anthropic_stub.stream_calls) == 1
        assert len(hit_chunks) == 1
        assert hit_chunks[0].cache_hit is True
        assert hit_chunks[0].model_used == "claude-3-5-sonnet"
        assert hit_chunks[0].provider_used == "anthropic"
        assert hit_chunks[0].routing_decision is not None
        assert hit_chunks[0].routing_decision.selected_tier == ModelTier.COMPLEX


class TestAutoRoutingCacheIsolation:
    async def test_semantically_identical_vectors_across_different_tiers_do_not_collide(
        self,
    ) -> None:
        cache_cfg = CacheConfig(
            backend="memory", threshold=0.5, min_query_length=1, embedding_model="hash"
        )
        router, openai_stub, anthropic_stub = _make_stubbed_router(cache_config=cache_cfg)
        # Replace encoder with constant vector so semantic similarity is 1.0 between any two prompts.
        from llm_cache_router.cache.memory import InMemorySemanticCache

        router._cache = InMemorySemanticCache(cache_cfg, encoder=_ConstantEncoder())  # noqa: SLF001

        simple_resp = await router.complete(
            [{"role": "user", "content": "What is TLS?"}],
            model=AUTO_ROUTING_MODEL,
        )
        assert simple_resp.model_used == "gpt-4o-mini"
        assert simple_resp.cache_hit is False

        complex_resp = await router.complete(
            [
                {
                    "role": "user",
                    "content": (
                        "Design a multi-region distributed TLS termination architecture "
                        "with zero downtime failover, strict latency constraints, and "
                        "consensus replication."
                    ),
                }
            ],
            model=AUTO_ROUTING_MODEL,
        )
        assert complex_resp.cache_hit is False
        assert complex_resp.model_used == "claude-3-5-sonnet"
        assert complex_resp.provider_used == "anthropic"
        assert len(openai_stub.complete_calls) == 1
        assert len(anthropic_stub.complete_calls) == 1

    async def test_cache_hit_preserves_routing_metadata_and_does_not_leak_to_explicit(self) -> None:
        router, openai_stub, _ = _make_stubbed_router()
        msgs = [{"role": "user", "content": "What is DNS resolution?"}]

        first = await router.complete(msgs, model=AUTO_ROUTING_MODEL)
        assert first.cache_hit is False
        assert first.model_used == "gpt-4o-mini"
        assert first.routing_decision is not None
        assert first.routing_decision.selected_tier == ModelTier.SIMPLE

        second = await router.complete(msgs, model=AUTO_ROUTING_MODEL)
        assert second.cache_hit is True
        assert second.model_used == "gpt-4o-mini"
        assert second.routing_decision is not None
        assert second.routing_decision.requested_model == AUTO_ROUTING_MODEL
        assert second.routing_decision.selected_tier == ModelTier.SIMPLE

        explicit_hit = await router.complete(msgs, model="gpt-4o-mini")
        assert explicit_hit.cache_hit is True
        assert explicit_hit.model_used == "gpt-4o-mini"
        assert explicit_hit.routing_decision is None
        assert len(openai_stub.complete_calls) == 1

    async def test_tier_config_change_does_not_reuse_stale_model_cache(self) -> None:
        cache_cfg = CacheConfig(
            backend="memory", threshold=0.9, min_query_length=1, embedding_model="hash"
        )
        router_a, stub_a_openai, _ = _make_stubbed_router(cache_config=cache_cfg)

        first = await router_a.complete(
            [{"role": "user", "content": "What is HTTP?"}],
            model=AUTO_ROUTING_MODEL,
        )
        assert first.model_used == "gpt-4o-mini"

        # Simulate reconfigured tier 1 pointing simple queries to gpt-4o sharing the same cache backend.
        updated_tiers = ModelTierConfig(
            simple_model="openai/gpt-4o",
            moderate_model="openai/gpt-4o",
            complex_model="anthropic/claude-3-5-sonnet",
        )
        router_a._tier_policy = TierRoutingPolicy(updated_tiers, providers=_provider_settings())  # noqa: SLF001

        second = await router_a.complete(
            [{"role": "user", "content": "What is HTTP?"}],
            model=AUTO_ROUTING_MODEL,
        )
        assert second.cache_hit is False
        assert second.model_used == "gpt-4o"
        assert len(stub_a_openai.complete_calls) == 2

    async def test_auto_routing_preserves_parameter_fingerprints_and_cache_bypass(self) -> None:
        router, openai_stub, _ = _make_stubbed_router()
        msgs = [{"role": "user", "content": "What is TLS?"}]

        r1 = await router.complete(msgs, model=AUTO_ROUTING_MODEL, temperature=0.0)
        assert r1.cache_hit is False

        r2 = await router.complete(msgs, model=AUTO_ROUTING_MODEL, temperature=0.7)
        assert r2.cache_hit is False
        assert r2.model_used == "gpt-4o-mini"

        tools_spec = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
        r3 = await router.complete(msgs, model=AUTO_ROUTING_MODEL, tools=tools_spec)
        r4 = await router.complete(msgs, model=AUTO_ROUTING_MODEL, tools=tools_spec)
        assert r3.cache_hit is False
        assert r4.cache_hit is False
        assert len(openai_stub.complete_calls) == 4

    async def test_custom_complexity_config_controls_tier_selection(self) -> None:
        router = LLMRouter(
            providers=_provider_settings(),
            cache=CacheConfig(backend="memory", min_query_length=1, embedding_model="hash"),
            model_tiers=_tier_config(),
            complexity_config=ComplexityConfig(
                simple_threshold=2,
                moderate_threshold=3,
                complex_threshold=100,
            ),
        )
        anthropic_stub = _MultiModelStubProvider("anthropic")
        router._providers["anthropic"] = anthropic_stub  # noqa: SLF001

        resp = await router.complete(
            [{"role": "user", "content": "What is HTTP?"}],
            model=AUTO_ROUTING_MODEL,
        )
        assert resp.provider_used == "anthropic"
        assert resp.model_used == "claude-3-5-sonnet"
        assert resp.routing_decision is not None
        assert resp.routing_decision.selected_tier == ModelTier.COMPLEX


class TestGatewayAutoRoutingIntegration:
    def test_models_endpoint_includes_virtual_alias_only_when_configured(self) -> None:
        unconfigured_router, _, _ = _make_stubbed_router(with_tiers=False)
        app_no_auto = create_app(unconfigured_router, enable_metrics=False)
        client_no_auto = TestClient(app_no_auto)
        resp_no_auto = client_no_auto.get("/v1/models")
        assert resp_no_auto.status_code == 200
        ids_no_auto = [item["id"] for item in resp_no_auto.json()["data"]]
        assert AUTO_ROUTING_MODEL not in ids_no_auto
        assert "sk-secret-openai-1234" not in resp_no_auto.text

        configured_router, _, _ = _make_stubbed_router(with_tiers=True)
        app_with_auto = create_app(configured_router, enable_metrics=False)
        client_with_auto = TestClient(app_with_auto)
        resp_with_auto = client_with_auto.get("/v1/models")
        assert resp_with_auto.status_code == 200
        data_with_auto = resp_with_auto.json()["data"]
        auto_cards = [item for item in data_with_auto if item["id"] == AUTO_ROUTING_MODEL]
        assert len(auto_cards) == 1
        assert auto_cards[0]["owned_by"] == "inferroute"
        assert "sk-ant-secret-5678" not in resp_with_auto.text

    def test_gateway_chat_completions_non_streaming_and_headers(self) -> None:
        router, openai_stub, _ = _make_stubbed_router(with_tiers=True)
        client = TestClient(create_app(router, enable_metrics=False))

        payload = {
            "model": AUTO_ROUTING_MODEL,
            "messages": [{"role": "user", "content": "What is HTTP?"}],
        }
        first = client.post("/v1/chat/completions", json=payload)
        assert first.status_code == 200
        body = first.json()
        assert body["model"] == "gpt-4o-mini"
        assert body["choices"][0]["message"]["content"] == "openai:gpt-4o-mini:ok"
        assert first.headers["x-inferroute-requested-model"] == AUTO_ROUTING_MODEL
        assert first.headers["x-inferroute-selected-model"] == "gpt-4o-mini"
        assert first.headers["x-inferroute-complexity-level"] == "simple"
        assert int(first.headers["x-inferroute-complexity-score"]) <= 30
        assert first.headers["x-inferroute-selected-tier"] == "simple"
        assert first.headers["x-inferroute-provider"] == "openai"
        assert first.headers["x-inferroute-cache-hit"] == "false"

        second = client.post("/v1/chat/completions", json=payload)
        assert second.status_code == 200
        assert second.headers["x-inferroute-cache-hit"] == "true"
        assert second.headers["x-inferroute-requested-model"] == AUTO_ROUTING_MODEL
        assert second.headers["x-inferroute-selected-model"] == "gpt-4o-mini"
        assert second.headers["x-inferroute-selected-tier"] == "simple"
        assert float(second.headers["x-inferroute-cost-usd"]) == 0.0
        assert len(openai_stub.complete_calls) == 1

    def test_gateway_explicit_model_has_no_complexity_headers_or_classifier_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        router, _, _ = _make_stubbed_router(with_tiers=True)
        client = TestClient(create_app(router, enable_metrics=False))

        def _fail(self: ComplexityClassifier, messages: Any) -> ComplexityResult:
            raise AssertionError("Classifier should not be called on explicit model request")

        monkeypatch.setattr(ComplexityClassifier, "classify", _fail)

        resp = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "What is HTTP?"}]},
        )
        assert resp.status_code == 200
        assert resp.json()["model"] == "gpt-4o"
        assert resp.headers["x-inferroute-requested-model"] == "gpt-4o"
        assert resp.headers["x-inferroute-selected-model"] == "gpt-4o"
        assert "x-inferroute-complexity-level" not in resp.headers
        assert "x-inferroute-complexity-score" not in resp.headers
        assert "x-inferroute-selected-tier" not in resp.headers

    def test_gateway_streaming_auto_routing_headers_and_sse_chunks(self) -> None:
        router, _, anthropic_stub = _make_stubbed_router(with_tiers=True)
        client = TestClient(create_app(router, enable_metrics=False))

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": AUTO_ROUTING_MODEL,
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Design a multi-region distributed rate limiter supporting high "
                            "availability, consensus trade-offs, backpressure, and sub-10ms P99 latency."
                        ),
                    }
                ],
            },
        )
        assert resp.status_code == 200
        assert len(anthropic_stub.stream_calls) == 1
        assert resp.headers["x-inferroute-requested-model"] == AUTO_ROUTING_MODEL
        assert resp.headers["x-inferroute-selected-model"] == "claude-3-5-sonnet"
        assert resp.headers["x-inferroute-complexity-level"] == "complex"
        assert int(resp.headers["x-inferroute-complexity-score"]) >= 66
        assert resp.headers["x-inferroute-selected-tier"] == "complex"
        assert resp.headers["x-inferroute-provider"] == "anthropic"
        assert resp.headers["x-inferroute-cache-hit"] == "false"

        data_lines = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
        assert data_lines[-1] == "[DONE]"
        chunk_payloads = [json.loads(raw) for raw in data_lines[:-1]]
        assert all(chunk["model"] == "claude-3-5-sonnet" for chunk in chunk_payloads)
        assert chunk_payloads[-1]["usage"] == {
            "prompt_tokens": 15,
            "completion_tokens": 8,
            "total_tokens": 23,
        }

    def test_gateway_auto_routing_unconfigured_returns_openai_error_envelope(self) -> None:
        router, _, _ = _make_stubbed_router(with_tiers=False)
        client = TestClient(create_app(router, enable_metrics=False))

        for stream_flag in (False, True):
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": AUTO_ROUTING_MODEL,
                    "stream": stream_flag,
                    "messages": [{"role": "user", "content": "What is HTTP?"}],
                },
            )
            assert resp.status_code == 400
            err = resp.json()["error"]
            assert err["type"] == "invalid_request_error"
            assert err["param"] == "model"
            assert err["code"] == "auto_routing_not_configured"
            assert "sk-secret" not in resp.text
