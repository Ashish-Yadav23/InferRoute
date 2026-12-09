from __future__ import annotations

import time
from datetime import date, timedelta
from unittest.mock import AsyncMock

import httpx
import pytest

from llm_cache_router.pricing.manager import (
    DEFAULT_REMOTE_URL,
    PricingManager,
    UntrustedPricingSourceError,
)
from llm_cache_router.pricing.models import ModelPricing


def test_pricing_manager_loads_bundled_data() -> None:
    manager = PricingManager()
    assert manager.get("openai/gpt-4o")["input"] == 2.50

    mini = manager.get_model_pricing("openai/gpt-4o-mini")
    assert isinstance(mini, ModelPricing)
    assert mini.provider == "openai"
    assert mini.model == "gpt-4o-mini"
    assert mini.input_price_per_million_tokens == 0.15
    assert mini.output_price_per_million_tokens == 0.60
    assert mini.cached_input_price_per_million_tokens == 0.075
    assert mini.currency == "USD"
    assert mini.source_url == "https://openai.com/api/pricing/"
    assert mini.is_free is False


def test_pricing_override_takes_priority() -> None:
    manager = PricingManager(pricing_override={"openai/gpt-4o": {"input": 1.00, "output": 5.00}})
    assert manager.get("openai/gpt-4o")["input"] == 1.00


@pytest.mark.asyncio
async def test_ensure_fresh_skips_fetch_when_ttl_not_expired() -> None:
    manager = PricingManager(ttl_seconds=3600)
    manager._fetch_remote = AsyncMock()  # type: ignore[method-assign]  # noqa: SLF001
    manager._loaded_at = time.monotonic()  # noqa: SLF001

    await manager.ensure_fresh()

    manager._fetch_remote.assert_not_called()  # type: ignore[attr-defined]  # noqa: SLF001


@pytest.mark.asyncio
async def test_ensure_fresh_fetches_when_ttl_expired() -> None:
    manager = PricingManager(ttl_seconds=3600)
    manager._fetch_remote = AsyncMock()  # type: ignore[method-assign]  # noqa: SLF001
    manager._loaded_at = 0.0  # noqa: SLF001

    await manager.ensure_fresh()

    manager._fetch_remote.assert_awaited_once()  # type: ignore[attr-defined]  # noqa: SLF001


@pytest.mark.asyncio
async def test_fetch_remote_network_error_does_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = PricingManager()
    before = manager.all

    async def _raise_connect_error(*args: object, **kwargs: object) -> object:  # noqa: ARG001
        raise httpx.ConnectError("network error")

    monkeypatch.setattr(httpx.AsyncClient, "get", _raise_connect_error)

    await manager._fetch_remote()  # noqa: SLF001

    assert manager.all == before


def test_get_unknown_model_returns_zero_cost() -> None:
    manager = PricingManager()
    assert manager.get("unknown/model") == {"input": 0.0, "output": 0.0}


def test_verified_free_vs_unknown_pricing_distinguished() -> None:
    manager = PricingManager()

    free_model = manager.get_model_pricing("ollama/llama3.2")
    assert free_model is not None
    assert free_model.is_free is True
    assert free_model.verified_free is True
    assert free_model.input_price_per_million_tokens == 0.0
    assert free_model.output_price_per_million_tokens == 0.0

    unknown_model = manager.get_model_pricing("gemini/unlisted-custom-model")
    assert unknown_model is None
    assert manager.get_or_none("gemini/unlisted-custom-model") is None


def test_untrusted_remote_url_rejected() -> None:
    with pytest.raises(UntrustedPricingSourceError):
        PricingManager(remote_url="https://untrusted.example.com/pricing.json")

    with pytest.raises(UntrustedPricingSourceError):
        PricingManager(
            remote_url="http://raw.githubusercontent.com/svalench/llm-cache-router/main/pricing.json"
        )


def test_pricing_staleness_detection() -> None:
    manager = PricingManager(ttl_seconds=60, stale_after_days=7)
    # Offline bundled catalog verified on catalog date is fresh within window
    fresh_today = date.fromisoformat(manager.catalog_status().last_verified_at or "2026-12-09")
    assert manager.is_stale(today=fresh_today) is False

    # Past max age -> stale
    assert manager.is_stale(today=fresh_today + timedelta(days=10)) is True

    # After remote load, expired TTL -> stale
    manager._loaded_at = 100.0  # noqa: SLF001
    assert manager.is_stale(now_monotonic=120.0) is False
    assert manager.is_stale(now_monotonic=200.0) is True


@pytest.mark.asyncio
async def test_atomic_catalog_update_preserves_valid_catalog_on_invalid_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = PricingManager(
        trusted_remote_urls=[DEFAULT_REMOTE_URL],
        ttl_seconds=3600,
    )
    before = manager.all_models()

    # Invalid negative price in remote response -> rejected & old catalog preserved
    bad_response = httpx.Response(
        200,
        json={"openai/gpt-4o": {"input": -1.0, "output": 10.0}},
        request=httpx.Request("GET", DEFAULT_REMOTE_URL),
    )

    async def _return_bad(*args: object, **kwargs: object) -> httpx.Response:  # noqa: ARG001
        return bad_response

    monkeypatch.setattr(httpx.AsyncClient, "get", _return_bad)
    await manager._fetch_remote()  # noqa: SLF001

    assert manager.all_models() == before
    assert manager.is_stale() is True

    # Valid remote payload -> atomic update succeeds
    good_response = httpx.Response(
        200,
        json={
            "_meta": {"updated_at": "2026-12-09"},
            "openai/gpt-4o": {"input": 2.5, "output": 10.0, "cached_input": 1.25},
            "ollama/llama3.2": {"input": 0.0, "output": 0.0, "verified_free": True},
        },
        request=httpx.Request("GET", DEFAULT_REMOTE_URL),
    )

    async def _return_good(*args: object, **kwargs: object) -> httpx.Response:  # noqa: ARG001
        return good_response

    monkeypatch.setattr(httpx.AsyncClient, "get", _return_good)
    await manager._fetch_remote()  # noqa: SLF001

    assert manager.catalog_status().source == "remote"
    assert manager.catalog_status().is_stale is False
    assert set(manager.all_models().keys()) == {"openai/gpt-4o", "ollama/llama3.2"}
    assert manager.get_model_pricing("openai/gpt-4o").cached_input_price_per_million_tokens == 1.25  # type: ignore[union-attr]
