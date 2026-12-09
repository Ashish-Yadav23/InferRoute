from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Collection
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from llm_cache_router.pricing.models import ModelPricing, PricingCatalogStatus

logger = logging.getLogger(__name__)

DEFAULT_REMOTE_URL = (
    "https://raw.githubusercontent.com/svalench/llm-cache-router/main/"
    "llm_cache_router/pricing/pricing.json"
)
_DEFAULT_PRICE = {"input": 0.0, "output": 0.0}
_DEFAULT_STALE_AFTER_DAYS = 30


class UntrustedPricingSourceError(ValueError):
    """Raised when a pricing refresh source URL is not in the trusted allowlist."""


class PricingValidationError(ValueError):
    """Raised when a pricing catalog payload fails schema or non-negativity validation."""


def _bundled_pricing_path() -> Path:
    return Path(__file__).with_name("pricing.json")


def _split_model_key(model_key: str) -> tuple[str, str]:
    if "/" not in model_key:
        raise PricingValidationError(
            f"Pricing key must use '<provider>/<model>' format (got {model_key!r})"
        )
    provider_name, model_name = model_key.split("/", 1)
    if not provider_name.strip() or not model_name.strip():
        raise PricingValidationError(f"Pricing key has empty provider/model (got {model_key!r})")
    return provider_name.strip(), model_name.strip()


def _entry_to_model_pricing(
    model_key: str,
    raw_value: Any,
    extra_meta: dict[str, Any] | None = None,
) -> ModelPricing:
    if not isinstance(raw_value, dict):
        raise PricingValidationError(f"Pricing entry for {model_key!r} must be an object")

    merged: dict[str, Any] = {}
    if isinstance(extra_meta, dict):
        merged.update(extra_meta)
    merged.update(raw_value)

    if "input" in raw_value:
        merged["input_price_per_million_tokens"] = raw_value["input"]
    elif "input_price_per_million_tokens" not in merged:
        raise PricingValidationError(f"Pricing entry for {model_key!r} missing input price")

    if "output" in raw_value:
        merged["output_price_per_million_tokens"] = raw_value["output"]
    elif "output_price_per_million_tokens" not in merged:
        raise PricingValidationError(f"Pricing entry for {model_key!r} missing output price")

    if "cached_input" in raw_value:
        merged["cached_input_price_per_million_tokens"] = raw_value["cached_input"]
    elif "cached_input_price_per_million_tokens" not in raw_value and (
        merged.get("cached_input") is not None
        and "cached_input_price_per_million_tokens" not in merged
    ):
        merged["cached_input_price_per_million_tokens"] = merged["cached_input"]

    provider_name, model_name = _split_model_key(model_key)
    try:
        return ModelPricing(
            provider=str(merged.get("provider", provider_name)),
            model=str(merged.get("model", model_name)),
            input_price_per_million_tokens=float(merged["input_price_per_million_tokens"]),
            output_price_per_million_tokens=float(merged["output_price_per_million_tokens"]),
            cached_input_price_per_million_tokens=(
                float(merged["cached_input_price_per_million_tokens"])
                if merged.get("cached_input_price_per_million_tokens") is not None
                else None
            ),
            currency=merged.get("currency", "USD"),
            source_url=merged.get("source_url"),
            effective_date=merged.get("effective_date"),
            last_verified_at=merged.get("last_verified_at"),
            verified_free=bool(raw_value.get("verified_free", False)),
        )
    except Exception as exc:
        raise PricingValidationError(f"Invalid pricing entry for {model_key!r}: {exc}") from exc


def _normalize_catalog(
    payload: dict[str, Any],
    *,
    strict: bool = True,
) -> tuple[dict[str, ModelPricing], dict[str, dict[str, float]], str | None]:
    raw_catalog_meta = payload.get("_catalog")
    if raw_catalog_meta is not None and not isinstance(raw_catalog_meta, dict):
        if strict:
            raise PricingValidationError("Pricing '_catalog' section must be an object")
        raw_catalog_meta = {}
    catalog_meta = raw_catalog_meta if isinstance(raw_catalog_meta, dict) else {}

    meta = payload.get("_meta")
    verified_at = None
    if isinstance(meta, dict):
        raw_verified = meta.get("last_verified_at") or meta.get("updated_at")
        if isinstance(raw_verified, str) and raw_verified.strip():
            verified_at = raw_verified.strip()

    models: dict[str, ModelPricing] = {}
    legacy_data: dict[str, dict[str, float]] = {}

    for model_key, value in payload.items():
        if model_key.startswith("_"):
            continue
        extra_meta = catalog_meta.get(model_key) if isinstance(catalog_meta, dict) else None
        if extra_meta is None and verified_at is not None:
            extra_meta = {"last_verified_at": verified_at}
        elif isinstance(extra_meta, dict) and "last_verified_at" not in extra_meta and verified_at:
            extra_meta = {**extra_meta, "last_verified_at": verified_at}

        model_pricing = _entry_to_model_pricing(model_key, value, extra_meta=extra_meta)
        models[model_key] = model_pricing
        legacy_data[model_key] = {
            "input": model_pricing.input_price_per_million_tokens,
            "output": model_pricing.output_price_per_million_tokens,
        }

    if strict and not models:
        raise PricingValidationError("Pricing catalog must contain at least one model entry")

    return models, legacy_data, verified_at


def _normalize_payload(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    _, legacy_data, _ = _normalize_catalog(payload, strict=False)
    return legacy_data


def _validate_trusted_url(url: str, trusted_urls: frozenset[str]) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise UntrustedPricingSourceError(
            f"Remote pricing URL must use HTTPS with a valid host (got {url!r})"
        )
    if url not in trusted_urls:
        raise UntrustedPricingSourceError(
            f"Untrusted remote pricing URL {url!r}; only explicitly allowlisted official catalog "
            "URLs are permitted"
        )


class PricingManager:
    def __init__(
        self,
        remote_url: str = DEFAULT_REMOTE_URL,
        ttl_seconds: int = 3600,
        pricing_override: dict[str, dict[str, Any]] | None = None,
        *,
        trusted_remote_urls: Collection[str] | None = None,
        stale_after_days: int = _DEFAULT_STALE_AFTER_DAYS,
    ) -> None:
        allowlist = frozenset(
            trusted_remote_urls if trusted_remote_urls is not None else (DEFAULT_REMOTE_URL,)
        )
        _validate_trusted_url(remote_url, allowlist)
        self._remote_url = remote_url
        self._trusted_remote_urls = allowlist
        self._ttl_seconds = ttl_seconds
        self._stale_after_days = stale_after_days
        self._pricing_override = dict(pricing_override or {})

        bundled_catalog, bundled_legacy, verified_at = self._load_bundled_catalog()
        self._catalog_verified_at = verified_at
        self._catalog, self._data = self._merge_overrides(
            bundled_catalog, bundled_legacy, self._pricing_override
        )
        self._source: str = "override" if self._pricing_override else "bundled"
        self._loaded_at = 0.0
        self._last_refresh_failed = False
        self._lock = asyncio.Lock()

    async def ensure_fresh(self) -> None:
        now = time.monotonic()
        if self._loaded_at > 0.0 and now - self._loaded_at <= self._ttl_seconds:
            return

        async with self._lock:
            now = time.monotonic()
            if self._loaded_at > 0.0 and now - self._loaded_at <= self._ttl_seconds:
                return
            await self._fetch_remote()

    async def _fetch_remote(self) -> None:
        try:
            _validate_trusted_url(self._remote_url, self._trusted_remote_urls)
            async with httpx.AsyncClient(timeout=5.0, follow_redirects=False) as client:
                response = await client.get(self._remote_url)
                response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise PricingValidationError("Remote pricing payload must be an object")
            remote_catalog, remote_legacy, verified_at = _normalize_catalog(payload, strict=True)
            merged_catalog, merged_legacy = self._merge_overrides(
                remote_catalog, remote_legacy, self._pricing_override
            )
            # Atomic swap after complete validation
            self._catalog = merged_catalog
            self._data = merged_legacy
            self._catalog_verified_at = verified_at or date.today().isoformat()
            self._source = "override" if self._pricing_override else "remote"
            self._loaded_at = time.monotonic()
            self._last_refresh_failed = False
        except Exception as exc:  # noqa: BLE001
            self._last_refresh_failed = True
            logger.warning("Failed to refresh pricing data (preserving valid catalog): %s", exc)

    def get(self, model_key: str) -> dict[str, float]:
        pricing = self._data.get(model_key, _DEFAULT_PRICE)
        return {"input": pricing["input"], "output": pricing["output"]}

    def get_or_none(self, model_key: str) -> dict[str, float] | None:
        """Return input/output prices or None when the model is unknown to the catalog."""
        pricing = self._data.get(model_key)
        if pricing is None:
            return None
        return {"input": pricing["input"], "output": pricing["output"]}

    def get_model_pricing(self, model_key: str) -> ModelPricing | None:
        """Return structured ModelPricing, distinguishing verified free models from None (unknown)."""
        entry = self._catalog.get(model_key)
        if entry is None:
            return None
        return entry.model_copy(deep=True)

    @property
    def all(self) -> dict[str, dict[str, float]]:
        return {
            key: {"input": value["input"], "output": value["output"]}
            for key, value in self._data.items()
        }

    def all_models(self) -> dict[str, ModelPricing]:
        return {key: value.model_copy(deep=True) for key, value in self._catalog.items()}

    def is_stale(
        self,
        *,
        now_monotonic: float | None = None,
        today: date | None = None,
    ) -> bool:
        if self._last_refresh_failed:
            return True
        now_val = time.monotonic() if now_monotonic is None else now_monotonic
        if self._loaded_at > 0.0:
            return (now_val - self._loaded_at) > self._ttl_seconds
        if not self._catalog_verified_at:
            return True
        try:
            verified_date = date.fromisoformat(self._catalog_verified_at)
        except ValueError:
            return True
        ref_today = datetime.now(UTC).date() if today is None else today
        return (ref_today - verified_date).days > self._stale_after_days

    def catalog_status(
        self,
        *,
        now_monotonic: float | None = None,
        today: date | None = None,
    ) -> PricingCatalogStatus:
        source_val: str = self._source
        if source_val not in {"bundled", "remote", "override"}:
            source_val = "bundled"
        trusted = True
        try:
            _validate_trusted_url(self._remote_url, self._trusted_remote_urls)
        except UntrustedPricingSourceError:
            trusted = False
        return PricingCatalogStatus(
            source=source_val,  # type: ignore[arg-type]
            ttl_seconds=self._ttl_seconds,
            loaded_at_ts=self._loaded_at if self._loaded_at > 0.0 else None,
            last_verified_at=self._catalog_verified_at,
            is_stale=self.is_stale(now_monotonic=now_monotonic, today=today),
            trusted_remote=trusted,
            model_count=len(self._catalog),
        )

    async def sync_and_save(self) -> None:
        await self._fetch_remote()
        catalog_meta: dict[str, Any] = {}
        for key, item in self._catalog.items():
            entry_meta: dict[str, Any] = {
                "currency": item.currency,
                "verified_free": item.verified_free,
            }
            if item.cached_input_price_per_million_tokens is not None:
                entry_meta["cached_input"] = item.cached_input_price_per_million_tokens
            if item.source_url:
                entry_meta["source_url"] = item.source_url
            if item.effective_date:
                entry_meta["effective_date"] = item.effective_date
            if item.last_verified_at:
                entry_meta["last_verified_at"] = item.last_verified_at
            catalog_meta[key] = entry_meta

        payload: dict[str, Any] = {
            "_meta": {
                "updated_at": date.today().isoformat(),
                "source": self._remote_url,
            },
            "_catalog": catalog_meta,
        }
        payload.update(self._data)
        _bundled_pricing_path().write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _merge_overrides(
        base_catalog: dict[str, ModelPricing],
        base_legacy: dict[str, dict[str, float]],
        overrides: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, ModelPricing], dict[str, dict[str, float]]]:
        merged_catalog = {k: v.model_copy(deep=True) for k, v in base_catalog.items()}
        merged_legacy = {k: dict(v) for k, v in base_legacy.items()}
        for model_key, raw_override in overrides.items():
            existing = merged_catalog.get(model_key)
            existing_meta = existing.model_dump() if existing is not None else None
            parsed = _entry_to_model_pricing(model_key, raw_override, extra_meta=existing_meta)
            merged_catalog[model_key] = parsed
            merged_legacy[model_key] = {
                "input": parsed.input_price_per_million_tokens,
                "output": parsed.output_price_per_million_tokens,
            }
        return merged_catalog, merged_legacy

    def _load_bundled_catalog(
        self,
    ) -> tuple[dict[str, ModelPricing], dict[str, dict[str, float]], str | None]:
        try:
            payload = json.loads(_bundled_pricing_path().read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise PricingValidationError("Bundled pricing payload must be an object")
            return _normalize_catalog(payload, strict=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load bundled pricing data: %s", exc)
            return {}, {}, None

    def _load_bundled(self) -> dict[str, dict[str, float]]:
        _, legacy_data, _ = self._load_bundled_catalog()
        return legacy_data


_default_manager: PricingManager | None = None


def get_pricing_manager(**kwargs: Any) -> PricingManager:
    global _default_manager
    if _default_manager is None:
        _default_manager = PricingManager(**kwargs)
    return _default_manager
