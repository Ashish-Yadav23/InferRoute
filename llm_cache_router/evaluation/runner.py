from __future__ import annotations

import asyncio
import hashlib
import json
import os
import platform
import random
import subprocess
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from llm_cache_router.cost.estimator import RequestCostEstimator
from llm_cache_router.evaluation.dataset import BenchmarkCase, BenchmarkDataset, load_dataset
from llm_cache_router.evaluation.metrics import (
    build_comparison,
    compute_cost_metrics,
    compute_latency_metrics,
    compute_quality_metrics,
    compute_repeated_variance,
    compute_routing_accuracy,
)
from llm_cache_router.evaluation.mock_providers import SimulatedBenchmarkProvider
from llm_cache_router.evaluation.models import (
    BenchmarkMode,
    BenchmarkReport,
    ConfigurationId,
    ConfigurationReport,
    EvaluationRunConfig,
    ReproducibilityMetadata,
    RequestExecutionRecord,
)
from llm_cache_router.evaluation.quality import JudgeCallable, evaluate_response_quality
from llm_cache_router.models import CacheConfig, WarmupEntry
from llm_cache_router.pricing.manager import PricingManager
from llm_cache_router.router import LLMRouter, ProviderSettings
from llm_cache_router.routing.complexity import ComplexityClassifier
from llm_cache_router.routing.tiers import (
    AUTO_ROUTING_MODEL,
    ROUTING_POLICY_VERSION,
    ModelTierConfig,
)

ENV_ALLOW_LIVE_EVAL = "INFERROUTE_ALLOW_LIVE_EVAL"


class LiveBenchmarkSafetyError(ValueError):
    """Raised when live provider benchmark safety preconditions are not satisfied."""


def _detect_git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if completed.returncode == 0:
            return completed.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None
    return None


def _pricing_catalog_hash(pricing_manager: PricingManager) -> str:
    models_dump = {k: v.model_dump() for k, v in sorted(pricing_manager.all_models().items())}
    encoded = json.dumps(models_dump, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _parse_provider_model(key: str) -> tuple[str, str]:
    if "/" not in key:
        raise ValueError(f"Expected '<provider>/<model>' format, got {key!r}")
    provider, model = key.split("/", 1)
    return provider, model


def _build_offline_provider_settings(config: EvaluationRunConfig) -> ProviderSettings:
    by_provider: dict[str, list[str]] = {}
    all_keys = [
        config.baseline_model,
        config.model_tiers.simple_model,
        *config.model_tiers.simple_fallback_models,
        config.model_tiers.moderate_model,
        *config.model_tiers.moderate_fallback_models,
        config.model_tiers.complex_model,
        *config.model_tiers.complex_fallback_models,
    ]
    for key in all_keys:
        prov, mod = _parse_provider_model(key)
        lst = by_provider.setdefault(prov, [])
        if mod not in lst:
            lst.append(mod)

    settings: ProviderSettings = {}
    for prov, models in by_provider.items():
        if prov == "ollama":
            settings[prov] = {"base_url": "http://localhost:11434", "models": models}
        else:
            settings[prov] = {"api_key": f"offline-eval-{prov}", "models": models}
    return settings


def verify_live_safety(
    config: EvaluationRunConfig,
    cases: list[BenchmarkCase],
    pricing_manager: PricingManager,
    *,
    env: Mapping[str, str] | None = None,
) -> float:
    """Validate mandatory dual opt-in, credentials, bounded pricing, and spend limits."""
    source_env = os.environ if env is None else env
    if config.mode != BenchmarkMode.LIVE:
        raise LiveBenchmarkSafetyError("verify_live_safety requires mode=BenchmarkMode.LIVE")
    if not config.live_safety.cli_live_flag:
        raise LiveBenchmarkSafetyError("Live benchmark requires explicit --live opt-in flag")
    env_flag = source_env.get(ENV_ALLOW_LIVE_EVAL, "").strip().lower()
    if not (config.live_safety.enabled_by_env and env_flag in {"1", "true", "yes"}):
        raise LiveBenchmarkSafetyError(
            f"Live benchmark requires explicit {ENV_ALLOW_LIVE_EVAL}=true configuration"
        )
    if config.live_safety.max_spend_usd <= 0.0:
        raise LiveBenchmarkSafetyError("Live benchmark requires positive max_spend_usd > 0")
    if config.live_safety.max_requests <= 0:
        raise LiveBenchmarkSafetyError("Live benchmark requires positive max_requests > 0")

    # Verify required provider credentials without leaking secret values
    active_keys = [
        config.baseline_model,
        config.model_tiers.simple_model,
        *config.model_tiers.simple_fallback_models,
        config.model_tiers.moderate_model,
        *config.model_tiers.moderate_fallback_models,
        config.model_tiers.complex_model,
        *config.model_tiers.complex_fallback_models,
    ]
    required_providers = {_parse_provider_model(k)[0] for k in active_keys}
    env_key_map = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "minimax": "MINIMAX_API_KEY",
        "qwen": "QWEN_API_KEY",
    }
    for prov in sorted(required_providers):
        if prov == "ollama":
            continue
        if prov == "openai_compatible":
            if not source_env.get("OPENAI_COMPATIBLE_BASE_URL", "").strip():
                raise LiveBenchmarkSafetyError(
                    "Live benchmark missing OPENAI_COMPATIBLE_BASE_URL credential config"
                )
            continue
        env_var = env_key_map.get(prov)
        if env_var and not source_env.get(env_var, "").strip():
            raise LiveBenchmarkSafetyError(
                f"Live benchmark missing required credential environment variable: {env_var}"
            )

    # Preflight pricing & spend bounding check
    estimator = RequestCostEstimator(pricing_manager=pricing_manager)
    bounded_cases = cases[: config.live_safety.max_requests]
    unknown_models = [k for k in active_keys if pricing_manager.get_model_pricing(k) is None]
    if unknown_models and not config.live_safety.allow_unknown_pricing:
        raise LiveBenchmarkSafetyError(
            "Live benchmark aborted: unknown pricing cannot be spend-bounded for model(s): "
            f"{sorted(set(unknown_models))}"
        )

    total_est = 0.0
    for case in bounded_cases:
        max_cand_est = 0.0
        for key in set(active_keys):
            est = estimator.estimate_request(
                model_key=key,
                messages=case.messages,
                max_tokens=case.parameters.get("max_tokens"),
                max_completion_tokens=case.parameters.get("max_completion_tokens"),
                tools=case.parameters.get("tools"),
                response_format=case.parameters.get("response_format"),
            )
            val = (
                est.conservative_max_total_cost_usd
                if est.conservative_max_total_cost_usd is not None
                else est.estimated_total_cost_usd
            )
            if val is not None and val > max_cand_est:
                max_cand_est = val
        # Baseline + 3 other configs upper-bound across 4 configs
        total_est += max_cand_est * 4.0

    if total_est > config.live_safety.max_spend_usd:
        raise LiveBenchmarkSafetyError(
            f"Preflight estimated spend (${total_est:.4f}) exceeds configured "
            f"max_spend_usd (${config.live_safety.max_spend_usd:.4f})"
        )
    return total_est


class BenchmarkRunner:
    """Executes reproducible four-configuration benchmarks for InferRoute."""

    def __init__(
        self,
        config: EvaluationRunConfig,
        *,
        live_provider_settings: ProviderSettings | None = None,
        judge_fn: JudgeCallable | None = None,
        fail_first_attempt_models: set[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.config = config
        self._live_provider_settings = live_provider_settings
        self._judge_fn = judge_fn
        self._fail_first_attempt_models = set(fail_first_attempt_models or set())
        self._env = env
        self._pricing_manager = PricingManager(pricing_override=config.pricing_override)
        self._estimator = RequestCostEstimator(pricing_manager=self._pricing_manager)

    def _build_cache_config(
        self, *, run_id: str, cfg_id: ConfigurationId, cache_enabled: bool
    ) -> CacheConfig:
        namespace = f"eval_{run_id}_{cfg_id.value}"
        return CacheConfig(
            backend=self.config.cache_backend,
            threshold=self.config.cache_threshold,
            ttl=self.config.cache_ttl,
            min_query_length=1 if cache_enabled else 10_000_000,
            embedding_model=self.config.embedding_model,
            redis_namespace=namespace,
            qdrant_collection=namespace,
        )

    def _build_router_for_config(
        self,
        *,
        run_id: str,
        cfg_id: ConfigurationId,
        dataset: BenchmarkDataset,
        cache_enabled: bool,
        auto_routing_enabled: bool,
    ) -> LLMRouter:
        provider_settings = (
            _build_offline_provider_settings(self.config)
            if self.config.mode == BenchmarkMode.OFFLINE
            else (self._live_provider_settings or _build_offline_provider_settings(self.config))
        )
        tiers_for_run: ModelTierConfig | None = None
        if auto_routing_enabled:
            tiers_for_run = self.config.model_tiers
            if cfg_id == ConfigurationId.ROUTING_ONLY:
                # Routing-only disables fallback if selection_policy was primary, or keeps configured tiers
                pass

        router = LLMRouter(
            providers=provider_settings,
            cache=self._build_cache_config(
                run_id=run_id, cfg_id=cfg_id, cache_enabled=cache_enabled
            ),
            strategy=self.config.explicit_strategy,
            model_tiers=tiers_for_run,
            pricing_manager=self._pricing_manager,
        )

        if self.config.mode == BenchmarkMode.OFFLINE:
            for provider_name in list(router._providers.keys()):  # noqa: SLF001
                router._providers[provider_name] = SimulatedBenchmarkProvider(  # noqa: SLF001
                    provider_name,
                    dataset.cases,
                    fail_first_attempt_models=self._fail_first_attempt_models,
                )
        return router

    async def _run_single_case(
        self,
        *,
        router: LLMRouter,
        case: BenchmarkCase,
        cfg_id: ConfigurationId,
        auto_routing_enabled: bool,
        cache_enabled: bool,
    ) -> RequestExecutionRecord:
        baseline_provider, baseline_model = _parse_provider_model(self.config.baseline_model)
        requested_model = AUTO_ROUTING_MODEL if auto_routing_enabled else self.config.baseline_model
        params = dict(case.parameters)
        bypass_expected = bool(params.pop("cache_bypass_expected", False))
        temperature = float(params.pop("temperature", 0.0))
        max_tokens = params.pop("max_tokens", None)

        routing_overhead_ms = 0.0
        if auto_routing_enabled and router.tier_policy is not None:
            t0 = time.perf_counter()
            router.tier_policy.classifier.classify(case.messages)
            routing_overhead_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        est_in, _ = self._estimator.estimate_input_tokens(
            case.messages,
            tools=params.get("tools"),
            response_format=params.get("response_format"),
        )
        embed_cost = (
            (est_in / 1_000_000) * self.config.remote_embedding_cost_per_million_tokens
            if (
                cache_enabled
                and not bypass_expected
                and self.config.remote_embedding_cost_per_million_tokens > 0
            )
            else 0.0
        )

        before_failed = router.stats().failed_attempt_cost_usd
        start = time.perf_counter()
        response_content = ""
        ttft_ms: float | None = None
        stream_dur_ms: float | None = None
        provider_latency_ms: float | None = None
        cache_hit = False
        selected_model = baseline_model
        selected_provider = baseline_provider
        selected_tier: str | None = None
        predicted_comp = None
        predicted_score: int | None = None
        fallback_used = False
        attempted_models: list[str] = []
        input_tokens: int | None = None
        output_tokens: int | None = None
        cached_tokens = 0
        actual_cost: float | None = None
        estimated_cost: float | None = None
        pricing_known = True
        success = True
        err_type: str | None = None
        err_msg: str | None = None

        try:
            if case.stream:
                chunks = []
                first_chunk_at: float | None = None
                async for chunk in router.stream(
                    messages=case.messages,
                    model=requested_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **params,
                ):
                    now = time.perf_counter()
                    if first_chunk_at is None:
                        first_chunk_at = now
                        ttft_ms = round((first_chunk_at - start) * 1000.0, 3)
                    chunks.append(chunk)

                end = time.perf_counter()
                if first_chunk_at is not None:
                    stream_dur_ms = round((end - first_chunk_at) * 1000.0, 3)
                response_content = "".join(c.delta for c in chunks)
                last = chunks[-1] if chunks else None
                if last is not None:
                    cache_hit = bool(last.cache_hit)
                    selected_provider = last.provider_used
                    selected_model = last.model_used
                    if cache_hit:
                        input_tokens = 0
                        output_tokens = 0
                        actual_cost = 0.0
                    else:
                        input_tokens = last.input_tokens
                        output_tokens = last.output_tokens
                        cached_tokens = last.cached_input_tokens or 0
                        actual_cost = last.cost_usd
                    if last.routing_decision is not None:
                        rd = last.routing_decision
                        selected_tier = rd.selected_tier.value
                        predicted_comp = rd.complexity_level
                        predicted_score = rd.complexity_score
                        fallback_used = rd.fallback_used
                        attempted_models = list(rd.attempted_models)
                        estimated_cost = rd.selected_estimated_cost_usd
                        pricing_known = rd.pricing_status != "unknown"
                    else:
                        model_key = f"{selected_provider}/{selected_model}"
                        est = self._estimator.estimate_request(
                            model_key=model_key,
                            messages=case.messages,
                            max_tokens=max_tokens,
                        )
                        pricing_known = est.pricing_known
                        estimated_cost = est.estimated_total_cost_usd
                        if not pricing_known:
                            actual_cost = None
            else:
                resp = await router.complete(
                    messages=case.messages,
                    model=requested_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **params,
                )
                response_content = resp.content
                cache_hit = resp.cache_hit
                selected_provider = resp.provider_used
                selected_model = resp.model_used
                provider_latency_ms = float(resp.latency_ms) if not cache_hit else 0.0
                if cache_hit:
                    input_tokens = 0
                    output_tokens = 0
                    actual_cost = 0.0
                else:
                    input_tokens = resp.input_tokens
                    output_tokens = resp.output_tokens
                    cached_tokens = resp.cached_input_tokens
                    actual_cost = resp.cost_usd

                if resp.routing_decision is not None:
                    rd = resp.routing_decision
                    selected_tier = rd.selected_tier.value
                    predicted_comp = rd.complexity_level
                    predicted_score = rd.complexity_score
                    fallback_used = rd.fallback_used
                    attempted_models = list(rd.attempted_models)
                    estimated_cost = rd.selected_estimated_cost_usd
                    pricing_known = rd.pricing_status != "unknown"
                else:
                    model_key = f"{selected_provider}/{selected_model}"
                    est = self._estimator.estimate_request(
                        model_key=model_key,
                        messages=case.messages,
                        max_tokens=max_tokens,
                    )
                    pricing_known = est.pricing_known
                    estimated_cost = est.estimated_total_cost_usd

                if not pricing_known and not cache_hit:
                    actual_cost = None
        except Exception as exc:  # noqa: BLE001
            success = False
            err_type = type(exc).__name__
            err_msg = str(exc)

        e2e_ms = round((time.perf_counter() - start) * 1000.0, 3)
        after_failed = router.stats().failed_attempt_cost_usd
        failed_delta = max(0.0, after_failed - before_failed)

        quality_score: float | None = None
        quality_passed: bool | None = None
        quality_method = ""
        quality_details: dict[str, Any] = {}
        judge_score: float | None = None
        judge_cost = 0.0
        if success:
            outcome = await evaluate_response_quality(
                case,
                response_content,
                judge_config=self.config.judge,
                judge_fn=self._judge_fn,
                seed=self.config.seed,
            )
            quality_score = outcome.score
            quality_passed = outcome.passed
            quality_method = outcome.method
            quality_details = outcome.details
            judge_score = outcome.judge_score
            judge_cost = outcome.judge_cost_usd

        return RequestExecutionRecord(
            case_id=case.id,
            category=case.category,
            config_id=cfg_id,
            expected_complexity=case.expected_complexity,
            predicted_complexity=predicted_comp,
            predicted_complexity_score=predicted_score,
            requested_model=requested_model,
            selected_model=selected_model if success else None,
            selected_provider=selected_provider if success else None,
            selected_tier=selected_tier,
            fallback_used=fallback_used,
            attempted_models=attempted_models,
            cache_hit=cache_hit,
            cache_bypassed=(not cache_enabled) or bypass_expected,
            success=success,
            error_type=err_type,
            error_message=err_msg,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_tokens,
            actual_cost_usd=actual_cost,
            estimated_cost_usd=estimated_cost,
            failed_attempt_cost_usd=failed_delta,
            embedding_cost_usd=embed_cost,
            pricing_known=pricing_known,
            end_to_end_latency_ms=e2e_ms,
            provider_latency_ms=provider_latency_ms,
            ttft_ms=ttft_ms,
            streaming_duration_ms=stream_dur_ms,
            routing_overhead_ms=routing_overhead_ms,
            response_content=response_content,
            quality_score=quality_score,
            quality_passed=quality_passed,
            quality_method=quality_method,
            quality_details=quality_details,
            judge_score=judge_score,
            judge_cost_usd=judge_cost,
        )

    async def _run_configuration(
        self,
        *,
        run_id: str,
        cfg_id: ConfigurationId,
        label: str,
        dataset: BenchmarkDataset,
        cases: list[BenchmarkCase],
        cache_enabled: bool,
        auto_routing_enabled: bool,
        spend_budget: list[float] | None = None,
    ) -> ConfigurationReport:
        router = self._build_router_for_config(
            run_id=run_id,
            cfg_id=cfg_id,
            dataset=dataset,
            cache_enabled=cache_enabled,
            auto_routing_enabled=auto_routing_enabled,
        )
        records: list[RequestExecutionRecord] = []
        skipped = 0
        try:
            if cache_enabled and self.config.warm_cache and cases:
                warm_entries = [
                    WarmupEntry(
                        messages=c.messages,
                        model=(
                            AUTO_ROUTING_MODEL
                            if auto_routing_enabled
                            else self.config.baseline_model
                        ),
                    )
                    for c in cases[: min(5, len(cases))]
                ]
                await router.warmup(warm_entries, concurrency=1, skip_cached=True)

            semaphore = asyncio.Semaphore(self.config.concurrency)
            budget_lock = asyncio.Lock()

            async def _exec(case: BenchmarkCase) -> RequestExecutionRecord | None:
                nonlocal skipped
                async with semaphore:
                    if spend_budget is not None:
                        async with budget_lock:
                            if spend_budget[0] >= self.config.live_safety.max_spend_usd:
                                skipped += 1
                                return None
                    rec = await self._run_single_case(
                        router=router,
                        case=case,
                        cfg_id=cfg_id,
                        auto_routing_enabled=auto_routing_enabled,
                        cache_enabled=cache_enabled,
                    )
                    if spend_budget is not None and rec.actual_cost_usd is not None:
                        async with budget_lock:
                            spend_budget[0] += rec.actual_cost_usd + rec.failed_attempt_cost_usd
                    return rec

            raw_results = await asyncio.gather(*[_exec(c) for c in cases])
            records = [r for r in raw_results if r is not None]
        finally:
            await router.close()

        successful = sum(1 for r in records if r.success)
        failed = len(records) - successful
        hits = sum(1 for r in records if r.cache_hit)
        misses = sum(1 for r in records if (not r.cache_hit and not r.cache_bypassed))
        total_eval = len(records)

        return ConfigurationReport(
            config_id=cfg_id,
            label=label,
            cache_enabled=cache_enabled,
            auto_routing_enabled=auto_routing_enabled,
            total_requests=total_eval,
            successful_requests=successful,
            failed_requests=failed,
            skipped_requests=skipped,
            cache_hits=hits,
            cache_misses=misses,
            cache_hit_rate=round(hits / total_eval, 4) if total_eval > 0 else 0.0,
            cost=compute_cost_metrics(records, pricing_manager=self._pricing_manager),
            quality=compute_quality_metrics(records),
            routing=compute_routing_accuracy(records),
            latency=compute_latency_metrics(records),
            records=records,
        )

    async def run(self, *, run_id: str | None = None) -> BenchmarkReport:
        dataset = load_dataset(self.config.dataset_path)
        cases = list(dataset.cases)
        if self.config.max_cases is not None:
            cases = cases[: self.config.max_cases]

        spend_budget: list[float] | None = None
        repeats = 1
        if self.config.mode == BenchmarkMode.LIVE:
            verify_live_safety(self.config, cases, self._pricing_manager, env=self._env)
            cases = cases[: self.config.live_safety.max_requests]
            spend_budget = [0.0]
            repeats = self.config.live_safety.repeats

        base_run_id = run_id or f"eval-{uuid.uuid4().hex[:10]}"
        specs = [
            (ConfigurationId.BASELINE, "Configuration A – Baseline", False, False),
            (ConfigurationId.CACHE_ONLY, "Configuration B – Semantic Cache Only", True, False),
            (
                ConfigurationId.ROUTING_ONLY,
                "Configuration C – Intelligent Routing Only",
                False,
                True,
            ),
            (
                ConfigurationId.FULL_OPTIMIZATION,
                "Configuration D – Full InferRoute Optimization",
                True,
                True,
            ),
        ]

        rng = random.Random(self.config.seed)
        per_repeat_configs: list[dict[ConfigurationId, ConfigurationReport]] = []
        last_order: list[ConfigurationId] = []

        for rep_idx in range(repeats):
            ordered_specs = list(specs)
            if self.config.randomize_config_order:
                rng.shuffle(ordered_specs)
            last_order = [s[0] for s in ordered_specs]
            rep_run_id = f"{base_run_id}-r{rep_idx + 1}" if repeats > 1 else base_run_id
            rep_map: dict[ConfigurationId, ConfigurationReport] = {}
            for cfg_id, label, cache_on, auto_on in ordered_specs:
                rep_map[cfg_id] = await self._run_configuration(
                    run_id=rep_run_id,
                    cfg_id=cfg_id,
                    label=label,
                    dataset=dataset,
                    cases=cases,
                    cache_enabled=cache_on,
                    auto_routing_enabled=auto_on,
                    spend_budget=spend_budget,
                )
            per_repeat_configs.append(rep_map)

        primary_configs = per_repeat_configs[0]
        # Present configurations in deterministic A -> B -> C -> D dictionary order
        ordered_configs = {
            cid: primary_configs[cid]
            for cid in (
                ConfigurationId.BASELINE,
                ConfigurationId.CACHE_ONLY,
                ConfigurationId.ROUTING_ONLY,
                ConfigurationId.FULL_OPTIMIZATION,
            )
        }
        comparison = build_comparison(ordered_configs)
        variance = compute_repeated_variance(per_repeat_configs)

        status = self._pricing_manager.catalog_status()
        metadata = ReproducibilityMetadata(
            run_id=base_run_id,
            mode=self.config.mode,
            is_simulated=(self.config.mode == BenchmarkMode.OFFLINE),
            dataset_path=str(Path(self.config.dataset_path)),
            dataset_version=dataset.version,
            dataset_sha256=dataset.sha256,
            git_commit=_detect_git_commit(),
            python_version=platform.python_version(),
            platform_info=platform.platform(),
            pricing_catalog_hash=_pricing_catalog_hash(self._pricing_manager),
            pricing_status="stale" if status.is_stale else "verified",
            embedding_model=self.config.embedding_model,
            cache_backend=self.config.cache_backend,
            cache_threshold=self.config.cache_threshold,
            baseline_model=self.config.baseline_model,
            model_tiers=self.config.model_tiers,
            classifier_version=ComplexityClassifier().config.classifier_version,
            routing_policy_version=ROUTING_POLICY_VERSION,
            explicit_strategy=self.config.explicit_strategy,
            concurrency=self.config.concurrency,
            cache_warmed=self.config.warm_cache,
            config_execution_order=last_order,
            methodology_notes=[
                (
                    "SIMULATED OFFLINE BENCHMARK: Results validate InferRoute routing, caching, "
                    "quality evaluation, and accounting mechanics using deterministic mock "
                    "providers; they do NOT measure real-world model quality or savings."
                    if self.config.mode == BenchmarkMode.OFFLINE
                    else "LIVE PROVIDER BENCHMARK: Software-side max_spend_usd stops scheduling new "
                    "requests proactively; it is not a provider-enforced billing hard cap."
                ),
                "Host compute, Redis, Qdrant, and networking infrastructure costs are excluded.",
            ],
        )

        limitations = [
            "Software-side spending limits cannot prevent charges already in-flight at upstream providers.",
            "Deterministic rubric keyword scoring approximates conceptual coverage and is not a substitute for human evaluation.",
            "Phase 2A classifier accuracy on synthetic labels reflects alignment with dataset annotations, not live production distribution.",
        ]
        if self.config.mode == BenchmarkMode.OFFLINE:
            limitations.insert(
                0,
                "Offline mode uses deterministic simulated providers; cost and quality metrics demonstrate framework mechanics only.",
            )

        return BenchmarkReport(
            metadata=metadata,
            configurations=ordered_configs,
            comparison=comparison,
            repeated_variance=variance,
            limitations=limitations,
        )
