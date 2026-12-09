from __future__ import annotations

import math
from collections import defaultdict

from llm_cache_router.evaluation.models import (
    ClassAccuracyMetrics,
    ComparisonMetricRow,
    ConfigurationId,
    ConfigurationReport,
    CostMetricsSummary,
    LatencyMetricsSummary,
    QualityMetricsSummary,
    RepeatedRunVariance,
    RequestExecutionRecord,
    RoutingAccuracyMetrics,
)
from llm_cache_router.pricing.manager import PricingManager, get_pricing_manager
from llm_cache_router.routing.complexity import ComplexityLevel

_LEVELS = [
    ComplexityLevel.SIMPLE.value,
    ComplexityLevel.MODERATE.value,
    ComplexityLevel.COMPLEX.value,
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def compute_cost_metrics(
    records: list[RequestExecutionRecord],
    *,
    pricing_manager: PricingManager | None = None,
) -> CostMetricsSummary:
    pm = pricing_manager or get_pricing_manager()
    known_actual_costs: list[float] = []
    known_success_costs: list[float] = []
    estimated_costs: list[float] = []
    cached_input_cost_total = 0.0
    embedding_cost_total = 0.0
    failed_attempt_cost_total = 0.0
    judge_cost_total = 0.0
    unknown_pricing_requests = 0

    total_in = 0
    total_out = 0
    total_cached = 0
    cost_by_tier: dict[str, float] = defaultdict(float)
    cost_by_category: dict[str, float] = defaultdict(float)

    for rec in records:
        if rec.input_tokens is not None:
            total_in += rec.input_tokens
        if rec.output_tokens is not None:
            total_out += rec.output_tokens
        total_cached += rec.cached_input_tokens
        embedding_cost_total += rec.embedding_cost_usd
        failed_attempt_cost_total += rec.failed_attempt_cost_usd
        judge_cost_total += rec.judge_cost_usd

        if rec.estimated_cost_usd is not None:
            estimated_costs.append(rec.estimated_cost_usd)

        if not rec.pricing_known:
            unknown_pricing_requests += 1
            continue

        if rec.actual_cost_usd is not None:
            known_actual_costs.append(rec.actual_cost_usd)
            if rec.success:
                known_success_costs.append(rec.actual_cost_usd)
            tier_key = rec.selected_tier or "explicit"
            cost_by_tier[tier_key] += rec.actual_cost_usd
            cost_by_category[rec.category] += rec.actual_cost_usd

            if rec.cached_input_tokens > 0 and rec.selected_provider and rec.selected_model:
                pricing = pm.get_model_pricing(f"{rec.selected_provider}/{rec.selected_model}")
                if pricing is not None:
                    rate = (
                        pricing.cached_input_price_per_million_tokens
                        if pricing.cached_input_price_per_million_tokens is not None
                        else pricing.input_price_per_million_tokens
                    )
                    billable = min(
                        rec.cached_input_tokens, rec.input_tokens or rec.cached_input_tokens
                    )
                    cached_input_cost_total += (billable / 1_000_000) * rate

    has_known_actual = len(known_actual_costs) > 0 and unknown_pricing_requests < len(records)
    actual_inference = round(sum(known_actual_costs), 6) if has_known_actual else None
    success_inference = round(sum(known_success_costs), 6) if has_known_actual else None
    estimated_total = round(sum(estimated_costs), 6) if estimated_costs else None
    total_measured_api = (
        round(actual_inference + failed_attempt_cost_total + embedding_cost_total, 6)
        if actual_inference is not None
        else None
    )

    successful_count = sum(1 for r in records if r.success)
    cost_per_success = (
        round(actual_inference / successful_count, 6)
        if (actual_inference is not None and successful_count > 0)
        else None
    )
    cost_per_1k = (
        round((actual_inference / len(records)) * 1000.0, 6)
        if (actual_inference is not None and len(records) > 0)
        else None
    )

    return CostMetricsSummary(
        actual_inference_cost_usd=actual_inference,
        estimated_inference_cost_usd=estimated_total,
        cached_input_cost_usd=round(cached_input_cost_total, 6),
        embedding_api_cost_usd=round(embedding_cost_total, 6),
        total_measured_api_cost_usd=total_measured_api,
        successful_requests_cost_usd=success_inference,
        failed_attempts_cost_usd=round(failed_attempt_cost_total, 6),
        judge_cost_usd=round(judge_cost_total, 6),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_cached_input_tokens=total_cached,
        total_tokens=total_in + total_out,
        cost_per_successful_request_usd=cost_per_success,
        cost_per_1000_requests_usd=cost_per_1k,
        unknown_pricing_requests=unknown_pricing_requests,
        cost_by_tier={k: round(v, 6) for k, v in cost_by_tier.items()},
        cost_by_category={k: round(v, 6) for k, v in cost_by_category.items()},
    )


def compute_quality_metrics(records: list[RequestExecutionRecord]) -> QualityMetricsSummary:
    evaluated = [r for r in records if r.quality_score is not None]
    if not evaluated:
        return QualityMetricsSummary()

    all_scores = [r.quality_score for r in evaluated if r.quality_score is not None]
    pass_count = sum(1 for r in evaluated if r.quality_passed)

    by_complexity: dict[str, list[float]] = defaultdict(list)
    by_category: dict[str, list[float]] = defaultdict(list)
    hit_scores: list[float] = []
    miss_scores: list[float] = []
    simple_tier_scores: list[float] = []
    powerful_tier_scores: list[float] = []
    judge_scores: list[float] = []

    for r in evaluated:
        assert r.quality_score is not None
        by_complexity[r.expected_complexity.value].append(r.quality_score)
        by_category[r.category].append(r.quality_score)
        if r.cache_hit:
            hit_scores.append(r.quality_score)
        else:
            miss_scores.append(r.quality_score)
        if r.selected_tier == "simple":
            simple_tier_scores.append(r.quality_score)
        elif r.selected_tier == "complex":
            powerful_tier_scores.append(r.quality_score)
        if r.judge_score is not None:
            judge_scores.append(r.judge_score)

    return QualityMetricsSummary(
        evaluated_cases=len(evaluated),
        average_quality_score=round(sum(all_scores) / len(all_scores), 4),
        pass_rate=round(pass_count / len(evaluated), 4),
        quality_by_complexity={k: round(sum(v) / len(v), 4) for k, v in by_complexity.items()},
        quality_by_category={k: round(sum(v) / len(v), 4) for k, v in by_category.items()},
        cache_hit_quality=round(sum(hit_scores) / len(hit_scores), 4) if hit_scores else None,
        cache_miss_quality=round(sum(miss_scores) / len(miss_scores), 4) if miss_scores else None,
        simple_tier_quality=(
            round(sum(simple_tier_scores) / len(simple_tier_scores), 4)
            if simple_tier_scores
            else None
        ),
        powerful_tier_quality=(
            round(sum(powerful_tier_scores) / len(powerful_tier_scores), 4)
            if powerful_tier_scores
            else None
        ),
        judge_evaluated_cases=len(judge_scores),
        judge_average_score=round(sum(judge_scores) / len(judge_scores), 4)
        if judge_scores
        else None,
    )


def compute_routing_accuracy(records: list[RequestExecutionRecord]) -> RoutingAccuracyMetrics:
    matrix: dict[str, dict[str, int]] = {exp: {pred: 0 for pred in _LEVELS} for exp in _LEVELS}
    tier_dist: dict[str, int] = defaultdict(int)
    model_freq: dict[str, int] = defaultdict(int)
    fallback_count = 0
    fallback_success = 0
    unavailable_count = 0
    unknown_pricing_routing = 0
    classified_count = 0
    correct_count = 0

    for rec in records:
        if rec.selected_tier:
            tier_dist[rec.selected_tier] += 1
        if rec.selected_provider and rec.selected_model:
            model_freq[f"{rec.selected_provider}/{rec.selected_model}"] += 1
        elif rec.selected_model:
            model_freq[rec.selected_model] += 1

        if rec.fallback_used:
            fallback_count += 1
            if rec.success:
                fallback_success += 1
        if rec.error_type in {"AutoRoutingConfigError", "AutoRoutingNotConfiguredError"}:
            unavailable_count += 1
        if not rec.pricing_known and rec.selected_tier is not None:
            unknown_pricing_routing += 1

        if rec.predicted_complexity is not None:
            classified_count += 1
            exp_val = rec.expected_complexity.value
            pred_val = rec.predicted_complexity.value
            matrix[exp_val][pred_val] += 1
            if exp_val == pred_val:
                correct_count += 1

    per_class: dict[str, ClassAccuracyMetrics] = {}
    f1_sum = 0.0
    for cls_name in _LEVELS:
        tp = matrix[cls_name][cls_name]
        fp = sum(matrix[other][cls_name] for other in _LEVELS if other != cls_name)
        fn = sum(matrix[cls_name][other] for other in _LEVELS if other != cls_name)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_score = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec_score) / (prec + rec_score) if (prec + rec_score) > 0 else 0.0
        per_class[cls_name] = ClassAccuracyMetrics(
            precision=round(prec, 4),
            recall=round(rec_score, 4),
            f1=round(f1, 4),
            support=support,
        )
        f1_sum += f1

    accuracy = round(correct_count / classified_count, 4) if classified_count > 0 else 0.0
    macro_f1 = round(f1_sum / len(_LEVELS), 4) if classified_count > 0 else 0.0
    total = len(records)

    return RoutingAccuracyMetrics(
        evaluated_cases=classified_count,
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class=per_class,
        confusion_matrix=matrix,
        tier_distribution=dict(tier_dist),
        model_selection_frequency=dict(model_freq),
        fallback_count=fallback_count,
        fallback_rate=round(fallback_count / total, 4) if total > 0 else 0.0,
        fallback_success_count=fallback_success,
        fallback_success_rate=(
            round(fallback_success / fallback_count, 4) if fallback_count > 0 else None
        ),
        unavailable_candidate_count=unavailable_count,
        unknown_pricing_routing_count=unknown_pricing_routing,
    )


def compute_latency_metrics(records: list[RequestExecutionRecord]) -> LatencyMetricsSummary:
    if not records:
        return LatencyMetricsSummary()

    e2e = [r.end_to_end_latency_ms for r in records]
    hits = [r.end_to_end_latency_ms for r in records if r.cache_hit]
    misses = [r.end_to_end_latency_ms for r in records if not r.cache_hit]
    providers = [r.provider_latency_ms for r in records if r.provider_latency_ms is not None]
    overheads = [r.routing_overhead_ms for r in records]
    ttfts = [r.ttft_ms for r in records if r.ttft_ms is not None]
    stream_durs = [r.streaming_duration_ms for r in records if r.streaming_duration_ms is not None]

    return LatencyMetricsSummary(
        avg_ms=round(sum(e2e) / len(e2e), 3),
        p50_ms=round(_percentile(e2e, 50.0), 3),
        p95_ms=round(_percentile(e2e, 95.0), 3),
        min_ms=round(min(e2e), 3),
        max_ms=round(max(e2e), 3),
        cache_hit_avg_ms=round(sum(hits) / len(hits), 3) if hits else None,
        cache_miss_avg_ms=round(sum(misses) / len(misses), 3) if misses else None,
        provider_avg_ms=round(sum(providers) / len(providers), 3) if providers else None,
        routing_overhead_avg_ms=round(sum(overheads) / len(overheads), 3),
        ttft_avg_ms=round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
        streaming_duration_avg_ms=round(sum(stream_durs) / len(stream_durs), 3)
        if stream_durs
        else None,
    )


def build_comparison(
    configs: dict[ConfigurationId, ConfigurationReport],
) -> list[ComparisonMetricRow]:
    baseline = configs.get(ConfigurationId.BASELINE)
    base_cost = baseline.cost.actual_inference_cost_usd if baseline else None
    base_quality = baseline.quality.average_quality_score if baseline else None

    rows: list[ComparisonMetricRow] = []
    for cfg_id in (
        ConfigurationId.BASELINE,
        ConfigurationId.CACHE_ONLY,
        ConfigurationId.ROUTING_ONLY,
        ConfigurationId.FULL_OPTIMIZATION,
    ):
        report = configs.get(cfg_id)
        if report is None:
            continue
        opt_cost = report.cost.actual_inference_cost_usd
        opt_quality = report.quality.average_quality_score

        cost_savings: float | None = None
        cost_red_pct: float | None = None
        if base_cost is not None and opt_cost is not None and base_cost > 0:
            cost_savings = round(base_cost - opt_cost, 6)
            cost_red_pct = round(((base_cost - opt_cost) / base_cost) * 100.0, 2)

        q_diff: float | None = None
        q_ret_pct: float | None = None
        if base_quality is not None and opt_quality is not None and base_quality > 0:
            q_diff = round(opt_quality - base_quality, 4)
            q_ret_pct = round((opt_quality / base_quality) * 100.0, 2)

        rows.append(
            ComparisonMetricRow(
                config_id=cfg_id,
                label=report.label,
                actual_inference_cost_usd=opt_cost,
                cost_savings_usd=cost_savings,
                cost_reduction_pct=cost_red_pct,
                average_quality_score=opt_quality,
                quality_score_diff=q_diff,
                quality_retention_pct=q_ret_pct,
                avg_latency_ms=report.latency.avg_ms,
                p95_latency_ms=report.latency.p95_ms,
                cache_hit_rate=report.cache_hit_rate,
                failed_requests=report.failed_requests,
            )
        )
    return rows


def compute_repeated_variance(
    per_repeat_reports: list[dict[ConfigurationId, ConfigurationReport]],
) -> dict[ConfigurationId, RepeatedRunVariance]:
    if len(per_repeat_reports) < 2:
        return {}
    out: dict[ConfigurationId, RepeatedRunVariance] = {}
    for cfg_id in ConfigurationId:
        costs: list[float] = []
        latencies: list[float] = []
        for rep in per_repeat_reports:
            cfg = rep.get(cfg_id)
            if cfg is None:
                continue
            if cfg.cost.actual_inference_cost_usd is not None:
                costs.append(cfg.cost.actual_inference_cost_usd)
            latencies.append(cfg.latency.avg_ms)

        if not latencies:
            continue

        def _ci(vals: list[float]) -> float | None:
            if len(vals) < 2:
                return None
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
            return round(1.96 * math.sqrt(var / len(vals)), 6)

        out[cfg_id] = RepeatedRunVariance(
            repeats=len(per_repeat_reports),
            cost_mean_usd=_mean_or_none(costs),
            cost_ci95_usd=_ci(costs),
            latency_mean_ms=_mean_or_none(latencies),
            latency_ci95_ms=_ci(latencies),
        )
    return out
