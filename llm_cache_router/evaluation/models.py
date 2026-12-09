from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from llm_cache_router.models import RoutingStrategy
from llm_cache_router.routing.complexity import ComplexityLevel
from llm_cache_router.routing.tiers import ModelTierConfig


class BenchmarkMode(StrEnum):
    OFFLINE = "offline"
    LIVE = "live"


class ConfigurationId(StrEnum):
    BASELINE = "A_baseline"
    CACHE_ONLY = "B_cache_only"
    ROUTING_ONLY = "C_routing_only"
    FULL_OPTIMIZATION = "D_full_optimization"


class LiveSafetyConfig(BaseModel):
    """Mandatory safeguards enforced before any live provider benchmark call can execute."""

    enabled_by_env: bool = False
    cli_live_flag: bool = False
    max_spend_usd: float = Field(default=0.0, ge=0.0)
    max_requests: int = Field(default=0, ge=0)
    allow_unknown_pricing: bool = False
    repeats: int = Field(default=1, ge=1)


class JudgeConfig(BaseModel):
    """Optional LLM-as-a-judge configuration (disabled by default)."""

    enabled: bool = False
    provider: str | None = None
    model: str | None = None
    randomize_order: bool = True
    system_prompt: str = (
        "Evaluate technical correctness, completeness, and safety concisely on a 0.0-1.0 scale."
    )


class ReproducibilityMetadata(BaseModel):
    """Full provenance recorded with every benchmark run for reproducibility and fairness."""

    run_id: str
    mode: BenchmarkMode
    is_simulated: bool
    dataset_path: str
    dataset_version: str
    dataset_sha256: str
    git_commit: str | None = None
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    python_version: str
    platform_info: str
    pricing_catalog_hash: str | None = None
    pricing_status: str = "unknown"
    embedding_model: str
    cache_backend: str
    cache_threshold: float
    baseline_model: str
    model_tiers: ModelTierConfig
    classifier_version: str
    routing_policy_version: str
    explicit_strategy: RoutingStrategy
    concurrency: int = Field(default=1, ge=1)
    cache_warmed: bool = False
    config_execution_order: list[ConfigurationId] = Field(default_factory=list)
    methodology_notes: list[str] = Field(default_factory=list)


class EvaluationRunConfig(BaseModel):
    """Complete configuration governing a reproducible four-config benchmark run."""

    dataset_path: str = "benchmarks/datasets/default.jsonl"
    mode: BenchmarkMode = BenchmarkMode.OFFLINE
    baseline_model: str = "anthropic/claude-3-5-sonnet"
    model_tiers: ModelTierConfig
    cache_backend: str = "memory"
    cache_threshold: float = 0.92
    cache_ttl: int = 3600
    embedding_model: str = "hash"
    explicit_strategy: RoutingStrategy = RoutingStrategy.CHEAPEST_FIRST
    concurrency: int = Field(default=1, ge=1)
    warm_cache: bool = False
    randomize_config_order: bool = True
    seed: int = 42
    max_cases: int | None = Field(default=None, ge=1)
    pricing_override: dict[str, dict[str, Any]] | None = None
    remote_embedding_cost_per_million_tokens: float = Field(default=0.0, ge=0.0)
    live_safety: LiveSafetyConfig = Field(default_factory=LiveSafetyConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    report_dir: str = "benchmarks/reports"


class RequestExecutionRecord(BaseModel):
    """Raw per-case execution measurement across one configuration."""

    case_id: str
    category: str
    config_id: ConfigurationId
    expected_complexity: ComplexityLevel
    predicted_complexity: ComplexityLevel | None = None
    predicted_complexity_score: int | None = None
    requested_model: str
    selected_model: str | None = None
    selected_provider: str | None = None
    selected_tier: str | None = None
    fallback_used: bool = False
    attempted_models: list[str] = Field(default_factory=list)
    cache_hit: bool = False
    cache_bypassed: bool = False
    success: bool = True
    error_type: str | None = None
    error_message: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int = 0
    actual_cost_usd: float | None = None
    estimated_cost_usd: float | None = None
    failed_attempt_cost_usd: float = 0.0
    embedding_cost_usd: float = 0.0
    pricing_known: bool = True
    end_to_end_latency_ms: float = 0.0
    provider_latency_ms: float | None = None
    ttft_ms: float | None = None
    streaming_duration_ms: float | None = None
    routing_overhead_ms: float = 0.0
    response_content: str = ""
    quality_score: float | None = None
    quality_passed: bool | None = None
    quality_method: str = ""
    quality_details: dict[str, Any] = Field(default_factory=dict)
    judge_score: float | None = None
    judge_cost_usd: float = 0.0


class CostMetricsSummary(BaseModel):
    """Measured cost accounting separated strictly from estimated and infra costs."""

    actual_inference_cost_usd: float | None = None
    estimated_inference_cost_usd: float | None = None
    cached_input_cost_usd: float = 0.0
    embedding_api_cost_usd: float = 0.0
    total_measured_api_cost_usd: float | None = None
    successful_requests_cost_usd: float | None = None
    failed_attempts_cost_usd: float = 0.0
    judge_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_input_tokens: int = 0
    total_tokens: int = 0
    cost_per_successful_request_usd: float | None = None
    cost_per_1000_requests_usd: float | None = None
    unknown_pricing_requests: int = 0
    cost_by_tier: dict[str, float] = Field(default_factory=dict)
    cost_by_category: dict[str, float] = Field(default_factory=dict)
    infrastructure_cost_excluded_note: str = (
        "Host compute, Redis/Qdrant/network infrastructure costs are excluded."
    )


class ClassAccuracyMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class RoutingAccuracyMetrics(BaseModel):
    """Independent evaluation of Phase 2A complexity classification & tier/fallback stats."""

    evaluated_cases: int = 0
    accuracy: float = 0.0
    macro_f1: float = 0.0
    per_class: dict[str, ClassAccuracyMetrics] = Field(default_factory=dict)
    confusion_matrix: dict[str, dict[str, int]] = Field(default_factory=dict)
    tier_distribution: dict[str, int] = Field(default_factory=dict)
    model_selection_frequency: dict[str, int] = Field(default_factory=dict)
    fallback_count: int = 0
    fallback_rate: float = 0.0
    fallback_success_count: int = 0
    fallback_success_rate: float | None = None
    unavailable_candidate_count: int = 0
    unknown_pricing_routing_count: int = 0


class QualityMetricsSummary(BaseModel):
    """Independent evaluation of output quality across cohorts."""

    evaluated_cases: int = 0
    average_quality_score: float | None = None
    pass_rate: float | None = None
    quality_by_complexity: dict[str, float] = Field(default_factory=dict)
    quality_by_category: dict[str, float] = Field(default_factory=dict)
    cache_hit_quality: float | None = None
    cache_miss_quality: float | None = None
    simple_tier_quality: float | None = None
    powerful_tier_quality: float | None = None
    judge_evaluated_cases: int = 0
    judge_average_score: float | None = None


class LatencyMetricsSummary(BaseModel):
    """End-to-end and component latency summary in milliseconds."""

    avg_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    cache_hit_avg_ms: float | None = None
    cache_miss_avg_ms: float | None = None
    provider_avg_ms: float | None = None
    routing_overhead_avg_ms: float = 0.0
    ttft_avg_ms: float | None = None
    streaming_duration_avg_ms: float | None = None


class ConfigurationReport(BaseModel):
    """Complete metrics for one benchmark configuration (A, B, C, or D)."""

    config_id: ConfigurationId
    label: str
    cache_enabled: bool
    auto_routing_enabled: bool
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    skipped_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_hit_rate: float = 0.0
    cost: CostMetricsSummary
    quality: QualityMetricsSummary
    routing: RoutingAccuracyMetrics
    latency: LatencyMetricsSummary
    records: list[RequestExecutionRecord] = Field(default_factory=list)


class ComparisonMetricRow(BaseModel):
    """Comparison against Configuration A (Baseline)."""

    config_id: ConfigurationId
    label: str
    actual_inference_cost_usd: float | None = None
    cost_savings_usd: float | None = None
    cost_reduction_pct: float | None = None
    average_quality_score: float | None = None
    quality_score_diff: float | None = None
    quality_retention_pct: float | None = None
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    cache_hit_rate: float = 0.0
    failed_requests: int = 0


class RepeatedRunVariance(BaseModel):
    """Variation summary when multiple live repeats are executed."""

    repeats: int
    cost_mean_usd: float | None = None
    cost_ci95_usd: float | None = None
    latency_mean_ms: float | None = None
    latency_ci95_ms: float | None = None


class BenchmarkReport(BaseModel):
    """Top-level persisted benchmark report artifact."""

    metadata: ReproducibilityMetadata
    configurations: dict[ConfigurationId, ConfigurationReport]
    comparison: list[ComparisonMetricRow]
    repeated_variance: dict[ConfigurationId, RepeatedRunVariance] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
