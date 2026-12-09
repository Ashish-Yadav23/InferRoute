from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from llm_cache_router.cli import main as cli_main
from llm_cache_router.evaluation import (
    BenchmarkCase,
    BenchmarkMode,
    BenchmarkRunner,
    ConfigurationId,
    EvaluationRunConfig,
    EvaluationType,
    JudgeConfig,
    LiveBenchmarkSafetyError,
    LiveSafetyConfig,
    RequestExecutionRecord,
    compute_cost_metrics,
    compute_latency_metrics,
    compute_repeated_variance,
    compute_routing_accuracy,
    evaluate_response_quality,
    load_dataset,
    load_report,
    verify_live_safety,
    write_report_bundle,
)
from llm_cache_router.routing.complexity import ComplexityLevel
from llm_cache_router.routing.tiers import ModelTierConfig, TierSelectionPolicy


def _tiers() -> ModelTierConfig:
    return ModelTierConfig(
        simple_model="openai/gpt-4o-mini",
        simple_fallback_models=["anthropic/claude-haiku"],
        moderate_model="openai/gpt-4o",
        moderate_fallback_models=["anthropic/claude-3-5-sonnet"],
        complex_model="anthropic/claude-3-5-sonnet",
        complex_fallback_models=["openai/gpt-4o"],
        selection_policy=TierSelectionPolicy.LOWEST_ESTIMATED_COST,
    )


class TestQualityEvaluators:
    async def test_exact_match_and_json_schema_evaluators(self) -> None:
        exact_case = BenchmarkCase(
            id="q1",
            category="simple_factual",
            messages=[{"role": "user", "content": "What is HTTP?"}],
            expected_complexity=ComplexityLevel.SIMPLE,
            evaluation_type=EvaluationType.EXACT_MATCH,
            expected_output="Hypertext Transfer Protocol",
        )
        ok = await evaluate_response_quality(exact_case, "  hypertext transfer protocol. ")
        assert ok.passed is True
        assert ok.score == 1.0

        schema_case = BenchmarkCase(
            id="q2",
            category="text_formatting",
            messages=[{"role": "user", "content": "Return JSON"}],
            expected_complexity=ComplexityLevel.SIMPLE,
            evaluation_type=EvaluationType.JSON_SCHEMA,
            json_schema={
                "type": "object",
                "required": ["host", "port"],
                "properties": {"host": {"type": "string"}, "port": {"type": "integer"}},
            },
        )
        good_json = await evaluate_response_quality(
            schema_case, '```json\n{"host": "127.0.0.1", "port": 8000}\n```'
        )
        assert good_json.passed is True
        assert good_json.score == 1.0

        bad_json = await evaluate_response_quality(
            schema_case, '{"host": "127.0.0.1", "port": "x"}'
        )
        assert bad_json.passed is False
        assert bad_json.score < 1.0

    async def test_sql_result_evaluator_matches_rows_and_blocks_unsafe_sql(self) -> None:
        sql_case = BenchmarkCase(
            id="sql1",
            category="sql_generation",
            messages=[{"role": "user", "content": "Count rows"}],
            expected_complexity=ComplexityLevel.MODERATE,
            evaluation_type=EvaluationType.SQL_RESULT,
            sql_fixture={
                "schema_sql": "CREATE TABLE t (id INTEGER, region TEXT);",
                "seed_sql": "INSERT INTO t VALUES (1, 'us'), (2, 'us'), (3, 'eu');",
                "reference_query": "SELECT region, COUNT(*) FROM t GROUP BY region ORDER BY region ASC;",
            },
        )
        ok = await evaluate_response_quality(
            sql_case,
            "```sql\nSELECT region, COUNT(*) FROM t GROUP BY region ORDER BY region ASC;\n```",
        )
        assert ok.passed is True
        assert ok.score == 1.0

        unsafe = await evaluate_response_quality(sql_case, "DROP TABLE t;")
        assert unsafe.passed is False
        assert unsafe.score == 0.0
        assert unsafe.details["safe"] is False

    async def test_unit_test_evaluator_runs_safe_code_and_blocks_imports(self) -> None:
        py_case = BenchmarkCase(
            id="py1",
            category="python_programming",
            messages=[{"role": "user", "content": "Write add(a, b)"}],
            expected_complexity=ComplexityLevel.MODERATE,
            evaluation_type=EvaluationType.UNIT_TEST,
            unit_test_spec={
                "function_name": "add",
                "test_cases": [
                    {"args": [2, 3], "expected": 5},
                    {"args": [-1, 1], "expected": 0},
                ],
            },
        )
        ok = await evaluate_response_quality(py_case, "def add(a, b):\n    return a + b")
        assert ok.passed is True
        assert ok.score == 1.0

        unsafe = await evaluate_response_quality(
            py_case, "import os\ndef add(a, b):\n    return a + b"
        )
        assert unsafe.passed is False
        assert unsafe.details["safe"] is False

    async def test_optional_judge_records_cost_separately_and_tolerates_failure(self) -> None:
        rubric_case = BenchmarkCase(
            id="rub1",
            category="cpp_debugging",
            messages=[{"role": "user", "content": "Explain lock-free ordering"}],
            expected_complexity=ComplexityLevel.COMPLEX,
            evaluation_type=EvaluationType.RUBRIC,
            expected_output="Use acquire/release ordering.",
            evaluation_rubric=["Identifies memory ordering"],
            rubric_keywords=["acquire", "release"],
        )

        async def _good_judge(
            case: BenchmarkCase, a: str, b: str | None, cfg: JudgeConfig
        ) -> tuple[float, float]:
            del case, a, b, cfg
            return 0.92, 0.0012

        res_ok = await evaluate_response_quality(
            rubric_case,
            "Lock-free reads require acquire and release memory ordering guarantees across threads.",
            judge_config=JudgeConfig(enabled=True, provider="openai", model="gpt-4o"),
            judge_fn=_good_judge,
        )
        assert res_ok.judge_score == pytest.approx(0.92)
        assert res_ok.judge_cost_usd == pytest.approx(0.0012)

        async def _failing_judge(*args: object) -> tuple[float, float]:
            raise RuntimeError("judge outage")

        res_fail = await evaluate_response_quality(
            rubric_case,
            "Lock-free reads require acquire and release memory ordering guarantees across threads.",
            judge_config=JudgeConfig(enabled=True, provider="openai", model="gpt-4o"),
            judge_fn=_failing_judge,
        )
        assert res_fail.passed is True
        assert res_fail.judge_score is None
        assert res_fail.details["judge_error"] == "RuntimeError"


class TestMetricsAndConfusionMatrix:
    def test_confusion_matrix_cost_unknowns_and_percentiles(self) -> None:
        records = [
            RequestExecutionRecord(
                case_id="c1",
                category="simple_factual",
                config_id=ConfigurationId.FULL_OPTIMIZATION,
                expected_complexity=ComplexityLevel.SIMPLE,
                predicted_complexity=ComplexityLevel.SIMPLE,
                requested_model="inferroute/auto",
                selected_provider="openai",
                selected_model="gpt-4o-mini",
                selected_tier="simple",
                input_tokens=100,
                output_tokens=20,
                actual_cost_usd=0.00003,
                pricing_known=True,
                end_to_end_latency_ms=10.0,
            ),
            RequestExecutionRecord(
                case_id="c2",
                category="python_programming",
                config_id=ConfigurationId.FULL_OPTIMIZATION,
                expected_complexity=ComplexityLevel.MODERATE,
                predicted_complexity=ComplexityLevel.COMPLEX,
                requested_model="inferroute/auto",
                selected_provider="custom",
                selected_model="unknown-model",
                selected_tier="complex",
                fallback_used=True,
                actual_cost_usd=None,
                pricing_known=False,
                end_to_end_latency_ms=50.0,
            ),
            RequestExecutionRecord(
                case_id="c3",
                category="cpp_debugging",
                config_id=ConfigurationId.FULL_OPTIMIZATION,
                expected_complexity=ComplexityLevel.COMPLEX,
                predicted_complexity=ComplexityLevel.COMPLEX,
                requested_model="inferroute/auto",
                selected_provider="anthropic",
                selected_model="claude-3-5-sonnet",
                selected_tier="complex",
                cache_hit=True,
                input_tokens=0,
                output_tokens=0,
                actual_cost_usd=0.0,
                pricing_known=True,
                end_to_end_latency_ms=2.0,
            ),
        ]

        routing = compute_routing_accuracy(records)
        assert routing.evaluated_cases == 3
        assert routing.accuracy == pytest.approx(2 / 3, rel=1e-3)
        assert routing.confusion_matrix["simple"]["simple"] == 1
        assert routing.confusion_matrix["moderate"]["complex"] == 1
        assert routing.confusion_matrix["complex"]["complex"] == 1
        assert routing.fallback_count == 1
        assert routing.unknown_pricing_routing_count == 1

        cost = compute_cost_metrics(records)
        assert cost.unknown_pricing_requests == 1
        assert cost.actual_inference_cost_usd == pytest.approx(0.00003)

        all_unknown_cost = compute_cost_metrics([records[1]])
        assert all_unknown_cost.actual_inference_cost_usd is None
        assert all_unknown_cost.cost_per_successful_request_usd is None

        lat = compute_latency_metrics(records)
        assert lat.min_ms == 2.0
        assert lat.max_ms == 50.0
        assert lat.p50_ms == 10.0
        assert lat.p95_ms > 40.0
        assert lat.cache_hit_avg_ms == 2.0
        assert lat.cache_miss_avg_ms == 30.0


class TestBenchmarkRunnerReportingAndLiveSafety:
    async def test_four_configurations_streaming_fallback_and_report_bundle(
        self, tmp_path: Path
    ) -> None:
        cfg = EvaluationRunConfig(
            dataset_path="benchmarks/datasets/default.jsonl",
            mode=BenchmarkMode.OFFLINE,
            baseline_model="anthropic/claude-3-5-sonnet",
            model_tiers=_tiers(),
            embedding_model="hash",
            max_cases=18,  # Covers factual repeats/bypass, formatting, SQL, and streaming C++
            concurrency=1,
            remote_embedding_cost_per_million_tokens=0.02,
            report_dir=str(tmp_path),
        )
        # Put streaming cpp_debug_001 first so injected 1st-attempt failure triggers cleanly on it,
        # leaving simple_factual_001 -> simple_factual_009 free to populate and hit semantic cache.
        ds = load_dataset("benchmarks/datasets/default.jsonl")
        subset = [
            *ds.cases[50:52],  # cpp_debug_001 (stream=True) + cpp_debug_002
            *ds.cases[0:4],  # simple factual
            *ds.cases[8:10],  # simple factual repeat + n=2 bypass
            *ds.cases[20:23],  # text formatting JSON
            *ds.cases[30:33],  # sql generation
            *ds.cases[40:42],  # python unit_test
            *ds.cases[100:102],  # arch_001
        ]
        subset_path = tmp_path / "subset.jsonl"
        subset_path.write_text(
            "\n".join(json.dumps(c.model_dump()) for c in subset) + "\n", encoding="utf-8"
        )
        cfg.dataset_path = str(subset_path)

        runner = BenchmarkRunner(
            cfg,
            fail_first_attempt_models={"openai/gpt-4o"},
        )
        report = await runner.run(run_id="test-run-001")

        assert report.metadata.is_simulated is True
        assert report.metadata.run_id == "test-run-001"
        assert set(report.configurations.keys()) == set(ConfigurationId)

        cfg_a = report.configurations[ConfigurationId.BASELINE]
        cfg_b = report.configurations[ConfigurationId.CACHE_ONLY]
        cfg_c = report.configurations[ConfigurationId.ROUTING_ONLY]
        cfg_d = report.configurations[ConfigurationId.FULL_OPTIMIZATION]

        assert cfg_a.cache_hits == 0
        assert cfg_c.cache_hits == 0
        assert cfg_b.cache_hits >= 1
        assert cfg_d.cache_hits >= 1
        assert cfg_d.cost.embedding_api_cost_usd > 0.0
        # Failed attempt on complex primary triggered fallback + failed cost accounting
        assert cfg_d.routing.fallback_count >= 1
        assert cfg_d.cost.failed_attempts_cost_usd > 0.0

        # Streaming case recorded TTFT and stream duration
        stream_recs = [r for r in cfg_d.records if r.case_id == "cpp_debug_001"]
        assert len(stream_recs) == 1
        assert stream_recs[0].ttft_ms is not None
        assert stream_recs[0].streaming_duration_ms is not None

        # Write full report bundle (JSON, CSV, MD, 7 SVGs) and verify roundtrip
        written = write_report_bundle(report, tmp_path)
        assert written["json"].is_file()
        assert written["summary_csv"].is_file()
        assert written["requests_csv"].is_file()
        assert written["markdown"].is_file()
        for chart_name in (
            "cost_comparison",
            "quality_retention",
            "cost_vs_quality_tradeoff",
            "latency_comparison",
            "cache_hit_rate",
            "tier_distribution",
            "confusion_matrix",
        ):
            chart_path = written[chart_name]
            assert chart_path.is_file()
            assert "SIMULATED (Offline Mock)" in chart_path.read_text(encoding="utf-8")

        reloaded = load_report(tmp_path, "test-run-001")
        assert reloaded.metadata.dataset_sha256 == report.metadata.dataset_sha256

        with written["summary_csv"].open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 4

        variance = compute_repeated_variance([report.configurations, report.configurations])
        assert ConfigurationId.BASELINE in variance
        assert variance[ConfigurationId.BASELINE].repeats == 2

    def test_live_mode_safeguards_block_unsafe_or_unbounded_runs(self) -> None:
        ds = load_dataset("benchmarks/datasets/default.jsonl")
        base_cfg = EvaluationRunConfig(
            dataset_path="benchmarks/datasets/default.jsonl",
            mode=BenchmarkMode.LIVE,
            baseline_model="anthropic/claude-3-5-sonnet",
            model_tiers=_tiers(),
            live_safety=LiveSafetyConfig(
                enabled_by_env=True,
                cli_live_flag=True,
                max_spend_usd=5.0,
                max_requests=5,
            ),
        )
        pm = BenchmarkRunner(base_cfg)._pricing_manager  # noqa: SLF001

        # Missing CLI --live flag
        with pytest.raises(LiveBenchmarkSafetyError, match="--live"):
            verify_live_safety(
                base_cfg.model_copy(
                    update={
                        "live_safety": base_cfg.live_safety.model_copy(
                            update={"cli_live_flag": False}
                        )
                    }
                ),
                ds.cases,
                pm,
                env={
                    "INFERROUTE_ALLOW_LIVE_EVAL": "true",
                    "OPENAI_API_KEY": "k",
                    "ANTHROPIC_API_KEY": "k",
                },
            )

        # Missing INFERROUTE_ALLOW_LIVE_EVAL env var
        with pytest.raises(LiveBenchmarkSafetyError, match="INFERROUTE_ALLOW_LIVE_EVAL"):
            verify_live_safety(
                base_cfg,
                ds.cases,
                pm,
                env={"OPENAI_API_KEY": "k", "ANTHROPIC_API_KEY": "k"},
            )

        # Missing provider API key
        with pytest.raises(LiveBenchmarkSafetyError, match="ANTHROPIC_API_KEY"):
            verify_live_safety(
                base_cfg,
                ds.cases,
                pm,
                env={"INFERROUTE_ALLOW_LIVE_EVAL": "true", "OPENAI_API_KEY": "k"},
            )

        # Unknown pricing aborts live run
        unknown_tiers = _tiers().model_copy(update={"simple_model": "gemini/unpriced-model"})
        with pytest.raises(LiveBenchmarkSafetyError, match="unknown pricing"):
            verify_live_safety(
                base_cfg.model_copy(update={"model_tiers": unknown_tiers}),
                ds.cases,
                pm,
                env={
                    "INFERROUTE_ALLOW_LIVE_EVAL": "true",
                    "OPENAI_API_KEY": "k",
                    "ANTHROPIC_API_KEY": "k",
                    "GEMINI_API_KEY": "k",
                },
            )

        # Insufficient max_spend_usd aborts preflight
        with pytest.raises(LiveBenchmarkSafetyError, match="exceeds configured max_spend_usd"):
            verify_live_safety(
                base_cfg.model_copy(
                    update={
                        "live_safety": base_cfg.live_safety.model_copy(
                            update={"max_spend_usd": 0.00001}
                        )
                    }
                ),
                ds.cases,
                pm,
                env={
                    "INFERROUTE_ALLOW_LIVE_EVAL": "true",
                    "OPENAI_API_KEY": "k",
                    "ANTHROPIC_API_KEY": "k",
                },
            )

    def test_cli_eval_run_offline_and_report_and_mode_conflict(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "llm-cache-router",
                "eval",
                "run",
                "--mode",
                "offline",
                "--config",
                "benchmarks/configs/default_offline.json",
                "--max-cases",
                "6",
                "--output-dir",
                str(tmp_path),
                "--run-id",
                "cli-run",
            ],
        )
        cli_main()
        out = capsys.readouterr().out
        assert "SIMULATED OFFLINE BENCHMARK" in out
        assert (tmp_path / "cli-run" / "report.json").is_file()

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "llm-cache-router",
                "eval",
                "report",
                "--run-id",
                "cli-run",
                "--reports-dir",
                str(tmp_path),
            ],
        )
        cli_main()
        rep_out = capsys.readouterr().out
        assert "InferRoute Benchmark Report (`cli-run`)" in rep_out

        # Conflicting --mode offline --live must exit cleanly with error
        monkeypatch.setattr(
            sys,
            "argv",
            ["llm-cache-router", "eval", "run", "--mode", "offline", "--live"],
        )
        with pytest.raises(SystemExit):
            cli_main()
