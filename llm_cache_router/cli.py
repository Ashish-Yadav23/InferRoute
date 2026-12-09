from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from llm_cache_router.evaluation.models import (
    BenchmarkMode,
    EvaluationRunConfig,
    LiveSafetyConfig,
)
from llm_cache_router.evaluation.reporting import (
    load_report,
    render_markdown_report,
    write_report_bundle,
)
from llm_cache_router.evaluation.runner import ENV_ALLOW_LIVE_EVAL, BenchmarkRunner
from llm_cache_router.routing.tiers import ModelTierConfig


def _default_tiers() -> ModelTierConfig:
    return ModelTierConfig(
        simple_model="openai/gpt-4o-mini",
        simple_fallback_models=["anthropic/claude-haiku"],
        moderate_model="openai/gpt-4o",
        moderate_fallback_models=["anthropic/claude-3-5-sonnet"],
        complex_model="anthropic/claude-3-5-sonnet",
        complex_fallback_models=["openai/gpt-4o"],
    )


def _load_eval_config(args: argparse.Namespace) -> EvaluationRunConfig:
    if args.mode == "offline" and args.live:
        raise SystemExit("Cannot combine --mode offline with --live")

    mode = BenchmarkMode.LIVE if (args.live or args.mode == "live") else BenchmarkMode.OFFLINE
    raw: dict[str, Any] = {}
    if args.config:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8"))

    if "model_tiers" not in raw:
        raw["model_tiers"] = _default_tiers().model_dump()
    if args.dataset:
        raw["dataset_path"] = args.dataset
    if args.max_cases is not None:
        raw["max_cases"] = args.max_cases
    if args.concurrency is not None:
        raw["concurrency"] = args.concurrency
    if args.warm_cache:
        raw["warm_cache"] = True
    if args.output_dir:
        raw["report_dir"] = args.output_dir

    raw["mode"] = mode.value
    if mode == BenchmarkMode.LIVE:
        env_enabled = os.environ.get(ENV_ALLOW_LIVE_EVAL, "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        raw["live_safety"] = LiveSafetyConfig(
            enabled_by_env=env_enabled,
            cli_live_flag=bool(args.live),
            max_spend_usd=float(args.max_spend_usd or 0.0),
            max_requests=int(args.max_requests or 0),
        ).model_dump()

    return EvaluationRunConfig(**raw)


def _handle_eval(args: argparse.Namespace) -> None:
    if args.eval_command == "run":
        cfg = _load_eval_config(args)
        live_settings = None
        if cfg.mode == BenchmarkMode.LIVE:
            from llm_cache_router.gateway.config import GatewayConfig

            live_settings = GatewayConfig.from_env().providers
        runner = BenchmarkRunner(cfg, live_provider_settings=live_settings)
        report = asyncio.run(runner.run(run_id=args.run_id))
        paths = write_report_bundle(report, cfg.report_dir)
        print(render_markdown_report(report))
        print(f"Artifacts saved under: {paths['markdown'].parent}")
        return

    if args.eval_command == "report":
        report = load_report(args.reports_dir, args.run_id)
        print(render_markdown_report(report))


def main() -> None:
    parser = argparse.ArgumentParser(prog="llm-cache-router")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run an offline stub-provider cache demo (no API key)")
    commands.add_parser("pricing-sync", help="Fetch remote pricing and update bundled pricing.json")
    serve_parser = commands.add_parser(
        "serve", help="Run the unauthenticated InferRoute OpenAI-compatible gateway locally"
    )
    serve_parser.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=None, help="Bind port (default: 8000)")

    eval_parser = commands.add_parser("eval", help="Run reproducible InferRoute benchmarks")
    eval_sub = eval_parser.add_subparsers(dest="eval_command", required=True)

    run_parser = eval_sub.add_parser("run", help="Execute a 4-configuration benchmark suite")
    run_parser.add_argument("--mode", choices=["offline", "live"], default=None)
    run_parser.add_argument("--live", action="store_true", help="Opt-in to live provider calls")
    run_parser.add_argument("--dataset", default=None, help="Path to JSONL/JSON dataset")
    run_parser.add_argument("--config", default=None, help="Path to benchmark JSON config")
    run_parser.add_argument("--max-cases", type=int, default=None)
    run_parser.add_argument("--concurrency", type=int, default=None)
    run_parser.add_argument("--warm-cache", action="store_true")
    run_parser.add_argument("--max-spend-usd", type=float, default=None)
    run_parser.add_argument("--max-requests", type=int, default=None)
    run_parser.add_argument("--output-dir", default="benchmarks/reports")
    run_parser.add_argument("--run-id", default=None)

    report_parser = eval_sub.add_parser("report", help="Print a persisted benchmark report")
    report_parser.add_argument("--run-id", required=True)
    report_parser.add_argument("--reports-dir", default="benchmarks/reports")

    args = parser.parse_args()

    if args.command == "demo":
        from llm_cache_router.demo import main as demo_main

        demo_main()
    elif args.command == "pricing-sync":
        from llm_cache_router.pricing.manager import get_pricing_manager

        asyncio.run(get_pricing_manager().sync_and_save())
        print("pricing.json synced successfully")
    elif args.command == "serve":
        try:
            import fastapi  # noqa: F401
        except ImportError as exc:
            raise SystemExit(
                "The FastAPI gateway extra is required for `llm-cache-router serve`. "
                'Install with: pip install "llm-cache-router[fastapi]" "uvicorn>=0.30"'
            ) from exc
        try:
            import uvicorn
        except ImportError as exc:
            raise SystemExit(
                "uvicorn is required for `llm-cache-router serve`. "
                'Install with: pip install "llm-cache-router[fastapi]" "uvicorn>=0.30"'
            ) from exc
        from llm_cache_router.gateway import GatewayConfig, create_app

        cfg = GatewayConfig.from_env()
        host = args.host or cfg.host
        port = args.port or cfg.port
        uvicorn.run(create_app(cfg), host=host, port=port)
    elif args.command == "eval":
        _handle_eval(args)


if __name__ == "__main__":
    main()
