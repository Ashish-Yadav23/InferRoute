from __future__ import annotations

import csv
import html
from pathlib import Path

from llm_cache_router.evaluation.models import BenchmarkReport, ConfigurationId

_PALETTE = {
    ConfigurationId.BASELINE: "#64748b",
    ConfigurationId.CACHE_ONLY: "#0284c7",
    ConfigurationId.ROUTING_ONLY: "#d97706",
    ConfigurationId.FULL_OPTIMIZATION: "#059669",
}


def _short_label(cfg_id: ConfigurationId) -> str:
    return {
        ConfigurationId.BASELINE: "A: Baseline",
        ConfigurationId.CACHE_ONLY: "B: Cache",
        ConfigurationId.ROUTING_ONLY: "C: Routing",
        ConfigurationId.FULL_OPTIMIZATION: "D: Full Opt",
    }[cfg_id]


def _bar_chart_svg(
    *,
    title: str,
    subtitle: str,
    bars: list[tuple[str, float, str, str]],
    unit_suffix: str = "",
) -> str:
    width = 680
    height = 320
    margin_left = 70
    margin_right = 30
    margin_top = 68
    margin_bottom = 56
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    max_val = max((val for _, val, _, _ in bars), default=0.0)
    if max_val <= 0.0:
        max_val = 1.0

    count = max(1, len(bars))
    slot_w = plot_w / count
    bar_w = min(72.0, slot_w * 0.56)

    elements: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin_left}" y="28" font-family="Arial, sans-serif" font-size="16" font-weight="bold" fill="#0f172a">{html.escape(title)}</text>',
        f'<text x="{margin_left}" y="48" font-family="Arial, sans-serif" font-size="12" fill="#475569">{html.escape(subtitle)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{width - margin_right}" y2="{margin_top + plot_h}" stroke="#cbd5e1" stroke-width="1"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    for idx, (label, val, val_label, color) in enumerate(bars):
        bar_h = (max(0.0, val) / max_val) * (plot_h - 18)
        x = margin_left + idx * slot_w + (slot_w - bar_w) / 2.0
        y = margin_top + plot_h - bar_h
        elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="4" fill="{color}"/>'
        )
        elements.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{max(margin_top + 12, y - 6):.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#0f172a">{html.escape(val_label)}{html.escape(unit_suffix)}</text>'
        )
        elements.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{margin_top + plot_h + 20}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#334155">{html.escape(label)}</text>'
        )

    elements.append("</svg>")
    return "\n".join(elements)


def _scatter_tradeoff_svg(
    *,
    subtitle: str,
    points: list[tuple[str, float, float, str]],
) -> str:
    width = 680
    height = 340
    left, right, top, bottom = 75, 40, 68, 56
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_x = max((p[1] for p in points), default=1.0) or 1.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="28" font-family="Arial, sans-serif" font-size="16" font-weight="bold" fill="#0f172a">Cost vs. Quality Trade-Off</text>',
        f'<text x="{left}" y="48" font-family="Arial, sans-serif" font-size="12" fill="#475569">{html.escape(subtitle)}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" stroke="#94a3b8" stroke-width="1"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#94a3b8" stroke-width="1"/>',
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#475569">Actual Inference Cost (USD)</text>',
        f'<text x="18" y="{top + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})" font-family="Arial, sans-serif" font-size="11" fill="#475569">Quality Score (0-1)</text>',
    ]
    for label, cost_val, q_val, color in points:
        cx = left + (max(0.0, cost_val) / max_x) * (plot_w - 30)
        cy = top + plot_h - min(1.0, max(0.0, q_val)) * (plot_h - 15)
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="{color}"/>')
        lines.append(
            f'<text x="{cx + 12:.1f}" y="{cy + 4:.1f}" font-family="Arial, sans-serif" font-size="11" fill="#0f172a">{html.escape(label)} (${cost_val:.4f}, {q_val:.2f})</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def _confusion_matrix_svg(
    *,
    subtitle: str,
    matrix: dict[str, dict[str, int]],
) -> str:
    levels = ["simple", "moderate", "complex"]
    width = 520
    height = 360
    start_x, start_y = 140, 95
    cell_w, cell_h = 100, 70
    max_cell = max(
        (matrix.get(r, {}).get(c, 0) for r in levels for c in levels),
        default=1,
    )
    max_cell = max(1, max_cell)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="30" y="30" font-family="Arial, sans-serif" font-size="16" font-weight="bold" fill="#0f172a">Complexity Classifier Confusion Matrix</text>',
        f'<text x="30" y="50" font-family="Arial, sans-serif" font-size="12" fill="#475569">{html.escape(subtitle)}</text>',
        '<text x="290" y="78" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" font-weight="bold" fill="#334155">Predicted</text>',
        '<text x="24" y="205" text-anchor="middle" transform="rotate(-90 24 205)" font-family="Arial, sans-serif" font-size="12" font-weight="bold" fill="#334155">Expected</text>',
    ]
    for ci, col in enumerate(levels):
        lines.append(
            f'<text x="{start_x + ci * cell_w + cell_w / 2:.1f}" y="{start_y - 6}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#334155">{col}</text>'
        )
    for ri, row in enumerate(levels):
        y = start_y + ri * cell_h
        lines.append(
            f'<text x="{start_x - 10}" y="{y + cell_h / 2 + 4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="11" fill="#334155">{row}</text>'
        )
        for ci, col in enumerate(levels):
            x = start_x + ci * cell_w
            count = matrix.get(row, {}).get(col, 0)
            intensity = count / max_cell
            fill = (
                "#bbf7d0"
                if row == col and intensity > 0.2
                else ("#dbeafe" if intensity > 0 else "#f8fafc")
            )
            lines.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{fill}" stroke="#cbd5e1" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 + 5:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" font-weight="bold" fill="#0f172a">{count}</text>'
            )
    lines.append("</svg>")
    return "\n".join(lines)


def generate_charts(report: BenchmarkReport, charts_dir: Path) -> dict[str, Path]:
    """Generate the 7 benchmark SVG charts exclusively from measured run data."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = "SIMULATED (Offline Mock)" if report.metadata.is_simulated else "LIVE PROVIDER RUN"
    subtitle = (
        f"{mode_tag} | run={report.metadata.run_id} | dataset v{report.metadata.dataset_version}"
    )

    ordered_ids = [
        cid
        for cid in (
            ConfigurationId.BASELINE,
            ConfigurationId.CACHE_ONLY,
            ConfigurationId.ROUTING_ONLY,
            ConfigurationId.FULL_OPTIMIZATION,
        )
        if cid in report.configurations
    ]

    # 1. Cost comparison
    cost_bars = [
        (
            _short_label(cid),
            report.configurations[cid].cost.actual_inference_cost_usd or 0.0,
            (
                f"${report.configurations[cid].cost.actual_inference_cost_usd:.4f}"
                if report.configurations[cid].cost.actual_inference_cost_usd is not None
                else "N/A"
            ),
            _PALETTE[cid],
        )
        for cid in ordered_ids
    ]
    # 2. Quality retention
    comp_map = {row.config_id: row for row in report.comparison}
    q_bars = [
        (
            _short_label(cid),
            comp_map[cid].quality_retention_pct or 0.0,
            (
                f"{comp_map[cid].quality_retention_pct:.1f}%"
                if comp_map[cid].quality_retention_pct is not None
                else "N/A"
            ),
            _PALETTE[cid],
        )
        for cid in ordered_ids
        if cid in comp_map
    ]
    # 3. Cost vs Quality scatter
    tradeoff_pts = [
        (
            _short_label(cid),
            report.configurations[cid].cost.actual_inference_cost_usd or 0.0,
            report.configurations[cid].quality.average_quality_score or 0.0,
            _PALETTE[cid],
        )
        for cid in ordered_ids
    ]
    # 4. Latency comparison
    lat_bars = [
        (
            _short_label(cid),
            report.configurations[cid].latency.avg_ms,
            f"{report.configurations[cid].latency.avg_ms:.1f}",
            _PALETTE[cid],
        )
        for cid in ordered_ids
    ]
    # 5. Cache hit rate
    hit_bars = [
        (
            _short_label(cid),
            report.configurations[cid].cache_hit_rate * 100.0,
            f"{report.configurations[cid].cache_hit_rate * 100.0:.1f}%",
            _PALETTE[cid],
        )
        for cid in ordered_ids
    ]
    # 6. Model-tier distribution (from Config D or Config C)
    routed_cfg = report.configurations.get(
        ConfigurationId.FULL_OPTIMIZATION
    ) or report.configurations.get(ConfigurationId.ROUTING_ONLY)
    tier_dist = routed_cfg.routing.tier_distribution if routed_cfg else {}
    tier_bars = [
        (tier_name, float(tier_dist.get(tier_name, 0)), str(tier_dist.get(tier_name, 0)), color)
        for tier_name, color in (
            ("simple", "#059669"),
            ("moderate", "#d97706"),
            ("complex", "#6366f1"),
        )
    ]
    # 7. Confusion matrix
    matrix = routed_cfg.routing.confusion_matrix if routed_cfg else {}

    files = {
        "cost_comparison": (
            charts_dir / "cost_comparison.svg",
            _bar_chart_svg(
                title="Actual Inference Cost Comparison (USD)", subtitle=subtitle, bars=cost_bars
            ),
        ),
        "quality_retention": (
            charts_dir / "quality_retention.svg",
            _bar_chart_svg(
                title="Quality Retention vs. Baseline (%)", subtitle=subtitle, bars=q_bars
            ),
        ),
        "cost_vs_quality_tradeoff": (
            charts_dir / "cost_vs_quality_tradeoff.svg",
            _scatter_tradeoff_svg(subtitle=subtitle, points=tradeoff_pts),
        ),
        "latency_comparison": (
            charts_dir / "latency_comparison.svg",
            _bar_chart_svg(
                title="End-to-End Average Latency (ms)",
                subtitle=subtitle,
                bars=lat_bars,
                unit_suffix=" ms",
            ),
        ),
        "cache_hit_rate": (
            charts_dir / "cache_hit_rate.svg",
            _bar_chart_svg(title="Semantic Cache Hit Rate (%)", subtitle=subtitle, bars=hit_bars),
        ),
        "tier_distribution": (
            charts_dir / "tier_distribution.svg",
            _bar_chart_svg(
                title="Routed Model-Tier Distribution", subtitle=subtitle, bars=tier_bars
            ),
        ),
        "confusion_matrix": (
            charts_dir / "confusion_matrix.svg",
            _confusion_matrix_svg(subtitle=subtitle, matrix=matrix),
        ),
    }

    written: dict[str, Path] = {}
    for key, (path, svg_content) in files.items():
        path.write_text(svg_content + "\n", encoding="utf-8")
        written[key] = path
    return written


def render_markdown_report(report: BenchmarkReport) -> str:
    mode_banner = (
        "**MODE: SIMULATED OFFLINE BENCHMARK** — Measured using deterministic mock providers "
        "to validate framework mechanics; NOT real-world cost savings or model quality."
        if report.metadata.is_simulated
        else "**MODE: LIVE PROVIDER BENCHMARK** — Real provider execution subject to upstream rate limits and billing."
    )
    lines: list[str] = [
        f"# InferRoute Benchmark Report (`{report.metadata.run_id}`)",
        "",
        f"> {mode_banner}",
        "",
        "## Executive Comparison",
        "",
        "| Configuration | Actual Cost (USD) | Cost Reduction | Avg Quality | Quality Retention | Avg Latency (ms) | p95 Latency (ms) | Cache Hit Rate | Failed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.comparison:
        cost_str = (
            f"${row.actual_inference_cost_usd:.6f}"
            if row.actual_inference_cost_usd is not None
            else "Unavailable"
        )
        red_str = (
            f"{row.cost_reduction_pct:.2f}%"
            if row.cost_reduction_pct is not None
            else "Unavailable"
        )
        q_str = (
            f"{row.average_quality_score:.4f}" if row.average_quality_score is not None else "N/A"
        )
        q_ret = (
            f"{row.quality_retention_pct:.2f}%"
            if row.quality_retention_pct is not None
            else "Unavailable"
        )
        lines.append(
            f"| {row.label} | {cost_str} | {red_str} | {q_str} | {q_ret} | "
            f"{row.avg_latency_ms:.2f} | {row.p95_latency_ms:.2f} | "
            f"{row.cache_hit_rate * 100:.1f}% | {row.failed_requests} |"
        )

    routed = report.configurations.get(
        ConfigurationId.FULL_OPTIMIZATION
    ) or report.configurations.get(ConfigurationId.ROUTING_ONLY)
    if routed is not None:
        lines.extend(
            [
                "",
                "## Phase 2A Classifier & Routing Metrics",
                "",
                f"- **Classification Accuracy:** {routed.routing.accuracy * 100:.2f}% (`macro_f1={routed.routing.macro_f1:.4f}` across `{routed.routing.evaluated_cases}` classified requests)",
                f"- **Tier Distribution:** `{routed.routing.tier_distribution}`",
                f"- **Model Selection Frequency:** `{routed.routing.model_selection_frequency}`",
                f"- **Fallback Count / Rate:** `{routed.routing.fallback_count}` (`{routed.routing.fallback_rate * 100:.2f}%`)",
                f"- **Unknown Pricing Routing Count:** `{routed.routing.unknown_pricing_routing_count}`",
                "",
                "### Confusion Matrix (Expected vs. Predicted)",
                "",
                "| Expected \\ Predicted | simple | moderate | complex |",
                "|---|---:|---:|---:|",
            ]
        )
        for lvl in ("simple", "moderate", "complex"):
            row_m = routed.routing.confusion_matrix.get(lvl, {})
            lines.append(
                f"| {lvl} | {row_m.get('simple', 0)} | {row_m.get('moderate', 0)} | {row_m.get('complex', 0)} |"
            )

    lines.extend(
        [
            "",
            "## Reproducibility Metadata",
            "",
            f"- **Dataset:** `{report.metadata.dataset_path}` (`version={report.metadata.dataset_version}`, `sha256={report.metadata.dataset_sha256}`)",
            f"- **Git Commit:** `{report.metadata.git_commit or 'unknown'}`",
            f"- **Python / Platform:** `{report.metadata.python_version}` (`{report.metadata.platform_info}`)",
            f"- **Classifier / Routing Policy Version:** `{report.metadata.classifier_version}` / `{report.metadata.routing_policy_version}`",
            f"- **Cache Backend / Threshold / Embedding:** `{report.metadata.cache_backend}` / `{report.metadata.cache_threshold}` / `{report.metadata.embedding_model}`",
            f"- **Execution Order:** `{[c.value for c in report.metadata.config_execution_order]}` (concurrency=`{report.metadata.concurrency}`)",
            "",
            "## Limitations",
            "",
        ]
    )
    for lim in report.limitations:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def write_report_bundle(report: BenchmarkReport, base_dir: str | Path) -> dict[str, Path]:
    """Persist JSON, CSV summary, CSV requests, Markdown, and 7 SVG charts under base_dir/run_id."""
    run_dir = Path(base_dir) / report.metadata.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    json_path = run_dir / "report.json"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    summary_csv = run_dir / "summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "config_id",
                "label",
                "is_simulated",
                "total_requests",
                "successful_requests",
                "failed_requests",
                "skipped_requests",
                "cache_hit_rate",
                "actual_inference_cost_usd",
                "estimated_inference_cost_usd",
                "failed_attempts_cost_usd",
                "embedding_api_cost_usd",
                "cost_reduction_pct",
                "average_quality_score",
                "quality_retention_pct",
                "avg_latency_ms",
                "p50_latency_ms",
                "p95_latency_ms",
            ]
        )
        comp_by_id = {c.config_id: c for c in report.comparison}
        for cid, cfg in report.configurations.items():
            comp = comp_by_id.get(cid)
            writer.writerow(
                [
                    cid.value,
                    cfg.label,
                    report.metadata.is_simulated,
                    cfg.total_requests,
                    cfg.successful_requests,
                    cfg.failed_requests,
                    cfg.skipped_requests,
                    cfg.cache_hit_rate,
                    cfg.cost.actual_inference_cost_usd,
                    cfg.cost.estimated_inference_cost_usd,
                    cfg.cost.failed_attempts_cost_usd,
                    cfg.cost.embedding_api_cost_usd,
                    comp.cost_reduction_pct if comp else None,
                    cfg.quality.average_quality_score,
                    comp.quality_retention_pct if comp else None,
                    cfg.latency.avg_ms,
                    cfg.latency.p50_ms,
                    cfg.latency.p95_ms,
                ]
            )

    requests_csv = run_dir / "requests.csv"
    with requests_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "config_id",
                "case_id",
                "category",
                "expected_complexity",
                "predicted_complexity",
                "selected_tier",
                "selected_provider",
                "selected_model",
                "cache_hit",
                "fallback_used",
                "success",
                "actual_cost_usd",
                "estimated_cost_usd",
                "quality_score",
                "quality_passed",
                "end_to_end_latency_ms",
            ]
        )
        for cid, cfg in report.configurations.items():
            for rec in cfg.records:
                writer.writerow(
                    [
                        cid.value,
                        rec.case_id,
                        rec.category,
                        rec.expected_complexity.value,
                        rec.predicted_complexity.value if rec.predicted_complexity else "",
                        rec.selected_tier or "",
                        rec.selected_provider or "",
                        rec.selected_model or "",
                        rec.cache_hit,
                        rec.fallback_used,
                        rec.success,
                        rec.actual_cost_usd,
                        rec.estimated_cost_usd,
                        rec.quality_score,
                        rec.quality_passed,
                        rec.end_to_end_latency_ms,
                    ]
                )

    md_path = run_dir / "report.md"
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    charts = generate_charts(report, run_dir / "charts")
    return {
        "json": json_path,
        "summary_csv": summary_csv,
        "requests_csv": requests_csv,
        "markdown": md_path,
        **charts,
    }


def load_report(base_dir: str | Path, run_id: str) -> BenchmarkReport:
    report_path = Path(base_dir) / run_id / "report.json"
    return BenchmarkReport.model_validate_json(report_path.read_text(encoding="utf-8"))
