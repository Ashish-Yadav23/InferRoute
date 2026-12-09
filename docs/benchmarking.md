# Phase 2D: Reproducible Benchmarking, Quality Evaluation & Performance Analysis

`llm_cache_router.evaluation` provides an offline-safe, reproducible evaluation harness comparing four configurations on a common versioned dataset:

- **Configuration A – Baseline:** Semantic caching disabled; routes every request directly to a single configured baseline model.
- **Configuration B – Semantic Cache Only:** Semantic caching enabled on top of the baseline model (no automatic tier routing).
- **Configuration C – Intelligent Routing Only:** Semantic caching disabled; enables `inferroute/auto` with Phase 2A complexity classification and Phase 2C cost-aware tier selection.
- **Configuration D – Full InferRoute Optimization:** Semantic caching + `inferroute/auto` + cost-aware tier selection + same-tier fallback.

> [!IMPORTANT]
> Offline runs execute deterministic `SimulatedBenchmarkProvider` mocks without network calls. Offline metrics validate InferRoute mechanics **only** and must never be presented as measured real-world cost savings or production model quality.

---

## 1. Benchmark Dataset (`benchmarks/datasets/default.jsonl`)

- **Version / Integrity:** `1.0.0`, SHA-256 checksummed on every load via [`load_dataset()`](../llm_cache_router/evaluation/dataset.py).
- **Coverage (`120` synthetic cases, `10` per category):**
  1. `simple_factual` (incl. exact repeat, paraphrase group, `n=2` cache-bypass)
  2. `basic_programming`
  3. `text_formatting` (JSON schema & parameter variants `temperature=0.0` vs `0.5`)
  4. `sql_generation` (`sql_result` verified against isolated in-memory SQLite fixtures)
  5. `python_programming` (`unit_test` verified under strict AST allowlist)
  6. `cpp_debugging` (incl. streaming case)
  7. `algorithmic_problem_solving`
  8. `mathematical_reasoning`
  9. `technical_document_analysis` (incl. long-context simple summarization controls)
  10. `multi_step_reasoning`
  11. `system_architecture_design` (incl. `tools` cache-bypass & `seed` parameter variant)
  12. `distributed_systems_concurrency` (incl. paraphrase pair)

---

## 2. Evaluation Methodology

### Cost Calculation
- Tracks actual provider inference cost, estimated cost, cached-input token cost, remote embedding API cost (when configured), successful request spend, and failed-attempt spend separately.
- Missing or unknown pricing stays `None` (`Unavailable`), never `$0.00`. Infrastructure compute/database costs are excluded.
- Formula: `Cost Reduction (%) = (Baseline Actual Cost - Optimized Actual Cost) / Baseline Actual Cost * 100` (computed only when baseline actual cost > 0).

### Response Quality Evaluation ([`quality.py`](../llm_cache_router/evaluation/quality.py))
- Evaluated independently of `ComplexityClassifier`:
  - `exact_match`: normalized string match.
  - `json_schema`: JSON parse & schema/type validation.
  - `sql_result`: read-only `SELECT`/`WITH` check + isolated SQLite execution against seed fixtures.
  - `unit_test`: AST-whitelisted pure Python execution (no imports/dunders/IO) against deterministic assertions.
  - `rubric`: deterministic conceptual keyword/substance checks, plus optional blinded LLM-as-a-judge (`disabled` by default; evaluator cost tracked separately; judge failures do not fail runs).
- `Quality Retention (%) = Optimized Quality Score / Baseline Quality Score * 100`.

### Routing Accuracy & Latency
- Evaluates Phase 2A classification separately from answer quality: accuracy, per-class precision/recall/F1, macro-F1, and 3×3 confusion matrix, alongside tier distribution, fallback counts, and unknown-pricing routing counts.
- Latency records end-to-end duration (mean, p50, p95, min, max), cache-hit vs cache-miss latency, provider latency, routing overhead, and streaming TTFT / stream duration.

---

## 3. CLI Usage

### Offline Benchmark (Zero API Keys, Zero Network)

```bash
llm-cache-router eval run --mode offline --config benchmarks/configs/default_offline.json
llm-cache-router eval report --run-id <RUN_ID>
```

### Live Provider Benchmark (Strictly Opt-In)

Live benchmarking requires **both**:
1. Explicit environment variable: `INFERROUTE_ALLOW_LIVE_EVAL=true`
2. Explicit CLI flags: `--live --max-spend-usd <CAP> --max-requests <COUNT>`

```bash
export INFERROUTE_ALLOW_LIVE_EVAL=true
llm-cache-router eval run --live --max-spend-usd 2.00 --max-requests 50
```

> [!WARNING]
> Live preflight aborts automatically if any candidate model lacks verified pricing or if conservative estimated spend exceeds `--max-spend-usd`. Software spend caps stop scheduling new requests once the budget threshold is crossed; they do not enforce a provider-side billing hard cap on requests already in-flight.

---

## 4. Outputs & Artifacts

Each run writes isolated artifacts under `benchmarks/reports/<run_id>/` (gitignored):
- `report.json`, `summary.csv`, `requests.csv`, `report.md`
- `charts/`: `cost_comparison.svg`, `quality_retention.svg`, `cost_vs_quality_tradeoff.svg`, `latency_comparison.svg`, `cache_hit_rate.svg`, `tier_distribution.svg`, `confusion_matrix.svg`
