# Phase 2A: Deterministic Query Complexity Classification

`ComplexityClassifier` (`llm_cache_router/routing/complexity.py`, version `2a.1`) provides deterministic, zero-network query complexity scoring for chat message payloads.

> [!NOTE]
> Phase 2A implements standalone classification only. Model tier selection (`Phase 2B`), cost-aware routing (`Phase 2C`), and empirical quality/cost benchmarking (`Phase 2D`) are intentionally out of scope here. Heuristic classification scores should not be interpreted as measured routing accuracy or verified cost savings.

---

## Architecture

- **Module:** `llm_cache_router/routing/` (`complexity.py`, `__init__.py`), re-exported at top level from `llm_cache_router`.
- **Zero external dependencies / offline-safe:** Pure Python + Pydantic v2 models (`ComplexityConfig`, `ComplexityResult`, `ComplexityLevel`). Makes no LLM or network calls.
- **Separation of concerns:** Existing `llm_cache_router/strategies/` (`cheapest`, `fastest`, `fallback`) and `LLMRouter` (`router.py`) remain unmodified in Phase 2A.
- **Multimodal & malformed-input safety:** Accepts OpenAI/Anthropic-style message sequences, extracts text blocks from multimodal lists, ignores image URLs and non-dict items safely, and returns `score=0` (`SIMPLE`, `reasons=["empty_input"]`) for empty or malformed inputs.

---

## Scoring Methodology

`ComplexityClassifier.classify(messages)` evaluates five non-negative, per-dimension-capped feature groups and sums them into a bounded `0–100` integer score:

| Dimension Key | Default Cap | Signals Evaluated |
| :--- | :---: | :--- |
| `length_context` | `22` | Character-based token estimate (`ceil(len(text) / 4)`), turn count (`>= 3`, `>= 6`), and substantive system/developer context (`>= 20` estimated tokens). Capped at `22` so long summarization or formatting prompts do not drift into `COMPLEX`. |
| `code_complexity` | `40` | Fenced code blocks & indented/syntax lines, detected languages (`python`, `cpp_c`, `js_ts`, `rust_go`, `sql`), multi-language presence, debugging markers (`segfault`, `traceback`, `deadlock`, `race condition`, `undefined behavior`), and concurrency/distributed primitives (`std::atomic`, `memory_order`, `lock-free`, `asyncio`, `consensus`, `backpressure`, `sharding`). |
| `reasoning_complexity` | `44` | Multi-step indicators (`step-by-step`, `compare`, `trade-offs`, `derive`, `prove`, `analyze`, numbered steps), algorithmic/mathematical notation (`time complexity`, `Big-O`, `recurrence`, `theorem`), system architecture terms (`system architecture`, `high availability`, `rate limiter`, `multi-region`, `failover`), and multiple questions (`? >= 2`). |
| `constraint_complexity` | `22` | Distinct explicit constraints (`must`, `without`, `strict`, `invariant`, `P99`, `SLA/SLO`, `backward compatible`, `under contention`) and edge-case/failure-mode requirements (`edge cases`, `failure modes`, `rollback`, `JSON schema`). |
| `task_characteristics` | `22` | Complex analysis/design (`debug`, `design a`, `prove`, `derive`), technical explanation (`explain how/why`, `internals`), and code implementation (`write a`, `implement`, `SQL query`, `window function`), with lower weights (`4–6`) for simple formatting, summarization, or definition prompts when higher-complexity task cues are absent. |

Because all feature weights are non-negative (`>= 0`), adding complexity signals to a prompt cannot decrease its raw feature score (monotonicity).

---

## Configurable Thresholds

`ComplexityConfig` defines default classification bands and validates strict ordering (`0 <= simple_threshold < moderate_threshold < complex_threshold <= 100`):

| Level | Default Score Range | Config Field |
| :--- | :---: | :--- |
| `ComplexityLevel.SIMPLE` | `0–30` | `simple_threshold: int = 30` |
| `ComplexityLevel.MODERATE` | `31–65` | `moderate_threshold: int = 65` |
| `ComplexityLevel.COMPLEX` | `66–100` | `complex_threshold: int = 100` |

```python
from llm_cache_router.routing import ComplexityClassifier, ComplexityConfig

classifier = ComplexityClassifier(
    ComplexityConfig(simple_threshold=25, moderate_threshold=60, complex_threshold=100)
)
result = classifier.classify([{"role": "user", "content": "What is HTTP?"}])
print(result.score, result.level, result.reasons)
```

---

## Verified Sample Outputs

The table below shows actual outputs produced by `ComplexityClassifier` (`classifier_version="2a.1"`) under default configuration:

| Prompt Category | Score | Level | Triggered Reasons |
| :--- | :---: | :--- | :--- |
| Short definition (`"What is HTTP?"`) | `4` | `simple` | `simple_definition` |
| Basic formatting (`"Convert these bullet points into a numbered JSON list."`) | `6` | `simple` | `basic_formatting` |
| Long-context summarization (`~2500+` tokens) | `20` | `simple` | `long_context_input`, `summarization` |
| Empty input (`""`) | `0` | `simple` | `empty_input` |
| Moderate technical comparison (`Redis TTL lazy vs active expiration`) | `36` | `moderate` | `multi_step_reasoning`, `technical_explanation` |
| SQL window query (`JOIN` + window ranking) | `34` | `moderate` | `programming_syntax:sql`, `code_implementation` |
| Standard Python task (`CSV parser + summary statistics`) | `34` | `moderate` | `programming_syntax:python`, `code_implementation` |
| C++ lock-free debugging (`std::shared_ptr`, `memory_order`, race condition) | `77` | `complex` | `programming_syntax:cpp_c`, `code_debugging`, `concurrency_or_distributed_systems`, `multi_step_reasoning`, `complex_analysis_or_design` |
| Multi-step algorithmic proof (decision-tree lower bound + recurrence + edge cases) | `77` | `complex` | `multi_step_reasoning`, `algorithmic_or_math_reasoning`, `explicit_constraints`, `edge_case_handling`, `complex_analysis_or_design` |
| Distributed architecture design (multi-region rate limiter + P99 SLA) | `83` | `complex` | `concurrency_or_distributed_systems`, `multi_step_reasoning`, `system_architecture_design`, `explicit_constraints`, `complex_analysis_or_design` |

---

## Known Limitations

1. **Heuristic vs. Empirical Accuracy:** Rule-based lexical and structural heuristics approximate human-judged prompt difficulty deterministically, but they do not measure actual downstream model response quality or benchmarked cost savings. Empirical evaluation belongs to Phase 2D.
2. **English-Centric Keywords:** Most task, reasoning, and constraint patterns target English technical prompts; non-English queries rely primarily on code syntax, fenced blocks, punctuation, and length cues.
3. **Implicit Complexity:** Short natural-language riddles or domain-specific questions phrased without explicit technical terms, constraints, or multi-step markers may score lower than their true semantic difficulty.
4. **Approximate Token Count:** Token length is estimated deterministically via `ceil(len(full_text) / 4)` rather than invoking model-specific tokenizers.

---

## How Phase 2B Will Consume `ComplexityClassifier`

In Phase 2B (Intelligent Multi-Tier Model Routing), a complexity-aware routing strategy or tier selector will call `ComplexityClassifier.classify(messages)` prior to provider dispatch:

1. Obtain `ComplexityResult` (`score`, `level`, `reasons`, `classifier_version`).
2. Map `ComplexityLevel` (`SIMPLE` -> fast/economy tier, `MODERATE` -> balanced tier, `COMPLEX` -> frontier/reasoning tier) against configured provider/model pools without hardcoding vendor pricing in the classifier itself.
3. Record `score`, `level`, and `classifier_version` into routing observability metadata for auditability and downstream Phase 2D evaluation.
