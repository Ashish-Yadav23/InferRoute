# Phase 2C: Cost-Aware Routing, Pricing & Same-Tier Fallback

Phase 2C extends InferRoute's complexity-based tier router (`model="inferroute/auto"`) with a validated pricing catalog, pre-execution token/cost estimation, cost-aware selection within each complexity tier, same-tier fallback, failed-attempt accounting, and gateway diagnostic headers.

> [!NOTE]
> InferRoute compares candidates **strictly within the resolved complexity tier**. It never automatically downgrades a `COMPLEX` query to a `SIMPLE` tier model, makes no claim that models within the same tier have identical output quality, and publishes no measured cost-savings claims prior to Phase 2D benchmarking.

---

## 1. Pricing Catalog & Correctness (`llm_cache_router/pricing/`)

- **Structured Schema (`ModelPricing`):** Tracks `provider`, `model`, `input_price_per_million_tokens`, `output_price_per_million_tokens`, optional `cached_input_price_per_million_tokens`, `currency="USD"`, `source_url`, `effective_date`, `last_verified_at`, and `verified_free`.
- **Unknown Pricing Is Never `$0.00`:**
  - `PricingManager.get_model_pricing(model_key)` returns `None` when a model is absent from the catalog, distinguishing unpriced/unverified models from verified free models such as `ollama/llama3.2` (`verified_free=True`, `is_free=True`).
  - Existing `PricingManager.get()` / `get_or_none()` APIs remain backward compatible.
- **Bundled Offline Catalog & Trusted Refresh:**
  - Ships an offline [`pricing.json`](../llm_cache_router/pricing/pricing.json) catalog using only official documented vendor prices and source URLs.
  - Rejects untrusted/non-HTTPS remote pricing URLs (`UntrustedPricingSourceError`), validates downloaded payloads atomically before swapping, preserves the last valid catalog on refresh errors, and reports staleness via `is_stale()` / `catalog_status()`.

---

## 2. Request Token & Cost Estimation (`llm_cache_router/cost/estimator.py`)

- **Input Tokens:** Lightweight offline approximation from messages, roles, multimodal text blocks, tool definitions, and `response_format` (`is_approximate=True`). Approximate estimates are never labeled as exact provider-reported usage.
- **Expected vs. Max Output Tokens:**
  - Expected output tokens use per-model or `default_expected_output_tokens`, clamped to `min(expected, limit)` when `max_tokens` / `max_completion_tokens` is set.
  - When a request output limit is supplied and pricing is known, `conservative_max_output_cost_usd` and `conservative_max_total_cost_usd` are reported separately.
- **Cached Input & Actual vs. Estimated Cost:**
  - `compute_token_cost_usd()` subtracts billable cached input tokens from total input tokens so cached tokens are priced cleanly without double-counting.
  - Pre-call estimates remain separate from post-call actual provider-reported costs in `CostTracker`.
  - When an interrupted stream or upstream failure carries trustworthy usage metadata, `CostTracker.record_failed_attempt()` records spend separately in `RouterStats.failed_attempt_cost_usd` without masking the upstream error.

---

## 3. Selection Policies & Unknown Pricing Behaviour

Configure per-tier fallback lists and policies via `ModelTierConfig` or environment variables:

```env
INFERROUTE_SIMPLE_MODEL=openai/gpt-4o-mini
INFERROUTE_SIMPLE_FALLBACK_MODELS=anthropic/claude-haiku
INFERROUTE_MODERATE_MODEL=openai/gpt-4o
INFERROUTE_MODERATE_FALLBACK_MODELS=anthropic/claude-3-5-sonnet
INFERROUTE_COMPLEX_MODEL=anthropic/claude-3-5-sonnet
INFERROUTE_COMPLEX_FALLBACK_MODELS=openai/gpt-4o

INFERROUTE_SELECTION_POLICY=lowest_estimated_cost
INFERROUTE_UNKNOWN_PRICING_POLICY=prefer_primary
```

### `TierSelectionPolicy`
- **`primary` (default):** Always attempts only the configured primary model for the tier without switching automatically.
- **`primary_first`:** Tries the configured primary model first, then falls back to configured same-tier alternatives on eligible transient failures.
- **`lowest_estimated_cost`:** Ranks eligible same-tier candidates by `estimated_total_cost_usd` (breaking ties by configured candidate order). Cross-tier downgrades are prohibited.

### `UnknownPricingPolicy` (under `lowest_estimated_cost`)
- **`prefer_primary` (default):** If the primary model's price is unknown, preserves primary first deterministically and sets `cost_optimal_selection=False`; when primary is known and a fallback candidate is unknown, unknown candidates never rank ahead of verified candidates and `cost_optimal_selection` remains `False`.
- **`exclude_unknown`:** Excludes candidates with unknown or untrusted pricing before cost ranking (errors with `AutoRoutingConfigError` if no known candidate remains).
- **`error_on_unknown`:** Rejects cost-optimized selection (`AutoRoutingConfigError` / HTTP `400`) when any eligible candidate in the tier lacks verified pricing.

---

## 4. Fallback Safety & Cache Consistency

- **Fallback-Eligible Errors:** Exhausted retryable timeouts, network/connection errors, HTTP `408`, `429`, and `5xx` errors (`RetryConfig` runs per candidate without nested outer retry multiplication).
- **Non-Fallback Errors:** HTTP `400`, `401`, `403`, `404`, `422`, explicit non-retryable errors (`ProviderError(..., retryable=False)`, such as safety blocks), and `BudgetExceededError` fail fast without fallback. When all candidates fail, the original upstream exception is preserved.
- **Streaming Rule:** Same-tier fallback is permitted **only before any chunk has been delivered to the client**. Once any response event is yielded, subsequent errors record available partial usage as failed-attempt cost and propagate without switching providers.
- **Semantic Cache Scope:** Before executing any primary or fallback candidate, InferRoute checks the cache using that concrete candidate's `(provider, model)` identity and canonical request fingerprint, storing successful responses under the actual serving model.

---

## 5. Diagnostic Headers (`POST /v1/chat/completions`)

Alongside Phase 1/2B headers, `inferroute/auto` emits:

| Header | Description | Notes |
| :--- | :--- | :--- |
| `X-InferRoute-Selection-Policy` | `primary`, `primary_first`, or `lowest_estimated_cost` | Always emitted for `inferroute/auto` |
| `X-InferRoute-Pricing-Status` | `verified`, `verified_free`, `stale`, or `unknown` | Reflects winning candidate pricing state |
| `X-InferRoute-Fallback-Used` | `true` or `false` | Finalized before SSE stream bytes start |
| `X-InferRoute-Estimated-Cost-USD` | Estimated USD cost (`6` decimal places) | **Omitted** when pricing is unknown |

---

## 6. Known Limitations

- Input token counts are character-based approximations when model-specific tokenizers are not installed.
- `CostTracker` enforces daily/monthly accounting in-memory per process; distributed/persistent multi-instance budget enforcement belongs to Phase 3.
- Quality equivalence between models inside the same tier is not assumed or measured prior to Phase 2D evaluation.
