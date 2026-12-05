# Phase 2B: Intelligent Multi-Tier Model Routing

InferRoute supports automatic complexity-based model selection using the virtual model alias `inferroute/auto` across both the Python SDK (`LLMRouter`) and the OpenAI-compatible HTTP gateway (`POST /v1/chat/completions`).

> [!NOTE]
> `inferroute/auto` is an **InferRoute virtual model alias**, not an upstream provider model ID. Phase 2B adds deterministic complexity-to-tier routing with one configured target per tier. Dynamic cost-aware routing, pricing optimization, multi-tier fallback chains (Phase 2C), and empirical quality/cost benchmarking (Phase 2D) are out of scope here. Heuristic tier routing makes no claims of measured cost savings or accuracy until evaluated in Phase 2D.

---

## Architecture & Request Flow

When a request arrives with `model`:

1. **Explicit model (`model != "inferroute/auto"`):**
   - Bypasses `ComplexityClassifier` completely.
   - Uses standard explicit model routing (`CHEAPEST_FIRST`, `FASTEST_FIRST`, or `FALLBACK_CHAIN`) and explicit semantic cache scope.
2. **Virtual auto-routing (`model == "inferroute/auto"`):**
   - Requires a configured `TierRoutingPolicy` (`ModelTierConfig`). If unconfigured, raises `AutoRoutingNotConfiguredError` (HTTP `400`, `code="auto_routing_not_configured"`) rather than guessing a provider.
   - Runs `ComplexityClassifier.classify(messages)` **once** (offline, deterministic, zero extra LLM API calls).
   - Maps `ComplexityResult.level` to a `ModelTier` (`SIMPLE` -> `simple_model`, `MODERATE` -> `moderate_model`, `COMPLEX` -> `complex_model`) and produces a structured `RoutingDecision`.
   - Evaluates cache eligibility and performs semantic cache lookup/store **using the resolved concrete model and selected provider**.
   - Dispatches misses to the selected concrete provider/model and returns the actual concrete model ID in `LLMResponse.model_used`, `LLMStreamChunk.model_used`, OpenAI JSON `model`, and SSE chunk `model`.

---

## Configuring Providers & Model Tiers

Model tier configuration (`ModelTierConfig`) is intentionally separate from complexity classification thresholds (`ComplexityConfig`). No specific provider names or model IDs are hardcoded; every tier uses `<provider>/<model>` syntax and is validated against registered providers and configured `models` lists at initialization.

### Python Configuration (`LLMRouter`)

```python
from llm_cache_router import (
    AUTO_ROUTING_MODEL,
    CacheConfig,
    ComplexityConfig,
    LLMRouter,
    ModelTierConfig,
)

router = LLMRouter(
    providers={
        "openai": {"api_key": os.environ["OPENAI_API_KEY"], "models": ["gpt-4o-mini", "gpt-4o"]},
        "anthropic": {"api_key": os.environ["ANTHROPIC_API_KEY"], "models": ["claude-3-5-sonnet"]},
    },
    cache=CacheConfig(backend="memory"),
    model_tiers=ModelTierConfig(
        simple_model="openai/gpt-4o-mini",
        moderate_model="openai/gpt-4o",
        complex_model="anthropic/claude-3-5-sonnet",
    ),
    complexity_config=ComplexityConfig(),  # optional
)
```

### Environment Configuration (Gateway)

Set provider credentials, available concrete models, and all three tier mappings without real credentials committed to source control:

```env
OPENAI_API_KEY=your-openai-key
OPENAI_MODELS=gpt-4o-mini,gpt-4o

ANTHROPIC_API_KEY=your-anthropic-key
ANTHROPIC_MODELS=claude-3-5-sonnet

INFERROUTE_SIMPLE_MODEL=openai/gpt-4o-mini
INFERROUTE_MODERATE_MODEL=openai/gpt-4o
INFERROUTE_COMPLEX_MODEL=anthropic/claude-3-5-sonnet
```

Validation behavior:

- **All three unset:** Automatic routing is disabled (`model_tiers=None`). Explicit models still work, `GET /v1/models` omits `inferroute/auto`, and requests targeting `inferroute/auto` return HTTP `400` (`auto_routing_not_configured`).
- **Partially set or invalid target:** Fails immediately at `GatewayConfig.from_env()` / `TierRoutingPolicy` initialization with `AutoRoutingConfigError` listing missing variables, malformed `<provider>/<model>` targets, unsupported providers, unconfigured providers, or models absent from the provider's configured `models` list.

---

## Using `inferroute/auto`

### Direct Python SDK

```python
resp = await router.complete(
    messages=[{"role": "user", "content": "What is HTTP?"}],
    model="inferroute/auto",
)
print(resp.model_used)          # e.g. "gpt-4o-mini"
print(resp.routing_decision)    # requested_model, selected_tier, complexity_score, ...
```

### Python OpenAI SDK (via Gateway)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-dev")

resp = client.chat.completions.create(
    model="inferroute/auto",
    messages=[{"role": "user", "content": "Design a multi-region distributed rate limiter with sub-10ms P99 latency."}],
)
print(resp.model)  # actual selected concrete model, e.g. "claude-3-5-sonnet"
```

### JavaScript / TypeScript OpenAI SDK (via Gateway)

```javascript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8000/v1",
  apiKey: "local-dev",
});

const resp = await client.chat.completions.create({
  model: "inferroute/auto",
  messages: [{ role: "user", content: "Write a SQL window function query to rank revenue." }],
});
console.log(resp.model); // actual selected concrete model, e.g. "gpt-4o"
```

---

## Model Discovery (`GET /v1/models`)

- Returns concrete configured models owned by their configured provider (`owned_by: "<provider>"`).
- Includes `{"id": "inferroute/auto", "object": "model", "owned_by": "inferroute"}` **only** when automatic tier routing is properly configured.
- Never exposes API keys or internal provider URLs/secrets.

---

## Routing Diagnostic Headers

`POST /v1/chat/completions` emits routing observability headers alongside cache (`X-InferRoute-Cache-Hit`, `X-InferRoute-Cache-Similarity`), provider (`X-InferRoute-Provider`), and cost (`X-InferRoute-Cost-USD`) headers. For SSE (`stream=true`), headers are emitted before the response stream starts.

| Header | Emitted When | Example Value |
| :--- | :--- | :--- |
| `X-InferRoute-Requested-Model` | Always | `inferroute/auto` or `gpt-4o` |
| `X-InferRoute-Selected-Model` | Always | `gpt-4o-mini` |
| `X-InferRoute-Complexity-Level` | `model="inferroute/auto"` | `simple` / `moderate` / `complex` |
| `X-InferRoute-Complexity-Score` | `model="inferroute/auto"` | `4` (`0–100`) |
| `X-InferRoute-Selected-Tier` | `model="inferroute/auto"` | `simple` / `moderate` / `complex` |

---

## Semantic Cache Interaction

1. For `inferroute/auto`, `ComplexityClassifier` and tier resolution execute **before** cache lookup so the request's canonical cache fingerprint and cache `model` key are scoped to `(decision.selected_provider, decision.resolved_model)` plus all generation parameters (`temperature`, `max_tokens`, `top_p`, `stop`, `seed`, `response_format`, etc.).
2. Semantically similar prompts classified into different tiers (for example, `simple` -> `openai/gpt-4o-mini` vs `complex` -> `anthropic/claude-3-5-sonnet`) produce distinct model scopes and SHA-256 request fingerprints and **cannot cross-contaminate** cache lookups.
3. Reconfiguring tier assignments switches subsequent lookups to the newly resolved model/provider key without returning stale responses from a previously assigned tier model.
4. Cache hits on `inferroute/auto` preserve the incoming request's `RoutingDecision` metadata in responses and headers, while cache hits for explicit model requests keep `routing_decision=None`.
5. Requests with `n > 1`, `tools`, `tool_choice`, or `parallel_tool_calls` continue to bypass the cache safely even under `inferroute/auto`.

---

## Limitations (Phase 2B Scope)

- One concrete primary `<provider>/<model>` target is configured per tier; automatic multi-tier fallback chains and cost-aware dynamic optimization belong to Phase 2C.
- Heuristic complexity classification uses deterministic rules rather than empirical quality/cost benchmarks (Phase 2D).
