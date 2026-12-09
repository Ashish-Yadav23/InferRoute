from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

from llm_cache_router.evaluation.dataset import BenchmarkCase, EvaluationType
from llm_cache_router.models import LLMResponse, LLMStreamChunk, Message, TokenUsage
from llm_cache_router.providers.base import LLMProvider, ProviderConfig, ProviderError


def _extract_last_user_text(messages: list[Message]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                return " ".join(
                    str(b.get("text", ""))
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ).strip()
    return ""


class SimulatedBenchmarkProvider(LLMProvider):
    """Deterministic zero-network provider simulating realistic offline benchmark behaviors."""

    def __init__(
        self,
        provider_name: str,
        cases: list[BenchmarkCase],
        *,
        fail_first_attempt_models: set[str] | None = None,
    ) -> None:
        super().__init__(
            ProviderConfig(name=provider_name, api_key=f"offline-mock-{provider_name}")
        )
        self._provider_name = provider_name
        self._case_by_prompt: dict[str, BenchmarkCase] = {
            _extract_last_user_text(c.messages): c for c in cases
        }
        self._fail_first_attempt_models = set(fail_first_attempt_models or set())
        self._seen_first_failure: set[str] = set()

    @staticmethod
    def _simulated_latency_ms(model: str) -> int:
        if "mini" in model or "haiku" in model or "llama" in model:
            return 18
        if "gpt-4o" in model:
            return 42
        return 75

    @staticmethod
    def _is_economy_model(model: str) -> bool:
        return "mini" in model or "haiku" in model or "llama" in model

    def _synthesize_response_text(
        self, case: BenchmarkCase | None, model: str, messages: list[Message]
    ) -> str:
        if case is None:
            return f"Simulated offline response from {self._provider_name}/{model}."

        if case.evaluation_type == EvaluationType.EXACT_MATCH:
            return case.expected_output or ""

        if case.evaluation_type == EvaluationType.JSON_SCHEMA:
            props = (case.json_schema or {}).get("properties", {})
            payload: dict[str, Any] = {}
            for k, spec in props.items():
                ptype = spec.get("type") if isinstance(spec, dict) else "string"
                if ptype == "integer":
                    payload[k] = 200 if k == "code" else 8000
                elif ptype == "array":
                    payload[k] = ["alpha", "beta", "gamma"]
                elif k == "host":
                    payload[k] = "127.0.0.1"
                elif k == "name":
                    payload[k] = "Ada Lovelace"
                elif k == "role":
                    payload[k] = "engineer"
                elif k == "status":
                    payload[k] = "ok"
                else:
                    payload[k] = "simulated"
            return json.dumps(payload)

        if case.evaluation_type in {EvaluationType.SQL_RESULT, EvaluationType.UNIT_TEST}:
            return case.expected_output or ""

        # RUBRIC evaluation: strong/moderate models include full rubric analysis;
        # economy models simulate concise partial detail on complex prompts.
        keywords = list(case.rubric_keywords)
        if self._is_economy_model(model) and case.expected_complexity.value == "complex":
            subset = keywords[: max(1, len(keywords) // 2)]
            return (
                f"Concise simulated analysis ({self._provider_name}/{model}) touching "
                + ", ".join(subset)
                + "."
            )
        criteria_text = "; ".join(case.evaluation_rubric)
        kw_text = ", ".join(keywords)
        return (
            f"Comprehensive simulated technical analysis ({self._provider_name}/{model}): "
            f"{criteria_text}. Key mechanisms verified: {kw_text}."
        )

    @staticmethod
    def _simulated_tokens(messages: list[Message], output_text: str, model: str) -> tuple[int, int]:
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        in_tok = max(12, prompt_chars // 4 + 12)
        base_out = max(16, len(output_text) // 4 + 24)
        if not ("mini" in model or "haiku" in model):
            base_out += 20
        return in_tok, base_out

    async def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        del temperature, max_tokens, kwargs
        full_key = f"{self._provider_name}/{model}"
        if full_key in self._fail_first_attempt_models and full_key not in self._seen_first_failure:
            self._seen_first_failure.add(full_key)
            raise ProviderError(
                f"Simulated transient 503 on {full_key}",
                status_code=503,
                retryable=True,
                usage=TokenUsage(input_tokens=40, output_tokens=0),
            )

        prompt = _extract_last_user_text(messages)
        case = self._case_by_prompt.get(prompt)
        content = self._synthesize_response_text(case, model, messages)
        sim_ms = self._simulated_latency_ms(model)
        await asyncio.sleep(sim_ms / 2000.0)
        in_tok, out_tok = self._simulated_tokens(messages, content, model)
        return LLMResponse(
            content=content,
            provider_used=self._provider_name,
            model_used=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=sim_ms,
        )

    async def stream(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[LLMStreamChunk, None]:
        del temperature, max_tokens, kwargs
        full_key = f"{self._provider_name}/{model}"
        if full_key in self._fail_first_attempt_models and full_key not in self._seen_first_failure:
            self._seen_first_failure.add(full_key)
            raise ProviderError(
                f"Simulated pre-stream 503 on {full_key}",
                status_code=503,
                retryable=True,
                usage=TokenUsage(input_tokens=40, output_tokens=0),
            )

        prompt = _extract_last_user_text(messages)
        case = self._case_by_prompt.get(prompt)
        content = self._synthesize_response_text(case, model, messages)
        in_tok, out_tok = self._simulated_tokens(messages, content, model)
        midpoint = max(1, len(content) // 2)

        await asyncio.sleep(0.002)
        yield LLMStreamChunk(
            delta=content[:midpoint],
            provider_used=self._provider_name,
            model_used=model,
            is_final=False,
        )
        await asyncio.sleep(0.002)
        yield LLMStreamChunk(
            delta=content[midpoint:],
            provider_used=self._provider_name,
            model_used=model,
            is_final=True,
            finish_reason="stop",
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
