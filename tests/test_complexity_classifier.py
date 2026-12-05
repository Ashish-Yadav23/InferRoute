from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_cache_router.routing import (
    CLASSIFIER_VERSION,
    ComplexityClassifier,
    ComplexityConfig,
    ComplexityLevel,
    ComplexityResult,
)


def _msg(content: str, role: str = "user") -> dict[str, str]:
    return {"role": role, "content": content}


class TestComplexityClassificationCategories:
    def test_simple_factual_definition(self) -> None:
        classifier = ComplexityClassifier()
        result = classifier.classify([_msg("What is HTTP?")])

        assert isinstance(result, ComplexityResult)
        assert result.level == ComplexityLevel.SIMPLE
        assert 0 <= result.score <= 30
        assert "simple_definition" in result.reasons
        assert result.classifier_version == CLASSIFIER_VERSION
        assert result.estimated_tokens >= 1

    def test_simple_definition_with_language_name_stays_simple(self) -> None:
        classifier = ComplexityClassifier()
        result = classifier.classify([_msg("What is a Python list?")])

        assert result.level == ComplexityLevel.SIMPLE
        assert result.score <= 30
        assert "simple_definition" in result.reasons

    def test_basic_formatting_and_summarization_are_simple(self) -> None:
        classifier = ComplexityClassifier()

        fmt_result = classifier.classify(
            [_msg("Convert these bullet points into a numbered JSON list.")]
        )
        assert fmt_result.level == ComplexityLevel.SIMPLE
        assert fmt_result.score <= 30
        assert "basic_formatting" in fmt_result.reasons

        sum_result = classifier.classify(
            [_msg("Summarize this paragraph in 2 sentences: FastAPI validates payloads cleanly.")]
        )
        assert sum_result.level == ComplexityLevel.SIMPLE
        assert sum_result.score <= 30
        assert "summarization" in sum_result.reasons

    def test_moderate_technical_explanation(self) -> None:
        classifier = ComplexityClassifier()
        result = classifier.classify(
            [
                _msg(
                    "Explain how Redis TTL expiration works internally and compare "
                    "lazy vs active expiration trade-offs."
                )
            ]
        )

        assert result.level == ComplexityLevel.MODERATE
        assert 31 <= result.score <= 65
        assert "technical_explanation" in result.reasons
        assert "multi_step_reasoning" in result.reasons

    def test_moderate_sql_query_generation(self) -> None:
        classifier = ComplexityClassifier()
        result = classifier.classify(
            [
                _msg(
                    "Write a SQL query using a window function and JOIN to rank the "
                    "top 3 customers by revenue per region."
                )
            ]
        )

        assert result.level == ComplexityLevel.MODERATE
        assert 31 <= result.score <= 65
        assert "programming_syntax:sql" in result.reasons
        assert "code_implementation" in result.reasons

    def test_moderate_normal_programming_task(self) -> None:
        classifier = ComplexityClassifier()
        py_result = classifier.classify(
            [
                _msg(
                    "Write a Python function that parses a CSV file, handles missing "
                    "values, and returns summary statistics."
                )
            ]
        )
        assert py_result.level == ComplexityLevel.MODERATE
        assert 31 <= py_result.score <= 65
        assert "programming_syntax:python" in py_result.reasons

        ts_result = classifier.classify(
            [
                _msg(
                    "Implement an async TypeScript helper function: "
                    "`async function fetchUser(id: string) => Promise<User>`."
                )
            ]
        )
        assert ts_result.level == ComplexityLevel.MODERATE
        assert 31 <= ts_result.score <= 65
        assert "programming_syntax:js_ts" in ts_result.reasons

    def test_complex_cpp_concurrency_debugging(self) -> None:
        classifier = ComplexityClassifier()
        result = classifier.classify(
            [
                _msg(
                    "Debug this C++ multithreaded std::shared_ptr race condition causing "
                    "a segfault under lock-free reads; analyze memory ordering "
                    "(memory_order_acquire/release), undefined behavior, and deadlocks."
                )
            ]
        )

        assert result.level == ComplexityLevel.COMPLEX
        assert 66 <= result.score <= 100
        assert "programming_syntax:cpp_c" in result.reasons
        assert "code_debugging" in result.reasons
        assert "concurrency_or_distributed_systems" in result.reasons

    def test_complex_multi_step_algorithmic_proof(self) -> None:
        classifier = ComplexityClassifier()
        result = classifier.classify(
            [
                _msg(
                    "Step 1: Prove the time complexity lower bound of comparison-based "
                    "sorting using a decision tree. Step 2: Derive the recurrence and "
                    "analyze worst-case vs average-case behavior when memory bandwidth "
                    "is constrained. Also address edge cases."
                )
            ]
        )

        assert result.level == ComplexityLevel.COMPLEX
        assert 66 <= result.score <= 100
        assert "multi_step_reasoning" in result.reasons
        assert "algorithmic_or_math_reasoning" in result.reasons

    def test_complex_distributed_architecture_design(self) -> None:
        classifier = ComplexityClassifier()
        result = classifier.classify(
            [
                _msg(
                    "Design a multi-region distributed rate limiter and LLM gateway "
                    "supporting high availability, consensus or eventual consistency "
                    "trade-offs, backpressure, circuit breaking, and sub-10ms P99 latency."
                )
            ]
        )

        assert result.level == ComplexityLevel.COMPLEX
        assert 66 <= result.score <= 100
        assert "system_architecture_design" in result.reasons
        assert "concurrency_or_distributed_systems" in result.reasons

    def test_long_simple_prompt_does_not_become_complex(self) -> None:
        classifier = ComplexityClassifier()
        repeated = "The team met on Tuesday to schedule coffee chats and order office notebooks. "
        long_prompt = "Summarize the main topic of this short note in one sentence: " + (
            repeated * 180
        )

        result = classifier.classify(
            [
                _msg("Keep your reply brief and clear.", role="system"),
                _msg(long_prompt, role="user"),
            ]
        )

        assert result.estimated_tokens >= 1000
        assert result.level == ComplexityLevel.SIMPLE
        assert result.score <= 30
        assert "long_context_input" in result.reasons
        assert result.feature_scores["length_context"] <= classifier.config.max_length_context_score


class TestInputsAndContexts:
    @pytest.mark.parametrize(
        "messages",
        [
            [],
            [_msg("")],
            [_msg("   \n\t  ")],
            None,
            "not a message list",
            [{"role": "user", "content": None}, "bad-entry", 123, {}],
        ],
    )
    def test_empty_and_malformed_inputs_handled_safely(self, messages: object) -> None:
        classifier = ComplexityClassifier()
        result = classifier.classify(messages)

        assert result.score == 0
        assert result.level == ComplexityLevel.SIMPLE
        assert result.reasons == ["empty_input"]
        assert result.estimated_tokens == 0

    def test_multimodal_and_developer_role_messages(self) -> None:
        classifier = ComplexityClassifier()
        messages = [
            {
                "role": "developer",
                "content": (
                    "Always verify failure modes, strict JSON schema invariants, "
                    "and rollback safety in distributed systems."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this architecture diagram "},
                    {"type": "image_url", "image_url": {"url": "https://example.invalid/img.png"}},
                    {
                        "type": "text",
                        "text": "and design a fault tolerant multi-region failover strategy.",
                    },
                ],
            },
        ]

        result = classifier.classify(messages)
        assert result.level in {ComplexityLevel.MODERATE, ComplexityLevel.COMPLEX}
        assert result.score > 40
        assert "system_instruction_context" in result.reasons
        assert "system_architecture_design" in result.reasons

    def test_multi_language_fenced_code_blocks(self) -> None:
        classifier = ComplexityClassifier()
        messages = [
            _msg(
                "Compare these implementations and debug the concurrency bug:\n"
                "```python\nasync def worker(q):\n    return await q.get()\n```\n"
                "```sql\nSELECT user_id, COUNT(*) FROM events GROUP BY user_id;\n```"
            )
        ]

        result = classifier.classify(messages)
        assert "multi_block_code" in result.reasons
        assert "multi_language_syntax" in result.reasons
        assert result.feature_scores["code_complexity"] >= 30


class TestThresholdsDeterminismAndMonotonicity:
    def test_threshold_boundary_mapping(self) -> None:
        classifier = ComplexityClassifier()

        assert classifier._level_for_score(0) == ComplexityLevel.SIMPLE
        assert classifier._level_for_score(30) == ComplexityLevel.SIMPLE
        assert classifier._level_for_score(31) == ComplexityLevel.MODERATE
        assert classifier._level_for_score(65) == ComplexityLevel.MODERATE
        assert classifier._level_for_score(66) == ComplexityLevel.COMPLEX
        assert classifier._level_for_score(100) == ComplexityLevel.COMPLEX

    def test_custom_thresholds_and_upper_score_clamping(self) -> None:
        config = ComplexityConfig(
            simple_threshold=15,
            moderate_threshold=50,
            complex_threshold=90,
            classifier_version="2a.custom",
        )
        classifier = ComplexityClassifier(config=config)

        assert classifier._level_for_score(15) == ComplexityLevel.SIMPLE
        assert classifier._level_for_score(16) == ComplexityLevel.MODERATE
        assert classifier._level_for_score(50) == ComplexityLevel.MODERATE
        assert classifier._level_for_score(51) == ComplexityLevel.COMPLEX

        heavy = classifier.classify(
            [
                _msg(
                    "Step 1: Debug this C++ std::atomic lock-free race condition and segfault. "
                    "Step 2: Design a multi-region distributed consensus architecture with "
                    "strict SLA, P99 latency under 5ms, backward compatible rollback, "
                    "and Big-O amortized complexity proof across Python and SQL."
                )
            ]
        )
        assert heavy.score <= 90
        assert heavy.level == ComplexityLevel.COMPLEX
        assert heavy.classifier_version == "2a.custom"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"simple_threshold": 50, "moderate_threshold": 50, "complex_threshold": 100},
            {"simple_threshold": 60, "moderate_threshold": 40, "complex_threshold": 100},
            {"simple_threshold": 10, "moderate_threshold": 80, "complex_threshold": 80},
            {"simple_threshold": -1, "moderate_threshold": 50, "complex_threshold": 100},
            {"simple_threshold": 10, "moderate_threshold": 50, "complex_threshold": 101},
        ],
    )
    def test_invalid_threshold_configs_rejected(self, kwargs: dict[str, int]) -> None:
        with pytest.raises(ValidationError):
            ComplexityConfig(**kwargs)

    def test_classification_is_strictly_deterministic(self) -> None:
        classifier = ComplexityClassifier()
        messages = [
            _msg("Explain how consistent hashing works and compare trade-offs with range sharding.")
        ]

        results = [classifier.classify(messages) for _ in range(5)]
        first = results[0]
        for current in results[1:]:
            assert current == first

    def test_monotonicity_adding_complexity_signals_never_reduces_score(self) -> None:
        classifier = ComplexityClassifier()

        base = [_msg("Explain how caching works.")]
        with_code = [
            _msg(
                "Explain how Python asyncio caching works:\n```python\nasync def get():\n    pass\n```"
            )
        ]
        with_constraints = [
            _msg(
                "Explain how Python asyncio caching works under contention, compare trade-offs, "
                "ensure strict failure mode handling and backward compatible rollback:\n"
                "```python\nasync def get():\n    pass\n```"
            )
        ]

        s1 = classifier.classify(base).score
        s2 = classifier.classify(with_code).score
        s3 = classifier.classify(with_constraints).score

        assert s1 <= s2 <= s3
