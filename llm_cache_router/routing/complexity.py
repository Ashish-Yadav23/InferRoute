from __future__ import annotations

import math
import re
from collections.abc import Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, model_validator

if TYPE_CHECKING:
    from llm_cache_router.models import Message

CLASSIFIER_VERSION = "2a.1"


class ComplexityLevel(StrEnum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class ComplexityConfig(BaseModel):
    """Configuration for deterministic query complexity classification."""

    simple_threshold: int = Field(default=30, ge=0, le=98)
    moderate_threshold: int = Field(default=65, ge=1, le=99)
    complex_threshold: int = Field(default=100, ge=2, le=100)
    classifier_version: str = CLASSIFIER_VERSION

    # Maximum score caps per dimension (weights remain non-negative for monotonicity).
    max_length_context_score: int = Field(default=22, ge=0, le=100)
    max_code_score: int = Field(default=40, ge=0, le=100)
    max_reasoning_score: int = Field(default=44, ge=0, le=100)
    max_constraint_score: int = Field(default=22, ge=0, le=100)
    max_task_score: int = Field(default=22, ge=0, le=100)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> ComplexityConfig:
        if not (
            0 <= self.simple_threshold < self.moderate_threshold < self.complex_threshold <= 100
        ):
            raise ValueError(
                "Thresholds must satisfy 0 <= simple_threshold < moderate_threshold "
                "< complex_threshold <= 100"
            )
        return self


class ComplexityResult(BaseModel):
    """Output of deterministic complexity classification."""

    score: int = Field(..., ge=0, le=100)
    level: ComplexityLevel
    reasons: list[str] = Field(default_factory=list)
    classifier_version: str = CLASSIFIER_VERSION
    estimated_tokens: int = Field(default=0, ge=0)
    feature_scores: dict[str, int] = Field(default_factory=dict)


# --- Structural & semantic signal patterns ---

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```|```", re.MULTILINE)
_CODE_LINE_RE = re.compile(r"(?m)^(?:\s{4,}|\t)(?:\S+)|(?:;\s*$)|(?:\{\s*$)|(?:\}\s*$)")
_LANG_PATTERNS: dict[str, re.Pattern[str]] = {
    "python": re.compile(
        r"\b(?:async\s+def|def\s+\w+\(|class\s+\w+[\(:]|lambda\s+\w+|pytest|asyncio|python)\b|__\w+__",
        re.IGNORECASE,
    ),
    "cpp_c": re.compile(
        r"#include\b|\bstd::|\btemplate\s*<|\bmalloc\b|\bnullptr\b|\bc\+\+\b|->\w+",
        re.IGNORECASE,
    ),
    "js_ts": re.compile(
        r"\b(?:async\s+function\s+\w+|function\s+\w+\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|"
        r"interface\s+\w+\s*\{|typescript)\b|=>"
    ),
    "rust_go": re.compile(
        r"\b(?:pub\s+fn\s+\w+|impl\s+\w+|goroutine\w*|chan\s+\w+|func\s+\w+\s*\(|rust|golang)\b",
        re.IGNORECASE,
    ),
    "sql": re.compile(
        r"\b(?:select\b[\s\S]*?\bfrom\b|insert\s+into|create\s+table|left\s+join|"
        r"inner\s+join|group\s+by|window\s+function|over\s*\(|with\s+\w+\s+as\s*\(|"
        r"cte|sql|postgresql|mysql|b-?trees?|hash\s+index(?:es)?)\b",
        re.IGNORECASE,
    ),
}

_DEBUG_RE = re.compile(
    r"\b(?:debug|debugging|traceback|stack\s*trace|segfault|segmentation\s+fault|"
    r"undefined\s+behavior|memory\s+leak|core\s+dumped|exception|nullpointer|"
    r"deadlock\w*|race\s+condition\w*|data\s+race\w*|failing\s+test\w*|bug\w*|fix\s+(?:this|the|it))\b",
    re.IGNORECASE,
)
_CONCURRENCY_SYSTEMS_RE = re.compile(
    r"\b(?:mutex\w*|lock[- ]free|std::atomic|memory_order\w*|pthread\w*|semaphore\w*|"
    r"thread[- ]safe|coroutine\w*|asyncio|goroutine\w*|raft|consensus|idempotenc\w*|"
    r"backpressure|sharding|consistent\s+hashing|distributed(?:\s+lock|\s+system|\s+\w+)?|"
    r"network\s+partitions?|eventual\s+consistency|deadlock\w*|race\s+condition\w*|contention)\b",
    re.IGNORECASE,
)

_MULTI_STEP_RE = re.compile(
    r"\b(?:step[- ]by[- ]step|first\b[\s\S]*?\bthen\b|compare\s+and\s+contrast|"
    r"compare\b|trade[- ]?offs?|pros\s+and\s+cons|justify|derive|prove|analyze|evaluate|"
    r"walk\s+through|break\s+down|identify\b[\s\S]*?\band\s+(?:explain|fix))\b",
    re.IGNORECASE,
)
_NUMBERED_STEPS_RE = re.compile(r"(?m)^\s*(?:\d+[\.\)]|\(\d+\)|[-*]\s+\*\*)\s+\S+")
_ALGO_MATH_RE = re.compile(
    r"\b(?:time\s+complexity|space\s+complexity|big[- ]o|o\([^)]+\)|"
    r"dynamic\s+programming|dijkstra|bellman[- ]ford|recurrence|integral|"
    r"derivative|eigenvalue|matrix\s+multiplication|bayesian|probability|"
    r"np[- ]hard|np[- ]complete|theorem|asymptotic|amortized|memory\s+model\s+invariant)\b|\$\$|\\frac",
    re.IGNORECASE,
)
_ARCHITECTURE_RE = re.compile(
    r"\b(?:system\s+architecture|architecture\w*|system\s+design|design\s+a\b|"
    r"high\s+availability|fault\s+toleran\w+|scalab\w+|rate\s+limiter|"
    r"load\s+balancer|database\s+schema|cache\s+invalidation|failover|"
    r"replication|microservice\w*|event[- ]driven|multi[- ]region)\b",
    re.IGNORECASE,
)

_CONSTRAINT_RE = re.compile(
    r"\b(?:must(?:\s+not)?|should\s+not|cannot|without(?:\s+\w+)?|"
    r"at\s+least|at\s+most|backward\s+compatible|zero\s+(?:downtime|double[- ]billing)|"
    r"strict\w*|invariant\w*|guarantee\w*|ensure\s+that|constrain(?:t\w*|ed)|"
    r"latency\s+(?:under|<)|p99|rps|qps|sla|slo|under\s+(?:\w+\s+)?(?:contention|constraints?))\b",
    re.IGNORECASE,
)
_EDGE_CASE_RE = re.compile(
    r"\b(?:edge\s+case\w*|corner\s+case\w*|failure\s+mode\w*|error\s+handling|"
    r"malformed|retry|rollback|timeout\w*|json\s+schema|strictly\s+valid\s+json|"
    r"partitions?)\b",
    re.IGNORECASE,
)

_SIMPLE_DEFINITION_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are)|define|who\s+(?:is|was)|when\s+(?:was|did)|"
    r"where\s+is|meaning\s+of|stand\s+for)\b",
    re.IGNORECASE,
)
_SIMPLE_FORMATTING_RE = re.compile(
    r"\b(?:format|reformat|convert\s+(?:this|the)\s+(?:list|text)|"
    r"bullet\s+points?|csv|markdown\s+table|proofread|fix\s+grammar|"
    r"translate\s+to)\b",
    re.IGNORECASE,
)
_SUMMARIZATION_RE = re.compile(
    r"\b(?:summarize|summary|tl;?dr|key\s+takeaways|in\s+\d+\s+sentences?)\b",
    re.IGNORECASE,
)
_TECH_EXPLANATION_RE = re.compile(
    r"\b(?:explain\s+(?:how|why)|how\s+does|how\s+do|why\s+does|difference\s+between|"
    r"when\s+to\s+use|under\s+the\s+hood|internals|how\s+\w+\s+works?)\b",
    re.IGNORECASE,
)
_CODE_IMPL_RE = re.compile(
    r"\b(?:write\s+(?:a|an)\b|implement|refactor|optimize|sql\s+query|function|"
    r"class|module|algorithm|script|window\s+function|cte)\b",
    re.IGNORECASE,
)
_COMPLEX_TASK_RE = re.compile(
    r"\b(?:debug\b|design\s+a\b|system\s+architecture|prove\b|derive\b|"
    r"failure\s+modes?|race\s+condition|deadlock)\b",
    re.IGNORECASE,
)


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    text = item.get("text")
                    if isinstance(text, str) and text:
                        parts.append(text)
                elif "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts)
    if content is None:
        return ""
    return str(content)


class ComplexityClassifier:
    """Deterministic, zero-network weighted query complexity classifier.

    Classifies chat message sequences into ``SIMPLE``, ``MODERATE``, or ``COMPLEX``
    with a bounded ``0–100`` score and explainable reason tags, without performing
    model selection or calling external APIs.
    """

    def __init__(self, config: ComplexityConfig | None = None) -> None:
        self.config = config or ComplexityConfig()

    def classify(self, messages: Sequence[Message] | Any) -> ComplexityResult:
        """Classify a sequence of OpenAI/Anthropic-style chat messages."""
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
            return self._empty_result()

        all_chunks: list[str] = []
        system_chunks: list[str] = []
        user_chunks: list[str] = []
        valid_message_count = 0

        for raw_msg in messages:
            if not isinstance(raw_msg, dict):
                continue
            role = str(raw_msg.get("role", "user")).strip().lower()
            text = _extract_message_text(raw_msg.get("content")).strip()
            if not text:
                continue
            valid_message_count += 1
            all_chunks.append(text)
            if role in {"system", "developer"}:
                system_chunks.append(text)
            elif role == "user":
                user_chunks.append(text)

        if not all_chunks:
            return self._empty_result()

        full_text = "\n".join(all_chunks)
        primary_text = user_chunks[-1] if user_chunks else all_chunks[-1]
        system_text = "\n".join(system_chunks)
        estimated_tokens = max(1, math.ceil(len(full_text) / 4))
        system_tokens = math.ceil(len(system_text) / 4) if system_text else 0

        reasons: list[str] = []

        # A. Length and conversation context (capped to avoid classifying long simple prompts as COMPLEX)
        length_score = 0
        if estimated_tokens >= 1000:
            length_score += 14
            reasons.append("long_context_input")
        elif estimated_tokens >= 400:
            length_score += 10
            reasons.append("long_context_input")
        elif estimated_tokens >= 150:
            length_score += 6
            reasons.append("elevated_context_length")
        elif estimated_tokens >= 40:
            length_score += 3

        if valid_message_count >= 6:
            length_score += 5
            reasons.append("multi_turn_conversation")
        elif valid_message_count >= 3:
            length_score += 3
            reasons.append("multi_turn_conversation")

        if system_tokens >= 20:
            length_score += 3
            reasons.append("system_instruction_context")

        length_score = min(length_score, self.config.max_length_context_score)

        # B. Code-related complexity
        code_score = 0
        fenced_blocks = _FENCED_CODE_RE.findall(full_text)
        code_lines = _CODE_LINE_RE.findall(full_text)
        if len(fenced_blocks) >= 2 or len(code_lines) >= 12:
            code_score += 14
            reasons.append("multi_block_code")
        elif fenced_blocks or len(code_lines) >= 3:
            code_score += 10
            reasons.append("code_block_present")

        matched_langs = [name for name, pat in _LANG_PATTERNS.items() if pat.search(full_text)]
        if len(matched_langs) >= 2:
            code_score += 20
            reasons.append("multi_language_syntax")
        elif len(matched_langs) == 1:
            code_score += 16
            reasons.append(f"programming_syntax:{matched_langs[0]}")

        debug_matches = _DEBUG_RE.findall(full_text)
        if debug_matches:
            code_score += 14 if (fenced_blocks or matched_langs) else 10
            reasons.append("code_debugging")

        concurrency_matches = _CONCURRENCY_SYSTEMS_RE.findall(full_text)
        if concurrency_matches:
            code_score += 16
            reasons.append("concurrency_or_distributed_systems")

        code_score = min(code_score, self.config.max_code_score)

        # C. Reasoning, algorithmic, mathematical, and architecture complexity
        reasoning_score = 0
        multi_step_matches = _MULTI_STEP_RE.findall(full_text)
        numbered_steps = _NUMBERED_STEPS_RE.findall(full_text)
        if len(multi_step_matches) >= 2 or len(numbered_steps) >= 3:
            reasoning_score += 18
            reasons.append("multi_step_reasoning")
        elif multi_step_matches or len(numbered_steps) >= 2:
            reasoning_score += 14
            reasons.append("multi_step_reasoning")

        if _ALGO_MATH_RE.search(full_text):
            reasoning_score += 20
            reasons.append("algorithmic_or_math_reasoning")

        if _ARCHITECTURE_RE.search(full_text):
            reasoning_score += 22
            reasons.append("system_architecture_design")

        question_count = primary_text.count("?")
        if question_count >= 2:
            reasoning_score += 8
            reasons.append("multiple_questions")

        reasoning_score = min(reasoning_score, self.config.max_reasoning_score)

        # D. Constraint and edge-case complexity
        constraint_score = 0
        constraint_hits = {m.lower() for m in _CONSTRAINT_RE.findall(full_text)}
        if len(constraint_hits) >= 5:
            constraint_score += 16
            reasons.append("multiple_constraints")
        elif len(constraint_hits) >= 3:
            constraint_score += 12
            reasons.append("multiple_constraints")
        elif len(constraint_hits) >= 1:
            constraint_score += 8
            reasons.append("explicit_constraints")

        if _EDGE_CASE_RE.search(full_text):
            constraint_score += 8
            reasons.append("edge_case_handling")

        constraint_score = min(constraint_score, self.config.max_constraint_score)

        # E. Task characteristics (non-negative weights preserve monotonicity)
        task_score = 0
        if _COMPLEX_TASK_RE.search(full_text):
            task_score += 20
            reasons.append("complex_analysis_or_design")
        if _TECH_EXPLANATION_RE.search(full_text):
            task_score += 18
            reasons.append("technical_explanation")
        if _CODE_IMPL_RE.search(full_text):
            task_score += 18
            reasons.append("code_implementation")

        if task_score == 0:
            if _SIMPLE_FORMATTING_RE.search(primary_text):
                task_score += 6
                reasons.append("basic_formatting")
            elif _SUMMARIZATION_RE.search(primary_text):
                task_score += 6
                reasons.append("summarization")
            elif _SIMPLE_DEFINITION_RE.search(primary_text):
                task_score += 4
                reasons.append("simple_definition")

        task_score = min(task_score, self.config.max_task_score)

        raw_score = length_score + code_score + reasoning_score + constraint_score + task_score
        bounded_score = max(0, min(self.config.complex_threshold, raw_score))
        level = self._level_for_score(bounded_score)

        if not reasons:
            reasons.append("general_short_query")

        # Preserve insertion order while deduplicating reasons
        unique_reasons = list(dict.fromkeys(reasons))

        return ComplexityResult(
            score=bounded_score,
            level=level,
            reasons=unique_reasons,
            classifier_version=self.config.classifier_version,
            estimated_tokens=estimated_tokens,
            feature_scores={
                "length_context": length_score,
                "code_complexity": code_score,
                "reasoning_complexity": reasoning_score,
                "constraint_complexity": constraint_score,
                "task_characteristics": task_score,
            },
        )

    def _level_for_score(self, score: int) -> ComplexityLevel:
        if score <= self.config.simple_threshold:
            return ComplexityLevel.SIMPLE
        if score <= self.config.moderate_threshold:
            return ComplexityLevel.MODERATE
        return ComplexityLevel.COMPLEX

    def _empty_result(self) -> ComplexityResult:
        return ComplexityResult(
            score=0,
            level=ComplexityLevel.SIMPLE,
            reasons=["empty_input"],
            classifier_version=self.config.classifier_version,
            estimated_tokens=0,
            feature_scores={
                "length_context": 0,
                "code_complexity": 0,
                "reasoning_complexity": 0,
                "constraint_complexity": 0,
                "task_characteristics": 0,
            },
        )
