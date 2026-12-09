from __future__ import annotations

import ast
import json
import random
import re
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from llm_cache_router.evaluation.dataset import BenchmarkCase, EvaluationType
from llm_cache_router.evaluation.models import JudgeConfig

_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n([\s\S]*?)```", re.MULTILINE)
_UNSAFE_SQL_RE = re.compile(
    r"\b(?:drop|delete|insert|update|alter|attach|detach|pragma|create|replace|vacuum|reindex)\b",
    re.IGNORECASE,
)
_UNSAFE_BUILTINS = {
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
}
_SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


@dataclass(frozen=True, slots=True)
class QualityEvaluationOutcome:
    score: float
    passed: bool
    method: str
    details: dict[str, Any]
    judge_score: float | None = None
    judge_cost_usd: float = 0.0


JudgeCallable = Callable[
    [BenchmarkCase, str, str | None, JudgeConfig], Awaitable[tuple[float, float]]
]


def _strip_code_fence(text: str) -> str:
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _normalize_text(text: str) -> str:
    collapsed = " ".join(text.strip().split())
    return collapsed.rstrip(".!").lower()


def _evaluate_exact_match(case: BenchmarkCase, response_text: str) -> QualityEvaluationOutcome:
    expected = case.expected_output or ""
    exact = _normalize_text(response_text) == _normalize_text(expected)
    return QualityEvaluationOutcome(
        score=1.0 if exact else 0.0,
        passed=exact,
        method="exact_match",
        details={"expected_normalized": _normalize_text(expected), "matched": exact},
    )


def _check_json_type(value: Any, expected_type: str | None) -> bool:
    if expected_type is None:
        return True
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def _evaluate_json_schema(case: BenchmarkCase, response_text: str) -> QualityEvaluationOutcome:
    raw = _strip_code_fence(response_text)
    try:
        parsed = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return QualityEvaluationOutcome(
            score=0.0,
            passed=False,
            method="json_schema",
            details={"valid_json": False, "error": str(exc)},
        )

    schema = case.json_schema or {}
    root_type = schema.get("type")
    if not _check_json_type(parsed, root_type):
        return QualityEvaluationOutcome(
            score=0.25,
            passed=False,
            method="json_schema",
            details={"valid_json": True, "root_type_mismatch": root_type},
        )

    if not isinstance(parsed, dict):
        return QualityEvaluationOutcome(
            score=1.0,
            passed=True,
            method="json_schema",
            details={"valid_json": True},
        )

    required = [str(k) for k in schema.get("required", [])]
    raw_props = schema.get("properties")
    props: dict[str, Any] = raw_props if isinstance(raw_props, dict) else {}
    total_checks = max(1, len(required) + len(props))
    passed_checks = 0
    missing_keys: list[str] = []
    type_errors: list[str] = []

    for req_key in required:
        if req_key in parsed:
            passed_checks += 1
        else:
            missing_keys.append(req_key)

    for prop_name, prop_schema in props.items():
        if prop_name in parsed and isinstance(prop_schema, dict):
            if _check_json_type(parsed[prop_name], prop_schema.get("type")):
                passed_checks += 1
            else:
                type_errors.append(prop_name)

    all_ok = not missing_keys and not type_errors
    score = round(passed_checks / total_checks, 4) if total_checks else 1.0
    return QualityEvaluationOutcome(
        score=1.0 if all_ok else score,
        passed=all_ok,
        method="json_schema",
        details={
            "valid_json": True,
            "missing_keys": missing_keys,
            "type_errors": type_errors,
        },
    )


def _is_safe_select_sql(sql: str) -> tuple[bool, str | None]:
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        return False, "empty_sql"
    # Disallow multi-statement injection via embedded semicolons
    if ";" in stripped:
        return False, "multiple_statements_disallowed"
    upper = stripped.upper()
    if not (upper.startswith("SELECT ") or upper.startswith("WITH ")):
        return False, "only_select_or_with_allowed"
    if _UNSAFE_SQL_RE.search(stripped):
        return False, "unsafe_sql_keyword_detected"
    return True, None


def _evaluate_sql_result(case: BenchmarkCase, response_text: str) -> QualityEvaluationOutcome:
    fixture = case.sql_fixture or {}
    candidate_sql = _strip_code_fence(response_text)
    safe, reason = _is_safe_select_sql(candidate_sql)
    if not safe:
        return QualityEvaluationOutcome(
            score=0.0,
            passed=False,
            method="sql_result",
            details={"safe": False, "reason": reason},
        )

    schema_sql = str(fixture.get("schema_sql", ""))
    seed_sql = str(fixture.get("seed_sql", ""))
    ref_sql = str(fixture.get("reference_query", ""))
    ref_safe, ref_reason = _is_safe_select_sql(ref_sql)
    if not ref_safe:
        return QualityEvaluationOutcome(
            score=0.0,
            passed=False,
            method="sql_result",
            details={"safe": False, "reason": f"invalid_reference_sql:{ref_reason}"},
        )

    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(schema_sql + "\n" + seed_sql)
            expected_rows = conn.execute(ref_sql).fetchall()
            actual_rows = conn.execute(candidate_sql.rstrip(";")).fetchall()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return QualityEvaluationOutcome(
            score=0.0,
            passed=False,
            method="sql_result",
            details={"sqlite_error": type(exc).__name__, "message": str(exc)},
        )

    ordered = "ORDER BY" in ref_sql.upper()
    matched = (
        actual_rows == expected_rows
        if ordered
        else sorted(map(str, actual_rows)) == sorted(map(str, expected_rows))
    )
    return QualityEvaluationOutcome(
        score=1.0 if matched else 0.0,
        passed=matched,
        method="sql_result",
        details={
            "matched": matched,
            "expected_row_count": len(expected_rows),
            "actual_row_count": len(actual_rows),
        },
    )


def _validate_safe_python_ast(code: str) -> tuple[bool, str | None]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.AsyncWith, ast.With)
        ):
            return False, f"disallowed_syntax:{type(node).__name__}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "dunder_attribute_disallowed"
        if isinstance(node, ast.Name) and node.id in _UNSAFE_BUILTINS:
            return False, f"unsafe_builtin:{node.id}"
    return True, None


def _evaluate_unit_test(case: BenchmarkCase, response_text: str) -> QualityEvaluationOutcome:
    spec = case.unit_test_spec or {}
    fn_name = str(spec.get("function_name", ""))
    test_cases = spec.get("test_cases") or []
    code = _strip_code_fence(response_text)

    safe, reason = _validate_safe_python_ast(code)
    if not safe:
        return QualityEvaluationOutcome(
            score=0.0,
            passed=False,
            method="unit_test",
            details={"safe": False, "reason": reason},
        )

    namespace: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS}
    try:
        compiled = compile(code, "<benchmark-candidate>", "exec")
        exec(compiled, namespace, namespace)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return QualityEvaluationOutcome(
            score=0.0,
            passed=False,
            method="unit_test",
            details={"execution_error": type(exc).__name__},
        )

    fn = namespace.get(fn_name)
    if not callable(fn):
        return QualityEvaluationOutcome(
            score=0.0,
            passed=False,
            method="unit_test",
            details={"missing_function": fn_name},
        )

    passed_count = 0
    for tc in test_cases:
        args = tc.get("args", [])
        expected = tc.get("expected")
        try:
            actual = fn(*args)
            if actual == expected:
                passed_count += 1
        except Exception:  # noqa: BLE001
            continue

    total = max(1, len(test_cases))
    score = round(passed_count / total, 4)
    return QualityEvaluationOutcome(
        score=score,
        passed=(passed_count == len(test_cases) and len(test_cases) > 0),
        method="unit_test",
        details={"passed_tests": passed_count, "total_tests": len(test_cases)},
    )


def _evaluate_rubric_deterministic(
    case: BenchmarkCase, response_text: str
) -> QualityEvaluationOutcome:
    stripped = response_text.strip()
    if len(stripped) < 20:
        return QualityEvaluationOutcome(
            score=0.0,
            passed=False,
            method="rubric",
            details={"reason": "response_too_short", "rubric_items": len(case.evaluation_rubric)},
        )

    lowered = stripped.lower()
    keywords = [kw.lower() for kw in case.rubric_keywords if kw.strip()]
    if keywords:
        matched_kws = [kw for kw in keywords if kw in lowered]
        kw_ratio = len(matched_kws) / len(keywords)
        # Substance bonus up to 0.25 + keyword rubric coverage up to 0.75
        substance = 0.25 if len(stripped) >= 60 else 0.10
        score = round(min(1.0, substance + 0.75 * kw_ratio), 4)
    else:
        matched_kws = []
        score = 0.85 if len(stripped) >= 80 else 0.65

    passed = score >= 0.70
    return QualityEvaluationOutcome(
        score=score,
        passed=passed,
        method="rubric",
        details={
            "matched_keywords": matched_kws,
            "total_keywords": len(keywords),
            "rubric_criteria": list(case.evaluation_rubric),
        },
    )


async def evaluate_response_quality(
    case: BenchmarkCase,
    response_text: str,
    *,
    judge_config: JudgeConfig | None = None,
    judge_fn: JudgeCallable | None = None,
    seed: int = 42,
) -> QualityEvaluationOutcome:
    """Evaluate response quality independently from query complexity classification."""
    if case.evaluation_type == EvaluationType.EXACT_MATCH:
        outcome = _evaluate_exact_match(case, response_text)
    elif case.evaluation_type == EvaluationType.JSON_SCHEMA:
        outcome = _evaluate_json_schema(case, response_text)
    elif case.evaluation_type == EvaluationType.SQL_RESULT:
        outcome = _evaluate_sql_result(case, response_text)
    elif case.evaluation_type == EvaluationType.UNIT_TEST:
        outcome = _evaluate_unit_test(case, response_text)
    else:
        outcome = _evaluate_rubric_deterministic(case, response_text)

    if (
        judge_config is not None
        and judge_config.enabled
        and judge_fn is not None
        and case.evaluation_type == EvaluationType.RUBRIC
    ):
        reference = case.expected_output
        if judge_config.randomize_order and reference is not None:
            rng = random.Random(f"{seed}:{case.id}")
            swap = rng.random() < 0.5
        else:
            swap = False
        first_arg = reference if (swap and reference is not None) else response_text
        second_arg = response_text if (swap and reference is not None) else reference
        try:
            j_score, j_cost = await judge_fn(case, first_arg, second_arg, judge_config)
            bounded_judge = max(0.0, min(1.0, float(j_score)))
            return QualityEvaluationOutcome(
                score=outcome.score,
                passed=outcome.passed,
                method=f"{outcome.method}+judge",
                details={**outcome.details, "judge_blinding_swapped": swap},
                judge_score=bounded_judge,
                judge_cost_usd=max(0.0, float(j_cost)),
            )
        except Exception as exc:  # noqa: BLE001
            # Judge failures must never invalidate or abort deterministic benchmark results.
            return QualityEvaluationOutcome(
                score=outcome.score,
                passed=outcome.passed,
                method=outcome.method,
                details={**outcome.details, "judge_error": type(exc).__name__},
                judge_score=None,
                judge_cost_usd=0.0,
            )

    return outcome
