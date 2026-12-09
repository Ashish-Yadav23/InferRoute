from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from llm_cache_router.evaluation.dataset import EvaluationType, load_dataset
from llm_cache_router.routing.complexity import ComplexityLevel


def test_default_dataset_loads_with_balanced_categories_and_sha256() -> None:
    ds = load_dataset("benchmarks/datasets/default.jsonl")
    assert ds.version == "1.0.0"
    assert len(ds.sha256) == 64
    assert 100 <= ds.total_cases <= 150

    categories = Counter(case.category for case in ds.cases)
    assert len(categories) == 12
    assert all(count >= 8 for count in categories.values())

    complexities = Counter(case.expected_complexity for case in ds.cases)
    assert complexities[ComplexityLevel.SIMPLE] >= 25
    assert complexities[ComplexityLevel.MODERATE] >= 25
    assert complexities[ComplexityLevel.COMPLEX] >= 25

    eval_types = {case.evaluation_type for case in ds.cases}
    assert {
        EvaluationType.EXACT_MATCH,
        EvaluationType.JSON_SCHEMA,
        EvaluationType.SQL_RESULT,
        EvaluationType.UNIT_TEST,
        EvaluationType.RUBRIC,
    }.issubset(eval_types)

    # Includes paraphrases, streaming, and safe cache-bypass cases
    assert any(case.paraphrase_group is not None for case in ds.cases)
    assert any(case.stream for case in ds.cases)
    assert any(case.parameters.get("cache_bypass_expected") for case in ds.cases)


def test_dataset_hashing_is_deterministic_and_sensitive_to_edits(tmp_path: Path) -> None:
    first = load_dataset("benchmarks/datasets/default.jsonl")
    second = load_dataset("benchmarks/datasets/default.jsonl")
    assert first.sha256 == second.sha256

    json_copy = tmp_path / "subset.json"
    json_copy.write_text(
        json.dumps(
            {
                "version": "2.0.0",
                "cases": [case.model_dump() for case in first.cases[:3]],
            }
        ),
        encoding="utf-8",
    )
    loaded_json = load_dataset(json_copy)
    assert loaded_json.version == "2.0.0"
    assert loaded_json.total_cases == 3
    assert loaded_json.sha256 != first.sha256


def test_duplicate_case_ids_rejected(tmp_path: Path) -> None:
    bad_file = tmp_path / "dup.jsonl"
    row = {
        "id": "dup_001",
        "category": "simple_factual",
        "messages": [{"role": "user", "content": "What is HTTP?"}],
        "expected_complexity": "simple",
        "evaluation_type": "exact_match",
        "expected_output": "Hypertext Transfer Protocol",
    }
    bad_file.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate benchmark case id"):
        load_dataset(bad_file)
