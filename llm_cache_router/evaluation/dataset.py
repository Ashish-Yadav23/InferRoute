from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from llm_cache_router.models import Message
from llm_cache_router.routing.complexity import ComplexityLevel


class EvaluationType(StrEnum):
    EXACT_MATCH = "exact_match"
    JSON_SCHEMA = "json_schema"
    SQL_RESULT = "sql_result"
    UNIT_TEST = "unit_test"
    RUBRIC = "rubric"


class BenchmarkCase(BaseModel):
    """Single reproducible evaluation test case in an InferRoute benchmark dataset."""

    id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    messages: list[Message] = Field(..., min_length=1)
    expected_complexity: ComplexityLevel
    evaluation_type: EvaluationType
    expected_output: str | None = None
    json_schema: dict[str, Any] | None = None
    sql_fixture: dict[str, Any] | None = None
    unit_test_spec: dict[str, Any] | None = None
    evaluation_rubric: list[str] = Field(default_factory=list)
    rubric_keywords: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    paraphrase_group: str | None = None
    stream: bool = False
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_case_requirements(self) -> BenchmarkCase:
        if self.evaluation_type == EvaluationType.EXACT_MATCH and self.expected_output is None:
            raise ValueError(f"Case {self.id!r} with exact_match requires expected_output")
        if self.evaluation_type == EvaluationType.JSON_SCHEMA and not isinstance(
            self.json_schema, dict
        ):
            raise ValueError(f"Case {self.id!r} with json_schema requires json_schema object")
        if self.evaluation_type == EvaluationType.SQL_RESULT and not isinstance(
            self.sql_fixture, dict
        ):
            raise ValueError(f"Case {self.id!r} with sql_result requires sql_fixture object")
        if self.evaluation_type == EvaluationType.UNIT_TEST and not isinstance(
            self.unit_test_spec, dict
        ):
            raise ValueError(f"Case {self.id!r} with unit_test requires unit_test_spec object")
        if self.evaluation_type == EvaluationType.RUBRIC and not self.evaluation_rubric:
            raise ValueError(f"Case {self.id!r} with rubric requires non-empty evaluation_rubric")
        return self


class BenchmarkDataset(BaseModel):
    """Versioned, integrity-hashed collection of benchmark cases."""

    version: str = Field(..., min_length=1)
    sha256: str = Field(..., min_length=64, max_length=64)
    source_path: str
    cases: list[BenchmarkCase] = Field(..., min_length=1)

    @property
    def total_cases(self) -> int:
        return len(self.cases)


def load_dataset(path: str | Path, *, default_version: str = "1.0.0") -> BenchmarkDataset:
    """Load and validate a JSONL or JSON benchmark dataset and compute its SHA-256 hash."""
    dataset_path = Path(path)
    raw_bytes = dataset_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")

    version = default_version
    raw_cases: list[dict[str, Any]] = []

    if dataset_path.suffix.lower() == ".json":
        payload = json.loads(text)
        if isinstance(payload, dict):
            version = str(payload.get("version") or default_version)
            raw_list = payload.get("cases")
            if not isinstance(raw_list, list):
                raise ValueError("JSON dataset object must contain a 'cases' list")
            raw_cases = raw_list
        elif isinstance(payload, list):
            raw_cases = payload
        else:
            raise ValueError("JSON dataset root must be an object or array")
    else:
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Dataset line {line_no} must be a JSON object")
            if "_meta" in item and len(item) == 1 and isinstance(item["_meta"], dict):
                version = str(item["_meta"].get("version") or version)
                continue
            raw_cases.append(item)

    if not raw_cases:
        raise ValueError(f"Dataset {dataset_path} contains no test cases")

    cases: list[BenchmarkCase] = []
    seen_ids: set[str] = set()
    for raw_item in raw_cases:
        case = BenchmarkCase(**raw_item)
        if case.id in seen_ids:
            raise ValueError(f"Duplicate benchmark case id detected: {case.id!r}")
        seen_ids.add(case.id)
        cases.append(case)

    return BenchmarkDataset(
        version=version,
        sha256=digest,
        source_path=str(dataset_path),
        cases=cases,
    )
