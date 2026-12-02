"""Deterministic retrieval, citation, numeric, abstention, and version-confusion metrics."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from regrag.retrieve import RetrievalHit

DEFAULT_QUESTIONS_PATH = Path(__file__).with_name("questions.jsonl")

ABLATION_CONFIGS: tuple[str, ...] = (
    "bm25_fixed",
    "bm25_clause",
    "dense_clause",
    "hybrid_rrf",
    "hybrid_rerank",
    "extractive",
)

_VALID_SPLITS = frozenset({"dev", "test"})
_VALID_CATEGORIES = frozenset(
    {"numeric", "definitional", "procedural_cross_ref", "unanswerable", "version_sensitive"}
)
_REQUIRED_QUESTION_FIELDS = (
    "question_id",
    "split",
    "category",
    "question",
    "year",
    "doc_type",
    "answerable",
    "gold_chunk_ids",
    "gold_clause_ids",
    "gold_doc_ids",
    "gold_page_ranges",
    "expected_number",
    "expected_unit",
    "tolerance",
    "notes",
)

_CHUNK_BRACKET_RE = re.compile(r"\[[^\[\]\n]+::[^\[\]\n]+\]")
_DOC_YEAR_RE = re.compile(r"(20\d{2})")
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9.])"
    r"(?:"
    r"\((?P<pnum>[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\)"
    r"|(?P<num>(?:(?<=^)|(?<=[\s|(,:=]))[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r")"
    r"(?![.\d])"
    r"(?:\s*(?P<unit>°\s*[CFcf]|wt\.?%|%|oC|[A-Za-z]+(?:[./][A-Za-z0-9]+)*))?",
)

_UNIT_ALIASES: dict[str, str] = {
    "kg": "kg",
    "kgs": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "mm": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "cm": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "m": "m",
    "metre": "m",
    "metres": "m",
    "meter": "m",
    "meters": "m",
    "km": "km",
    "kilometre": "km",
    "kilometres": "km",
    "kilometer": "km",
    "kilometers": "km",
    "mm2": "mm2",
    "mm²": "mm2",
    "cm2": "cm2",
    "cm²": "cm2",
    "m2": "m2",
    "m²": "m2",
    "cc": "cc",
    "cm3": "cc",
    "cm³": "cc",
    "l": "l",
    "litre": "l",
    "litres": "l",
    "liter": "l",
    "liters": "l",
    "ml": "ml",
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "ms": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "min": "min",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "kph": "km/h",
    "km/h": "km/h",
    "kmh": "km/h",
    "m/s": "m/s",
    "mph": "mph",
    "kg/h": "kg/h",
    "kg/hr": "kg/h",
    "mg/kg": "mg/kg",
    "mg/l": "mg/l",
    "ppm": "ppm",
    "w": "w",
    "watt": "w",
    "watts": "w",
    "kw": "kw",
    "kilowatt": "kw",
    "kilowatts": "kw",
    "mw": "mw",
    "megawatt": "mw",
    "megawatts": "mw",
    "j": "j",
    "joule": "j",
    "joules": "j",
    "kj": "kj",
    "kilojoule": "kj",
    "kilojoules": "kj",
    "mj": "mj",
    "megajoule": "mj",
    "megajoules": "mj",
    "n": "n",
    "newton": "n",
    "newtons": "n",
    "kn": "kn",
    "kilonewton": "kn",
    "kilonewtons": "kn",
    "nm": "nm",
    "pa": "pa",
    "pascal": "pa",
    "pascals": "pa",
    "kpa": "kpa",
    "kilopascal": "kpa",
    "kilopascals": "kpa",
    "mpa": "mpa",
    "bar": "bar",
    "barg": "bar",
    "deg": "deg",
    "degs": "deg",
    "degree": "deg",
    "degrees": "deg",
    "°": "deg",
    "degc": "degc",
    "°c": "degc",
    "oc": "degc",
    "celsius": "degc",
    "degf": "degf",
    "°f": "degf",
    "fahrenheit": "degf",
    "%": "%",
    "percent": "%",
    "pct": "%",
    "wt%": "wt%",
    "wt.%": "wt%",
    "cst": "cst",
    "mpa.s": "mpa.s",
    "mpas": "mpa.s",
    "octane": "octane",
    "ron": "octane",
    "hz": "hz",
    "khz": "khz",
    "mhz": "mhz",
    "rpm": "rpm",
    "v": "v",
    "kv": "kv",
    "a": "a",
    "point": "points",
    "points": "points",
    "pt": "points",
    "pts": "points",
    "engine": "engines",
    "engines": "engines",
    "version": "versions",
    "versions": "versions",
    "gear": "gears",
    "gears": "gears",
    "competition": "competitions",
    "competitions": "competitions",
    "set": "sets",
    "sets": "sets",
    "gearbox": "gearboxes",
    "gearboxes": "gearboxes",
    "lap": "laps",
    "laps": "laps",
    "day": "days",
    "days": "days",
}
_KNOWN_CANONICAL_UNITS = frozenset(_UNIT_ALIASES.values())


@dataclass(frozen=True)
class QuestionRecord:
    """Validated benchmark evaluation question and gold provenance."""

    question_id: str
    split: str
    category: str
    question: str
    year: int | None
    doc_type: str | None
    answerable: bool
    gold_chunk_ids: tuple[str, ...]
    gold_clause_ids: tuple[str, ...]
    gold_doc_ids: tuple[str, ...]
    gold_page_ranges: tuple[tuple[int, int], ...]
    expected_number: float | None
    expected_unit: str | None
    tolerance: float | None
    notes: str


@dataclass(frozen=True)
class QuestionPrediction:
    """Compact retrieval and citation prediction record for a single (question, config)."""

    question_id: str
    config: str
    abstained: bool
    abstention_reason: str | None
    retrieved_chunk_ids: tuple[str, ...]
    retrieved_clause_ids: tuple[str, ...]
    retrieved_doc_ids: tuple[str, ...]
    retrieved_years: tuple[int, ...]
    retrieved_section_kinds: tuple[str, ...]
    retrieved_page_ranges: tuple[tuple[int, int], ...]
    retrieved_fixed_matched_gold_ids: tuple[str, ...]
    cited_chunk_ids: tuple[str, ...]
    cited_clause_ids: tuple[str, ...]
    cited_doc_ids: tuple[str, ...]
    cited_years: tuple[int, ...]
    cited_section_kinds: tuple[str, ...]
    extracted_numbers: tuple[tuple[float, str | None], ...]
    answer_text: str | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0


@dataclass(frozen=True)
class ConfigMetrics:
    """Aggregated deterministic evaluation metrics for one configuration."""

    config: str
    question_count: int
    answerable_count: int
    unanswerable_count: int
    numeric_count: int
    version_target_count: int
    recall_at_5: float
    ndcg_at_10: float
    citation_precision: float
    citation_recall: float
    numeric_exact_match: float
    abstention_precision: float
    abstention_recall: float
    version_confusion_rate: float
    mean_latency_ms: float
    cost_per_1k_queries_usd: float


@dataclass(frozen=True)
class GateThresholds:
    """Pre-registered held-out gate acceptance thresholds (ADR-011)."""

    min_ndcg_gain: float = 0.08
    min_citation_recall_gain: float = 0.08
    max_version_confusion_rate: float = 0.0
    min_abstention_precision: float = 0.75
    min_abstention_recall: float = 0.80
    min_citation_precision: float = 0.50
    min_numeric_exact_match: float = 0.50


DEFAULT_GATE_THRESHOLDS = GateThresholds()


@dataclass(frozen=True)
class GateCheck:
    """Outcome of a single pre-registered gate check."""

    name: str
    passed: bool
    actual: float
    threshold: float
    detail: str


@dataclass(frozen=True)
class GateVerdict:
    """Aggregate pass/fail gate verdict comparing candidate vs baseline."""

    passed: bool
    candidate_config: str
    baseline_config: str
    split: str
    checks: tuple[GateCheck, ...]
    summary: str


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and math.isfinite(float(value))
    )


def _parse_question_row(raw: Any, line_num: int) -> QuestionRecord:
    ctx = f"line {line_num}"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{ctx}: expected JSON object")
    missing = [field for field in _REQUIRED_QUESTION_FIELDS if field not in raw]
    if missing:
        raise ValueError(f"{ctx}: missing required field(s): {', '.join(missing)}")

    qid = raw["question_id"]
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError(f"{ctx}: question_id must be a non-empty string")
    split = raw["split"]
    if not isinstance(split, str) or split not in _VALID_SPLITS:
        raise ValueError(f"{ctx}: invalid split {split!r}")
    category = raw["category"]
    if not isinstance(category, str) or category not in _VALID_CATEGORIES:
        raise ValueError(f"{ctx}: invalid category {category!r}")
    question = raw["question"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{ctx}: question must be a non-empty string")

    year = raw["year"]
    if year is not None and not _is_strict_int(year):
        raise ValueError(f"{ctx}: year must be int or null")
    doc_type = raw["doc_type"]
    if doc_type is not None and (not isinstance(doc_type, str) or not doc_type.strip()):
        raise ValueError(f"{ctx}: doc_type must be non-empty string or null")
    answerable = raw["answerable"]
    if not isinstance(answerable, bool):
        raise ValueError(f"{ctx}: answerable must be boolean")

    gold_chunk_ids = tuple(str(x) for x in _require_str_list(raw["gold_chunk_ids"], ctx))
    gold_clause_ids = tuple(str(x) for x in _require_str_list(raw["gold_clause_ids"], ctx))
    gold_doc_ids = tuple(str(x) for x in _require_str_list(raw["gold_doc_ids"], ctx))

    raw_ranges = raw["gold_page_ranges"]
    if not isinstance(raw_ranges, list):
        raise ValueError(f"{ctx}: gold_page_ranges must be a list")
    parsed_ranges: list[tuple[int, int]] = []
    for item in raw_ranges:
        if (
            not isinstance(item, list | tuple)
            or len(item) != 2
            or not _is_strict_int(item[0])
            or not _is_strict_int(item[1])
            or item[0] < 1
            or item[0] > item[1]
        ):
            raise ValueError(f"{ctx}: invalid page range {item!r}")
        parsed_ranges.append((int(item[0]), int(item[1])))
    gold_page_ranges = tuple(parsed_ranges)

    if answerable:
        if not gold_chunk_ids:
            raise ValueError(f"{ctx}: answerable question must have >= 1 gold_chunk_id")
        if not (
            len(gold_chunk_ids)
            == len(gold_clause_ids)
            == len(gold_doc_ids)
            == len(gold_page_ranges)
        ):
            raise ValueError(f"{ctx}: gold_* lists must have identical length")
    elif gold_chunk_ids or gold_clause_ids or gold_doc_ids or gold_page_ranges:
        raise ValueError(f"{ctx}: unanswerable question must have empty gold_* lists")

    expected_number_raw = raw["expected_number"]
    expected_number: float | None
    if expected_number_raw is None:
        expected_number = None
    elif _is_finite_number(expected_number_raw):
        expected_number = float(expected_number_raw)
    else:
        raise ValueError(f"{ctx}: expected_number must be finite number or null")

    expected_unit_raw = raw["expected_unit"]
    if expected_unit_raw is not None and not isinstance(expected_unit_raw, str):
        raise ValueError(f"{ctx}: expected_unit must be string or null")

    tolerance_raw = raw["tolerance"]
    tolerance: float | None
    if tolerance_raw is None:
        tolerance = None
    elif _is_finite_number(tolerance_raw) and float(tolerance_raw) >= 0.0:
        tolerance = float(tolerance_raw)
    else:
        raise ValueError(f"{ctx}: tolerance must be non-negative finite number or null")

    if expected_number is not None and tolerance is None:
        raise ValueError(f"{ctx}: tolerance is required when expected_number is set")
    if not answerable and expected_number is not None:
        raise ValueError(f"{ctx}: unanswerable question cannot have expected_number")

    notes = raw["notes"]
    if not isinstance(notes, str):
        raise ValueError(f"{ctx}: notes must be a string")

    return QuestionRecord(
        question_id=qid.strip(),
        split=split,
        category=category,
        question=question.strip(),
        year=year,
        doc_type=doc_type.strip() if doc_type is not None else None,
        answerable=answerable,
        gold_chunk_ids=gold_chunk_ids,
        gold_clause_ids=gold_clause_ids,
        gold_doc_ids=gold_doc_ids,
        gold_page_ranges=gold_page_ranges,
        expected_number=expected_number,
        expected_unit=expected_unit_raw,
        tolerance=tolerance,
        notes=notes,
    )


def _require_str_list(value: Any, ctx: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value):
        raise ValueError(f"{ctx}: expected list of non-empty strings")
    return value


def load_questions(
    path: Path | str = DEFAULT_QUESTIONS_PATH,
    *,
    split: str | None = None,
) -> tuple[QuestionRecord, ...]:
    """Load and validate evaluation questions from a JSONL file."""
    if split is not None and split not in _VALID_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; expected one of {sorted(_VALID_SPLITS)}")

    file_path = Path(path)
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Could not read questions file ({file_path}): {exc}") from exc

    records: list[QuestionRecord] = []
    seen_ids: set[str] = set()
    for line_num, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_num} of {file_path}: {exc}") from exc
        rec = _parse_question_row(payload, line_num)
        if rec.question_id in seen_ids:
            raise ValueError(f"Duplicate question_id {rec.question_id!r} in {file_path}")
        seen_ids.add(rec.question_id)
        records.append(rec)

    if not records:
        raise ValueError(f"Questions file {file_path} contains no records")

    if split is not None:
        return tuple(rec for rec in records if rec.split == split)
    return tuple(records)


def normalize_unit(unit: str | None) -> str | None:
    """Normalize a physical or regulatory unit string to its canonical form."""
    if unit is None:
        return None
    cleaned = re.sub(r"\s+", "", unit.strip()).lower()
    if not cleaned:
        return None
    if cleaned in _UNIT_ALIASES:
        return _UNIT_ALIASES[cleaned]
    stripped = cleaned.rstrip(".,;:)")
    if not stripped:
        return None
    return _UNIT_ALIASES.get(stripped, stripped)


def extract_numeric_candidates(text: str) -> tuple[tuple[float, str | None], ...]:
    """Extract numeric values and optional normalized adjacent units from answer text."""
    if not isinstance(text, str) or not text.strip():
        return ()

    cleaned = _CHUNK_BRACKET_RE.sub(" ", text)
    candidates: list[tuple[float, str | None]] = []
    for match in _NUMERIC_TOKEN_RE.finditer(cleaned):
        raw_num = match.group("pnum") or match.group("num")
        if raw_num is None:
            continue
        try:
            value = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue

        raw_unit = match.group("unit")
        norm_unit: str | None = None
        if raw_unit is not None:
            candidate_unit = normalize_unit(raw_unit)
            if candidate_unit in _KNOWN_CANONICAL_UNITS:
                norm_unit = candidate_unit
        candidates.append((value, norm_unit))

    return tuple(candidates)


def _gold_year(doc_id: str, fallback: int | None) -> int | None:
    match = _DOC_YEAR_RE.search(doc_id)
    if match is not None:
        return int(match.group(1))
    return fallback


def _gold_section_kind(chunk_id: str) -> str:
    parts = chunk_id.split("::")
    return parts[1] if len(parts) >= 2 and parts[1] else "normative"


def fixed_hit_matches_gold(hit: RetrievalHit, question: QuestionRecord) -> bool:
    """Fair-match a fixed-window hit against gold provenance using page overlap and clause token."""
    if not question.answerable or not question.gold_chunk_ids:
        return False
    for g_cid, g_clid, g_did, (g_ps, g_pe) in zip(
        question.gold_chunk_ids,
        question.gold_clause_ids,
        question.gold_doc_ids,
        question.gold_page_ranges,
        strict=True,
    ):
        g_year = _gold_year(g_did, question.year)
        g_sk = _gold_section_kind(g_cid)
        if hit.doc_id != g_did:
            continue
        if g_year is not None and hit.year != g_year:
            continue
        if hit.section_kind != g_sk:
            continue
        if hit.page_start > g_pe or hit.page_end < g_ps:
            continue
        token_re = re.compile(rf"(?<![A-Za-z0-9.]){re.escape(g_clid)}(?![A-Za-z0-9.(])")
        if token_re.search(hit.text):
            return True
    return False


def _matched_gold_indices_for_clause_item(
    question: QuestionRecord,
    *,
    chunk_id: str,
    doc_id: str,
    year: int,
    clause_id: str,
    section_kind: str,
) -> list[int]:
    matched: list[int] = []
    for idx, (g_cid, g_clid, g_did) in enumerate(
        zip(
            question.gold_chunk_ids,
            question.gold_clause_ids,
            question.gold_doc_ids,
            strict=True,
        )
    ):
        g_year = _gold_year(g_did, question.year)
        if chunk_id == g_cid or (
            section_kind != "amendment_preview"
            and doc_id == g_did
            and (g_year is None or year == g_year)
            and clause_id == g_clid
        ):
            matched.append(idx)
    return matched


def _dcg_at_k(rels: Sequence[float]) -> float:
    return sum(rel / math.log2(rank + 1) for rank, rel in enumerate(rels, start=1))


def _idcg_at_k(num_gold: int, k: int = 10) -> float:
    return sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, num_gold) + 1))


def score_question_retrieval(
    question: QuestionRecord,
    prediction: QuestionPrediction,
) -> tuple[float, float]:
    """Compute (recall@5, nDCG@10) for a single answerable question."""
    if not question.answerable or not question.gold_chunk_ids:
        return (0.0, 0.0)
    if prediction.abstained or not prediction.retrieved_chunk_ids:
        return (0.0, 0.0)

    num_gold = len(question.gold_chunk_ids)
    idcg = _idcg_at_k(num_gold, k=10)

    if prediction.config == "bm25_fixed":
        matched_set = set(prediction.retrieved_fixed_matched_gold_ids)
        hits_at_5 = sum(1 for cid in prediction.retrieved_chunk_ids[:5] if cid in matched_set)
        recall_at_5 = min(1.0, hits_at_5 / num_gold)
        rels = [1.0 if cid in matched_set else 0.0 for cid in prediction.retrieved_chunk_ids[:10]]
        ndcg_at_10 = min(1.0, _dcg_at_k(rels) / idcg) if idcg > 0.0 else 0.0
        return (recall_at_5, ndcg_at_10)

    matched_at_5: set[int] = set()
    for idx in range(min(5, len(prediction.retrieved_chunk_ids))):
        matched_at_5.update(
            _matched_gold_indices_for_clause_item(
                question,
                chunk_id=prediction.retrieved_chunk_ids[idx],
                doc_id=prediction.retrieved_doc_ids[idx],
                year=prediction.retrieved_years[idx],
                clause_id=prediction.retrieved_clause_ids[idx],
                section_kind=prediction.retrieved_section_kinds[idx],
            )
        )
    recall_at_5 = len(matched_at_5) / num_gold

    seen_gold: set[int] = set()
    rels = []
    for idx in range(min(10, len(prediction.retrieved_chunk_ids))):
        new_matches = [
            g_idx
            for g_idx in _matched_gold_indices_for_clause_item(
                question,
                chunk_id=prediction.retrieved_chunk_ids[idx],
                doc_id=prediction.retrieved_doc_ids[idx],
                year=prediction.retrieved_years[idx],
                clause_id=prediction.retrieved_clause_ids[idx],
                section_kind=prediction.retrieved_section_kinds[idx],
            )
            if g_idx not in seen_gold
        ]
        if new_matches:
            seen_gold.update(new_matches)
            rels.append(1.0)
        else:
            rels.append(0.0)
    ndcg_at_10 = min(1.0, _dcg_at_k(rels) / idcg) if idcg > 0.0 else 0.0
    return (recall_at_5, ndcg_at_10)


def score_question_citations(
    question: QuestionRecord,
    prediction: QuestionPrediction,
) -> tuple[float, float]:
    """Compute (citation_precision, citation_recall) for a single answerable question."""
    if not question.answerable or not question.gold_chunk_ids:
        return (0.0, 0.0)
    if prediction.abstained or not prediction.cited_chunk_ids:
        return (0.0, 0.0)

    num_gold = len(question.gold_chunk_ids)
    num_cited = len(prediction.cited_chunk_ids)

    if prediction.config == "bm25_fixed":
        matched_set = set(prediction.retrieved_fixed_matched_gold_ids)
        matched_cited = sum(1 for cid in prediction.cited_chunk_ids if cid in matched_set)
        return (matched_cited / num_cited, min(1.0, matched_cited / num_gold))

    matched_cited = 0
    covered_gold: set[int] = set()
    for idx in range(num_cited):
        matches = _matched_gold_indices_for_clause_item(
            question,
            chunk_id=prediction.cited_chunk_ids[idx],
            doc_id=prediction.cited_doc_ids[idx],
            year=prediction.cited_years[idx],
            clause_id=prediction.cited_clause_ids[idx],
            section_kind=prediction.cited_section_kinds[idx],
        )
        if matches:
            matched_cited += 1
            covered_gold.update(matches)
    return (matched_cited / num_cited, len(covered_gold) / num_gold)


def score_question_numeric(
    question: QuestionRecord,
    prediction: QuestionPrediction,
) -> bool:
    """Return True iff >=1 cited gold clause exists and a number matches within tolerance/unit."""
    if not question.answerable or question.expected_number is None:
        return False
    if prediction.abstained or not prediction.cited_chunk_ids:
        return False

    _, citation_recall = score_question_citations(question, prediction)
    if citation_recall <= 0.0:
        return False

    expected = float(question.expected_number)
    tol = float(question.tolerance) if question.tolerance is not None else 0.0
    expected_unit = normalize_unit(question.expected_unit)

    for raw_val, raw_unit in prediction.extracted_numbers:
        if abs(float(raw_val) - expected) > tol + 1e-12:
            continue
        norm_unit = normalize_unit(raw_unit)
        if norm_unit is None or expected_unit is None or norm_unit == expected_unit:
            return True
    return False


def _has_version_confusion(question: QuestionRecord, prediction: QuestionPrediction) -> bool:
    if not question.answerable or question.year is None:
        return False
    return (
        any(y != question.year for y in prediction.retrieved_years)
        or any(y != question.year for y in prediction.cited_years)
        or any(sk == "amendment_preview" for sk in prediction.retrieved_section_kinds)
        or any(sk == "amendment_preview" for sk in prediction.cited_section_kinds)
    )


def compute_config_metrics(
    questions: Sequence[QuestionRecord],
    predictions: Sequence[QuestionPrediction],
    *,
    config: str,
) -> ConfigMetrics:
    """Aggregate all evaluation metrics for one configuration across a question split."""
    if not questions:
        raise ValueError("questions must not be empty")

    pred_by_id: dict[str, QuestionPrediction] = {}
    for pred in predictions:
        if pred.config != config:
            raise ValueError(f"Expected prediction config {config!r}, got {pred.config!r}")
        if pred.question_id in pred_by_id:
            raise ValueError(f"Duplicate prediction for question_id {pred.question_id!r}")
        pred_by_id[pred.question_id] = pred

    missing = [q.question_id for q in questions if q.question_id not in pred_by_id]
    if missing:
        raise ValueError(f"Missing predictions for config {config!r}: {missing[:5]}")

    answerable_qs = [q for q in questions if q.answerable]
    unanswerable_qs = [q for q in questions if not q.answerable]
    numeric_qs = [q for q in questions if q.expected_number is not None]
    version_qs = [q for q in questions if q.answerable and q.year is not None]

    r5_sum = 0.0
    ndcg_sum = 0.0
    cit_p_sum = 0.0
    cit_r_sum = 0.0
    for q in answerable_qs:
        pred = pred_by_id[q.question_id]
        r5, ndcg = score_question_retrieval(q, pred)
        cp, cr = score_question_citations(q, pred)
        r5_sum += r5
        ndcg_sum += ndcg
        cit_p_sum += cp
        cit_r_sum += cr

    ans_n = len(answerable_qs)
    num_hits = sum(1 for q in numeric_qs if score_question_numeric(q, pred_by_id[q.question_id]))

    tp = sum(1 for q in unanswerable_qs if pred_by_id[q.question_id].abstained)
    fp = sum(1 for q in answerable_qs if pred_by_id[q.question_id].abstained)
    fn = sum(1 for q in unanswerable_qs if not pred_by_id[q.question_id].abstained)
    abstention_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    abstention_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    confused = sum(1 for q in version_qs if _has_version_confusion(q, pred_by_id[q.question_id]))

    n_q = len(questions)
    total_latency = sum(pred_by_id[q.question_id].latency_ms for q in questions)
    total_cost = sum(pred_by_id[q.question_id].cost_usd for q in questions)

    return ConfigMetrics(
        config=config,
        question_count=n_q,
        answerable_count=ans_n,
        unanswerable_count=len(unanswerable_qs),
        numeric_count=len(numeric_qs),
        version_target_count=len(version_qs),
        recall_at_5=r5_sum / ans_n if ans_n > 0 else 0.0,
        ndcg_at_10=ndcg_sum / ans_n if ans_n > 0 else 0.0,
        citation_precision=cit_p_sum / ans_n if ans_n > 0 else 0.0,
        citation_recall=cit_r_sum / ans_n if ans_n > 0 else 0.0,
        numeric_exact_match=num_hits / len(numeric_qs) if numeric_qs else 0.0,
        abstention_precision=abstention_precision,
        abstention_recall=abstention_recall,
        version_confusion_rate=confused / len(version_qs) if version_qs else 0.0,
        mean_latency_ms=total_latency / n_q,
        cost_per_1k_queries_usd=(total_cost / n_q) * 1000.0,
    )


def evaluate_gate(
    metrics_by_config: Mapping[str, ConfigMetrics],
    *,
    candidate_config: str = "extractive",
    baseline_config: str = "bm25_fixed",
    split: str = "test",
    thresholds: GateThresholds = DEFAULT_GATE_THRESHOLDS,
) -> GateVerdict:
    """Evaluate all 6 pre-registered held-out gate rules against ConfigMetrics."""
    if candidate_config not in metrics_by_config:
        raise ValueError(f"Missing candidate_config {candidate_config!r} in metrics_by_config")
    if baseline_config not in metrics_by_config:
        raise ValueError(f"Missing baseline_config {baseline_config!r} in metrics_by_config")

    cand = metrics_by_config[candidate_config]
    base = metrics_by_config[baseline_config]

    ndcg_gain = cand.ndcg_at_10 - base.ndcg_at_10
    cit_recall_gain = cand.citation_recall - base.citation_recall
    eps = 1e-12
    abs_p_ok = cand.abstention_precision + eps >= thresholds.min_abstention_precision
    abs_r_ok = cand.abstention_recall + eps >= thresholds.min_abstention_recall
    abs_passed = abs_p_ok and abs_r_ok
    abs_actual = cand.abstention_recall if abs_p_ok else cand.abstention_precision
    abs_thresh = (
        thresholds.min_abstention_recall if abs_p_ok else thresholds.min_abstention_precision
    )

    checks = (
        GateCheck(
            name="ndcg_gain_vs_baseline",
            passed=ndcg_gain + eps >= thresholds.min_ndcg_gain,
            actual=ndcg_gain,
            threshold=thresholds.min_ndcg_gain,
            detail=(
                f"{cand.ndcg_at_10:.4f} - {base.ndcg_at_10:.4f} = {ndcg_gain:+.4f} "
                f"(>= {thresholds.min_ndcg_gain:.2f})"
            ),
        ),
        GateCheck(
            name="citation_recall_gain_vs_baseline",
            passed=cit_recall_gain + eps >= thresholds.min_citation_recall_gain,
            actual=cit_recall_gain,
            threshold=thresholds.min_citation_recall_gain,
            detail=(
                f"{cand.citation_recall:.4f} - {base.citation_recall:.4f} = "
                f"{cit_recall_gain:+.4f} (>= {thresholds.min_citation_recall_gain:.2f})"
            ),
        ),
        GateCheck(
            name="version_confusion_rate",
            passed=cand.version_confusion_rate <= thresholds.max_version_confusion_rate + eps,
            actual=cand.version_confusion_rate,
            threshold=thresholds.max_version_confusion_rate,
            detail=(
                f"{cand.version_confusion_rate:.4f} "
                f"(<= {thresholds.max_version_confusion_rate:.2f})"
            ),
        ),
        GateCheck(
            name="abstention_quality",
            passed=abs_passed,
            actual=abs_actual,
            threshold=abs_thresh,
            detail=(
                f"P={cand.abstention_precision:.4f} (>={thresholds.min_abstention_precision:.2f}), "
                f"R={cand.abstention_recall:.4f} (>={thresholds.min_abstention_recall:.2f})"
            ),
        ),
        GateCheck(
            name="citation_precision",
            passed=cand.citation_precision + eps >= thresholds.min_citation_precision,
            actual=cand.citation_precision,
            threshold=thresholds.min_citation_precision,
            detail=f"{cand.citation_precision:.4f} (>= {thresholds.min_citation_precision:.2f})",
        ),
        GateCheck(
            name="numeric_exact_match",
            passed=cand.numeric_exact_match + eps >= thresholds.min_numeric_exact_match,
            actual=cand.numeric_exact_match,
            threshold=thresholds.min_numeric_exact_match,
            detail=f"{cand.numeric_exact_match:.4f} (>= {thresholds.min_numeric_exact_match:.2f})",
        ),
    )

    passed = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    status = "PASS" if passed else "FAIL"
    summary = (
        f"GATE VERDICT: {status} ({passed_count}/{len(checks)} checks passed; "
        f"candidate={candidate_config}, baseline={baseline_config}, split={split})"
    )
    return GateVerdict(
        passed=passed,
        candidate_config=candidate_config,
        baseline_config=baseline_config,
        split=split,
        checks=checks,
        summary=summary,
    )


__all__ = [
    "ABLATION_CONFIGS",
    "DEFAULT_GATE_THRESHOLDS",
    "DEFAULT_QUESTIONS_PATH",
    "ConfigMetrics",
    "GateCheck",
    "GateThresholds",
    "GateVerdict",
    "QuestionPrediction",
    "QuestionRecord",
    "compute_config_metrics",
    "evaluate_gate",
    "extract_numeric_candidates",
    "fixed_hit_matches_gold",
    "load_questions",
    "normalize_unit",
    "score_question_citations",
    "score_question_numeric",
    "score_question_retrieval",
]
