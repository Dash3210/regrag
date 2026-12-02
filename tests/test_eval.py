"""Tests for Phase P3 deterministic evaluation metrics, gating, and runner."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import Any

import pytest

import regrag.eval as eval_pkg
from regrag.answer import AnswerResult, Citation
from regrag.eval import (
    ABLATION_CONFIGS,
    DEFAULT_GATE_THRESHOLDS,
    DEFAULT_PINNED_PREDICTIONS_PATH,
    DEFAULT_PINNED_RESULTS_PATH,
    DEFAULT_QUESTIONS_PATH,
    ConfigMetrics,
    EvalError,
    EvalRunReport,
    GateCheck,
    GateThresholds,
    GateVerdict,
    NegativeControlOutcome,
    NegativeGateReport,
    QuestionPrediction,
    QuestionRecord,
    compute_config_metrics,
    evaluate_gate,
    extract_numeric_candidates,
    fixed_hit_matches_gold,
    format_ablation_markdown,
    load_questions,
    normalize_unit,
    run_eval,
    run_gate_negative,
    score_question_citations,
    score_question_numeric,
    score_question_retrieval,
)
from regrag.retrieve import RetrievalHit, RetrievalResult


def _make_question(
    *,
    question_id: str = "Q_SYN_001",
    split: str = "test",
    category: str = "numeric",
    question: str = "What is the maximum fuel mass flow in 2024?",
    year: int | None = 2024,
    doc_type: str | None = "technical",
    answerable: bool = True,
    gold_chunk_ids: tuple[str, ...] = ("fia_2024_technical::normative::5.2.3",),
    gold_clause_ids: tuple[str, ...] = ("5.2.3",),
    gold_doc_ids: tuple[str, ...] = ("fia_2024_technical",),
    gold_page_ranges: tuple[tuple[int, int], ...] = ((50, 50),),
    expected_number: float | None = 100.0,
    expected_unit: str | None = "kg/h",
    tolerance: float | None = 0.5,
    notes: str = "synthetic test case",
) -> QuestionRecord:
    return QuestionRecord(
        question_id=question_id,
        split=split,
        category=category,
        question=question,
        year=year,
        doc_type=doc_type,
        answerable=answerable,
        gold_chunk_ids=gold_chunk_ids,
        gold_clause_ids=gold_clause_ids,
        gold_doc_ids=gold_doc_ids,
        gold_page_ranges=gold_page_ranges,
        expected_number=expected_number,
        expected_unit=expected_unit,
        tolerance=tolerance,
        notes=notes,
    )


def _make_prediction(
    *,
    question_id: str = "Q_SYN_001",
    config: str = "extractive",
    abstained: bool = False,
    abstention_reason: str | None = None,
    retrieved_chunk_ids: tuple[str, ...] = ("fia_2024_technical::normative::5.2.3",),
    retrieved_clause_ids: tuple[str, ...] = ("5.2.3",),
    retrieved_doc_ids: tuple[str, ...] = ("fia_2024_technical",),
    retrieved_years: tuple[int, ...] = (2024,),
    retrieved_section_kinds: tuple[str, ...] = ("normative",),
    retrieved_page_ranges: tuple[tuple[int, int], ...] = ((50, 50),),
    retrieved_fixed_matched_gold_ids: tuple[str, ...] = (),
    cited_chunk_ids: tuple[str, ...] = ("fia_2024_technical::normative::5.2.3",),
    cited_clause_ids: tuple[str, ...] = ("5.2.3",),
    cited_doc_ids: tuple[str, ...] = ("fia_2024_technical",),
    cited_years: tuple[int, ...] = (2024,),
    cited_section_kinds: tuple[str, ...] = ("normative",),
    extracted_numbers: tuple[tuple[float, str | None], ...] = ((100.0, "kg/h"),),
    answer_text: str | None = None,
    latency_ms: float = 10.0,
    cost_usd: float = 0.0,
) -> QuestionPrediction:
    return QuestionPrediction(
        question_id=question_id,
        config=config,
        abstained=abstained,
        abstention_reason=abstention_reason,
        retrieved_chunk_ids=retrieved_chunk_ids,
        retrieved_clause_ids=retrieved_clause_ids,
        retrieved_doc_ids=retrieved_doc_ids,
        retrieved_years=retrieved_years,
        retrieved_section_kinds=retrieved_section_kinds,
        retrieved_page_ranges=retrieved_page_ranges,
        retrieved_fixed_matched_gold_ids=retrieved_fixed_matched_gold_ids,
        cited_chunk_ids=cited_chunk_ids,
        cited_clause_ids=cited_clause_ids,
        cited_doc_ids=cited_doc_ids,
        cited_years=cited_years,
        cited_section_kinds=cited_section_kinds,
        extracted_numbers=extracted_numbers,
        answer_text=answer_text,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
    )


def _make_hit(
    *,
    chunk_id: str,
    doc_id: str = "fia_2024_technical",
    year: int = 2024,
    doc_type: str = "technical",
    clause_id: str = "5.2.3",
    text: str = "5.2.3 Fuel mass flow must not exceed 100kg/h.",
    page_start: int = 50,
    page_end: int = 50,
    section_kind: str = "normative",
    score: float = 5.0,
    rank: int = 1,
    config: str = "hybrid_rerank",
) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        year=year,
        doc_type=doc_type,
        article="Article 5",
        clause_id=clause_id,
        parent_clause_id="5.2" if clause_id else None,
        breadcrumb="Article 5",
        text=text,
        tables_markdown=(),
        cross_refs=(),
        page_start=page_start,
        page_end=page_end,
        section_kind=section_kind,
        has_diagram=False,
        source_sha256="a" * 64,
        score=score,
        rank=rank,
        config=config,
    )


def _oracle_gold_year(doc_id: str, fallback: int | None) -> int | None:
    if "2024" in doc_id:
        return 2024
    if "2025" in doc_id:
        return 2025
    return fallback


def _oracle_clause_match(
    q: QuestionRecord,
    chunk_id: str,
    doc_id: str,
    year: int,
    clause_id: str,
    section_kind: str,
) -> list[int]:
    matched: list[int] = []
    for idx, g_cid in enumerate(q.gold_chunk_ids):
        g_doc = q.gold_doc_ids[idx]
        g_clause = q.gold_clause_ids[idx]
        g_year = _oracle_gold_year(g_doc, q.year)
        if chunk_id == g_cid or (
            section_kind != "amendment_preview"
            and doc_id == g_doc
            and (g_year is None or year == g_year)
            and clause_id == g_clause
        ):
            matched.append(idx)
    return matched


def _naive_oracle_metrics(
    questions: list[QuestionRecord],
    preds: list[QuestionPrediction],
    config: str,
) -> dict[str, float | int]:
    """Independent plain-Python metric oracle for verifying ConfigMetrics."""
    pred_by_id = {p.question_id: p for p in preds}
    answerable_qs = [q for q in questions if q.answerable]
    unanswerable_qs = [q for q in questions if not q.answerable]
    numeric_qs = [q for q in questions if q.expected_number is not None]
    version_qs = [q for q in questions if q.answerable and q.year is not None]

    r5_scores: list[float] = []
    ndcg10_scores: list[float] = []
    cit_p_scores: list[float] = []
    cit_r_scores: list[float] = []

    for q in answerable_qs:
        p = pred_by_id[q.question_id]
        if p.abstained or not p.retrieved_chunk_ids:
            r5_scores.append(0.0)
            ndcg10_scores.append(0.0)
        elif config == "bm25_fixed":
            matched_set = set(p.retrieved_fixed_matched_gold_ids)
            hits_5 = sum(1 for cid in p.retrieved_chunk_ids[:5] if cid in matched_set)
            r5_scores.append(min(1.0, hits_5 / len(q.gold_chunk_ids)))
            dcg = sum(
                1.0 / math.log2(rank + 1)
                for rank, cid in enumerate(p.retrieved_chunk_ids[:10], start=1)
                if cid in matched_set
            )
            idcg = sum(
                1.0 / math.log2(rank + 1)
                for rank in range(1, min(10, len(q.gold_chunk_ids)) + 1)
            )
            ndcg10_scores.append(min(1.0, dcg / idcg) if idcg > 0 else 0.0)
        else:
            top5_gold: set[int] = set()
            for j in range(min(5, len(p.retrieved_chunk_ids))):
                top5_gold.update(
                    _oracle_clause_match(
                        q,
                        p.retrieved_chunk_ids[j],
                        p.retrieved_doc_ids[j],
                        p.retrieved_years[j],
                        p.retrieved_clause_ids[j],
                        p.retrieved_section_kinds[j],
                    )
                )
            r5_scores.append(len(top5_gold) / len(q.gold_chunk_ids))
            seen_gold: set[int] = set()
            dcg = 0.0
            for rank in range(1, min(10, len(p.retrieved_chunk_ids)) + 1):
                j = rank - 1
                matches = [
                    idx
                    for idx in _oracle_clause_match(
                        q,
                        p.retrieved_chunk_ids[j],
                        p.retrieved_doc_ids[j],
                        p.retrieved_years[j],
                        p.retrieved_clause_ids[j],
                        p.retrieved_section_kinds[j],
                    )
                    if idx not in seen_gold
                ]
                if matches:
                    seen_gold.update(matches)
                    dcg += 1.0 / math.log2(rank + 1)
            idcg = sum(
                1.0 / math.log2(rank + 1)
                for rank in range(1, min(10, len(q.gold_chunk_ids)) + 1)
            )
            ndcg10_scores.append(min(1.0, dcg / idcg) if idcg > 0 else 0.0)

        if p.abstained or not p.cited_chunk_ids:
            cit_p_scores.append(0.0)
            cit_r_scores.append(0.0)
        elif config == "bm25_fixed":
            matched_set = set(p.retrieved_fixed_matched_gold_ids)
            m_count = sum(1 for cid in p.cited_chunk_ids if cid in matched_set)
            cit_p_scores.append(m_count / len(p.cited_chunk_ids))
            cit_r_scores.append(min(1.0, m_count / len(q.gold_chunk_ids)))
        else:
            hit_cites = 0
            covered_gold: set[int] = set()
            for j in range(len(p.cited_chunk_ids)):
                matches = _oracle_clause_match(
                    q,
                    p.cited_chunk_ids[j],
                    p.cited_doc_ids[j],
                    p.cited_years[j],
                    p.cited_clause_ids[j],
                    p.cited_section_kinds[j],
                )
                if matches:
                    hit_cites += 1
                    covered_gold.update(matches)
            cit_p_scores.append(hit_cites / len(p.cited_chunk_ids))
            cit_r_scores.append(len(covered_gold) / len(q.gold_chunk_ids))

    num_hits = 0
    for q in numeric_qs:
        p = pred_by_id[q.question_id]
        if p.abstained or not p.cited_chunk_ids:
            continue
        has_gold_cite = any(
            (cid in set(p.retrieved_fixed_matched_gold_ids))
            if config == "bm25_fixed"
            else bool(
                _oracle_clause_match(
                    q,
                    cid,
                    p.cited_doc_ids[j],
                    p.cited_years[j],
                    p.cited_clause_ids[j],
                    p.cited_section_kinds[j],
                )
            )
            for j, cid in enumerate(p.cited_chunk_ids)
        )
        if not has_gold_cite:
            continue
        assert q.expected_number is not None
        tol = q.tolerance if q.tolerance is not None else 0.0
        exp_u = normalize_unit(q.expected_unit)
        matched_num = any(
            abs(val - q.expected_number) <= tol + 1e-12
            and (
                normalize_unit(unit) is None
                or exp_u is None
                or normalize_unit(unit) == exp_u
            )
            for val, unit in p.extracted_numbers
        )
        if matched_num:
            num_hits += 1

    tp = sum(1 for q in unanswerable_qs if pred_by_id[q.question_id].abstained)
    fp = sum(1 for q in answerable_qs if pred_by_id[q.question_id].abstained)
    fn = sum(1 for q in unanswerable_qs if not pred_by_id[q.question_id].abstained)
    abs_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    abs_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    confused = 0
    for q in version_qs:
        p = pred_by_id[q.question_id]
        if (
            any(y != q.year for y in p.retrieved_years)
            or any(y != q.year for y in p.cited_years)
            or any(sk == "amendment_preview" for sk in p.retrieved_section_kinds)
            or any(sk == "amendment_preview" for sk in p.cited_section_kinds)
        ):
            confused += 1

    n_q = len(questions)
    return {
        "question_count": n_q,
        "answerable_count": len(answerable_qs),
        "unanswerable_count": len(unanswerable_qs),
        "numeric_count": len(numeric_qs),
        "version_target_count": len(version_qs),
        "recall_at_5": sum(r5_scores) / len(answerable_qs),
        "ndcg_at_10": sum(ndcg10_scores) / len(answerable_qs),
        "citation_precision": sum(cit_p_scores) / len(answerable_qs),
        "citation_recall": sum(cit_r_scores) / len(answerable_qs),
        "numeric_exact_match": num_hits / len(numeric_qs),
        "abstention_precision": abs_p,
        "abstention_recall": abs_r,
        "version_confusion_rate": confused / len(version_qs),
        "mean_latency_ms": sum(pred_by_id[q.question_id].latency_ms for q in questions) / n_q,
        "cost_per_1k_queries_usd": (
            sum(pred_by_id[q.question_id].cost_usd for q in questions) / n_q
        )
        * 1000.0,
    }


def test_questions_jsonl_schema_and_stratification() -> None:
    all_questions = load_questions(DEFAULT_QUESTIONS_PATH)
    assert len(all_questions) == 150
    assert len({q.question_id for q in all_questions}) == 150

    dev_questions = load_questions(DEFAULT_QUESTIONS_PATH, split="dev")
    test_questions = load_questions(DEFAULT_QUESTIONS_PATH, split="test")
    assert len(dev_questions) == 30
    assert len(test_questions) == 120

    assert dict(Counter(q.category for q in dev_questions)) == {
        "numeric": 8,
        "definitional": 8,
        "procedural_cross_ref": 6,
        "unanswerable": 5,
        "version_sensitive": 3,
    }
    assert dict(Counter(q.category for q in test_questions)) == {
        "numeric": 32,
        "definitional": 32,
        "procedural_cross_ref": 24,
        "unanswerable": 20,
        "version_sensitive": 12,
    }

    for q in all_questions:
        if q.answerable:
            assert len(q.gold_chunk_ids) >= 1
            assert len(q.gold_clause_ids) == len(q.gold_chunk_ids)
            assert len(q.gold_doc_ids) == len(q.gold_chunk_ids)
            assert len(q.gold_page_ranges) == len(q.gold_chunk_ids)
            for ps, pe in q.gold_page_ranges:
                assert 1 <= ps <= pe
        else:
            assert q.gold_chunk_ids == ()
            assert q.expected_number is None


def test_load_questions_rejects_invalid_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_questions(DEFAULT_QUESTIONS_PATH, split="validation")

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"question_id": "Q1"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(bad_jsonl)


@pytest.mark.parametrize(
    ("raw_unit", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("kg", "kg"),
        ("kilograms", "kg"),
        ("mm", "mm"),
        ("millimetres", "mm"),
        ("l", "l"),
        ("litre", "l"),
        ("litres", "l"),
        ("liter", "l"),
        ("liters", "l"),
        ("s", "s"),
        ("sec", "s"),
        ("seconds", "s"),
        ("second", "s"),
        ("h", "h"),
        ("hr", "h"),
        ("hours", "h"),
        ("hour", "h"),
        ("min", "min"),
        ("minutes", "min"),
        ("minute", "min"),
        ("kph", "km/h"),
        ("km/h", "km/h"),
        ("kW", "kw"),
        ("kilowatts", "kw"),
        ("deg", "deg"),
        ("degrees", "deg"),
        ("%", "%"),
        ("percent", "%"),
        ("barG", "bar"),
        ("bar", "bar"),
        ("degC", "degc"),
        ("oC", "degc"),
        ("°C", "degc"),
    ],
)
def test_normalize_unit_aliases(raw_unit: str | None, expected: str | None) -> None:
    assert normalize_unit(raw_unit) == expected


def test_extract_numeric_candidates_handles_commas_units_tables_and_clauses() -> None:
    text = (
        "[fia_2024_technical::normative::5.2.3] "
        "5.2.3 Fuel mass flow may not exceed 100kg/h, length 1,000 mm, "
        "power 120 kilowatts, flashpoint 93 oC, limit 50%, pressure 500barG, "
        "total race time three (3) hours.\n"
        "| Property | Units | Min | Max |\n"
        "| --- | --- | --- | --- |\n"
        "| Sulphur | mg/kg | - | 10 |\n"
    )
    extracted = extract_numeric_candidates(text)
    assert (100.0, "kg/h") in extracted
    assert (1000.0, "mm") in extracted
    assert (120.0, "kw") in extracted
    assert (93.0, "degc") in extracted
    assert (50.0, "%") in extracted
    assert (500.0, "bar") in extracted
    assert (3.0, "h") in extracted
    assert (10.0, None) in extracted
    assert all(val != 2024.0 for val, _ in extracted)
    assert all(val != 5.2 for val, _ in extracted)


def test_score_question_numeric_unit_tolerance_and_citation_rules() -> None:
    q = _make_question(expected_number=100.0, expected_unit="kilograms", tolerance=0.5)

    # Matching value within tolerance, unit alias, and gold citation -> True
    pred_ok = _make_prediction(extracted_numbers=((100.5, "kg"),))
    assert score_question_numeric(q, pred_ok) is True

    # Unitless table cell matches when gold citation present
    pred_table = _make_prediction(extracted_numbers=((100.0, None),))
    assert score_question_numeric(q, pred_table) is True

    # Outside tolerance -> False
    pred_out = _make_prediction(extracted_numbers=((100.6, "kg"),))
    assert score_question_numeric(q, pred_out) is False

    # Wrong unit -> False
    pred_wrong_unit = _make_prediction(extracted_numbers=((100.0, "mm"),))
    assert score_question_numeric(q, pred_wrong_unit) is False

    # Right number + unit, but NO cited gold clause -> False
    pred_no_gold_cite = _make_prediction(
        cited_chunk_ids=("fia_2024_technical::normative::9.9.9",),
        cited_clause_ids=("9.9.9",),
        extracted_numbers=((100.0, "kg"),),
    )
    assert score_question_numeric(q, pred_no_gold_cite) is False


def test_fair_matching_bm25_fixed_and_clause_configs() -> None:
    q = _make_question(
        question_id="Q_MATCH",
        gold_chunk_ids=(
            "fia_2024_technical::normative::4.1",
            "fia_2025_technical::normative::4.1",
        ),
        gold_clause_ids=("4.1", "4.1"),
        gold_doc_ids=("fia_2024_technical", "fia_2025_technical"),
        gold_page_ranges=((46, 46), (47, 47)),
        year=None,
        category="version_sensitive",
        expected_number=None,
        expected_unit=None,
        tolerance=None,
    )

    # bm25_fixed uses retrieved_fixed_matched_gold_ids
    fixed_pred = _make_prediction(
        question_id="Q_MATCH",
        config="bm25_fixed",
        retrieved_chunk_ids=(
            "fia_2024_technical::normative::fixed::0001",
            "fia_2024_technical::normative::fixed::0002",
        ),
        retrieved_clause_ids=("", ""),
        retrieved_doc_ids=("fia_2024_technical", "fia_2024_technical"),
        retrieved_years=(2024, 2024),
        retrieved_section_kinds=("normative", "normative"),
        retrieved_page_ranges=((45, 46), (48, 49)),
        retrieved_fixed_matched_gold_ids=("fia_2024_technical::normative::fixed::0001",),
        cited_chunk_ids=("fia_2024_technical::normative::fixed::0001",),
        cited_clause_ids=("",),
        cited_doc_ids=("fia_2024_technical",),
        cited_years=(2024,),
        cited_section_kinds=("normative",),
    )
    r5_fixed, ndcg_fixed = score_question_retrieval(q, fixed_pred)
    assert r5_fixed == pytest.approx(0.5)
    expected_idcg = 1.0 + 1.0 / math.log2(3)
    assert ndcg_fixed == pytest.approx(1.0 / expected_idcg)

    # Clause config matches (doc_id, year, clause_id) when section_kind != amendment_preview,
    # and MUST reject amendment_preview even with matching clause_id.
    clause_pred = _make_prediction(
        question_id="Q_MATCH",
        config="hybrid_rerank",
        retrieved_chunk_ids=(
            "fia_2024_technical::amendment_preview::4.1",
            "fia_2025_technical::appendix::4.1",
        ),
        retrieved_clause_ids=("4.1", "4.1"),
        retrieved_doc_ids=("fia_2024_technical", "fia_2025_technical"),
        retrieved_years=(2024, 2025),
        retrieved_section_kinds=("amendment_preview", "appendix"),
        retrieved_page_ranges=((46, 46), (47, 47)),
        cited_chunk_ids=("fia_2025_technical::appendix::4.1",),
        cited_clause_ids=("4.1",),
        cited_doc_ids=("fia_2025_technical",),
        cited_years=(2025,),
        cited_section_kinds=("appendix",),
    )
    r5_clause, ndcg_clause = score_question_retrieval(q, clause_pred)
    assert r5_clause == pytest.approx(0.5)
    assert ndcg_clause == pytest.approx((1.0 / math.log2(3)) / expected_idcg)
    cp, cr = score_question_citations(q, clause_pred)
    assert cp == pytest.approx(1.0)
    assert cr == pytest.approx(0.5)


def test_compute_config_metrics_matches_naive_oracle() -> None:
    questions = [
        _make_question(
            question_id="Q1",
            category="numeric",
            year=2024,
            expected_number=100.0,
            expected_unit="kg/h",
            tolerance=0.5,
        ),
        _make_question(
            question_id="Q2",
            category="procedural_cross_ref",
            year=2025,
            gold_chunk_ids=(
                "fia_2025_technical::normative::3.2.5",
                "fia_2025_technical::normative::3.2.4",
            ),
            gold_clause_ids=("3.2.5", "3.2.4"),
            gold_doc_ids=("fia_2025_technical", "fia_2025_technical"),
            gold_page_ranges=((13, 14), (13, 13)),
            expected_number=None,
            expected_unit=None,
            tolerance=None,
        ),
        _make_question(
            question_id="Q3",
            category="definitional",
            year=2024,
            gold_chunk_ids=("fia_2024_technical::normative::2.5",),
            gold_clause_ids=("2.5",),
            gold_doc_ids=("fia_2024_technical",),
            gold_page_ranges=((8, 8),),
            expected_number=None,
            expected_unit=None,
            tolerance=None,
        ),
        _make_question(
            question_id="Q4",
            category="unanswerable",
            year=2026,
            answerable=False,
            gold_chunk_ids=(),
            gold_clause_ids=(),
            gold_doc_ids=(),
            gold_page_ranges=(),
            expected_number=None,
            expected_unit=None,
            tolerance=None,
        ),
        _make_question(
            question_id="Q5",
            category="unanswerable",
            year=None,
            answerable=False,
            gold_chunk_ids=(),
            gold_clause_ids=(),
            gold_doc_ids=(),
            gold_page_ranges=(),
            expected_number=None,
            expected_unit=None,
            tolerance=None,
        ),
    ]
    preds = [
        _make_prediction(
            question_id="Q1",
            config="extractive",
            retrieved_chunk_ids=("fia_2024_technical::normative::5.2.3",),
            retrieved_clause_ids=("5.2.3",),
            retrieved_doc_ids=("fia_2024_technical",),
            retrieved_years=(2024,),
            retrieved_section_kinds=("normative",),
            retrieved_page_ranges=((50, 50),),
            cited_chunk_ids=("fia_2024_technical::normative::5.2.3",),
            cited_clause_ids=("5.2.3",),
            cited_doc_ids=("fia_2024_technical",),
            cited_years=(2024,),
            cited_section_kinds=("normative",),
            extracted_numbers=((100.2, "kg/h"),),
            latency_ms=10.0,
            cost_usd=0.001,
        ),
        _make_prediction(
            question_id="Q2",
            config="extractive",
            retrieved_chunk_ids=(
                "fia_2025_technical::normative::9.9.9",
                "fia_2025_technical::normative::3.2.5",
                "fia_2025_technical::normative::3.2.4",
            ),
            retrieved_clause_ids=("9.9.9", "3.2.5", "3.2.4"),
            retrieved_doc_ids=(
                "fia_2025_technical",
                "fia_2025_technical",
                "fia_2025_technical",
            ),
            retrieved_years=(2025, 2025, 2025),
            retrieved_section_kinds=("normative", "normative", "normative"),
            retrieved_page_ranges=((10, 10), (13, 14), (13, 13)),
            cited_chunk_ids=(
                "fia_2025_technical::normative::9.9.9",
                "fia_2025_technical::normative::3.2.5",
            ),
            cited_clause_ids=("9.9.9", "3.2.5"),
            cited_doc_ids=("fia_2025_technical", "fia_2025_technical"),
            cited_years=(2025, 2025),
            cited_section_kinds=("normative", "normative"),
            extracted_numbers=(),
            latency_ms=20.0,
            cost_usd=0.002,
        ),
        _make_prediction(
            question_id="Q3",
            config="extractive",
            abstained=True,
            abstention_reason="low_retrieval_score",
            retrieved_chunk_ids=(),
            retrieved_clause_ids=(),
            retrieved_doc_ids=(),
            retrieved_years=(),
            retrieved_section_kinds=(),
            retrieved_page_ranges=(),
            cited_chunk_ids=(),
            cited_clause_ids=(),
            cited_doc_ids=(),
            cited_years=(),
            cited_section_kinds=(),
            extracted_numbers=(),
            latency_ms=5.0,
            cost_usd=0.0,
        ),
        _make_prediction(
            question_id="Q4",
            config="extractive",
            abstained=True,
            abstention_reason="unsupported_year",
            retrieved_chunk_ids=(),
            retrieved_clause_ids=(),
            retrieved_doc_ids=(),
            retrieved_years=(),
            retrieved_section_kinds=(),
            retrieved_page_ranges=(),
            cited_chunk_ids=(),
            cited_clause_ids=(),
            cited_doc_ids=(),
            cited_years=(),
            cited_section_kinds=(),
            extracted_numbers=(),
            latency_ms=5.0,
            cost_usd=0.0,
        ),
        _make_prediction(
            question_id="Q5",
            config="extractive",
            abstained=False,
            retrieved_chunk_ids=("fia_2024_technical::normative::1.1",),
            retrieved_clause_ids=("1.1",),
            retrieved_doc_ids=("fia_2024_technical",),
            retrieved_years=(2024,),
            retrieved_section_kinds=("normative",),
            retrieved_page_ranges=((1, 1),),
            cited_chunk_ids=("fia_2024_technical::normative::1.1",),
            cited_clause_ids=("1.1",),
            cited_doc_ids=("fia_2024_technical",),
            cited_years=(2024,),
            cited_section_kinds=("normative",),
            extracted_numbers=(),
            latency_ms=10.0,
            cost_usd=0.0,
        ),
    ]

    actual = compute_config_metrics(questions, preds, config="extractive")
    oracle = _naive_oracle_metrics(questions, preds, config="extractive")

    assert actual.config == "extractive"
    assert actual.question_count == oracle["question_count"]
    assert actual.answerable_count == oracle["answerable_count"]
    assert actual.unanswerable_count == oracle["unanswerable_count"]
    assert actual.numeric_count == oracle["numeric_count"]
    assert actual.version_target_count == oracle["version_target_count"]
    assert actual.recall_at_5 == pytest.approx(oracle["recall_at_5"])
    assert actual.ndcg_at_10 == pytest.approx(oracle["ndcg_at_10"])
    assert actual.citation_precision == pytest.approx(oracle["citation_precision"])
    assert actual.citation_recall == pytest.approx(oracle["citation_recall"])
    assert actual.numeric_exact_match == pytest.approx(oracle["numeric_exact_match"])
    assert actual.abstention_precision == pytest.approx(oracle["abstention_precision"])
    assert actual.abstention_recall == pytest.approx(oracle["abstention_recall"])
    assert actual.version_confusion_rate == pytest.approx(oracle["version_confusion_rate"])
    assert actual.mean_latency_ms == pytest.approx(oracle["mean_latency_ms"])
    assert actual.cost_per_1k_queries_usd == pytest.approx(oracle["cost_per_1k_queries_usd"])


def _metric_fixture(config: str, **overrides: float) -> ConfigMetrics:
    defaults: dict[str, Any] = {
        "config": config,
        "question_count": 120,
        "answerable_count": 100,
        "unanswerable_count": 20,
        "numeric_count": 34,
        "version_target_count": 90,
        "recall_at_5": 0.80,
        "ndcg_at_10": 0.70,
        "citation_precision": 0.65,
        "citation_recall": 0.70,
        "numeric_exact_match": 0.65,
        "abstention_precision": 0.85,
        "abstention_recall": 0.90,
        "version_confusion_rate": 0.0,
        "mean_latency_ms": 12.0,
        "cost_per_1k_queries_usd": 0.0,
    }
    defaults.update(overrides)
    return ConfigMetrics(**defaults)


def test_evaluate_gate_boundaries_and_failure_isolation() -> None:
    base = _metric_fixture(
        "bm25_fixed",
        ndcg_at_10=0.50,
        citation_recall=0.40,
        citation_precision=0.30,
        numeric_exact_match=0.40,
        abstention_precision=0.60,
        abstention_recall=0.40,
    )
    exact_pass = _metric_fixture(
        "extractive",
        ndcg_at_10=0.58,
        citation_recall=0.48,
        version_confusion_rate=0.0,
        abstention_precision=0.75,
        abstention_recall=0.80,
        citation_precision=0.50,
        numeric_exact_match=0.50,
    )
    verdict_pass = evaluate_gate(
        {"bm25_fixed": base, "extractive": exact_pass},
        candidate_config="extractive",
        baseline_config="bm25_fixed",
        split="test",
        thresholds=DEFAULT_GATE_THRESHOLDS,
    )
    assert verdict_pass.passed is True
    assert len(verdict_pass.checks) == 6
    assert all(c.passed for c in verdict_pass.checks)

    failing_cases: list[dict[str, float]] = [
        {"ndcg_at_10": 0.5799},
        {"citation_recall": 0.4799},
        {"version_confusion_rate": 0.001},
        {"abstention_precision": 0.7499},
        {"abstention_recall": 0.7999},
        {"citation_precision": 0.4999},
        {"numeric_exact_match": 0.4999},
    ]
    for patch_fields in failing_cases:
        cand = replace(exact_pass, **patch_fields)  # type: ignore[arg-type]
        verdict = evaluate_gate({"bm25_fixed": base, "extractive": cand})
        assert verdict.passed is False
        assert sum(1 for c in verdict.checks if not c.passed) == 1


class _FakeRetriever:
    """Offline deterministic retriever double for run_eval / run_gate_negative tests."""

    def __init__(self, questions: list[QuestionRecord], *, abstain_version: bool = False) -> None:
        self._by_q = {q.question: q for q in questions}
        self._abstain_version = abstain_version
        self.calls: list[tuple[str, str]] = []

    def retrieve(
        self,
        query: str,
        config: str = "hybrid_rerank",
        *,
        top_k: int = 5,
        year: int | None = None,
        doc_type: str | None = None,
        include_amendment_preview: bool = False,
    ) -> RetrievalResult:
        del top_k, include_amendment_preview
        self.calls.append((query, config))
        q = self._by_q[query]
        if not q.answerable or (self._abstain_version and q.category == "version_sensitive"):
            return RetrievalResult(
                query=query,
                config=config,
                top_k=10,
                requested_year=year,
                effective_year=year,
                requested_doc_type=doc_type,
                allowed_section_kinds=("normative", "appendix"),
                hits=(),
                abstained=True,
                abstention_reason="low_retrieval_score",
                candidate_count=0,
                latency_ms=1.5,
            )

        hits: tuple[RetrievalHit, ...]
        if config == "bm25_fixed":
            hits = (
                _make_hit(
                    chunk_id="fia_2024_technical::normative::fixed::9999",
                    doc_id="fia_2024_technical",
                    year=2024,
                    clause_id="",
                    text="Unrelated fixed window prose.",
                    page_start=1,
                    page_end=1,
                    score=1.0,
                    rank=1,
                    config="bm25_fixed",
                ),
            )
        else:
            hits_list: list[RetrievalHit] = []
            for rank, (gcid, gclid, gdid, gpr) in enumerate(
                zip(
                    q.gold_chunk_ids,
                    q.gold_clause_ids,
                    q.gold_doc_ids,
                    q.gold_page_ranges,
                    strict=True,
                ),
                start=1,
            ):
                gyear = _oracle_gold_year(gdid, q.year) or 2024
                num_str = (
                    f"{q.expected_number} {q.expected_unit or ''}".strip()
                    if q.expected_number is not None
                    else "definition"
                )
                hits_list.append(
                    _make_hit(
                        chunk_id=gcid,
                        doc_id=gdid,
                        year=gyear,
                        clause_id=gclid,
                        text=f"{gclid} Requirement value is {num_str}.",
                        page_start=gpr[0],
                        page_end=gpr[1],
                        section_kind=gcid.split("::")[1],
                        score=10.0 - rank * 0.1,
                        rank=rank,
                        config=config,
                    )
                )
            hits = tuple(hits_list)

        return RetrievalResult(
            query=query,
            config=config,
            top_k=10,
            requested_year=year,
            effective_year=year,
            requested_doc_type=doc_type,
            allowed_section_kinds=("normative", "appendix"),
            hits=hits,
            abstained=False,
            abstention_reason=None,
            candidate_count=len(hits),
            latency_ms=2.0,
        )


class _FakeAnswerEngine:
    """Offline AnswerEngine double asserting hybrid_rerank RetrievalResult reuse."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, RetrievalResult | None]] = []

    def answer(
        self,
        question: str,
        *,
        mode: str = "extractive",
        config: str = "hybrid_rerank",
        top_k: int = 5,
        max_citations: int = 2,
        year: int | None = None,
        doc_type: str | None = None,
        include_amendment_preview: bool = False,
        retrieval_result: RetrievalResult | None = None,
    ) -> AnswerResult:
        del mode, config, top_k, max_citations, include_amendment_preview
        assert retrieval_result is not None, "run_eval must reuse hybrid_rerank RetrievalResult"
        self.calls.append((question, retrieval_result))
        if retrieval_result.abstained or not retrieval_result.hits:
            return AnswerResult(
                question=question,
                mode="extractive",
                config="hybrid_rerank",
                answer="Abstained.",
                citations=(),
                abstained=True,
                abstention_reason=retrieval_result.abstention_reason,
                latency_ms=0.5,
                cost_usd=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                requested_year=year,
                effective_year=retrieval_result.effective_year,
                verification_passed=True,
                retrieval_result=retrieval_result,
            )
        citations = tuple(
            Citation(
                doc_id=h.doc_id,
                year=h.year,
                clause_id=h.clause_id,
                chunk_id=h.chunk_id,
                text=h.text,
                score=h.score,
                page_start=h.page_start,
                page_end=h.page_end,
                section_kind=h.section_kind,
            )
            for h in retrieval_result.hits[:2]
        )
        answer_str = "\n".join(f"[{c.chunk_id}] {c.text}" for c in citations)
        return AnswerResult(
            question=question,
            mode="extractive",
            config="hybrid_rerank",
            answer=answer_str,
            citations=citations,
            abstained=False,
            abstention_reason=None,
            latency_ms=0.5,
            cost_usd=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            requested_year=year,
            effective_year=retrieval_result.effective_year,
            verification_passed=True,
            retrieval_result=retrieval_result,
        )


def _write_synthetic_questions(path: Path) -> list[QuestionRecord]:
    rows = [
        {
            "question_id": "QS1",
            "split": "test",
            "category": "numeric",
            "question": "Fuel flow 2024?",
            "year": 2024,
            "doc_type": "technical",
            "answerable": True,
            "gold_chunk_ids": ["fia_2024_technical::normative::5.2.3"],
            "gold_clause_ids": ["5.2.3"],
            "gold_doc_ids": ["fia_2024_technical"],
            "gold_page_ranges": [[50, 50]],
            "expected_number": 100.0,
            "expected_unit": "kg/h",
            "tolerance": 0.5,
            "notes": "n1",
        },
        {
            "question_id": "QS2",
            "split": "test",
            "category": "version_sensitive",
            "question": "Driver ballast 2025?",
            "year": 2025,
            "doc_type": "technical",
            "answerable": True,
            "gold_chunk_ids": ["fia_2025_technical::normative::4.6.2"],
            "gold_clause_ids": ["4.6.2"],
            "gold_doc_ids": ["fia_2025_technical"],
            "gold_page_ranges": [[48, 48]],
            "expected_number": 82.0,
            "expected_unit": "kg",
            "tolerance": 0.1,
            "notes": "n2",
        },
        {
            "question_id": "QS3",
            "split": "test",
            "category": "unanswerable",
            "question": "2026 limit?",
            "year": 2026,
            "doc_type": "technical",
            "answerable": False,
            "gold_chunk_ids": [],
            "gold_clause_ids": [],
            "gold_doc_ids": [],
            "gold_page_ranges": [],
            "expected_number": None,
            "expected_unit": None,
            "tolerance": None,
            "notes": "n3",
        },
    ]
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    return list(load_questions(path, split="test"))


def test_run_eval_live_write_pinned_and_pinned_recompute_and_tamper(tmp_path: Path) -> None:
    q_path = tmp_path / "questions.jsonl"
    questions = _write_synthetic_questions(q_path)
    pinned_preds = tmp_path / "pinned_predictions.jsonl"
    pinned_res = tmp_path / "pinned_results.json"
    empty_index = tmp_path / "no_index"
    md_out = tmp_path / "report.md"

    retriever = _FakeRetriever(questions)
    engine = _FakeAnswerEngine()

    report_live = run_eval(
        questions_path=q_path,
        index_dir=empty_index,
        pinned_predictions_path=pinned_preds,
        pinned_results_path=pinned_res,
        mode="live",
        split="test",
        write_pinned=True,
        output_path=md_out,
        retriever=retriever,  # type: ignore[arg-type]
        answer_engine=engine,  # type: ignore[arg-type]
    )
    assert report_live.mode == "live"
    assert report_live.gate_verdict.passed is True
    # hybrid_rerank is called once per question, not twice!
    assert sum(1 for _, cfg in retriever.calls if cfg == "hybrid_rerank") == len(questions)
    assert len(engine.calls) == len(questions)

    # Pinned artifacts must be LF-only and must NOT store answer_text prose
    raw_preds = pinned_preds.read_bytes()
    assert b"\r" not in raw_preds
    assert b"\r" not in pinned_res.read_bytes()
    assert b"\r" not in md_out.read_bytes()
    for line in raw_preds.decode("utf-8").splitlines():
        row = json.loads(line)
        assert row.get("answer_text") is None

    # Markdown formatter checks
    md_text = format_ablation_markdown(report_live)
    assert "GATE VERDICT: PASS" in md_text
    for cfg in ABLATION_CONFIGS:
        assert cfg in md_text
    assert md_out.read_text(encoding="utf-8").strip() == md_text.strip()

    # Corrupting stored metric in pinned_results.json (without changing sha256)
    # still yields recomputed passing verdict in mode="auto" -> "pinned"
    res_payload = json.loads(pinned_res.read_text(encoding="utf-8"))
    res_payload["metrics_by_config"]["extractive"]["ndcg_at_10"] = 0.0
    res_payload["gate_verdict"]["passed"] = False
    pinned_res.write_text(json.dumps(res_payload) + "\n", encoding="utf-8")

    report_pinned = run_eval(
        questions_path=q_path,
        index_dir=empty_index,
        pinned_predictions_path=pinned_preds,
        pinned_results_path=pinned_res,
        mode="auto",
        split="test",
    )
    assert report_pinned.mode == "pinned"
    assert report_pinned.gate_verdict.passed is True
    assert report_pinned.metrics_by_config["extractive"].ndcg_at_10 == pytest.approx(1.0)

    # Tampering with pinned_predictions.jsonl must raise EvalError
    pinned_preds.write_text(
        pinned_preds.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )
    with pytest.raises(EvalError):
        run_eval(
            questions_path=q_path,
            index_dir=empty_index,
            pinned_predictions_path=pinned_preds,
            pinned_results_path=pinned_res,
            mode="pinned",
            split="test",
        )


def test_run_gate_negative_passes_and_detects_non_degraded_control(tmp_path: Path) -> None:
    q_path = tmp_path / "questions.jsonl"
    questions = _write_synthetic_questions(q_path)
    pinned_preds = tmp_path / "pinned_predictions.jsonl"
    pinned_res = tmp_path / "pinned_results.json"
    empty_index = tmp_path / "no_index"

    retriever = _FakeRetriever(questions)
    engine = _FakeAnswerEngine()

    run_eval(
        questions_path=q_path,
        index_dir=empty_index,
        pinned_predictions_path=pinned_preds,
        pinned_results_path=pinned_res,
        mode="live",
        split="test",
        write_pinned=True,
        retriever=retriever,  # type: ignore[arg-type]
        answer_engine=engine,  # type: ignore[arg-type]
    )

    neg_report = run_gate_negative(
        questions_path=q_path,
        index_dir=empty_index,
        pinned_predictions_path=pinned_preds,
        pinned_results_path=pinned_res,
        mode="pinned",
        split="test",
    )
    assert neg_report.passed is True
    assert len(neg_report.controls) == 2
    for ctrl in neg_report.controls:
        assert ctrl.mutation_precondition is True
        assert ctrl.gate_verdict.passed is False
        assert ctrl.passed is True

    # Negative check: if version_sensitive items were abstained so sabotage cannot create
    # version confusion (mutation_precondition == False), run_gate_negative MUST fail!
    non_degraded_retriever = _FakeRetriever(questions, abstain_version=True)
    neg_fail_report = run_gate_negative(
        questions_path=q_path,
        index_dir=empty_index,
        pinned_predictions_path=pinned_preds,
        pinned_results_path=pinned_res,
        mode="live",
        split="test",
        retriever=non_degraded_retriever,  # type: ignore[arg-type]
        answer_engine=_FakeAnswerEngine(),  # type: ignore[arg-type]
    )
    assert neg_fail_report.passed is False
    sabotage_ctrl = next(
        c for c in neg_fail_report.controls if c.name == "version_blind_sabotage"
    )
    assert sabotage_ctrl.mutation_precondition is False
    assert sabotage_ctrl.passed is False


def test_fixed_hit_matches_gold_and_edge_cases() -> None:
    q = _make_question(
        question_id="QF1",
        gold_chunk_ids=("fia_2024_technical::normative::4.1",),
        gold_clause_ids=("4.1",),
        gold_doc_ids=("fia_2024_technical",),
        gold_page_ranges=((46, 47),),
        expected_number=None,
        expected_unit=None,
        tolerance=None,
    )
    hit_ok = _make_hit(
        chunk_id="fia_2024_technical::normative::fixed::0010",
        doc_id="fia_2024_technical",
        year=2024,
        clause_id="",
        text="4.1 The minimum mass is 798kg.",
        page_start=45,
        page_end=46,
        section_kind="normative",
        config="bm25_fixed",
    )
    assert fixed_hit_matches_gold(hit_ok, q) is True
    assert fixed_hit_matches_gold(replace(hit_ok, doc_id="fia_2024_sporting"), q) is False
    assert fixed_hit_matches_gold(replace(hit_ok, year=2025), q) is False
    assert fixed_hit_matches_gold(replace(hit_ok, section_kind="appendix"), q) is False
    assert fixed_hit_matches_gold(replace(hit_ok, page_start=48, page_end=49), q) is False
    assert fixed_hit_matches_gold(replace(hit_ok, text="Clause 14.1 and 4.10 only."), q) is False

    unans = _make_question(
        question_id="QU1",
        category="unanswerable",
        answerable=False,
        gold_chunk_ids=(),
        gold_clause_ids=(),
        gold_doc_ids=(),
        gold_page_ranges=(),
        expected_number=None,
        expected_unit=None,
        tolerance=None,
    )
    assert fixed_hit_matches_gold(hit_ok, unans) is False
    pred_abstain = _make_prediction(question_id="QU1", abstained=True)
    assert score_question_retrieval(unans, pred_abstain) == (0.0, 0.0)
    assert score_question_citations(unans, pred_abstain) == (0.0, 0.0)
    assert score_question_numeric(unans, pred_abstain) is False


def test_metrics_and_run_eval_validation_and_error_paths(tmp_path: Path) -> None:
    # load_questions error paths
    with pytest.raises(ValueError):
        load_questions(tmp_path / "missing.jsonl")
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(empty_file)
    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text("{not-json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(bad_json)

    # compute_config_metrics & evaluate_gate error paths
    q = _make_question(question_id="Q1")
    p = _make_prediction(question_id="Q1", config="extractive")
    with pytest.raises(ValueError):
        compute_config_metrics([], [p], config="extractive")
    with pytest.raises(ValueError):
        compute_config_metrics([q], [replace(p, config="bm25_fixed")], config="extractive")
    with pytest.raises(ValueError):
        compute_config_metrics([q], [p, p], config="extractive")
    with pytest.raises(ValueError):
        compute_config_metrics([q, _make_question(question_id="Q2")], [p], config="extractive")
    with pytest.raises(ValueError):
        evaluate_gate({"bm25_fixed": _metric_fixture("bm25_fixed")})
    with pytest.raises(ValueError):
        evaluate_gate({"extractive": _metric_fixture("extractive")})

    # run_eval validation & pinned tamper / JSON output paths
    q_path = tmp_path / "questions.jsonl"
    questions = _write_synthetic_questions(q_path)
    pinned_preds = tmp_path / "pinned_predictions.jsonl"
    pinned_res = tmp_path / "pinned_results.json"
    json_out = tmp_path / "report.json"

    with pytest.raises(EvalError):
        run_eval(questions_path=q_path, mode="invalid_mode")
    with pytest.raises(EvalError):
        run_eval(questions_path=q_path, mode="live", index_dir=tmp_path / "missing_idx")
    with pytest.raises(EvalError):
        run_eval(
            questions_path=q_path,
            mode="pinned",
            pinned_predictions_path=pinned_preds,
            pinned_results_path=pinned_res,
        )

    run_eval(
        questions_path=q_path,
        index_dir=tmp_path / "no_idx",
        pinned_predictions_path=pinned_preds,
        pinned_results_path=pinned_res,
        mode="live",
        split="test",
        write_pinned=True,
        output_path=json_out,
        retriever=_FakeRetriever(questions),  # type: ignore[arg-type]
        answer_engine=_FakeAnswerEngine(),  # type: ignore[arg-type]
    )
    assert json_out.is_file()
    assert b"\r" not in json_out.read_bytes()

    with pytest.raises(EvalError):
        run_eval(
            questions_path=q_path,
            pinned_predictions_path=pinned_preds,
            pinned_results_path=pinned_res,
            mode="pinned",
            write_pinned=True,
        )

    # Tampering questions.jsonl triggers questions_sha256 EvalError in pinned mode
    q_path.write_text(q_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(EvalError, match="questions_sha256"):
        run_eval(
            questions_path=q_path,
            pinned_predictions_path=pinned_preds,
            pinned_results_path=pinned_res,
            mode="pinned",
        )


def test_eval_public_exports_and_dataclasses() -> None:
    exported = (
        DEFAULT_PINNED_PREDICTIONS_PATH,
        DEFAULT_PINNED_RESULTS_PATH,
        EvalRunReport,
        GateCheck,
        GateThresholds,
        GateVerdict,
        NegativeControlOutcome,
        NegativeGateReport,
    )
    assert all(item is not None for item in exported)
    assert is_dataclass(EvalRunReport)
    assert is_dataclass(GateCheck)
    assert is_dataclass(GateThresholds)
    assert is_dataclass(GateVerdict)
    assert is_dataclass(NegativeControlOutcome)
    assert is_dataclass(NegativeGateReport)
    for name in eval_pkg.__all__:
        assert hasattr(eval_pkg, name)


def test_run_eval_split_all_writes_pinned_and_slices_test(tmp_path: Path) -> None:
    q_path = tmp_path / "questions_mixed.jsonl"
    dev_row = {
        "question_id": "QD1",
        "split": "dev",
        "category": "numeric",
        "question": "MGU-K power 2024?",
        "year": 2024,
        "doc_type": "technical",
        "answerable": True,
        "gold_chunk_ids": ["fia_2024_technical::normative::5.3.3"],
        "gold_clause_ids": ["5.3.3"],
        "gold_doc_ids": ["fia_2024_technical"],
        "gold_page_ranges": [[52, 53]],
        "expected_number": 120.0,
        "expected_unit": "kW",
        "tolerance": 0.5,
        "notes": "dev row",
    }
    test_rows = [
        {
            "question_id": "QS1",
            "split": "test",
            "category": "numeric",
            "question": "Fuel flow 2024?",
            "year": 2024,
            "doc_type": "technical",
            "answerable": True,
            "gold_chunk_ids": ["fia_2024_technical::normative::5.2.3"],
            "gold_clause_ids": ["5.2.3"],
            "gold_doc_ids": ["fia_2024_technical"],
            "gold_page_ranges": [[50, 50]],
            "expected_number": 100.0,
            "expected_unit": "kg/h",
            "tolerance": 0.5,
            "notes": "n1",
        },
        {
            "question_id": "QS2",
            "split": "test",
            "category": "version_sensitive",
            "question": "Driver ballast 2025?",
            "year": 2025,
            "doc_type": "technical",
            "answerable": True,
            "gold_chunk_ids": ["fia_2025_technical::normative::4.6.2"],
            "gold_clause_ids": ["4.6.2"],
            "gold_doc_ids": ["fia_2025_technical"],
            "gold_page_ranges": [[48, 48]],
            "expected_number": 82.0,
            "expected_unit": "kg",
            "tolerance": 0.1,
            "notes": "n2",
        },
        {
            "question_id": "QS3",
            "split": "test",
            "category": "unanswerable",
            "question": "2026 limit?",
            "year": 2026,
            "doc_type": "technical",
            "answerable": False,
            "gold_chunk_ids": [],
            "gold_clause_ids": [],
            "gold_doc_ids": [],
            "gold_page_ranges": [],
            "expected_number": None,
            "expected_unit": None,
            "tolerance": None,
            "notes": "n3",
        },
    ]
    q_path.write_text(
        "\n".join(json.dumps(r) for r in [dev_row, *test_rows]) + "\n",
        encoding="utf-8",
    )
    all_questions = list(load_questions(q_path, split=None))
    pinned_preds = tmp_path / "pinned_predictions.jsonl"
    pinned_res = tmp_path / "pinned_results.json"

    report_all = run_eval(
        questions_path=q_path,
        index_dir=tmp_path / "no_idx",
        pinned_predictions_path=pinned_preds,
        pinned_results_path=pinned_res,
        mode="live",
        split="all",
        write_pinned=True,
        retriever=_FakeRetriever(all_questions),  # type: ignore[arg-type]
        answer_engine=_FakeAnswerEngine(),  # type: ignore[arg-type]
    )
    assert report_all.split == "all"
    assert report_all.questions_count == 4
    assert len(pinned_preds.read_text(encoding="utf-8").splitlines()) == 4 * len(ABLATION_CONFIGS)

    report_test = run_eval(
        questions_path=q_path,
        index_dir=tmp_path / "no_idx",
        pinned_predictions_path=pinned_preds,
        pinned_results_path=pinned_res,
        mode="pinned",
        split="test",
    )
    assert report_test.split == "test"
    assert report_test.questions_count == 3
    assert report_test.gate_verdict.passed is True



