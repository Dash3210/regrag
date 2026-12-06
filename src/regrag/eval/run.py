"""Deterministic evaluation runner, pinned CI verifier, and negative-control gates."""

from __future__ import annotations

import contextlib
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from regrag.answer import AnswerEngine
from regrag.corpus.fetch import compute_sha256
from regrag.corpus.parse import _atomic_write_text
from regrag.eval.metrics import (
    ABLATION_CONFIGS,
    DEFAULT_QUESTIONS_PATH,
    ConfigMetrics,
    GateVerdict,
    QuestionPrediction,
    QuestionRecord,
    compute_config_metrics,
    evaluate_gate,
    extract_numeric_candidates,
    fixed_hit_matches_gold,
    load_questions,
)
from regrag.index.build import DEFAULT_INDEX_DIR
from regrag.retrieve import VALID_CONFIGS, HybridRetriever, RetrievalConfig, RetrievalResult

DEFAULT_PINNED_PREDICTIONS_PATH = Path(__file__).with_name("pinned_predictions.jsonl")
DEFAULT_PINNED_RESULTS_PATH = Path(__file__).with_name("pinned_results.json")

_VALID_MODES = frozenset({"auto", "live", "pinned"})


class EvalError(RuntimeError):
    """Raised when evaluation inputs, pinned integrity digests, or modes are invalid."""


@dataclass(frozen=True)
class EvalRunReport:
    """Complete evaluation run output including metrics, digests, and gate verdict."""

    mode: str
    split: str
    questions_count: int
    questions_sha256: str
    predictions_sha256: str
    metrics_by_config: dict[str, ConfigMetrics]
    gate_verdict: GateVerdict
    duration_s: float


@dataclass(frozen=True)
class NegativeControlOutcome:
    """Result of a single mandatory negative-control gate experiment."""

    name: str
    passed: bool
    mutation_precondition: bool
    gate_verdict: GateVerdict
    detail: str


@dataclass(frozen=True)
class NegativeGateReport:
    """Aggregate report of all negative-control gate checks."""

    passed: bool
    split: str
    controls: tuple[NegativeControlOutcome, ...]


def _resolve_mode(mode: str, index_dir: Path, retriever: HybridRetriever | None) -> str:
    if mode not in _VALID_MODES:
        raise EvalError(f"Unsupported eval mode {mode!r}; expected one of {sorted(_VALID_MODES)}")
    if mode != "auto":
        return mode
    if retriever is not None:
        return "live"
    if (index_dir / "index.sqlite").is_file() and (index_dir / "index_meta.json").is_file():
        return "live"
    return "pinned"


def _prediction_from_retrieval(
    question: QuestionRecord,
    result: RetrievalResult,
) -> QuestionPrediction:
    hits = result.hits
    fixed_matched = (
        tuple(h.chunk_id for h in hits if fixed_hit_matches_gold(h, question))
        if result.config == "bm25_fixed"
        else ()
    )
    cited_hits = () if result.abstained else hits[:2]
    extracted_numbers = (
        extract_numeric_candidates("\n".join(h.text for h in cited_hits)) if cited_hits else ()
    )
    return QuestionPrediction(
        question_id=question.question_id,
        config=result.config,
        abstained=result.abstained,
        abstention_reason=result.abstention_reason,
        retrieved_chunk_ids=tuple(h.chunk_id for h in hits),
        retrieved_clause_ids=tuple(h.clause_id for h in hits),
        retrieved_doc_ids=tuple(h.doc_id for h in hits),
        retrieved_years=tuple(h.year for h in hits),
        retrieved_section_kinds=tuple(h.section_kind for h in hits),
        retrieved_page_ranges=tuple((h.page_start, h.page_end) for h in hits),
        retrieved_fixed_matched_gold_ids=fixed_matched,
        cited_chunk_ids=tuple(c.chunk_id for c in cited_hits),
        cited_clause_ids=tuple(c.clause_id for c in cited_hits),
        cited_doc_ids=tuple(c.doc_id for c in cited_hits),
        cited_years=tuple(c.year for c in cited_hits),
        cited_section_kinds=tuple(c.section_kind for c in cited_hits),
        extracted_numbers=extracted_numbers,
        answer_text=None,
        latency_ms=float(result.latency_ms),
        cost_usd=0.0,
    )


def _prediction_to_dict(pred: QuestionPrediction) -> dict[str, Any]:
    payload = asdict(pred)
    payload["answer_text"] = None
    return payload


def _prediction_from_dict(raw: Mapping[str, Any]) -> QuestionPrediction:
    try:
        return QuestionPrediction(
            question_id=str(raw["question_id"]),
            config=str(raw["config"]),
            abstained=bool(raw["abstained"]),
            abstention_reason=(
                str(raw["abstention_reason"]) if raw.get("abstention_reason") is not None else None
            ),
            retrieved_chunk_ids=tuple(str(x) for x in raw["retrieved_chunk_ids"]),
            retrieved_clause_ids=tuple(str(x) for x in raw["retrieved_clause_ids"]),
            retrieved_doc_ids=tuple(str(x) for x in raw["retrieved_doc_ids"]),
            retrieved_years=tuple(int(x) for x in raw["retrieved_years"]),
            retrieved_section_kinds=tuple(str(x) for x in raw["retrieved_section_kinds"]),
            retrieved_page_ranges=tuple(
                (int(r[0]), int(r[1])) for r in raw["retrieved_page_ranges"]
            ),
            retrieved_fixed_matched_gold_ids=tuple(
                str(x) for x in raw["retrieved_fixed_matched_gold_ids"]
            ),
            cited_chunk_ids=tuple(str(x) for x in raw["cited_chunk_ids"]),
            cited_clause_ids=tuple(str(x) for x in raw["cited_clause_ids"]),
            cited_doc_ids=tuple(str(x) for x in raw["cited_doc_ids"]),
            cited_years=tuple(int(x) for x in raw["cited_years"]),
            cited_section_kinds=tuple(str(x) for x in raw["cited_section_kinds"]),
            extracted_numbers=tuple(
                (float(item[0]), str(item[1]) if item[1] is not None else None)
                for item in raw["extracted_numbers"]
            ),
            answer_text=None,
            latency_ms=float(raw.get("latency_ms", 0.0)),
            cost_usd=float(raw.get("cost_usd", 0.0)),
        )
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise EvalError(f"Malformed prediction record: {exc}") from exc


def _serialize_predictions_jsonl(
    predictions_by_config: Mapping[str, Sequence[QuestionPrediction]],
) -> str:
    lines: list[str] = []
    for cfg in ABLATION_CONFIGS:
        for pred in predictions_by_config.get(cfg, ()):
            lines.append(json.dumps(_prediction_to_dict(pred), sort_keys=True))
    return "\n".join(lines) + ("\n" if lines else "")


def _collect_live_predictions(
    questions: Sequence[QuestionRecord],
    *,
    index_dir: Path,
    retriever: HybridRetriever | None,
    answer_engine: AnswerEngine | None,
) -> dict[str, list[QuestionPrediction]]:
    if retriever is None and not (
        (index_dir / "index.sqlite").is_file() and (index_dir / "index_meta.json").is_file()
    ):
        raise EvalError(f"Live mode requested but index files missing under {index_dir}")

    preds_by_config: dict[str, list[QuestionPrediction]] = {cfg: [] for cfg in ABLATION_CONFIGS}
    with contextlib.ExitStack() as stack:
        active_retriever = (
            retriever
            if retriever is not None
            else stack.enter_context(HybridRetriever(index_dir))
        )
        active_engine = (
            answer_engine if answer_engine is not None else AnswerEngine(active_retriever)
        )

        for q in questions:
            bm25_clause_result: RetrievalResult | None = None
            for cfg in VALID_CONFIGS:
                cfg_typed: RetrievalConfig = cfg  # type: ignore[assignment]
                ret_res = active_retriever.retrieve(
                    q.question,
                    config=cfg_typed,
                    top_k=10,
                    year=q.year,
                    doc_type=q.doc_type,
                )
                preds_by_config[cfg].append(_prediction_from_retrieval(q, ret_res))
                if cfg == "bm25_clause":
                    bm25_clause_result = ret_res

            assert bm25_clause_result is not None
            ans_res = active_engine.answer(
                q.question,
                mode="extractive",
                config="bm25_clause",
                top_k=5,
                year=q.year,
                doc_type=q.doc_type,
                retrieval_result=bm25_clause_result,
            )
            preds_by_config["extractive"].append(
                QuestionPrediction(
                    question_id=q.question_id,
                    config="extractive",
                    abstained=ans_res.abstained,
                    abstention_reason=ans_res.abstention_reason,
                    retrieved_chunk_ids=tuple(h.chunk_id for h in bm25_clause_result.hits),
                    retrieved_clause_ids=tuple(h.clause_id for h in bm25_clause_result.hits),
                    retrieved_doc_ids=tuple(h.doc_id for h in bm25_clause_result.hits),
                    retrieved_years=tuple(h.year for h in bm25_clause_result.hits),
                    retrieved_section_kinds=tuple(
                        h.section_kind for h in bm25_clause_result.hits
                    ),
                    retrieved_page_ranges=tuple(
                        (h.page_start, h.page_end) for h in bm25_clause_result.hits
                    ),
                    retrieved_fixed_matched_gold_ids=(),
                    cited_chunk_ids=tuple(c.chunk_id for c in ans_res.citations),
                    cited_clause_ids=tuple(c.clause_id for c in ans_res.citations),
                    cited_doc_ids=tuple(c.doc_id for c in ans_res.citations),
                    cited_years=tuple(c.year for c in ans_res.citations),
                    cited_section_kinds=tuple(c.section_kind for c in ans_res.citations),
                    extracted_numbers=(
                        () if ans_res.abstained else extract_numeric_candidates(ans_res.answer)
                    ),
                    answer_text=None,
                    latency_ms=float(bm25_clause_result.latency_ms + ans_res.latency_ms),
                    cost_usd=float(ans_res.cost_usd),
                )
            )
    return preds_by_config


def _load_pinned_predictions(
    questions: Sequence[QuestionRecord],
    *,
    questions_path: Path,
    pinned_predictions_path: Path,
    pinned_results_path: Path,
) -> tuple[str, str, dict[str, list[QuestionPrediction]]]:
    for required in (questions_path, pinned_predictions_path, pinned_results_path):
        if not required.is_file():
            raise EvalError(f"Missing pinned evaluation artifact: {required}")

    try:
        meta = json.loads(pinned_results_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvalError(f"Could not read pinned results ({pinned_results_path}): {exc}") from exc

    if not isinstance(meta, dict):
        raise EvalError(f"Invalid pinned results root in {pinned_results_path}")

    expected_q_sha = meta.get("questions_sha256")
    expected_p_sha = meta.get("predictions_sha256")
    if not isinstance(expected_q_sha, str) or not isinstance(expected_p_sha, str):
        raise EvalError(f"Missing SHA-256 digests in {pinned_results_path}")

    actual_q_sha = compute_sha256(questions_path)
    actual_p_sha = compute_sha256(pinned_predictions_path)
    if actual_q_sha != expected_q_sha:
        raise EvalError(
            f"questions_sha256 mismatch: expected {expected_q_sha}, got {actual_q_sha}"
        )
    if actual_p_sha != expected_p_sha:
        raise EvalError(
            f"predictions_sha256 mismatch: expected {expected_p_sha}, got {actual_p_sha}"
        )

    split_ids = {q.question_id for q in questions}
    preds_by_config: dict[str, list[QuestionPrediction]] = {cfg: [] for cfg in ABLATION_CONFIGS}
    try:
        raw_lines = pinned_predictions_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvalError(
            f"Could not read pinned predictions ({pinned_predictions_path}): {exc}"
        ) from exc

    for line_num, line in enumerate(raw_lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise EvalError(
                f"Invalid JSON in {pinned_predictions_path} line {line_num}: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise EvalError(f"Expected JSON object in {pinned_predictions_path} line {line_num}")
        pred = _prediction_from_dict(payload)
        if pred.config in preds_by_config and pred.question_id in split_ids:
            preds_by_config[pred.config].append(pred)

    for cfg in ABLATION_CONFIGS:
        if len(preds_by_config[cfg]) != len(questions):
            raise EvalError(
                f"Pinned predictions for config {cfg!r} contain {len(preds_by_config[cfg])} "
                f"records for split, expected {len(questions)}"
            )

    return actual_q_sha, actual_p_sha, preds_by_config


def _report_to_json_dict(report: EvalRunReport) -> dict[str, Any]:
    return {
        "mode": report.mode,
        "split": report.split,
        "questions_count": report.questions_count,
        "questions_sha256": report.questions_sha256,
        "predictions_sha256": report.predictions_sha256,
        "metrics_by_config": {cfg: asdict(m) for cfg, m in report.metrics_by_config.items()},
        "gate_verdict": asdict(report.gate_verdict),
        "duration_s": report.duration_s,
    }


def _collect_predictions_and_metrics(
    *,
    questions_path: Path,
    index_dir: Path,
    pinned_predictions_path: Path,
    pinned_results_path: Path,
    mode: str,
    split: str,
    retriever: HybridRetriever | None,
    answer_engine: AnswerEngine | None,
) -> tuple[
    str,
    tuple[QuestionRecord, ...],
    str,
    str,
    str | None,
    dict[str, list[QuestionPrediction]],
    dict[str, ConfigMetrics],
]:
    target_split = None if split == "all" else split
    try:
        questions = load_questions(questions_path, split=target_split)
    except ValueError as exc:
        raise EvalError(str(exc)) from exc

    resolved_mode = _resolve_mode(mode, index_dir, retriever)
    if resolved_mode == "live":
        q_sha = compute_sha256(questions_path)
        preds_by_config = _collect_live_predictions(
            questions,
            index_dir=index_dir,
            retriever=retriever,
            answer_engine=answer_engine,
        )
        preds_jsonl = _serialize_predictions_jsonl(preds_by_config)
        p_sha = hashlib.sha256(preds_jsonl.encode("utf-8")).hexdigest()
    else:
        q_sha, p_sha, preds_by_config = _load_pinned_predictions(
            questions,
            questions_path=questions_path,
            pinned_predictions_path=pinned_predictions_path,
            pinned_results_path=pinned_results_path,
        )
        preds_jsonl = None

    metrics_by_config = {
        cfg: compute_config_metrics(questions, preds_by_config[cfg], config=cfg)
        for cfg in ABLATION_CONFIGS
    }
    return resolved_mode, questions, q_sha, p_sha, preds_jsonl, preds_by_config, metrics_by_config


def run_eval(
    questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
    index_dir: Path | str = DEFAULT_INDEX_DIR,
    pinned_predictions_path: Path | str = DEFAULT_PINNED_PREDICTIONS_PATH,
    pinned_results_path: Path | str = DEFAULT_PINNED_RESULTS_PATH,
    *,
    mode: str = "auto",
    split: str = "test",
    write_pinned: bool = False,
    output_path: Path | str | None = None,
    retriever: HybridRetriever | None = None,
    answer_engine: AnswerEngine | None = None,
) -> EvalRunReport:
    """Run deterministic 6-config ablation evaluation in live or SHA-verified pinned mode."""
    t0 = time.perf_counter()
    q_path = Path(questions_path)
    idx_dir = Path(index_dir)
    p_preds_path = Path(pinned_predictions_path)
    p_res_path = Path(pinned_results_path)

    (
        resolved_mode,
        questions,
        q_sha,
        p_sha,
        preds_jsonl,
        _,
        metrics_by_config,
    ) = _collect_predictions_and_metrics(
        questions_path=q_path,
        index_dir=idx_dir,
        pinned_predictions_path=p_preds_path,
        pinned_results_path=p_res_path,
        mode=mode,
        split=split,
        retriever=retriever,
        answer_engine=answer_engine,
    )

    gate_verdict = evaluate_gate(
        metrics_by_config,
        candidate_config="extractive",
        baseline_config="bm25_fixed",
        split=split,
    )
    report = EvalRunReport(
        mode=resolved_mode,
        split=split,
        questions_count=len(questions),
        questions_sha256=q_sha,
        predictions_sha256=p_sha,
        metrics_by_config=metrics_by_config,
        gate_verdict=gate_verdict,
        duration_s=max(0.0, time.perf_counter() - t0),
    )

    if write_pinned:
        if resolved_mode != "live" or preds_jsonl is None:
            raise EvalError("write_pinned=True is only supported in live mode")
        p_preds_path.parent.mkdir(parents=True, exist_ok=True)
        p_res_path.parent.mkdir(parents=True, exist_ok=True)
        written_p_sha = _atomic_write_text(p_preds_path, preds_jsonl)
        assert written_p_sha == p_sha
        _atomic_write_text(
            p_res_path,
            json.dumps(_report_to_json_dict(report), indent=2, sort_keys=True) + "\n",
        )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".md":
            _atomic_write_text(out, format_ablation_markdown(report) + "\n")
        else:
            _atomic_write_text(
                out,
                json.dumps(_report_to_json_dict(report), indent=2, sort_keys=True) + "\n",
            )

    return report


def format_ablation_markdown(report: EvalRunReport) -> str:
    """Format the 6-row ablation table, gate verdict, and 6-row gate check table in Markdown."""
    lines = [
        f"## Evaluation Ablation ({report.split}, mode={report.mode}, n={report.questions_count})",
        "",
        "| Config | recall@5 | nDCG@10 | citation P/R | numeric acc | abstain P/R | ver conf | ms/q | $/1k |",  # noqa: E501
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cfg in ABLATION_CONFIGS:
        m = report.metrics_by_config[cfg]
        lines.append(
            f"| `{cfg}` | {m.recall_at_5:.3f} | {m.ndcg_at_10:.3f} | "
            f"{m.citation_precision:.3f} / {m.citation_recall:.3f} | "
            f"{m.numeric_exact_match:.3f} | "
            f"{m.abstention_precision:.3f} / {m.abstention_recall:.3f} | "
            f"{m.version_confusion_rate:.3f} | {m.mean_latency_ms:.1f} | "
            f"${m.cost_per_1k_queries_usd:.2f} |"
        )

    verdict_label = "PASS" if report.gate_verdict.passed else "FAIL"
    lines.extend(
        [
            "",
            f"**GATE VERDICT: {verdict_label}** (`{report.gate_verdict.candidate_config}` vs `{report.gate_verdict.baseline_config}` on `{report.gate_verdict.split}`)",  # noqa: E501
            "",
            "| Check | Status | Actual | Threshold | Detail |",
            "| --- | --- | ---: | ---: | --- |",
        ]
    )
    for chk in report.gate_verdict.checks:
        status = "PASS" if chk.passed else "FAIL"
        lines.append(
            f"| `{chk.name}` | {status} | {chk.actual:.4f} | {chk.threshold:.4f} | {chk.detail} |"
        )

    return "\n".join(lines)


def _swap_year_str(text: str) -> str:
    return text.replace("2024", "__YR2025__").replace("2025", "2024").replace("__YR2025__", "2025")


def _sabotage_version_predictions(
    questions: Sequence[QuestionRecord],
    preds: Sequence[QuestionPrediction],
) -> list[QuestionPrediction]:
    q_by_id = {q.question_id: q for q in questions}
    sabotaged: list[QuestionPrediction] = []
    for pred in preds:
        q = q_by_id[pred.question_id]
        if q.category == "version_sensitive" and q.answerable:
            swapped_years = tuple(
                2025 if y == 2024 else (2024 if y == 2025 else y) for y in pred.cited_years
            )
            sabotaged.append(
                replace(
                    pred,
                    cited_years=swapped_years,
                    cited_doc_ids=tuple(_swap_year_str(d) for d in pred.cited_doc_ids),
                    cited_chunk_ids=tuple(_swap_year_str(c) for c in pred.cited_chunk_ids),
                )
            )
        else:
            sabotaged.append(pred)
    return sabotaged


def run_gate_negative(
    questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
    index_dir: Path | str = DEFAULT_INDEX_DIR,
    pinned_predictions_path: Path | str = DEFAULT_PINNED_PREDICTIONS_PATH,
    pinned_results_path: Path | str = DEFAULT_PINNED_RESULTS_PATH,
    *,
    mode: str = "auto",
    split: str = "test",
    retriever: HybridRetriever | None = None,
    answer_engine: AnswerEngine | None = None,
) -> NegativeGateReport:
    """Verify that degraded baseline and version-blind sabotage controls both fail the gate."""
    (
        _,
        questions,
        _,
        _,
        _,
        preds_by_config,
        metrics_by_config,
    ) = _collect_predictions_and_metrics(
        questions_path=Path(questions_path),
        index_dir=Path(index_dir),
        pinned_predictions_path=Path(pinned_predictions_path),
        pinned_results_path=Path(pinned_results_path),
        mode=mode,
        split=split,
        retriever=retriever,
        answer_engine=answer_engine,
    )

    baseline_config = "bm25_fixed"
    base_precond = baseline_config == "bm25_fixed" and baseline_config in metrics_by_config
    base_verdict = evaluate_gate(
        metrics_by_config,
        candidate_config="bm25_fixed",
        baseline_config=baseline_config,
        split=split,
    )
    ctrl_baseline = NegativeControlOutcome(
        name="bm25_fixed_as_candidate",
        passed=base_precond and not base_verdict.passed,
        mutation_precondition=base_precond,
        gate_verdict=base_verdict,
        detail=f"precondition={base_precond}, gate_passed={base_verdict.passed}",
    )

    sabotaged_preds = _sabotage_version_predictions(questions, preds_by_config["extractive"])
    sabotaged_metrics = compute_config_metrics(questions, sabotaged_preds, config="extractive")
    sabotage_precond = sabotaged_metrics.version_confusion_rate > 0.0
    sabotaged_map = {**metrics_by_config, "extractive": sabotaged_metrics}
    sabotage_verdict = evaluate_gate(
        sabotaged_map,
        candidate_config="extractive",
        baseline_config="bm25_fixed",
        split=split,
    )
    ctrl_sabotage = NegativeControlOutcome(
        name="version_blind_sabotage",
        passed=sabotage_precond and not sabotage_verdict.passed,
        mutation_precondition=sabotage_precond,
        gate_verdict=sabotage_verdict,
        detail=(
            f"version_confusion_rate={sabotaged_metrics.version_confusion_rate:.4f}, "
            f"precondition={sabotage_precond}, gate_passed={sabotage_verdict.passed}"
        ),
    )

    controls = (ctrl_baseline, ctrl_sabotage)
    return NegativeGateReport(
        passed=all(ctrl.passed for ctrl in controls),
        split=split,
        controls=controls,
    )


__all__ = [
    "DEFAULT_PINNED_PREDICTIONS_PATH",
    "DEFAULT_PINNED_RESULTS_PATH",
    "DEFAULT_QUESTIONS_PATH",
    "EvalError",
    "EvalRunReport",
    "NegativeControlOutcome",
    "NegativeGateReport",
    "format_ablation_markdown",
    "run_eval",
    "run_gate_negative",
]
