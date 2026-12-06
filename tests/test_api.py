"""Offline contract, security, telemetry, reload, and UI tests for Phase P4 FastAPI service."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client import CONTENT_TYPE_LATEST
from prometheus_client.parser import text_string_to_metric_families

from regrag import serve as serve_mod
from regrag.answer import (
    AnswerError,
    CitationVerificationError,
    LLMResponse,
    MissingCredentialsError,
)
from regrag.corpus.parse import ClauseRecord, CleanedPage
from regrag.eval.metrics import (
    ABLATION_CONFIGS,
    QuestionPrediction,
    compute_config_metrics,
    evaluate_gate,
    load_questions,
)
from regrag.eval.run import run_eval
from regrag.index import IndexIntegrityError, build_index
from regrag.retrieve import VersionLeakageError
from regrag.serve import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    MAX_QUESTION_LENGTH,
    MAX_YEAR,
    MIN_YEAR,
    RELOAD_TOKEN_ENV,
    CitationResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ReadyResponse,
    ReloadResponse,
    ServiceError,
    ServiceState,
    create_app,
    run_server,
    verify_startup_environment,
)


class _TopicEncoder:
    """Deterministic offline 6D encoder matching retrieval topic dimensions."""

    def __init__(self) -> None:
        self.model_name = "stub/api-topic-6d"
        self.dimension = 6

    def _encode_text(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.zeros(self.dimension, dtype=np.float32)
        if any(tok in lower for tok in ("mass", "weight", "798kg", "798 kg", "800kg", "800 kg")):
            vec[0] += 1.0
        if any(tok in lower for tok in ("wing", "flexibility", "deflect", "3.15.17")):
            vec[1] += 1.0
        if any(tok in lower for tok in ("pit", "speed", "80 km/h", "34.7")):
            vec[2] += 1.0
        if any(tok in lower for tok in ("halo", "cockpit", "safety", "titanium")):
            vec[3] += 1.0
        if float(np.linalg.norm(vec)) == 0.0:
            vec[5] = 1.0
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_text(t) for t in items]).astype(np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_text(t) for t in items]).astype(np.float32)


class _MappingReranker:
    """Deterministic offline cross-encoder reranker stub."""

    def __init__(self, *, model_name: str = "stub/api-reranker") -> None:
        self.model_name = model_name

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        q_tokens = {tok for tok in re.findall(r"[a-z0-9]+", query.lower()) if len(tok) > 2}
        scores: list[float] = []
        for passage in passages:
            p_tokens = set(re.findall(r"[a-z0-9]+", passage.lower()))
            overlap = len(q_tokens & p_tokens)
            scores.append(float(overlap) if overlap > 0 else -5.0)
        return scores


class _StubLLMClient:
    """Mock LLM client supporting valid citations, fabricated citations, or raised errors."""

    def __init__(
        self,
        *,
        provider: str,
        model_name: str,
        reply_text: str | None = None,
        error: Exception | None = None,
        cost_usd: float = 0.0012,
    ) -> None:
        self._provider = provider
        self._model_name = model_name
        self._reply_text = reply_text
        self._error = error
        self._cost_usd = cost_usd

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        del system_prompt
        if self._error is not None:
            raise self._error
        if self._reply_text is not None:
            text = self._reply_text
        else:
            match = re.search(r"\[([^\[\]\n]+::[^\[\]\n]+)\]", user_prompt)
            cid = match.group(1) if match else "unknown"
            text = f"According to [{cid}], the regulated minimum mass applies."
        return LLMResponse(
            text=text,
            prompt_tokens=120,
            completion_tokens=24,
            cost_usd=self._cost_usd,
            latency_ms=4.5,
        )


def _write_synthetic_corpus(
    base_dir: Path,
    *,
    extra_clauses: Sequence[ClauseRecord] = (),
) -> tuple[Path, Path, _TopicEncoder, _MappingReranker]:
    corpus_dir = base_dir / "corpus"
    processed_dir = base_dir / "processed"
    index_dir = base_dir / "index"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    shas = {
        "fia_2024_technical": "1" * 64,
        "fia_2025_technical": "2" * 64,
        "fia_2024_sporting": "3" * 64,
        "fia_2025_sporting": "4" * 64,
    }
    manifest_payload = {
        "manifest_version": 1,
        "corpus_name": "fia-f1-api-test",
        "documents": [
            {
                "doc_id": "fia_2024_technical",
                "year": 2024,
                "doc_type": "technical",
                "issue": "Issue 8",
                "published_date": "2024-10-17",
                "title": "2024 Technical Regulations",
                "filename": "fia_2024_technical.pdf",
                "url": "https://example.com/2024_tech.pdf",
                "sha256": shas["fia_2024_technical"],
                "expected_bytes": 1000,
                "expected_pages": 2,
            },
            {
                "doc_id": "fia_2025_technical",
                "year": 2025,
                "doc_type": "technical",
                "issue": "Issue 3",
                "published_date": "2025-04-07",
                "title": "2025 Technical Regulations",
                "filename": "fia_2025_technical.pdf",
                "url": "https://example.com/2025_tech.pdf",
                "sha256": shas["fia_2025_technical"],
                "expected_bytes": 1000,
                "expected_pages": 2,
            },
            {
                "doc_id": "fia_2024_sporting",
                "year": 2024,
                "doc_type": "sporting",
                "issue": "Issue 7",
                "published_date": "2024-07-31",
                "title": "2024 Sporting Regulations",
                "filename": "fia_2024_sporting.pdf",
                "url": "https://example.com/2024_sport.pdf",
                "sha256": shas["fia_2024_sporting"],
                "expected_bytes": 1000,
                "expected_pages": 1,
            },
            {
                "doc_id": "fia_2025_sporting",
                "year": 2025,
                "doc_type": "sporting",
                "issue": "Issue 5",
                "published_date": "2025-04-30",
                "title": "2025 Sporting Regulations",
                "filename": "fia_2025_sporting.pdf",
                "url": "https://example.com/2025_sport.pdf",
                "sha256": shas["fia_2025_sporting"],
                "expected_bytes": 1000,
                "expected_pages": 1,
            },
        ],
    }
    manifest_path = corpus_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    clauses: list[ClauseRecord] = [
        ClauseRecord(
            chunk_id="fia_2024_technical::normative::4.1",
            doc_id="fia_2024_technical",
            year=2024,
            doc_type="technical",
            article="Article 4",
            clause_id="4.1",
            parent_clause_id=None,
            breadcrumb="Article 4 > 4.1 Minimum mass",
            text="4.1 The minimum mass of the car, without fuel, must not be less than 798kg.",
            tables_markdown=("| Parameter | Limit |\n| --- | --- |\n| Minimum mass | 798 kg |",),
            cross_refs=(),
            page_start=12,
            page_end=12,
            section_kind="normative",
            has_diagram=False,
            source_sha256=shas["fia_2024_technical"],
        ),
        ClauseRecord(
            chunk_id="fia_2025_technical::normative::4.1",
            doc_id="fia_2025_technical",
            year=2025,
            doc_type="technical",
            article="Article 4",
            clause_id="4.1",
            parent_clause_id=None,
            breadcrumb="Article 4 > 4.1 Minimum mass",
            text="4.1 The minimum mass of the car, without fuel, must not be less than 800kg.",
            tables_markdown=("| Parameter | Limit |\n| --- | --- |\n| Minimum mass | 800 kg |",),
            cross_refs=(),
            page_start=12,
            page_end=12,
            section_kind="normative",
            has_diagram=False,
            source_sha256=shas["fia_2025_technical"],
        ),
        ClauseRecord(
            chunk_id="fia_2024_technical::amendment_preview::App.6",
            doc_id="fia_2024_technical",
            year=2024,
            doc_type="technical",
            article="Appendix 6",
            clause_id="App.6",
            parent_clause_id=None,
            breadcrumb="Appendix 6 > Approved Changes",
            text="Draft future change: minimum mass increases to 800kg for next season.",
            tables_markdown=(),
            cross_refs=(),
            page_start=178,
            page_end=178,
            section_kind="amendment_preview",
            has_diagram=False,
            source_sha256=shas["fia_2024_technical"],
        ),
        ClauseRecord(
            chunk_id="fia_2024_sporting::normative::34.7",
            doc_id="fia_2024_sporting",
            year=2024,
            doc_type="sporting",
            article="Article 34",
            clause_id="34.7",
            parent_clause_id="34",
            breadcrumb="Article 34 > 34.7 Pit lane speed limit",
            text=(
                "34.7 A pit lane speed limit of 80 km/h will be enforced "
                "throughout the Competition."
            ),
            tables_markdown=(),
            cross_refs=(),
            page_start=40,
            page_end=40,
            section_kind="normative",
            has_diagram=False,
            source_sha256=shas["fia_2024_sporting"],
        ),
        ClauseRecord(
            chunk_id="fia_2025_sporting::normative::34.7",
            doc_id="fia_2025_sporting",
            year=2025,
            doc_type="sporting",
            article="Article 34",
            clause_id="34.7",
            parent_clause_id="34",
            breadcrumb="Article 34 > 34.7 Pit lane speed limit",
            text="34.7 A pit lane speed limit of 80 km/h applies unless reduced to 60 km/h.",
            tables_markdown=(),
            cross_refs=(),
            page_start=41,
            page_end=41,
            section_kind="normative",
            has_diagram=False,
            source_sha256=shas["fia_2025_sporting"],
        ),
        *extra_clauses,
    ]
    pages = [
        CleanedPage(
            doc_id="fia_2024_technical",
            year=2024,
            doc_type="technical",
            page_num=12,
            section_kind="normative",
            text="4.1 The minimum mass of the car, without fuel, must not be less than 798kg.",
            tables_markdown=(),
            has_diagram=False,
            source_sha256=shas["fia_2024_technical"],
        ),
        CleanedPage(
            doc_id="fia_2025_technical",
            year=2025,
            doc_type="technical",
            page_num=12,
            section_kind="normative",
            text="4.1 The minimum mass of the car, without fuel, must not be less than 800kg.",
            tables_markdown=(),
            has_diagram=False,
            source_sha256=shas["fia_2025_technical"],
        ),
        CleanedPage(
            doc_id="fia_2024_sporting",
            year=2024,
            doc_type="sporting",
            page_num=40,
            section_kind="normative",
            text="34.7 A pit lane speed limit of 80 km/h will be enforced.",
            tables_markdown=(),
            has_diagram=False,
            source_sha256=shas["fia_2024_sporting"],
        ),
        CleanedPage(
            doc_id="fia_2025_sporting",
            year=2025,
            doc_type="sporting",
            page_num=41,
            section_kind="normative",
            text="34.7 A pit lane speed limit of 80 km/h applies unless reduced to 60 km/h.",
            tables_markdown=(),
            has_diagram=False,
            source_sha256=shas["fia_2025_sporting"],
        ),
    ]

    clauses_path = processed_dir / "clauses.jsonl"
    pages_path = processed_dir / "pages.jsonl"
    clauses_path.write_text(
        "".join(json.dumps(asdict(c), sort_keys=True) + "\n" for c in clauses),
        encoding="utf-8",
    )
    pages_path.write_text(
        "".join(json.dumps(asdict(p), sort_keys=True) + "\n" for p in pages),
        encoding="utf-8",
    )
    summary_path = processed_dir / "parse_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "manifest_sha256": manifest_sha,
                "clauses_sha256": hashlib.sha256(clauses_path.read_bytes()).hexdigest(),
                "pages_sha256": hashlib.sha256(pages_path.read_bytes()).hexdigest(),
                "total_clauses": len(clauses),
                "total_pages": len(pages),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    encoder = _TopicEncoder()
    reranker = _MappingReranker()
    build_index(
        processed_dir=processed_dir,
        manifest_path=manifest_path,
        index_dir=index_dir,
        encoder=encoder,
    )
    return index_dir, manifest_path, encoder, reranker


def _write_synthetic_pinned_eval(base_dir: Path) -> tuple[Path, Path, Path]:
    eval_dir = base_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    q_dst = eval_dir / "questions.jsonl"
    p_dst = eval_dir / "pinned_predictions.jsonl"
    r_dst = eval_dir / "pinned_results.json"

    question_rows: list[dict[str, Any]] = [
        {
            "question_id": "q_syn_001",
            "split": "test",
            "category": "numeric",
            "question": "What is the minimum mass of the car in 2024?",
            "year": 2024,
            "doc_type": "technical",
            "answerable": True,
            "gold_chunk_ids": ["fia_2024_technical::normative::4.1"],
            "gold_clause_ids": ["4.1"],
            "gold_doc_ids": ["fia_2024_technical"],
            "gold_page_ranges": [[12, 12]],
            "expected_number": 798.0,
            "expected_unit": "kg",
            "tolerance": 0.0,
            "notes": "Synthetic numeric test fixture.",
        },
        {
            "question_id": "q_syn_002",
            "split": "test",
            "category": "version_sensitive",
            "question": "What is the minimum mass of the car in 2025?",
            "year": 2025,
            "doc_type": "technical",
            "answerable": True,
            "gold_chunk_ids": ["fia_2025_technical::normative::4.1"],
            "gold_clause_ids": ["4.1"],
            "gold_doc_ids": ["fia_2025_technical"],
            "gold_page_ranges": [[12, 12]],
            "expected_number": 800.0,
            "expected_unit": "kg",
            "tolerance": 0.0,
            "notes": "Synthetic version-sensitive test fixture.",
        },
        {
            "question_id": "q_syn_003",
            "split": "test",
            "category": "unanswerable",
            "question": "What is the minimum mass of the car in 2026?",
            "year": 2026,
            "doc_type": None,
            "answerable": False,
            "gold_chunk_ids": [],
            "gold_clause_ids": [],
            "gold_doc_ids": [],
            "gold_page_ranges": [],
            "expected_number": None,
            "expected_unit": None,
            "tolerance": None,
            "notes": "Synthetic unanswerable test fixture.",
        },
    ]
    q_dst.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in question_rows),
        encoding="utf-8",
    )

    preds_by_config: dict[str, list[QuestionPrediction]] = {cfg: [] for cfg in ABLATION_CONFIGS}
    for cfg in ABLATION_CONFIGS:
        if cfg == "bm25_fixed":
            preds_by_config[cfg] = [
                QuestionPrediction(
                    question_id="q_syn_001",
                    config=cfg,
                    abstained=False,
                    abstention_reason=None,
                    retrieved_chunk_ids=("fia_2024_technical::fixed::0",),
                    retrieved_clause_ids=("fixed_0",),
                    retrieved_doc_ids=("fia_2024_technical",),
                    retrieved_years=(2024,),
                    retrieved_section_kinds=("normative",),
                    retrieved_page_ranges=((1, 1),),
                    retrieved_fixed_matched_gold_ids=(),
                    cited_chunk_ids=("fia_2024_technical::fixed::0",),
                    cited_clause_ids=("fixed_0",),
                    cited_doc_ids=("fia_2024_technical",),
                    cited_years=(2024,),
                    cited_section_kinds=("normative",),
                    extracted_numbers=(),
                    answer_text=None,
                    latency_ms=1.0,
                    cost_usd=0.0,
                ),
                QuestionPrediction(
                    question_id="q_syn_002",
                    config=cfg,
                    abstained=False,
                    abstention_reason=None,
                    retrieved_chunk_ids=("fia_2025_technical::fixed::0",),
                    retrieved_clause_ids=("fixed_0",),
                    retrieved_doc_ids=("fia_2025_technical",),
                    retrieved_years=(2025,),
                    retrieved_section_kinds=("normative",),
                    retrieved_page_ranges=((1, 1),),
                    retrieved_fixed_matched_gold_ids=(),
                    cited_chunk_ids=("fia_2025_technical::fixed::0",),
                    cited_clause_ids=("fixed_0",),
                    cited_doc_ids=("fia_2025_technical",),
                    cited_years=(2025,),
                    cited_section_kinds=("normative",),
                    extracted_numbers=(),
                    answer_text=None,
                    latency_ms=1.0,
                    cost_usd=0.0,
                ),
                QuestionPrediction(
                    question_id="q_syn_003",
                    config=cfg,
                    abstained=False,
                    abstention_reason=None,
                    retrieved_chunk_ids=(),
                    retrieved_clause_ids=(),
                    retrieved_doc_ids=(),
                    retrieved_years=(),
                    retrieved_section_kinds=(),
                    retrieved_page_ranges=(),
                    retrieved_fixed_matched_gold_ids=(),
                    cited_chunk_ids=(),
                    cited_clause_ids=(),
                    cited_doc_ids=(),
                    cited_years=(),
                    cited_section_kinds=(),
                    extracted_numbers=(),
                    answer_text=None,
                    latency_ms=1.0,
                    cost_usd=0.0,
                ),
            ]
        else:
            preds_by_config[cfg] = [
                QuestionPrediction(
                    question_id="q_syn_001",
                    config=cfg,
                    abstained=False,
                    abstention_reason=None,
                    retrieved_chunk_ids=("fia_2024_technical::normative::4.1",),
                    retrieved_clause_ids=("4.1",),
                    retrieved_doc_ids=("fia_2024_technical",),
                    retrieved_years=(2024,),
                    retrieved_section_kinds=("normative",),
                    retrieved_page_ranges=((12, 12),),
                    retrieved_fixed_matched_gold_ids=(),
                    cited_chunk_ids=("fia_2024_technical::normative::4.1",),
                    cited_clause_ids=("4.1",),
                    cited_doc_ids=("fia_2024_technical",),
                    cited_years=(2024,),
                    cited_section_kinds=("normative",),
                    extracted_numbers=((798.0, "kg"),),
                    answer_text=None,
                    latency_ms=1.5,
                    cost_usd=0.0,
                ),
                QuestionPrediction(
                    question_id="q_syn_002",
                    config=cfg,
                    abstained=False,
                    abstention_reason=None,
                    retrieved_chunk_ids=("fia_2025_technical::normative::4.1",),
                    retrieved_clause_ids=("4.1",),
                    retrieved_doc_ids=("fia_2025_technical",),
                    retrieved_years=(2025,),
                    retrieved_section_kinds=("normative",),
                    retrieved_page_ranges=((12, 12),),
                    retrieved_fixed_matched_gold_ids=(),
                    cited_chunk_ids=("fia_2025_technical::normative::4.1",),
                    cited_clause_ids=("4.1",),
                    cited_doc_ids=("fia_2025_technical",),
                    cited_years=(2025,),
                    cited_section_kinds=("normative",),
                    extracted_numbers=((800.0, "kg"),),
                    answer_text=None,
                    latency_ms=1.5,
                    cost_usd=0.0,
                ),
                QuestionPrediction(
                    question_id="q_syn_003",
                    config=cfg,
                    abstained=True,
                    abstention_reason="unsupported_year",
                    retrieved_chunk_ids=(),
                    retrieved_clause_ids=(),
                    retrieved_doc_ids=(),
                    retrieved_years=(),
                    retrieved_section_kinds=(),
                    retrieved_page_ranges=(),
                    retrieved_fixed_matched_gold_ids=(),
                    cited_chunk_ids=(),
                    cited_clause_ids=(),
                    cited_doc_ids=(),
                    cited_years=(),
                    cited_section_kinds=(),
                    extracted_numbers=(),
                    answer_text=None,
                    latency_ms=0.5,
                    cost_usd=0.0,
                ),
            ]

    pred_lines: list[str] = []
    for cfg in ABLATION_CONFIGS:
        for pred in preds_by_config[cfg]:
            payload = asdict(pred)
            payload["answer_text"] = None
            pred_lines.append(json.dumps(payload, sort_keys=True))
    p_dst.write_text("\n".join(pred_lines) + "\n", encoding="utf-8")

    questions = load_questions(q_dst, split="test")
    metrics_by_config = {
        cfg: compute_config_metrics(questions, preds_by_config[cfg], config=cfg)
        for cfg in ABLATION_CONFIGS
    }
    verdict = evaluate_gate(
        metrics_by_config,
        candidate_config="extractive",
        baseline_config="bm25_fixed",
        split="test",
    )
    assert verdict.passed is True
    q_sha = hashlib.sha256(q_dst.read_bytes()).hexdigest()
    p_sha = hashlib.sha256(p_dst.read_bytes()).hexdigest()
    results_payload = {
        "mode": "pinned",
        "split": "test",
        "questions_count": len(questions),
        "questions_sha256": q_sha,
        "predictions_sha256": p_sha,
        "metrics_by_config": {cfg: asdict(m) for cfg, m in metrics_by_config.items()},
        "gate_verdict": asdict(verdict),
        "duration_s": 0.0,
    }
    r_dst.write_text(
        json.dumps(results_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return q_dst, p_dst, r_dst


def test_public_exports_and_constants() -> None:
    expected = {
        "DEFAULT_HOST",
        "DEFAULT_PORT",
        "RELOAD_TOKEN_ENV",
        "MAX_QUESTION_LENGTH",
        "MIN_YEAR",
        "MAX_YEAR",
        "ServiceError",
        "QueryRequest",
        "CitationResponse",
        "QueryResponse",
        "HealthResponse",
        "ReadyResponse",
        "ReloadResponse",
        "ServiceState",
        "create_app",
        "run_server",
        "verify_startup_environment",
    }
    assert expected.issubset(set(serve_mod.__all__))
    assert DEFAULT_HOST == "127.0.0.1"
    assert DEFAULT_PORT == 8000
    assert RELOAD_TOKEN_ENV == "REGRAG_RELOAD_TOKEN"
    assert MAX_QUESTION_LENGTH == 1000
    assert MIN_YEAR == 1950
    assert MAX_YEAR == 2100
    assert issubclass(ServiceError, RuntimeError)
    # Smoke check exported model classes are importable and instantiable
    assert HealthResponse.model_fields["status"].is_required()
    assert ReadyResponse.model_fields["ready"].is_required()
    assert ReloadResponse.model_fields["status"].is_required()
    assert CitationResponse.model_fields["chunk_id"].is_required()
    assert QueryResponse.model_fields["answer"].is_required()
    assert QueryRequest(question="minimum mass").question == "minimum mass"


def test_lifespan_health_ready_and_clean_shutdown(tmp_path: Path) -> None:
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)

    app = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    state: ServiceState = app.state.service_state

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "ok"
        assert health["ready"] is True
        assert health["clause_count"] == 5
        assert health["fixed_chunk_count"] == 4
        assert health["available_years"] == [2024, 2025]
        assert health["available_doc_types"] == ["sporting", "technical"]
        assert health["reranker_model"] == "stub/api-reranker"
        assert health["detail"] is None
        assert health["loaded_at_utc"] is not None

        ready_resp = client.get("/ready")
        assert ready_resp.status_code == 200
        ready = ready_resp.json()
        assert ready["ready"] is True
        assert ready["status"] == "ok"
        assert ready["clause_count"] == 5
        assert ready["index_content_sha256"] == health["index_content_sha256"]
        assert ready["corpus_manifest_sha256"] == health["corpus_manifest_sha256"]
        assert ready["detail"] is None

        snapshot = state._snapshot
        assert snapshot is not None
        retriever = snapshot.retriever
        assert retriever._closed is False

    assert retriever._closed is True
    assert state._snapshot is None


def test_degraded_startup_and_ready_to_degraded_503_transitions(tmp_path: Path) -> None:
    # 1. Missing index at startup -> /health 200 degraded, /ready 503, /query 503, no OS paths
    missing_idx = tmp_path / "missing_index"
    missing_manifest = tmp_path / "missing_manifest.json"
    q_missing, p_missing, r_missing = _write_synthetic_pinned_eval(tmp_path / "missing_eval")
    app_missing = create_app(
        index_dir=missing_idx,
        manifest_path=missing_manifest,
        questions_path=q_missing,
        pinned_predictions_path=p_missing,
        pinned_results_path=r_missing,
    )
    with TestClient(app_missing) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_data = h.json()
        assert h_data["status"] == "degraded"
        assert h_data["ready"] is False
        assert h_data["clause_count"] == 0
        assert isinstance(h_data["detail"], str) and len(h_data["detail"]) > 0
        assert str(tmp_path) not in h_data["detail"]
        assert "Traceback" not in h_data["detail"]

        r = client.get("/ready")
        assert r.status_code == 503
        r_data = r.json()
        assert r_data["ready"] is False
        assert str(tmp_path) not in r_data["detail"]

        q = client.post("/query", json={"question": "What is the minimum mass in 2024?"})
        assert q.status_code == 503
        assert str(tmp_path) not in q.json()["detail"]

    # 2. Ready -> Degraded -> 503 transition when manifest/meta/sqlite changes on disk
    good_dir = tmp_path / "live"
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(good_dir)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(good_dir)
    app_live = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    with TestClient(app_live) as client:
        assert client.get("/ready").status_code == 200

        # Mutate manifest on disk -> triggers SHA drift -> degraded + 503
        manifest_path.write_text(manifest_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        h2 = client.get("/health")
        assert h2.status_code == 200
        assert h2.json()["status"] == "degraded"
        assert h2.json()["ready"] is False
        assert str(tmp_path) not in h2.json()["detail"]

        r2 = client.get("/ready")
        assert r2.status_code == 503
        assert r2.json()["ready"] is False

        q2 = client.post("/query", json={"question": "What is the minimum mass in 2024?"})
        assert q2.status_code == 503


def test_corrupt_index_startup_degraded(tmp_path: Path) -> None:
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)
    (index_dir / "index_meta.json").write_text("{not-valid-json", encoding="utf-8")
    app = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["ready"] is False
        assert str(tmp_path) not in h.json()["detail"]
        assert client.get("/ready").status_code == 503


def test_query_year_isolation_doc_type_and_abstention(tmp_path: Path) -> None:
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)
    app = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    with TestClient(app) as client:
        # 2024 minimum mass
        r2024 = client.post(
            "/query",
            json={
                "question": "What is the minimum mass of the car in 2024?",
                "year": 2024,
                "doc_type": "technical",
                "mode": "extractive",
                "config": "hybrid_rerank",
            },
        )
        assert r2024.status_code == 200
        d2024 = r2024.json()
        assert d2024["abstained"] is False
        assert d2024["verification_passed"] is True
        assert d2024["requested_year"] == 2024
        assert d2024["effective_year"] == 2024
        assert "798kg" in d2024["answer"]
        assert len(d2024["citations"]) >= 1
        assert all(c["year"] == 2024 for c in d2024["citations"])
        assert all(c["section_kind"] != "amendment_preview" for c in d2024["citations"])
        assert len(d2024["citations"][0]["tables_markdown"]) == 1

        # 2025 minimum mass (strictly isolated from 2024)
        r2025 = client.post(
            "/query",
            json={
                "question": "What is the minimum mass of the car in 2025?",
                "year": 2025,
                "doc_type": "technical",
            },
        )
        assert r2025.status_code == 200
        d2025 = r2025.json()
        assert d2025["abstained"] is False
        assert d2025["effective_year"] == 2025
        assert "800kg" in d2025["answer"]
        assert all(c["year"] == 2025 for c in d2025["citations"])

        # 2026 unsupported year abstention
        r2026 = client.post(
            "/query",
            json={"question": "What is the minimum mass of the car in 2026?", "year": 2026},
        )
        assert r2026.status_code == 200
        d2026 = r2026.json()
        assert d2026["abstained"] is True
        assert d2026["abstention_reason"] == "unsupported_year"
        assert d2026["citations"] == []

        # Sporting doc_type isolation
        rsport = client.post(
            "/query",
            json={
                "question": "What is the pit lane speed limit in 2024?",
                "year": 2024,
                "doc_type": "sporting",
            },
        )
        assert rsport.status_code == 200
        assert rsport.json()["abstained"] is False
        assert "80 km/h" in rsport.json()["answer"]

        # Unanswerable / out-of-domain abstention
        runans = client.post(
            "/query",
            json={"question": "Who won the 2024 Monaco Grand Prix?"},
        )
        assert runans.status_code == 200
        assert runans.json()["abstained"] is True
        assert runans.json()["abstention_reason"] == "non_regulatory_query"
        assert runans.json()["citations"] == []


def test_query_modes_local_hosted_credentials_and_sanitized_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)

    # 1. Working mocked local & hosted clients
    local_ok = _StubLLMClient(provider="ollama", model_name="stub-local")
    hosted_ok = _StubLLMClient(provider="hosted", model_name="stub-hosted", cost_usd=0.0025)
    app_ok = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
        local_client=local_ok,
        hosted_client=hosted_ok,
    )
    with TestClient(app_ok) as client:
        rloc = client.post(
            "/query",
            json={
                "question": "What is the minimum mass of the car in 2024?",
                "year": 2024,
                "mode": "local",
            },
        )
        assert rloc.status_code == 200
        assert rloc.json()["mode"] == "local"
        assert rloc.json()["abstained"] is False
        assert rloc.json()["verification_passed"] is True

        rhost = client.post(
            "/query",
            json={
                "question": "What is the minimum mass of the car in 2024?",
                "year": 2024,
                "mode": "hosted",
            },
        )
        assert rhost.status_code == 200
        assert rhost.json()["mode"] == "hosted"
        assert rhost.json()["cost_usd"] == pytest.approx(0.0025)
        assert rhost.json()["abstained"] is False

    # 2. Missing hosted credentials (env cleared + default client, and secret-bearing mock)
    monkeypatch.delenv("REGRAG_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app_no_creds = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    with TestClient(app_no_creds) as client:
        r_missing = client.post(
            "/query",
            json={"question": "What is the minimum mass in 2024?", "year": 2024, "mode": "hosted"},
        )
        assert r_missing.status_code == 503
        assert "credentials" in r_missing.json()["detail"].lower()

    secret_val = "sk-topsecret-do-not-leak-98765"
    bad_hosted = _StubLLMClient(
        provider="hosted",
        model_name="stub-hosted",
        error=MissingCredentialsError(f"failed with {secret_val} at {tmp_path}"),
    )
    bad_local = _StubLLMClient(
        provider="ollama",
        model_name="stub-local",
        error=AnswerError(f"transport failed at http://127.0.0.1:11434 path={tmp_path}"),
    )
    app_errs = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
        local_client=bad_local,
        hosted_client=bad_hosted,
    )
    with TestClient(app_errs) as client:
        r_sec = client.post(
            "/query",
            json={"question": "What is the minimum mass in 2024?", "year": 2024, "mode": "hosted"},
        )
        assert r_sec.status_code == 503
        assert secret_val not in r_sec.text
        assert str(tmp_path) not in r_sec.text

        r_trans = client.post(
            "/query",
            json={"question": "What is the minimum mass in 2024?", "year": 2024, "mode": "local"},
        )
        assert r_trans.status_code == 503
        assert "11434" not in r_trans.text
        assert str(tmp_path) not in r_trans.text

        # 3. Sanitized 500 on VersionLeakageError and unexpected RuntimeError
        state: ServiceState = app_errs.state.service_state
        assert state._snapshot is not None

        def _raise_leak(*_args: Any, **_kwargs: Any) -> Any:
            raise VersionLeakageError(f"leaked year at {tmp_path} secret={secret_val}")

        monkeypatch.setattr(state._snapshot.answer_engine, "answer", _raise_leak)
        r_leak = client.post(
            "/query",
            json={"question": "What is the minimum mass in 2024?", "year": 2024},
        )
        assert r_leak.status_code == 500
        assert str(tmp_path) not in r_leak.text
        assert secret_val not in r_leak.text
        assert "Traceback" not in r_leak.text

        def _raise_cit(*_args: Any, **_kwargs: Any) -> Any:
            raise CitationVerificationError(f"bad citation at {tmp_path} secret={secret_val}")

        monkeypatch.setattr(state._snapshot.answer_engine, "answer", _raise_cit)
        r_cit = client.post(
            "/query",
            json={"question": "What is the minimum mass in 2024?", "year": 2024},
        )
        assert r_cit.status_code == 500
        assert str(tmp_path) not in r_cit.text
        assert secret_val not in r_cit.text

        def _raise_unexpected(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError(f"crash at {tmp_path} secret={secret_val}")

        monkeypatch.setattr(state._snapshot.answer_engine, "answer", _raise_unexpected)
        r_crash = client.post(
            "/query",
            json={"question": "What is the minimum mass in 2024?", "year": 2024},
        )
        assert r_crash.status_code == 500
        assert str(tmp_path) not in r_crash.text
        assert secret_val not in r_crash.text
        assert "Traceback" not in r_crash.text


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   \t\n  "},
        {"question": "minimum\x00mass"},
        {"question": "x" * (MAX_QUESTION_LENGTH + 1)},
        {"question": 123},
        {"question": "minimum mass", "year": True},
        {"question": "minimum mass", "year": False},
        {"question": "minimum mass", "year": MIN_YEAR - 1},
        {"question": "minimum mass", "year": MAX_YEAR + 1},
        {"question": "minimum mass", "year": "2024"},
        {"question": "minimum mass", "year": 2024.5},
        {"question": "minimum mass", "extra_field": "forbidden"},
        {"question": "minimum mass", "mode": "openai"},
        {"question": "minimum mass", "config": "bm25_unknown"},
        {"question": "minimum mass", "doc_type": "financial"},
        {"question": "minimum mass", "top_k": 0},
        {"question": "minimum mass", "top_k": 21},
        {"question": "minimum mass", "top_k": True},
        {"question": "minimum mass", "max_citations": 0},
        {"question": "minimum mass", "max_citations": 11},
        {"question": "minimum mass", "max_citations": False},
    ],
)
def test_query_validation_422_edge_cases(tmp_path: Path, payload: dict[str, Any]) -> None:
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)
    app = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    with TestClient(app) as client:
        resp = client.post("/query", json=payload)
        assert resp.status_code == 422


def test_eval_endpoint_parity_and_tamper_503(tmp_path: Path) -> None:
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)

    expected = run_eval(
        questions_path=q_path,
        index_dir=index_dir,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        mode="pinned",
        split="test",
    )

    app = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    with TestClient(app) as client:
        resp = client.get("/eval")
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "pinned"
        assert body["split"] == "test"
        assert body["questions_count"] == expected.questions_count
        assert body["questions_sha256"] == expected.questions_sha256
        assert body["predictions_sha256"] == expected.predictions_sha256
        assert body["pinned_results_sha256"] == hashlib.sha256(r_path.read_bytes()).hexdigest()
        assert body["gate_verdict"]["passed"] == expected.gate_verdict.passed
        assert set(body["metrics_by_config"].keys()) == set(expected.metrics_by_config.keys())
        assert body["failure_summary"]["gate_passed"] == expected.gate_verdict.passed
        assert body["failure_summary"]["failed_check_count"] == 0

        # Tamper pinned_predictions.jsonl -> 503 with sanitized detail
        p_path.write_text(p_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        tampered = client.get("/eval")
        assert tampered.status_code == 503
        assert str(tmp_path) not in tampered.json()["detail"]

        # Remove pinned_results.json -> 503 with sanitized detail
        r_path.unlink()
        missing = client.get("/eval")
        assert missing.status_code == 503
        assert str(tmp_path) not in missing.json()["detail"]


def test_metrics_prometheus_parsing_bounded_cardinality_and_isolation(tmp_path: Path) -> None:
    d1 = tmp_path / "app1"
    d2 = tmp_path / "app2"
    idx1, man1, enc1, rer1 = _write_synthetic_corpus(d1)
    idx2, man2, enc2, rer2 = _write_synthetic_corpus(d2)
    q1, p1, r1 = _write_synthetic_pinned_eval(d1)
    q2, p2, r2 = _write_synthetic_pinned_eval(d2)

    app1 = create_app(
        index_dir=idx1,
        manifest_path=man1,
        questions_path=q1,
        pinned_predictions_path=p1,
        pinned_results_path=r1,
        encoder=enc1,
        reranker=rer1,
    )
    app2 = create_app(
        index_dir=idx2,
        manifest_path=man2,
        questions_path=q2,
        pinned_predictions_path=p2,
        pinned_results_path=r2,
        encoder=enc2,
        reranker=rer2,
    )
    assert app1.state.metrics_registry is not app2.state.metrics_registry

    with TestClient(app1) as c1, TestClient(app2) as c2:
        r_q1 = c1.post("/query", json={"question": "minimum mass in 2024", "year": 2024})
        assert r_q1.status_code == 200
        r_q2 = c1.post("/query", json={"question": "minimum mass in 2026", "year": 2026})
        assert r_q2.status_code == 200
        assert c1.get("/does-not-exist").status_code == 404
        assert c1.get("/does-not-exist-2").status_code == 404
        assert c1.get("/eval").status_code == 200

        m1_resp = c1.get("/metrics")
        assert m1_resp.status_code == 200
        assert m1_resp.headers["content-type"] == CONTENT_TYPE_LATEST

        families = {f.name: f for f in text_string_to_metric_families(m1_resp.text)}
        expected_families = {
            "regrag_http_requests",
            "regrag_http_request_duration_seconds",
            "regrag_queries",
            "regrag_query_latency_seconds",
            "regrag_abstention_ratio",
            "regrag_index_ready",
            "regrag_index_clauses",
            "regrag_eval_metric",
            "regrag_eval_gate_passed",
        }
        assert expected_families.issubset(set(families.keys()))

        http_samples = families["regrag_http_requests"].samples
        routes_seen = {s.labels["route"] for s in http_samples if "route" in s.labels}
        assert "other" in routes_seen
        assert "/does-not-exist" not in routes_seen
        assert "/does-not-exist-2" not in routes_seen
        other_4xx = [
            s.value
            for s in http_samples
            if s.name == "regrag_http_requests_total"
            and s.labels.get("route") == "other"
            and s.labels.get("status_class") == "4xx"
        ]
        assert sum(other_4xx) == 2.0

        abs_val = families["regrag_abstention_ratio"].samples[0].value
        assert abs_val == pytest.approx(0.5)
        assert families["regrag_index_ready"].samples[0].value == 1.0
        assert families["regrag_index_clauses"].samples[0].value == 5.0
        assert families["regrag_eval_gate_passed"].samples[0].value == 1.0

        # Second isolated app must have zero queries recorded
        m2_families = {
            f.name: f for f in text_string_to_metric_families(c2.get("/metrics").text)
        }
        q2_samples = [
            s for s in m2_families["regrag_queries"].samples if s.name == "regrag_queries_total"
        ]
        assert sum(s.value for s in q2_samples) == 0.0


def test_reload_auth_rollback_and_hot_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)

    app = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    state: ServiceState = app.state.service_state

    with TestClient(app) as client:
        # 1. Token unset/blank -> 503
        monkeypatch.delenv(RELOAD_TOKEN_ENV, raising=False)
        assert client.post("/reload").status_code == 503
        monkeypatch.setenv(RELOAD_TOKEN_ENV, "   ")
        assert client.post("/reload").status_code == 503

        # 2. Token configured -> missing / invalid / conflicting headers -> 401 + WWW-Authenticate
        token = "super-secret-reload-token"
        monkeypatch.setenv(RELOAD_TOKEN_ENV, token)

        for headers in (
            {},
            {"Authorization": "Basic dXNlcjpwYXNz"},
            {"Authorization": "Bearer wrong-token"},
            {"X-Reload-Token": "wrong-token"},
            {"X-Reload-Token": "   "},
            {"Authorization": f"Bearer {token}", "X-Reload-Token": "different-token"},
        ):
            r_unauth = client.post("/reload", headers=headers)
            assert r_unauth.status_code == 401
            assert r_unauth.headers.get("www-authenticate") == "Bearer"

        # 3. 422 rollback preserves active healthy index and retriever
        assert state._snapshot is not None
        initial_retriever = state._snapshot.retriever
        initial_sha = state._snapshot.index_content_sha256

        # Corrupt pinned predictions -> reload fails 422, active index still serves 200
        saved_preds_bytes = p_path.read_bytes()
        p_path.write_bytes(saved_preds_bytes + b"tamper\n")
        r_bad_eval = client.post("/reload", headers={"Authorization": f"Bearer {token}"})
        assert r_bad_eval.status_code == 422
        assert str(tmp_path) not in r_bad_eval.json()["detail"]
        assert initial_retriever._closed is False
        assert client.get("/ready").status_code == 200
        r_q = client.post("/query", json={"question": "minimum mass in 2024", "year": 2024})
        assert r_q.status_code == 200
        p_path.write_bytes(saved_preds_bytes)

        # Simulated index integrity failure -> 422 rollback
        def _boom_integrity(*_args: Any, **_kwargs: Any) -> Any:
            raise IndexIntegrityError(f"bad sqlite at {tmp_path}")

        monkeypatch.setattr(serve_mod, "verify_index_integrity", _boom_integrity)
        r_bad_idx = client.post("/reload", headers={"X-Reload-Token": token})
        assert r_bad_idx.status_code == 422
        assert str(tmp_path) not in r_bad_idx.json()["detail"]
        assert initial_retriever._closed is False
        monkeypatch.undo()
        monkeypatch.setenv(RELOAD_TOKEN_ENV, token)

        # 4. Build updated v2 index with an extra 2024 Halo clause and hot-swap cleanly
        halo_clause = ClauseRecord(
            chunk_id="fia_2024_technical::normative::15.2.1",
            doc_id="fia_2024_technical",
            year=2024,
            doc_type="technical",
            article="Article 15",
            clause_id="15.2.1",
            parent_clause_id="15.2",
            breadcrumb="Article 15 > 15.2 Cockpit > 15.2.1 Halo",
            text="15.2.1 The titanium halo cockpit safety structure must withstand 125kN.",
            tables_markdown=(),
            cross_refs=(),
            page_start=99,
            page_end=99,
            section_kind="normative",
            has_diagram=False,
            source_sha256="1" * 64,
        )
        v2_dir = tmp_path / "v2"
        v2_index_dir, v2_manifest_path, _, _ = _write_synthetic_corpus(
            v2_dir, extra_clauses=(halo_clause,)
        )
        state.index_dir = v2_index_dir
        state.manifest_path = v2_manifest_path

        r_ok = client.post(
            "/reload",
            headers={"Authorization": f"Bearer {token}", "X-Reload-Token": token},
        )
        assert r_ok.status_code == 200
        rel_data = r_ok.json()
        assert rel_data["status"] == "reloaded"
        assert rel_data["clause_count"] == 6
        assert rel_data["index_content_sha256"] != initial_sha
        assert initial_retriever._closed is True

        r_new = client.post(
            "/query",
            json={
                "question": "What must the halo cockpit safety structure withstand in 2024?",
                "year": 2024,
            },
        )
        assert r_new.status_code == 200
        assert r_new.json()["abstained"] is False
        assert "125kN" in r_new.json()["answer"]


def test_degraded_startup_recovers_via_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "cold-start-recover-token"
    monkeypatch.setenv(RELOAD_TOKEN_ENV, token)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)
    target_index = tmp_path / "index"
    target_manifest = tmp_path / "corpus" / "manifest.json"
    encoder = _TopicEncoder()
    reranker = _MappingReranker()

    app = create_app(
        index_dir=target_index,
        manifest_path=target_manifest,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "degraded"
        assert client.get("/ready").status_code == 503

        _write_synthetic_corpus(tmp_path)
        r_rel = client.post("/reload", headers={"Authorization": f"Bearer {token}"})
        assert r_rel.status_code == 200
        assert r_rel.json()["clause_count"] == 5
        assert client.get("/ready").status_code == 200
        assert client.get("/health").json()["status"] == "ok"


def test_ui_security_headers_zero_cdn_and_no_innerhtml(tmp_path: Path) -> None:
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)
    app = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["x-frame-options"] == "DENY"
        assert resp.headers["referrer-policy"] == "no-referrer"
        csp = resp.headers["content-security-policy"]
        assert "default-src 'none'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "connect-src 'self'" in csp
        assert "base-uri 'none'" in csp

        html = resp.text
        assert "innerHTML" not in html
        assert "outerHTML" not in html
        assert "insertAdjacentHTML" not in html
        assert "document.write" not in html
        assert "http://" not in html
        assert "https://" not in html
        assert "@import" not in html
        assert "<link" not in html.lower()
        assert "textContent" in html
        expected_ui_tokens = (
            "/health",
            "/eval",
            "/query",
            "question",
            "year",
            "doc_type",
            "mode",
            "config",
        )
        for token in expected_ui_tokens:
            assert token in html


def test_query_concurrency_serialized_by_lock(tmp_path: Path) -> None:
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)
    app = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    errors: list[Exception] = []
    results: list[int] = []

    with TestClient(app) as client:

        def _worker() -> None:
            try:
                r = client.post(
                    "/query",
                    json={"question": "What is the minimum mass in 2024?", "year": 2024},
                )
                results.append(r.status_code)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert errors == []
    assert results == [200] * 6


@pytest.mark.parametrize(
    ("kwargs", "expected_msg"),
    [
        ({"host": ""}, "host"),
        ({"host": "   "}, "host"),
        ({"host": 123}, "host"),
        ({"port": 0}, "port"),
        ({"port": 65536}, "port"),
        ({"port": True}, "port"),
        ({"port": False}, "port"),
        ({"port": "8000"}, "port"),
        ({"log_level": "verbose"}, "log_level"),
        ({"log_level": ""}, "log_level"),
    ],
)
def test_run_server_validation_errors(kwargs: dict[str, Any], expected_msg: str) -> None:
    with pytest.raises(ValueError, match=expected_msg):
        run_server(**kwargs)


def test_run_server_delegates_to_uvicorn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir, manifest_path, _enc, _rer = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)

    captured: dict[str, Any] = {}

    def _fake_uvicorn_run(app: Any, *, host: str, port: int, log_level: str) -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port
        captured["log_level"] = log_level

    monkeypatch.setattr(serve_mod.uvicorn, "run", _fake_uvicorn_run)

    run_server(
        host=" 0.0.0.0 ",
        port=9001,
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        log_level="WARNING",
    )
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 9001
    assert captured["log_level"] == "warning"
    assert captured["app"].title == "regrag"
    captured["app"].state.service_state.close()


def test_verify_startup_environment_success_and_failure_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Clean pass without index when require_index=False
    corpus_only = tmp_path / "no_index"
    index_dir, manifest_path, _enc, _rer = _write_synthetic_corpus(corpus_only)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(corpus_only)
    absent_index = corpus_only / "absent_index"

    info_no_idx = verify_startup_environment(
        index_dir=absent_index,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        require_index=False,
    )
    assert info_no_idx["eval_gate_passed"] is True
    assert info_no_idx["index_verified"] is False
    assert info_no_idx["clause_count"] == 0
    assert info_no_idx["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert info_no_idx["questions_sha256"] == hashlib.sha256(q_path.read_bytes()).hexdigest()
    assert info_no_idx["predictions_sha256"] == hashlib.sha256(p_path.read_bytes()).hexdigest()

    # 2. Missing required index fails when require_index=True
    with pytest.raises(ServiceError, match="index"):
        verify_startup_environment(
            index_dir=absent_index,
            manifest_path=manifest_path,
            questions_path=q_path,
            pinned_predictions_path=p_path,
            pinned_results_path=r_path,
            require_index=True,
        )

    # 3. Clean pass with matching index (both require_index=False and require_index=True)
    for req_idx in (False, True):
        info_with_idx = verify_startup_environment(
            index_dir=index_dir,
            manifest_path=manifest_path,
            questions_path=q_path,
            pinned_predictions_path=p_path,
            pinned_results_path=r_path,
            require_index=req_idx,
        )
        assert info_with_idx["eval_gate_passed"] is True
        assert info_with_idx["index_verified"] is True
        assert info_with_idx["clause_count"] == 5

    # 4. Fails on missing or invalid manifest
    missing_manifest = tmp_path / "missing_manifest.json"
    with pytest.raises(ServiceError, match="manifest"):
        verify_startup_environment(
            index_dir=absent_index,
            manifest_path=missing_manifest,
            questions_path=q_path,
            pinned_predictions_path=p_path,
            pinned_results_path=r_path,
        )

    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ServiceError, match="manifest"):
        verify_startup_environment(
            index_dir=absent_index,
            manifest_path=bad_manifest,
            questions_path=q_path,
            pinned_predictions_path=p_path,
            pinned_results_path=r_path,
        )

    # 5. Fails on manifest digest mismatch against index
    other_dir = tmp_path / "other_manifest"
    _other_idx, other_manifest, _, _ = _write_synthetic_corpus(other_dir)
    other_payload = json.loads(other_manifest.read_text(encoding="utf-8"))
    other_payload["corpus_name"] = "mismatched-corpus-name"
    other_manifest.write_text(json.dumps(other_payload) + "\n", encoding="utf-8")
    with pytest.raises(ServiceError, match="manifest_sha256"):
        verify_startup_environment(
            index_dir=index_dir,
            manifest_path=other_manifest,
            questions_path=q_path,
            pinned_predictions_path=p_path,
            pinned_results_path=r_path,
            require_index=True,
        )

    # 6. Fails on corrupt index (even with require_index=False when artifacts exist)
    corrupt_dir = tmp_path / "corrupt_idx"
    c_idx, c_man, _, _ = _write_synthetic_corpus(corrupt_dir)
    c_q, c_p, c_r = _write_synthetic_pinned_eval(corrupt_dir)
    (c_idx / "index_meta.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ServiceError, match="index"):
        verify_startup_environment(
            index_dir=c_idx,
            manifest_path=c_man,
            questions_path=c_q,
            pinned_predictions_path=c_p,
            pinned_results_path=c_r,
            require_index=False,
        )

    # 7. Fails on tampered pinned predictions
    saved_preds = p_path.read_bytes()
    p_path.write_bytes(saved_preds + b" ")
    with pytest.raises(ServiceError, match="Pinned evaluation"):
        verify_startup_environment(
            index_dir=absent_index,
            manifest_path=manifest_path,
            questions_path=q_path,
            pinned_predictions_path=p_path,
            pinned_results_path=r_path,
        )
    p_path.write_bytes(saved_preds)

    # 8. Fails when pinned evaluation gate verdict is False
    passing_report = run_eval(
        questions_path=q_path,
        index_dir=absent_index,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        mode="pinned",
        split="test",
    )
    failing_verdict = type(passing_report.gate_verdict)(
        passed=False,
        candidate_config=passing_report.gate_verdict.candidate_config,
        baseline_config=passing_report.gate_verdict.baseline_config,
        split=passing_report.gate_verdict.split,
        checks=passing_report.gate_verdict.checks,
        summary="GATE VERDICT: FAIL",
    )
    failing_report = type(passing_report)(
        mode=passing_report.mode,
        split=passing_report.split,
        questions_count=passing_report.questions_count,
        questions_sha256=passing_report.questions_sha256,
        predictions_sha256=passing_report.predictions_sha256,
        metrics_by_config=passing_report.metrics_by_config,
        gate_verdict=failing_verdict,
        duration_s=passing_report.duration_s,
    )
    monkeypatch.setattr(serve_mod, "run_eval", lambda **_kwargs: failing_report)
    with pytest.raises(ServiceError, match="gate failed"):
        verify_startup_environment(
            index_dir=absent_index,
            manifest_path=manifest_path,
            questions_path=q_path,
            pinned_predictions_path=p_path,
            pinned_results_path=r_path,
        )


def test_run_server_startup_verification_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir, manifest_path, _enc, _rer = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)

    uvicorn_called = False

    def _fake_uvicorn_run(app: Any, *, host: str, port: int, log_level: str) -> None:
        nonlocal uvicorn_called
        del host, port, log_level
        uvicorn_called = True
        app.state.service_state.close()

    monkeypatch.setattr(serve_mod.uvicorn, "run", _fake_uvicorn_run)

    # verify_startup=True rejects missing required index before uvicorn.run
    with pytest.raises(ServiceError):
        run_server(
            index_dir=tmp_path / "missing_index",
            manifest_path=manifest_path,
            questions_path=q_path,
            pinned_predictions_path=p_path,
            pinned_results_path=r_path,
            require_index=True,
            verify_startup=True,
        )
    assert uvicorn_called is False

    # verify_startup=False bypasses startup verification and starts uvicorn
    run_server(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        require_index=True,
        verify_startup=False,
    )
    assert uvicorn_called is True


def test_failed_reload_does_not_mutate_eval_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir, manifest_path, encoder, reranker = _write_synthetic_corpus(tmp_path)
    q_path, p_path, r_path = _write_synthetic_pinned_eval(tmp_path)
    token = "metrics-isolation-token"
    monkeypatch.setenv(RELOAD_TOKEN_ENV, token)

    app = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=q_path,
        pinned_predictions_path=p_path,
        pinned_results_path=r_path,
        encoder=encoder,
        reranker=reranker,
    )
    state: ServiceState = app.state.service_state

    with TestClient(app) as client:
        before_metrics = {
            f.name: f for f in text_string_to_metric_families(client.get("/metrics").text)
        }
        assert before_metrics["regrag_eval_gate_passed"].samples[0].value == 1.0

        # Simulate run_eval returning a failing report during reload, followed by HybridRetriever
        # raising so reload fails AFTER eval ran: Prometheus eval gauges must remain untouched.
        passing_report = run_eval(
            questions_path=q_path,
            index_dir=index_dir,
            pinned_predictions_path=p_path,
            pinned_results_path=r_path,
            mode="pinned",
            split="test",
        )
        failing_verdict = type(passing_report.gate_verdict)(
            passed=False,
            candidate_config=passing_report.gate_verdict.candidate_config,
            baseline_config=passing_report.gate_verdict.baseline_config,
            split=passing_report.gate_verdict.split,
            checks=passing_report.gate_verdict.checks,
            summary="GATE VERDICT: FAIL",
        )
        failing_report = type(passing_report)(
            mode=passing_report.mode,
            split=passing_report.split,
            questions_count=passing_report.questions_count,
            questions_sha256=passing_report.questions_sha256,
            predictions_sha256=passing_report.predictions_sha256,
            metrics_by_config=passing_report.metrics_by_config,
            gate_verdict=failing_verdict,
            duration_s=passing_report.duration_s,
        )

        monkeypatch.setattr(serve_mod, "run_eval", lambda **_kwargs: failing_report)

        def _boom_retriever(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("retriever construction failed")

        monkeypatch.setattr(serve_mod, "HybridRetriever", _boom_retriever)
        resp = client.post("/reload", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 422

        after_metrics = {
            f.name: f for f in text_string_to_metric_families(client.get("/metrics").text)
        }
        assert after_metrics["regrag_eval_gate_passed"].samples[0].value == 1.0
        assert state._snapshot is not None
