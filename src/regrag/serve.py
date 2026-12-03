"""FastAPI citation-grounded QA service, static query UI, and Prometheus telemetry (Phase P4)."""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

import uvicorn
from fastapi import FastAPI, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

from regrag import __version__
from regrag.answer import (
    AnswerEngine,
    AnswerError,
    AnswerMode,
    CitationVerificationError,
    LLMClient,
    MissingCredentialsError,
)
from regrag.corpus.fetch import DEFAULT_MANIFEST_PATH, ManifestError, compute_sha256, load_manifest
from regrag.eval.metrics import ABLATION_CONFIGS, DEFAULT_QUESTIONS_PATH
from regrag.eval.run import (
    DEFAULT_PINNED_PREDICTIONS_PATH,
    DEFAULT_PINNED_RESULTS_PATH,
    EvalError,
    EvalRunReport,
    run_eval,
)
from regrag.index.build import (
    DEFAULT_INDEX_DIR,
    DenseEncoder,
    IndexIntegrityError,
    verify_index_integrity,
)
from regrag.retrieve import (
    DEFAULT_RERANKER_MODEL,
    HybridRetriever,
    Reranker,
    RetrievalConfig,
    RetrievalError,
    VersionLeakageError,
)

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
RELOAD_TOKEN_ENV = "REGRAG_RELOAD_TOKEN"
MAX_QUESTION_LENGTH = 1000
MIN_YEAR = 1950
MAX_YEAR = 2100

_VALID_LOG_LEVELS = frozenset({"critical", "error", "warning", "info", "debug", "trace"})
_ALLOWED_METHODS = frozenset({"GET", "POST", "HEAD", "OPTIONS", "PUT", "PATCH", "DELETE"})
_KNOWN_ROUTES = frozenset({"/", "/health", "/ready", "/query", "/eval", "/metrics", "/reload"})
_ALLOWED_MODES = frozenset({"extractive", "local", "hosted"})
_ALLOWED_CONFIGS = frozenset(
    {"bm25_fixed", "bm25_clause", "dense_clause", "hybrid_rrf", "hybrid_rerank"}
)
_ALLOWED_ABSTENTION_REASONS = frozenset(
    {
        "none",
        "unsupported_domain",
        "non_regulatory_query",
        "low_retrieval_score",
        "no_matching_clauses",
        "empty_query",
        "unsupported_year",
        "conflicting_year_filter",
        "unverified_citations",
        "ungrounded_subject",
        "other",
    }
)
_EVAL_METRIC_NAMES = (
    "recall_at_5",
    "ndcg_at_10",
    "citation_precision",
    "citation_recall",
    "numeric_exact_match",
    "abstention_precision",
    "abstention_recall",
    "version_confusion_rate",
    "mean_latency_ms",
    "cost_per_1k_queries_usd",
)

_CSP_POLICY = (
    "default-src 'none'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; "
    "img-src 'self'; "
    "base-uri 'none'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)
_UI_SECURITY_HEADERS = {
    "Content-Security-Policy": _CSP_POLICY,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


class ServiceError(RuntimeError):
    """Raised when service configuration, initialization, or request execution fails."""


def _reject_bool_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    return value


class QueryRequest(BaseModel):
    """Strict request payload for citation-grounded regulatory QA."""

    model_config = ConfigDict(extra="forbid")

    question: str
    year: Annotated[int | None, Field(default=None, ge=MIN_YEAR, le=MAX_YEAR)] = None
    mode: AnswerMode = "extractive"
    config: RetrievalConfig = "hybrid_rerank"
    doc_type: Literal["technical", "sporting"] | None = None
    top_k: Annotated[int, Field(default=5, ge=1, le=20)] = 5
    max_citations: Annotated[int, Field(default=2, ge=1, le=10)] = 2

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("question must be a string")
        if "\x00" in value:
            raise ValueError("question must not contain NUL bytes")
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty")
        if len(stripped) > MAX_QUESTION_LENGTH:
            raise ValueError(f"question must be at most {MAX_QUESTION_LENGTH} characters")
        return stripped

    @field_validator("year", mode="before")
    @classmethod
    def _validate_year(cls, value: Any) -> int | None:
        if value is None:
            return None
        return _reject_bool_int(value, "year")

    @field_validator("top_k", mode="before")
    @classmethod
    def _validate_top_k(cls, value: Any) -> int:
        return _reject_bool_int(value, "top_k")

    @field_validator("max_citations", mode="before")
    @classmethod
    def _validate_max_citations(cls, value: Any) -> int:
        return _reject_bool_int(value, "max_citations")


class CitationResponse(BaseModel):
    """Verified corpus citation returned in a query response."""

    doc_id: str
    year: int
    clause_id: str
    chunk_id: str
    text: str
    score: float
    page_start: int
    page_end: int
    section_kind: str
    tables_markdown: list[str]


class QueryResponse(BaseModel):
    """Grounded QA response with provenance, abstention, and cost metadata."""

    answer: str
    mode: AnswerMode
    config: RetrievalConfig
    citations: list[CitationResponse]
    abstained: bool
    abstention_reason: str | None
    latency_ms: float
    cost_usd: float
    requested_year: int | None
    effective_year: int | None
    verification_passed: bool


class HealthResponse(BaseModel):
    """Always-200 service health and active index provenance snapshot."""

    status: Literal["ok", "degraded"]
    ready: bool
    service_version: str
    index_schema_version: int | None
    index_content_sha256: str | None
    index_sqlite_sha256: str | None
    corpus_manifest_sha256: str | None
    embedder_model: str | None
    reranker_model: str
    clause_count: int
    fixed_chunk_count: int
    available_years: list[int]
    available_doc_types: list[str]
    loaded_at_utc: str | None
    detail: str | None


class ReadyResponse(BaseModel):
    """Readiness probe payload indicating whether index artifacts are valid and queryable."""

    ready: bool
    status: str
    clause_count: int
    index_content_sha256: str | None
    corpus_manifest_sha256: str | None
    detail: str | None


class ReloadResponse(BaseModel):
    """Confirmation payload after atomic hot-reload of verified index artifacts."""

    status: str
    clause_count: int
    fixed_chunk_count: int
    index_content_sha256: str
    corpus_manifest_sha256: str
    loaded_at_utc: str


@dataclass(frozen=True)
class _RuntimeSnapshot:
    retriever: HybridRetriever
    answer_engine: AnswerEngine
    index_schema_version: int
    index_content_sha256: str
    index_sqlite_sha256: str
    corpus_manifest_sha256: str
    meta_sha256: str
    embedder_model: str
    reranker_model: str
    clause_count: int
    fixed_chunk_count: int
    available_years: tuple[int, ...]
    available_doc_types: tuple[str, ...]
    loaded_at_utc: str


class _ServiceMetrics:
    """Per-app isolated Prometheus registry and strictly bounded-label metrics."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.http_requests_total = Counter(
            "regrag_http_requests_total",
            "Total HTTP requests handled by the regrag service.",
            labelnames=("route", "method", "status_class"),
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "regrag_http_request_duration_seconds",
            "HTTP request latency in seconds.",
            labelnames=("route", "method"),
            registry=self.registry,
        )
        self.queries_total = Counter(
            "regrag_queries_total",
            "Total regulatory QA queries processed.",
            labelnames=("mode", "config", "outcome", "abstention_reason"),
            registry=self.registry,
        )
        self.query_latency_seconds = Histogram(
            "regrag_query_latency_seconds",
            "Regulatory QA query latency in seconds.",
            labelnames=("mode", "config"),
            registry=self.registry,
        )
        self.abstention_ratio = Gauge(
            "regrag_abstention_ratio",
            "Running ratio of abstained queries over completed queries.",
            registry=self.registry,
        )
        self.index_ready = Gauge(
            "regrag_index_ready",
            "Whether the retrieval index is loaded and ready (1=ready, 0=degraded).",
            registry=self.registry,
        )
        self.index_clauses = Gauge(
            "regrag_index_clauses",
            "Number of clause chunks in the active ready retrieval index.",
            registry=self.registry,
        )
        self.eval_metric = Gauge(
            "regrag_eval_metric",
            "Pinned evaluation benchmark metric values by config and metric name.",
            labelnames=("config", "metric"),
            registry=self.registry,
        )
        self.eval_gate_passed = Gauge(
            "regrag_eval_gate_passed",
            "Whether the latest pinned evaluation gate passed (1=pass, 0=fail).",
            registry=self.registry,
        )
        self._completed_queries = 0
        self._abstained_queries = 0
        self.abstention_ratio.set(0.0)
        self.index_ready.set(0.0)
        self.index_clauses.set(0.0)
        self.eval_gate_passed.set(0.0)

    def record_index_status(self, *, ready: bool, clause_count: int) -> None:
        self.index_ready.set(1.0 if ready else 0.0)
        self.index_clauses.set(float(clause_count if ready else 0))

    def record_query(
        self,
        *,
        mode: str,
        config: str,
        outcome: Literal["answered", "abstained", "error"],
        abstention_reason: str | None,
        latency_seconds: float | None = None,
    ) -> None:
        safe_mode = mode if mode in _ALLOWED_MODES else "other"
        safe_config = config if config in _ALLOWED_CONFIGS else "other"
        if abstention_reason is None:
            safe_reason = "none"
        elif abstention_reason in _ALLOWED_ABSTENTION_REASONS:
            safe_reason = abstention_reason
        else:
            safe_reason = "other"

        self.queries_total.labels(
            mode=safe_mode,
            config=safe_config,
            outcome=outcome,
            abstention_reason=safe_reason,
        ).inc()

        if latency_seconds is not None:
            self.query_latency_seconds.labels(mode=safe_mode, config=safe_config).observe(
                max(0.0, latency_seconds)
            )
        if outcome in {"answered", "abstained"}:
            self._completed_queries += 1
            if outcome == "abstained":
                self._abstained_queries += 1
            self.abstention_ratio.set(self._abstained_queries / self._completed_queries)

    def record_eval(self, report: EvalRunReport) -> None:
        self.eval_gate_passed.set(1.0 if report.gate_verdict.passed else 0.0)
        for cfg in ABLATION_CONFIGS:
            metrics = report.metrics_by_config.get(cfg)
            if metrics is None:
                continue
            metrics_dict = asdict(metrics)
            for metric_name in _EVAL_METRIC_NAMES:
                val = metrics_dict.get(metric_name)
                if isinstance(val, int | float) and not isinstance(val, bool):
                    self.eval_metric.labels(config=cfg, metric=metric_name).set(float(val))


def _status_class(status_code: int) -> str:
    if 200 <= status_code < 300:
        return "2xx"
    if 300 <= status_code < 400:
        return "3xx"
    if 400 <= status_code < 500:
        return "4xx"
    if 500 <= status_code < 600:
        return "5xx"
    return "other"


class _SanitizedLoadError(ServiceError):
    """Internal exception carrying a pre-sanitized, path-free error detail."""


class ServiceState:
    """Thread-safe service state manager supporting atomic runtime swaps and clean shutdown."""

    def __init__(
        self,
        *,
        index_dir: Path | str = DEFAULT_INDEX_DIR,
        manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
        questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
        pinned_predictions_path: Path | str = DEFAULT_PINNED_PREDICTIONS_PATH,
        pinned_results_path: Path | str = DEFAULT_PINNED_RESULTS_PATH,
        encoder: DenseEncoder | None = None,
        reranker: Reranker | None = None,
        local_client: LLMClient | None = None,
        hosted_client: LLMClient | None = None,
        verify_integrity: bool = True,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.manifest_path = Path(manifest_path)
        self.questions_path = Path(questions_path)
        self.pinned_predictions_path = Path(pinned_predictions_path)
        self.pinned_results_path = Path(pinned_results_path)
        self._encoder = encoder
        self._reranker = reranker
        self._local_client = local_client
        self._hosted_client = hosted_client
        self._verify_integrity = verify_integrity

        self._lock = threading.RLock()
        self._snapshot: _RuntimeSnapshot | None = None
        self._last_error: str | None = None
        self._closed = False
        self._metrics = _ServiceMetrics()

    @property
    def metrics(self) -> _ServiceMetrics:
        """Isolated Prometheus metrics container bound to this service state."""
        return self._metrics

    def _default_reranker_name(self) -> str:
        if self._reranker is not None:
            return self._reranker.model_name
        return DEFAULT_RERANKER_MODEL

    def _build_snapshot(
        self, *, verify_integrity: bool, verify_pinned_eval: bool
    ) -> tuple[_RuntimeSnapshot, EvalRunReport | None]:
        if not self.manifest_path.is_file():
            raise _SanitizedLoadError("Corpus manifest is unavailable.")
        try:
            load_manifest(self.manifest_path)
            manifest_sha256 = compute_sha256(self.manifest_path)
        except (ManifestError, OSError) as exc:
            logger.warning("Manifest validation failed during load: %s", exc)
            raise _SanitizedLoadError("Corpus manifest validation failed.") from exc

        sqlite_path = self.index_dir / "index.sqlite"
        meta_path = self.index_dir / "index_meta.json"
        if not sqlite_path.is_file() or not meta_path.is_file():
            raise _SanitizedLoadError("Retrieval index files are unavailable.")

        if verify_integrity:
            try:
                report = verify_index_integrity(self.index_dir)
            except IndexIntegrityError as exc:
                logger.warning("Index integrity verification failed: %s", exc)
                raise _SanitizedLoadError("Retrieval index failed integrity verification.") from exc
            if report.manifest_sha256 != manifest_sha256:
                raise _SanitizedLoadError("Loaded index does not match the active corpus manifest.")
            schema_version = report.schema_version
            content_sha256 = report.content_sha256
            sqlite_sha256 = report.index_sqlite_sha256
            clause_count = report.clause_count
            fixed_chunk_count = report.fixed_chunk_count
        else:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                schema_version = int(meta["schema_version"])
                content_sha256 = str(meta["content_sha256"])
                sqlite_sha256 = str(meta["index_sqlite_sha256"])
                clause_count = int(meta["clause_count"])
                fixed_chunk_count = int(meta["fixed_chunk_count"])
                meta_manifest_sha = str(meta["manifest_sha256"])
            except (OSError, KeyError, TypeError, ValueError) as exc:
                logger.warning("Failed reading index metadata: %s", exc)
                raise _SanitizedLoadError("Retrieval index metadata is invalid.") from exc
            if meta_manifest_sha != manifest_sha256:
                raise _SanitizedLoadError("Loaded index does not match the active corpus manifest.")

        if clause_count <= 0:
            raise _SanitizedLoadError("Retrieval index contains zero clauses.")

        try:
            meta_sha256 = compute_sha256(meta_path)
        except OSError as exc:
            logger.warning("Failed hashing index metadata: %s", exc)
            raise _SanitizedLoadError("Retrieval index metadata is unreadable.") from exc

        eval_report: EvalRunReport | None = None
        if verify_pinned_eval:
            try:
                eval_report = run_eval(
                    questions_path=self.questions_path,
                    index_dir=self.index_dir,
                    pinned_predictions_path=self.pinned_predictions_path,
                    pinned_results_path=self.pinned_results_path,
                    mode="pinned",
                    split="test",
                )
            except (EvalError, OSError, ValueError) as exc:
                logger.warning("Pinned evaluation verification failed during reload: %s", exc)
                raise _SanitizedLoadError(
                    "Pinned evaluation artifacts failed integrity verification."
                ) from exc

        retriever: HybridRetriever | None = None
        try:
            retriever = HybridRetriever(
                self.index_dir,
                encoder=self._encoder,
                reranker=self._reranker,
                verify_integrity=False,
            )
            answer_engine = AnswerEngine(
                retriever,
                local_client=self._local_client,
                hosted_client=self._hosted_client,
            )
        except Exception as exc:
            if retriever is not None:
                retriever.close()
            logger.warning("Failed initializing retriever/answer engine: %s", exc)
            raise _SanitizedLoadError("Retrieval runtime failed to initialize.") from exc

        loaded_at_utc = datetime.now(timezone.utc).isoformat()
        snapshot = _RuntimeSnapshot(
            retriever=retriever,
            answer_engine=answer_engine,
            index_schema_version=schema_version,
            index_content_sha256=content_sha256,
            index_sqlite_sha256=sqlite_sha256,
            corpus_manifest_sha256=manifest_sha256,
            meta_sha256=meta_sha256,
            embedder_model=retriever.embedder_model,
            reranker_model=self._default_reranker_name(),
            clause_count=clause_count,
            fixed_chunk_count=fixed_chunk_count,
            available_years=retriever.available_years,
            available_doc_types=retriever.available_doc_types,
            loaded_at_utc=loaded_at_utc,
        )
        return snapshot, eval_report

    def initialize(self) -> None:
        """Load the initial runtime snapshot if available, entering degraded mode on failure."""
        with self._lock:
            if self._closed or self._snapshot is not None:
                return
            try:
                snapshot, _eval_report = self._build_snapshot(
                    verify_integrity=self._verify_integrity,
                    verify_pinned_eval=False,
                )
            except _SanitizedLoadError as exc:
                self._snapshot = None
                self._last_error = str(exc)
                self._metrics.record_index_status(ready=False, clause_count=0)
            else:
                self._snapshot = snapshot
                self._last_error = None
                self._metrics.record_index_status(ready=True, clause_count=snapshot.clause_count)

            with contextlib.suppress(EvalError, OSError, ValueError):
                eval_report = run_eval(
                    questions_path=self.questions_path,
                    index_dir=self.index_dir,
                    pinned_predictions_path=self.pinned_predictions_path,
                    pinned_results_path=self.pinned_results_path,
                    mode="pinned",
                    split="test",
                )
                self._metrics.record_eval(eval_report)

    def _check_readiness_locked(self) -> tuple[bool, str | None, _RuntimeSnapshot | None]:
        snapshot = self._snapshot
        if self._closed:
            return False, "Service has been shut down.", snapshot
        if snapshot is None:
            return False, self._last_error or "Retrieval index is not loaded.", None
        if snapshot.clause_count <= 0:
            return False, "Retrieval index contains zero clauses.", snapshot

        sqlite_path = self.index_dir / "index.sqlite"
        meta_path = self.index_dir / "index_meta.json"
        if not sqlite_path.is_file() or not meta_path.is_file() or not self.manifest_path.is_file():
            return False, "Required index or manifest files are missing on disk.", snapshot

        try:
            current_manifest_sha = compute_sha256(self.manifest_path)
            current_meta_sha = compute_sha256(meta_path)
        except OSError:
            return False, "Index or manifest artifacts are unreadable on disk.", snapshot

        if current_manifest_sha != snapshot.corpus_manifest_sha256:
            return False, "Corpus manifest changed on disk; reload required.", snapshot
        if current_meta_sha != snapshot.meta_sha256:
            return False, "Index metadata changed on disk; reload required.", snapshot

        try:
            sqlite_uri = f"{sqlite_path.resolve().as_uri()}?mode=ro"
            with contextlib.closing(sqlite3.connect(sqlite_uri, uri=True)) as con:
                row = con.execute("SELECT COUNT(*) FROM chunks_clause").fetchone()
                if row is None or int(row[0]) <= 0:
                    return False, "Retrieval index database check returned empty clauses.", snapshot
        except (sqlite3.Error, OSError, ValueError):
            return False, "Retrieval index database check failed.", snapshot

        return True, None, snapshot

    def health(self) -> HealthResponse:
        """Return an always-200 health report reflecting live readiness and provenance."""
        with self._lock:
            ready, detail, snapshot = self._check_readiness_locked()
            self._metrics.record_index_status(
                ready=ready,
                clause_count=snapshot.clause_count if snapshot is not None else 0,
            )
            return HealthResponse(
                status="ok" if ready else "degraded",
                ready=ready,
                service_version=__version__,
                index_schema_version=snapshot.index_schema_version if snapshot else None,
                index_content_sha256=snapshot.index_content_sha256 if snapshot else None,
                index_sqlite_sha256=snapshot.index_sqlite_sha256 if snapshot else None,
                corpus_manifest_sha256=snapshot.corpus_manifest_sha256 if snapshot else None,
                embedder_model=snapshot.embedder_model if snapshot else None,
                reranker_model=(
                    snapshot.reranker_model if snapshot else self._default_reranker_name()
                ),
                clause_count=snapshot.clause_count if snapshot else 0,
                fixed_chunk_count=snapshot.fixed_chunk_count if snapshot else 0,
                available_years=list(snapshot.available_years) if snapshot else [],
                available_doc_types=list(snapshot.available_doc_types) if snapshot else [],
                loaded_at_utc=snapshot.loaded_at_utc if snapshot else None,
                detail=detail,
            )

    def ready(self) -> ReadyResponse:
        """Return live readiness status and sanitized failure detail if unready."""
        with self._lock:
            ready, detail, snapshot = self._check_readiness_locked()
            self._metrics.record_index_status(
                ready=ready,
                clause_count=snapshot.clause_count if snapshot is not None else 0,
            )
            return ReadyResponse(
                ready=ready,
                status="ok" if ready else "degraded",
                clause_count=snapshot.clause_count if snapshot else 0,
                index_content_sha256=snapshot.index_content_sha256 if snapshot else None,
                corpus_manifest_sha256=snapshot.corpus_manifest_sha256 if snapshot else None,
                detail=detail,
            )

    def _raise_query_error(
        self, payload: QueryRequest, *, status_code: int, detail: str
    ) -> None:
        self._metrics.record_query(
            mode=payload.mode,
            config=payload.config,
            outcome="error",
            abstention_reason=None,
        )
        raise _ServiceHttpError(status_code=status_code, detail=detail)

    def query(self, payload: QueryRequest) -> QueryResponse:
        """Execute a serialized, citation-grounded query under the state lock."""
        with self._lock:
            ready, detail, snapshot = self._check_readiness_locked()
            if not ready or snapshot is None:
                self._metrics.record_index_status(ready=False, clause_count=0)
                self._raise_query_error(
                    payload,
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=detail or "Service index is not ready.",
                )

            assert snapshot is not None
            try:
                ans = snapshot.answer_engine.answer(
                    payload.question,
                    mode=payload.mode,
                    config=payload.config,
                    top_k=payload.top_k,
                    max_citations=payload.max_citations,
                    year=payload.year,
                    doc_type=payload.doc_type,
                )
            except MissingCredentialsError:
                logger.warning("Query failed due to missing hosted LLM credentials.")
                self._raise_query_error(
                    payload,
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Hosted LLM credentials are not configured.",
                )
            except CitationVerificationError:
                logger.exception("Citation verification invariant failed during query.")
                self._raise_query_error(
                    payload,
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Query aborted due to citation verification failure.",
                )
            except AnswerError as exc:
                logger.warning("Answer generation backend error: %s", type(exc).__name__)
                self._raise_query_error(
                    payload,
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Answer generation backend is unavailable.",
                )
            except VersionLeakageError:
                logger.exception("Version isolation invariant failed during query.")
                self._raise_query_error(
                    payload,
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Query aborted due to version isolation check failure.",
                )
            except (RetrievalError, Exception) as exc:
                logger.exception("Unexpected error during query execution: %s", type(exc).__name__)
                self._raise_query_error(
                    payload,
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Internal query processing error.",
                )

            self._metrics.record_query(
                mode=ans.mode,
                config=ans.config,
                outcome="abstained" if ans.abstained else "answered",
                abstention_reason=ans.abstention_reason,
                latency_seconds=ans.latency_ms / 1000.0,
            )
            citations = [
                CitationResponse(
                    doc_id=c.doc_id,
                    year=c.year,
                    clause_id=c.clause_id,
                    chunk_id=c.chunk_id,
                    text=c.text,
                    score=c.score,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    section_kind=c.section_kind,
                    tables_markdown=list(c.tables_markdown),
                )
                for c in ans.citations
            ]
            return QueryResponse(
                answer=ans.answer,
                mode=ans.mode,  # type: ignore[arg-type]
                config=ans.config,  # type: ignore[arg-type]
                citations=citations,
                abstained=ans.abstained,
                abstention_reason=ans.abstention_reason,
                latency_ms=ans.latency_ms,
                cost_usd=ans.cost_usd,
                requested_year=ans.requested_year,
                effective_year=ans.effective_year,
                verification_passed=ans.verification_passed,
            )

    def reload(self) -> ReloadResponse:
        """Validate manifest, index integrity, and pinned eval, then atomically swap runtime."""
        new_snapshot, eval_report = self._build_snapshot(
            verify_integrity=True, verify_pinned_eval=True
        )
        old_snapshot: _RuntimeSnapshot | None = None
        with self._lock:
            if self._closed:
                new_snapshot.retriever.close()
                raise _SanitizedLoadError("Service has been shut down.")
            old_snapshot = self._snapshot
            self._snapshot = new_snapshot
            self._last_error = None
            self._metrics.record_index_status(ready=True, clause_count=new_snapshot.clause_count)
            if eval_report is not None:
                self._metrics.record_eval(eval_report)

        if old_snapshot is not None:
            old_snapshot.retriever.close()

        return ReloadResponse(
            status="reloaded",
            clause_count=new_snapshot.clause_count,
            fixed_chunk_count=new_snapshot.fixed_chunk_count,
            index_content_sha256=new_snapshot.index_content_sha256,
            corpus_manifest_sha256=new_snapshot.corpus_manifest_sha256,
            loaded_at_utc=new_snapshot.loaded_at_utc,
        )

    def evaluate_pinned(self) -> dict[str, Any]:
        """Run pinned evaluation verification and return structured summary payload."""
        try:
            report = run_eval(
                questions_path=self.questions_path,
                index_dir=self.index_dir,
                pinned_predictions_path=self.pinned_predictions_path,
                pinned_results_path=self.pinned_results_path,
                mode="pinned",
                split="test",
            )
            pinned_results_sha256 = compute_sha256(self.pinned_results_path)
        except (EvalError, OSError, ValueError) as exc:
            logger.warning("Pinned evaluation verification failed: %s", exc)
            self._metrics.eval_gate_passed.set(0.0)
            raise _ServiceHttpError(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Pinned evaluation artifacts are missing or failed integrity verification.",
            ) from None

        self._metrics.record_eval(report)
        failed_checks = [
            {
                "name": chk.name,
                "actual": chk.actual,
                "threshold": chk.threshold,
                "detail": chk.detail,
            }
            for chk in report.gate_verdict.checks
            if not chk.passed
        ]
        return {
            "mode": report.mode,
            "split": report.split,
            "questions_count": report.questions_count,
            "questions_sha256": report.questions_sha256,
            "predictions_sha256": report.predictions_sha256,
            "pinned_results_sha256": pinned_results_sha256,
            "gate_verdict": asdict(report.gate_verdict),
            "metrics_by_config": {
                cfg: asdict(metrics) for cfg, metrics in report.metrics_by_config.items()
            },
            "failure_summary": {
                "gate_passed": report.gate_verdict.passed,
                "failed_check_count": len(failed_checks),
                "failed_checks": failed_checks,
                "summary": report.gate_verdict.summary,
            },
        }

    def refresh_index_metrics(self) -> None:
        """Refresh index readiness and clause count Prometheus gauges from current state."""
        with self._lock:
            ready, _detail, snapshot = self._check_readiness_locked()
            self._metrics.record_index_status(
                ready=ready,
                clause_count=snapshot.clause_count if snapshot is not None else 0,
            )

    def close(self) -> None:
        """Close the active retriever cleanly and mark the service state closed."""
        snapshot: _RuntimeSnapshot | None = None
        with self._lock:
            self._closed = True
            snapshot = self._snapshot
            self._snapshot = None
            self._metrics.record_index_status(ready=False, clause_count=0)
        if snapshot is not None:
            snapshot.retriever.close()


class _ServiceHttpError(Exception):
    """Internal HTTP error carrying an explicit status code and sanitized detail."""

    def __init__(self, *, status_code: int, detail: str, headers: dict[str, str] | None = None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.headers = headers or {}


def _extract_reload_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization")
    x_header = request.headers.get("x-reload-token")

    bearer_token: str | None = None
    if auth_header is not None:
        parts = auth_header.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            return None
        bearer_token = parts[1].strip()

    x_token: str | None = None
    if x_header is not None:
        cleaned_x = x_header.strip()
        if not cleaned_x:
            return None
        x_token = cleaned_x

    if bearer_token is None and x_token is None:
        return None
    if bearer_token is not None and x_token is not None and not hmac.compare_digest(
        bearer_token, x_token
    ):
        return None
    return bearer_token if bearer_token is not None else x_token


def _verify_reload_auth(request: Request) -> None:
    expected = os.environ.get(RELOAD_TOKEN_ENV, "").strip()
    if not expected:
        raise _ServiceHttpError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Reload endpoint is disabled because reload token is not configured.",
        )
    provided = _extract_reload_token(request)
    if provided is None or not hmac.compare_digest(provided, expected):
        raise _ServiceHttpError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing reload token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>regrag — Citation-Grounded Regulatory QA</title>
  <style>
    :root {
      --bg: #f6f7f9;
      --surface: #ffffff;
      --border: #d8dee6;
      --text: #161b22;
      --muted: #57606a;
      --accent: #0969da;
      --ok-bg: #dafbe1;
      --ok-fg: #116329;
      --warn-bg: #fff8c5;
      --warn-fg: #7d4e00;
      --err-bg: #ffebe9;
      --err-fg: #a40e26;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container {
      max-width: 1020px;
      margin: 0 auto;
      padding: 24px 16px 48px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 20px;
    }
    h1 { font-size: 1.4rem; margin: 0; }
    h2 { font-size: 1.05rem; margin: 0 0 12px; }
    .badge {
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.85rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface);
    }
    .badge-ok { background: var(--ok-bg); color: var(--ok-fg); border-color: #82e596; }
    .badge-degraded { background: var(--err-bg); color: var(--err-fg); border-color: #ffaba8; }
    .badge-warn { background: var(--warn-bg); color: var(--warn-fg); border-color: #e3b341; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 16px;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-top: 12px;
    }
    label {
      display: block;
      font-size: 0.85rem;
      font-weight: 600;
      margin-bottom: 4px;
      color: var(--muted);
    }
    textarea, input, select {
      width: 100%;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font: inherit;
      background: #fff;
      color: var(--text);
    }
    button {
      margin-top: 14px;
      padding: 9px 16px;
      border: 0;
      border-radius: 6px;
      background: var(--accent);
      color: #fff;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
    }
    button:disabled { opacity: 0.6; cursor: wait; }
    .meta { font-size: 0.85rem; color: var(--muted); margin: 8px 0; }
    .answer-box {
      white-space: pre-wrap;
      padding: 12px;
      border-radius: 6px;
      background: #f0f4f8;
      border: 1px solid var(--border);
      margin-top: 8px;
    }
    .citation {
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px 12px;
      margin-top: 10px;
      background: #fafbfc;
    }
    .citation-head { font-weight: 600; font-size: 0.9rem; margin-bottom: 4px; }
    .citation-body { white-space: pre-wrap; font-size: 0.9rem; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
    }
    th, td {
      padding: 6px 8px;
      border-bottom: 1px solid var(--border);
      text-align: right;
    }
    th:first-child, td:first-child { text-align: left; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>regrag — Regulatory QA</h1>
        <div class="meta" id="provenance-line">Loading service provenance...</div>
      </div>
      <span class="badge" id="health-badge">Checking health...</span>
    </header>

    <section class="card">
      <h2>Ask a Regulation Question</h2>
      <form id="query-form">
        <label for="question">Question</label>
        <textarea id="question" name="question" rows="3" maxlength="1000" required
          placeholder="Example: What is the minimum car mass in 2024?"></textarea>
        <div class="grid">
          <div>
            <label for="year">Year (optional)</label>
            <input id="year" name="year" type="number" min="1950" max="2100" placeholder="Auto">
          </div>
          <div>
            <label for="doc_type">Document Type</label>
            <select id="doc_type" name="doc_type">
              <option value="">All types</option>
              <option value="technical">technical</option>
              <option value="sporting">sporting</option>
            </select>
          </div>
          <div>
            <label for="mode">Answer Mode</label>
            <select id="mode" name="mode">
              <option value="extractive">extractive</option>
              <option value="local">local</option>
              <option value="hosted">hosted</option>
            </select>
          </div>
          <div>
            <label for="config">Retrieval Config</label>
            <select id="config" name="config">
              <option value="hybrid_rerank">hybrid_rerank</option>
              <option value="hybrid_rrf">hybrid_rrf</option>
              <option value="dense_clause">dense_clause</option>
              <option value="bm25_clause">bm25_clause</option>
              <option value="bm25_fixed">bm25_fixed</option>
            </select>
          </div>
        </div>
        <button id="submit-btn" type="submit">Run Query</button>
      </form>
    </section>

    <section class="card hidden" id="result-section">
      <h2>Answer</h2>
      <div id="result-status"></div>
      <div class="meta" id="result-meta"></div>
      <div class="answer-box" id="result-answer"></div>
      <div id="citations-list"></div>
    </section>

    <section class="card">
      <h2>Pinned Ablation Summary</h2>
      <div class="meta" id="eval-summary">Loading evaluation summary...</div>
      <div id="eval-table-wrap"></div>
    </section>
  </div>

  <script>
    (function () {
      const healthBadge = document.getElementById("health-badge");
      const provenanceLine = document.getElementById("provenance-line");
      const queryForm = document.getElementById("query-form");
      const submitBtn = document.getElementById("submit-btn");
      const resultSection = document.getElementById("result-section");
      const resultStatus = document.getElementById("result-status");
      const resultMeta = document.getElementById("result-meta");
      const resultAnswer = document.getElementById("result-answer");
      const citationsList = document.getElementById("citations-list");
      const evalSummary = document.getElementById("eval-summary");
      const evalTableWrap = document.getElementById("eval-table-wrap");

      function makeEl(tag, className, text) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        if (text !== undefined && text !== null) el.textContent = String(text);
        return el;
      }

      async function loadHealth() {
        try {
          const resp = await fetch("/health");
          const data = await resp.json();
          const ok = data.status === "ok" && data.ready === true;
          healthBadge.className = "badge " + (ok ? "badge-ok" : "badge-degraded");
          healthBadge.textContent = ok
            ? "HEALTHY (" + data.clause_count + " clauses)"
            : "DEGRADED: " + (data.detail || "not ready");
          const years = Array.isArray(data.available_years) ? data.available_years.join(", ") : "";
          const rawSha = data.index_content_sha256;
          const idxSha = rawSha ? rawSha.slice(0, 12) : "none";
          provenanceLine.textContent =
            "v" + data.service_version +
            " | years: " + (years || "none") +
            " | index: " + idxSha;
        } catch (_err) {
          healthBadge.className = "badge badge-degraded";
          healthBadge.textContent = "HEALTH CHECK FAILED";
          provenanceLine.textContent = "Unable to reach /health endpoint.";
        }
      }

      async function loadEval() {
        try {
          const resp = await fetch("/eval");
          const data = await resp.json();
          if (!resp.ok) {
            evalSummary.textContent = data.detail || "Pinned evaluation unavailable.";
            evalTableWrap.replaceChildren();
            return;
          }
          const verdict = data.gate_verdict || {};
          evalSummary.textContent =
            "Split: " + data.split + " (n=" + data.questions_count + ") | " +
            (verdict.summary || "");

          const table = document.createElement("table");
          const thead = document.createElement("thead");
          const headRow = document.createElement("tr");
          const cols = [
            "Config", "recall@5", "nDCG@10", "citation P/R", "numeric", "abstain P/R", "ver conf"
          ];
          cols.forEach(
            function (label) {
              headRow.appendChild(makeEl("th", "", label));
            }
          );
          thead.appendChild(headRow);
          table.appendChild(thead);

          const tbody = document.createElement("tbody");
          const metricsMap = data.metrics_by_config || {};
          Object.keys(metricsMap).forEach(function (cfg) {
            const m = metricsMap[cfg];
            const tr = document.createElement("tr");
            const citPair =
              Number(m.citation_precision).toFixed(3) + " / " +
              Number(m.citation_recall).toFixed(3);
            const absPair =
              Number(m.abstention_precision).toFixed(3) + " / " +
              Number(m.abstention_recall).toFixed(3);
            tr.appendChild(makeEl("td", "", cfg));
            tr.appendChild(makeEl("td", "", Number(m.recall_at_5).toFixed(3)));
            tr.appendChild(makeEl("td", "", Number(m.ndcg_at_10).toFixed(3)));
            tr.appendChild(makeEl("td", "", citPair));
            tr.appendChild(makeEl("td", "", Number(m.numeric_exact_match).toFixed(3)));
            tr.appendChild(makeEl("td", "", absPair));
            tr.appendChild(makeEl("td", "", Number(m.version_confusion_rate).toFixed(3)));
            tbody.appendChild(tr);
          });
          table.appendChild(tbody);
          evalTableWrap.replaceChildren(table);
        } catch (_err) {
          evalSummary.textContent = "Unable to load /eval summary.";
        }
      }

      queryForm.addEventListener("submit", async function (evt) {
        evt.preventDefault();
        submitBtn.disabled = true;
        resultSection.classList.remove("hidden");
        resultStatus.replaceChildren(makeEl("span", "badge", "Running query..."));
        resultMeta.textContent = "";
        resultAnswer.textContent = "";
        citationsList.replaceChildren();

        const yearVal = document.getElementById("year").value.trim();
        const docTypeVal = document.getElementById("doc_type").value.trim();
        const payload = {
          question: document.getElementById("question").value,
          mode: document.getElementById("mode").value,
          config: document.getElementById("config").value
        };
        if (yearVal !== "") payload.year = Number(yearVal);
        if (docTypeVal !== "") payload.doc_type = docTypeVal;

        try {
          const resp = await fetch("/query", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
          });
          const data = await resp.json();
          if (!resp.ok) {
            resultStatus.replaceChildren(
              makeEl("span", "badge badge-degraded", "Error " + resp.status)
            );
            resultAnswer.textContent = typeof data.detail === "string"
              ? data.detail
              : JSON.stringify(data.detail || data);
            return;
          }

          const badgeClass = data.abstained ? "badge badge-warn" : "badge badge-ok";
          const badgeText = data.abstained
            ? "ABSTAINED (" + (data.abstention_reason || "unknown") + ")"
            : "VERIFIED ANSWER";
          resultStatus.replaceChildren(makeEl("span", badgeClass, badgeText));
          resultMeta.textContent =
            "mode=" + data.mode +
            " | config=" + data.config +
            " | effective_year=" + (data.effective_year === null ? "all" : data.effective_year) +
            " | latency=" + Number(data.latency_ms).toFixed(1) + "ms" +
            " | cost=$" + Number(data.cost_usd).toFixed(4);
          resultAnswer.textContent = data.answer;

          const cards = (data.citations || []).map(function (c) {
            const box = makeEl("div", "citation");
            const head = makeEl(
              "div",
              "citation-head",
              "[" + c.chunk_id + "] clause=" + c.clause_id +
              " | year=" + c.year +
              " | pages=" + c.page_start + "-" + c.page_end +
              " | score=" + Number(c.score).toFixed(3)
            );
            const body = makeEl("div", "citation-body", c.text);
            box.appendChild(head);
            box.appendChild(body);
            return box;
          });
          citationsList.replaceChildren.apply(citationsList, cards);
        } catch (_err) {
          resultStatus.replaceChildren(makeEl("span", "badge badge-degraded", "Network Error"));
          resultAnswer.textContent = "Failed to communicate with /query.";
        } finally {
          submitBtn.disabled = false;
        }
      });

      loadHealth();
      loadEval();
    })();
  </script>
</body>
</html>
"""


def create_app(
    *,
    index_dir: Path | str = DEFAULT_INDEX_DIR,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
    pinned_predictions_path: Path | str = DEFAULT_PINNED_PREDICTIONS_PATH,
    pinned_results_path: Path | str = DEFAULT_PINNED_RESULTS_PATH,
    encoder: DenseEncoder | None = None,
    reranker: Reranker | None = None,
    local_client: LLMClient | None = None,
    hosted_client: LLMClient | None = None,
    verify_integrity: bool = True,
) -> FastAPI:
    """Create and configure the isolated FastAPI application for regulatory QA."""
    state = ServiceState(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=questions_path,
        pinned_predictions_path=pinned_predictions_path,
        pinned_results_path=pinned_results_path,
        encoder=encoder,
        reranker=reranker,
        local_client=local_client,
        hosted_client=hosted_client,
        verify_integrity=verify_integrity,
    )
    state.initialize()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        state.initialize()
        try:
            yield
        finally:
            state.close()

    app = FastAPI(
        title="regrag",
        description="Citation-grounded multi-year regulatory QA service.",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.service_state = state
    app.state.metrics_registry = state.metrics.registry

    @app.middleware("http")
    async def _prometheus_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        t0 = time.perf_counter()
        raw_method = request.method.upper()
        method = raw_method if raw_method in _ALLOWED_METHODS else "OTHER"
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            elapsed = max(0.0, time.perf_counter() - t0)
            scope_route = request.scope.get("route")
            matched_path = getattr(scope_route, "path", None)
            route_label = matched_path if matched_path in _KNOWN_ROUTES else "other"
            state.metrics.http_requests_total.labels(
                route=route_label,
                method=method,
                status_class=_status_class(status_code),
            ).inc()
            state.metrics.http_request_duration_seconds.labels(
                route=route_label,
                method=method,
            ).observe(elapsed)

    @app.exception_handler(_ServiceHttpError)
    async def _service_http_error_handler(
        _request: Request, exc: _ServiceHttpError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled service exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )

    @app.get("/", response_class=HTMLResponse)
    def get_ui() -> HTMLResponse:
        return HTMLResponse(content=_INDEX_HTML, headers=_UI_SECURITY_HEADERS)

    @app.get("/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        return state.health()

    @app.get("/ready", response_model=ReadyResponse)
    def get_ready() -> Response:
        payload = state.ready()
        if payload.ready:
            return JSONResponse(status_code=status.HTTP_200_OK, content=payload.model_dump())
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )

    @app.post("/query", response_model=QueryResponse)
    def post_query(payload: QueryRequest) -> QueryResponse:
        return state.query(payload)

    @app.get("/eval")
    def get_eval() -> dict[str, Any]:
        return state.evaluate_pinned()

    @app.get("/metrics")
    def get_metrics() -> Response:
        state.refresh_index_metrics()
        return Response(
            content=generate_latest(state.metrics.registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.post("/reload", response_model=ReloadResponse)
    def post_reload(request: Request) -> ReloadResponse:
        _verify_reload_auth(request)
        try:
            return state.reload()
        except _SanitizedLoadError as exc:
            raise _ServiceHttpError(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from None
        except Exception as exc:
            logger.exception("Unexpected error during reload: %s", type(exc).__name__)
            raise _ServiceHttpError(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Reload rejected: index validation failed.",
            ) from None

    return app


def verify_startup_environment(
    *,
    index_dir: Path | str = DEFAULT_INDEX_DIR,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
    pinned_predictions_path: Path | str = DEFAULT_PINNED_PREDICTIONS_PATH,
    pinned_results_path: Path | str = DEFAULT_PINNED_RESULTS_PATH,
    require_index: bool = False,
) -> dict[str, Any]:
    """Validate corpus manifest, pinned evaluation gate, and optional/required index integrity."""
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise ServiceError("Corpus manifest is missing.")
    try:
        load_manifest(m_path)
        manifest_sha256 = compute_sha256(m_path)
    except (ManifestError, OSError) as exc:
        raise ServiceError("Corpus manifest validation failed.") from exc

    idx_dir = Path(index_dir)
    try:
        eval_report = run_eval(
            questions_path=questions_path,
            index_dir=idx_dir,
            pinned_predictions_path=pinned_predictions_path,
            pinned_results_path=pinned_results_path,
            mode="pinned",
            split="test",
        )
    except (EvalError, OSError, ValueError) as exc:
        raise ServiceError("Pinned evaluation verification failed.") from exc

    if not eval_report.gate_verdict.passed:
        raise ServiceError("Pinned evaluation gate failed.")

    sqlite_path = idx_dir / "index.sqlite"
    meta_path = idx_dir / "index_meta.json"
    has_index_artifacts = sqlite_path.exists() or meta_path.exists()
    index_verified = False
    clause_count = 0

    if require_index or has_index_artifacts:
        try:
            index_report = verify_index_integrity(idx_dir)
        except (IndexIntegrityError, OSError, ValueError) as exc:
            raise ServiceError("Retrieval index integrity verification failed.") from exc
        if index_report.manifest_sha256 != manifest_sha256:
            raise ServiceError("Retrieval index manifest_sha256 does not match corpus manifest.")
        if index_report.clause_count <= 0:
            raise ServiceError("Retrieval index contains zero clauses.")
        index_verified = True
        clause_count = index_report.clause_count

    return {
        "manifest_sha256": manifest_sha256,
        "questions_sha256": eval_report.questions_sha256,
        "predictions_sha256": eval_report.predictions_sha256,
        "eval_gate_passed": True,
        "index_verified": index_verified,
        "clause_count": clause_count,
    }


def run_server(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    index_dir: Path | str = DEFAULT_INDEX_DIR,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
    pinned_predictions_path: Path | str = DEFAULT_PINNED_PREDICTIONS_PATH,
    pinned_results_path: Path | str = DEFAULT_PINNED_RESULTS_PATH,
    log_level: str = "info",
    require_index: bool = False,
    verify_startup: bool = True,
) -> None:
    """Validate server bind parameters and launch the FastAPI app via uvicorn."""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host must be a non-empty string")
    clean_host = host.strip()

    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"port must be an integer between 1 and 65535, got {port!r}")

    if not isinstance(log_level, str) or log_level.strip().lower() not in _VALID_LOG_LEVELS:
        raise ValueError(
            f"log_level must be one of {sorted(_VALID_LOG_LEVELS)}, got {log_level!r}"
        )
    clean_log_level = log_level.strip().lower()

    if verify_startup:
        verify_startup_environment(
            index_dir=index_dir,
            manifest_path=manifest_path,
            questions_path=questions_path,
            pinned_predictions_path=pinned_predictions_path,
            pinned_results_path=pinned_results_path,
            require_index=require_index,
        )

    app = create_app(
        index_dir=index_dir,
        manifest_path=manifest_path,
        questions_path=questions_path,
        pinned_predictions_path=pinned_predictions_path,
        pinned_results_path=pinned_results_path,
    )
    uvicorn.run(app, host=clean_host, port=port, log_level=clean_log_level)


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "MAX_QUESTION_LENGTH",
    "MAX_YEAR",
    "MIN_YEAR",
    "RELOAD_TOKEN_ENV",
    "CitationResponse",
    "HealthResponse",
    "QueryRequest",
    "QueryResponse",
    "ReadyResponse",
    "ReloadResponse",
    "ServiceError",
    "ServiceState",
    "create_app",
    "run_server",
    "verify_startup_environment",
]
