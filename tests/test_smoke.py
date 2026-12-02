"""Smoke tests for regrag packaging, CLI wiring, phase gating, Makefile, and public exports."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import regrag
from regrag import _phase, cli
from regrag.corpus.fetch import ChecksumMismatchError, FetchError, FetchResult, ManifestError
from regrag.corpus.parse import ParseError, ParseReport
from regrag.eval import (
    ABLATION_CONFIGS,
    ConfigMetrics,
    EvalError,
    EvalRunReport,
    GateCheck,
    GateVerdict,
    NegativeControlOutcome,
    NegativeGateReport,
)
from regrag.index.build import IndexBuildError, IndexIntegrityError, IndexReport
from regrag.retrieve import RetrievalError
from regrag.serve import ServiceError


def _build_minimal_pdf(lines: list[str]) -> bytes:
    """Build a valid single-page PDF 1.4 binary parseable by pdfplumber."""
    text_ops = ["BT", "/F1 11 Tf", "72 720 Td"]
    for idx, line in enumerate(lines):
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            text_ops.append("0 -16 Td")
        text_ops.append(f"({escaped}) Tj")
    text_ops.append("ET")
    stream = "\n".join(text_ops).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def test_version_matches_metadata() -> None:
    assert isinstance(regrag.__version__, str)
    assert len(regrag.__version__) > 0
    installed_version = importlib.metadata.version("regrag")
    assert regrag.__version__ == installed_version


def test_version_fallback_when_package_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_version(package_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(package_name)

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    reloaded = importlib.reload(regrag)
    try:
        assert reloaded.__version__ == "0.0.0+unknown"
    finally:
        monkeypatch.undo()
        importlib.reload(regrag)


def test_py_typed_marker_present(repo_root: Path) -> None:
    assert (repo_root / "src" / "regrag" / "py.typed").is_file()


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["version"])
    assert code == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == f"regrag {regrag.__version__}"


def test_cli_empty_args_exits_two() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main([])
    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["version", "--help"],
        ["fetch", "--help"],
        ["parse", "--help"],
        ["index", "--help"],
        ["eval", "--help"],
        ["gate-negative", "--help"],
        ["serve", "--help"],
    ],
)
def test_cli_help_exits_zero(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "usage:" in captured.out.lower()


def test_cli_fetch_forwards_flags_and_prints_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_kwargs: dict[str, Any] = {}
    manifest = tmp_path / "manifest.json"
    raw_dir = tmp_path / "raw"

    def fake_fetch_corpus(**kwargs: Any) -> list[FetchResult]:
        captured_kwargs.update(kwargs)
        return [
            FetchResult(
                doc_id="fia_2024_technical",
                path=raw_dir / "doc.pdf",
                status="skipped_verified",
                sha256="a" * 64,
                size_bytes=1234,
                attempts=0,
            )
        ]

    monkeypatch.setattr(cli, "fetch_corpus", fake_fetch_corpus)

    code = cli.main(
        [
            "fetch",
            "--manifest",
            str(manifest),
            "--raw-dir",
            str(raw_dir),
            "--doc-id",
            "fia_2024_technical",
            "--doc-id",
            "fia_2025_technical",
            "--force",
        ]
    )
    assert code == 0
    assert captured_kwargs == {
        "manifest_path": manifest,
        "raw_dir": raw_dir,
        "doc_ids": ["fia_2024_technical", "fia_2025_technical"],
        "force": True,
    }
    out = capsys.readouterr().out
    assert "fia_2024_technical" in out
    assert "skipped_verified" in out


def test_cli_fetch_error_returns_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def failing_fetch_corpus(**kwargs: Any) -> list[FetchResult]:
        raise FetchError("simulated download failure")

    monkeypatch.setattr(cli, "fetch_corpus", failing_fetch_corpus)

    code = cli.main(["fetch", "--manifest", str(tmp_path / "manifest.json")])
    assert code == 1
    captured = capsys.readouterr()
    assert "simulated download failure" in captured.err


def test_cli_fetch_checksum_mismatch_returns_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def mismatch_fetch_corpus(**kwargs: Any) -> list[FetchResult]:
        raise ChecksumMismatchError("SHA-256 mismatch for doc")

    monkeypatch.setattr(cli, "fetch_corpus", mismatch_fetch_corpus)

    code = cli.main(["fetch", "--manifest", str(tmp_path / "manifest.json")])
    assert code == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_cli_fetch_and_parse_missing_manifest_error_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing_manifest.json"
    assert cli.main(["fetch", "--manifest", str(missing)]) == 1
    assert "regrag fetch:" in capsys.readouterr().err

    assert cli.main(["parse", "--manifest", str(missing)]) == 1
    assert "regrag parse:" in capsys.readouterr().err

    assert cli.main(["index", "--manifest", str(missing)]) == 1
    assert "regrag index:" in capsys.readouterr().err


def test_cli_parse_end_to_end_with_synthetic_pdf(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()

    pdf_bytes = _build_minimal_pdf(
        [
            "ARTICLE 4: MASS",
            "4.1 Minimum mass",
            "The mass of the car, without fuel, must not be less than 798kg.",
        ]
    )
    pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
    pdf_name = "synthetic_2024_tech.pdf"
    (raw_dir / pdf_name).write_bytes(pdf_bytes)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_version": 1,
                "corpus_name": "synthetic-test",
                "documents": [
                    {
                        "doc_id": "syn_2024_technical",
                        "year": 2024,
                        "doc_type": "technical",
                        "issue": "Issue 1",
                        "published_date": "2024-01-01",
                        "title": "Synthetic 2024 Technical Regulations",
                        "filename": pdf_name,
                        "url": "https://example.com/synthetic_2024_tech.pdf",
                        "sha256": pdf_sha,
                        "expected_bytes": len(pdf_bytes),
                        "expected_pages": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    code = cli.main(
        [
            "parse",
            "--manifest",
            str(manifest_path),
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(processed_dir),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Parsed 1 document(s): 1 pages" in out
    assert (processed_dir / "clauses.jsonl").is_file()
    assert (processed_dir / "pages.jsonl").is_file()
    assert (processed_dir / "parse_summary.json").is_file()
    clauses_text = (processed_dir / "clauses.jsonl").read_text(encoding="utf-8")
    assert "798kg" in clauses_text


def test_cli_parse_forwards_flags_and_prints_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_kwargs: dict[str, Any] = {}
    manifest = tmp_path / "manifest.json"
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    def fake_parse_corpus(**kwargs: Any) -> ParseReport:
        captured_kwargs.update(kwargs)
        return ParseReport(
            manifest_sha256="1" * 64,
            documents_parsed=2,
            total_pages=20,
            total_clauses=85,
            clauses_path=processed_dir / "clauses.jsonl",
            pages_path=processed_dir / "pages.jsonl",
            summary_path=processed_dir / "parse_summary.json",
            clauses_sha256="2" * 64,
            pages_sha256="3" * 64,
        )

    monkeypatch.setattr(cli, "parse_corpus", fake_parse_corpus)

    code = cli.main(
        [
            "parse",
            "--manifest",
            str(manifest),
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(processed_dir),
            "--doc-id",
            "fia_2024_sporting",
        ]
    )
    assert code == 0
    assert captured_kwargs == {
        "manifest_path": manifest,
        "raw_dir": raw_dir,
        "processed_dir": processed_dir,
        "doc_ids": ["fia_2024_sporting"],
    }
    out = capsys.readouterr().out
    assert "Parsed 2 document(s)" in out
    assert "85 clauses" in out


def test_cli_parse_error_returns_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def failing_parse_corpus(**kwargs: Any) -> ParseReport:
        raise ParseError("missing raw PDF")

    monkeypatch.setattr(cli, "parse_corpus", failing_parse_corpus)

    code = cli.main(["parse", "--raw-dir", str(tmp_path / "raw")])
    assert code == 1
    captured = capsys.readouterr()
    assert "missing raw PDF" in captured.err


def test_cli_index_forwards_flags_and_prints_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_kwargs: dict[str, Any] = {}
    manifest = tmp_path / "manifest.json"
    processed_dir = tmp_path / "processed"
    index_dir = tmp_path / "index"

    def fake_build_index(**kwargs: Any) -> IndexReport:
        captured_kwargs.update(kwargs)
        return IndexReport(
            schema_version=1,
            corpus_name="fia-f1-regulations",
            manifest_sha256="a" * 64,
            clauses_sha256="b" * 64,
            pages_sha256="c" * 64,
            index_sqlite_sha256="d" * 64,
            content_sha256="e" * 64,
            embedder_model="custom/e5-test",
            embedding_dim=384,
            clause_count=412,
            fixed_chunk_count=128,
            fixed_chunk_words=250,
            fixed_overlap_words=50,
            available_years=(2024, 2025),
            available_doc_types=("sporting", "technical"),
            available_section_kinds=("appendix", "normative"),
            index_dir=index_dir,
            sqlite_path=index_dir / "index.sqlite",
            meta_path=index_dir / "index_meta.json",
        )

    monkeypatch.setattr(cli, "build_index", fake_build_index)

    code = cli.main(
        [
            "index",
            "--manifest",
            str(manifest),
            "--processed-dir",
            str(processed_dir),
            "--index-dir",
            str(index_dir),
            "--embedder",
            "custom/e5-test",
            "--batch-size",
            "32",
            "--fixed-chunk-words",
            "250",
            "--fixed-overlap-words",
            "50",
        ]
    )
    assert code == 0
    assert captured_kwargs == {
        "processed_dir": processed_dir,
        "manifest_path": manifest,
        "index_dir": index_dir,
        "embedder_model": "custom/e5-test",
        "batch_size": 32,
        "fixed_chunk_words": 250,
        "fixed_overlap_words": 50,
    }
    out_lines = capsys.readouterr().out.strip().splitlines()
    assert len(out_lines) == 1
    out = out_lines[0]
    assert "412 clauses" in out
    assert "128 fixed chunks" in out
    assert f"content_sha256={'e' * 12}" in out
    assert f"index_sqlite_sha256={'d' * 12}" in out
    assert str(index_dir / "index.sqlite") in out
    assert str(index_dir / "index_meta.json") in out


@pytest.mark.parametrize(
    ("exc_factory", "expected_msg"),
    [
        (lambda: IndexBuildError("corrupt clauses.jsonl"), "corrupt clauses.jsonl"),
        (lambda: IndexIntegrityError("FTS5 row mismatch"), "FTS5 row mismatch"),
        (lambda: ManifestError("bad manifest schema"), "bad manifest schema"),
        (lambda: ValueError("batch_size must be a positive integer"), "batch_size must be"),
    ],
)
def test_cli_index_errors_return_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    exc_factory: Any,
    expected_msg: str,
) -> None:
    def failing_build_index(**kwargs: Any) -> IndexReport:
        raise exc_factory()

    monkeypatch.setattr(cli, "build_index", failing_build_index)

    code = cli.main(["index", "--index-dir", str(tmp_path / "index")])
    assert code == 1
    captured = capsys.readouterr()
    assert "regrag index:" in captured.err
    assert expected_msg in captured.err


def _make_fake_eval_report(
    *, passed: bool, split: str = "test", mode: str = "pinned"
) -> EvalRunReport:
    metrics_by_config = {
        cfg: ConfigMetrics(
            config=cfg,
            question_count=120,
            answerable_count=100,
            unanswerable_count=20,
            numeric_count=32,
            version_target_count=12,
            recall_at_5=0.80 if cfg != "bm25_fixed" else 0.50,
            ndcg_at_10=0.82 if cfg != "bm25_fixed" else 0.52,
            citation_precision=0.75 if cfg != "bm25_fixed" else 0.45,
            citation_recall=0.78 if cfg != "bm25_fixed" else 0.48,
            numeric_exact_match=0.72 if cfg != "bm25_fixed" else 0.40,
            abstention_precision=0.85,
            abstention_recall=0.90,
            version_confusion_rate=0.0,
            mean_latency_ms=12.5,
            cost_per_1k_queries_usd=0.0,
        )
        for cfg in ABLATION_CONFIGS
    }
    verdict = GateVerdict(
        passed=passed,
        candidate_config="extractive",
        baseline_config="bm25_fixed",
        split=split,
        checks=(
            GateCheck(
                name="ndcg_gain_vs_baseline",
                passed=passed,
                actual=0.30 if passed else 0.02,
                threshold=0.08,
                detail="synthetic check",
            ),
        ),
        summary=f"GATE VERDICT: {'PASS' if passed else 'FAIL'}",
    )
    return EvalRunReport(
        mode=mode,
        split=split,
        questions_count=120,
        questions_sha256="a" * 64,
        predictions_sha256="b" * 64,
        metrics_by_config=metrics_by_config,
        gate_verdict=verdict,
        duration_s=0.12,
    )


def _make_fake_negative_report(*, passed: bool, split: str = "test") -> NegativeGateReport:
    fail_verdict = GateVerdict(
        passed=not passed,
        candidate_config="bm25_fixed",
        baseline_config="bm25_fixed",
        split=split,
        checks=(),
        summary="synthetic negative verdict",
    )
    return NegativeGateReport(
        passed=passed,
        split=split,
        controls=(
            NegativeControlOutcome(
                name="bm25_fixed_as_candidate",
                passed=passed,
                mutation_precondition=True,
                gate_verdict=fail_verdict,
                detail=f"precondition=True, gate_passed={not passed}",
            ),
            NegativeControlOutcome(
                name="version_blind_sabotage",
                passed=passed,
                mutation_precondition=True,
                gate_verdict=fail_verdict,
                detail=(
                    f"version_confusion_rate=0.5000, precondition=True, "
                    f"gate_passed={not passed}"
                ),
            ),
        ),
    )


def test_cli_eval_forwards_flags_and_returns_zero_on_pass(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_kwargs: dict[str, Any] = {}
    questions = tmp_path / "questions.jsonl"
    index_dir = tmp_path / "index"
    pinned_preds = tmp_path / "pinned_predictions.jsonl"
    pinned_res = tmp_path / "pinned_results.json"
    out_path = tmp_path / "report.md"

    def fake_run_eval(**kwargs: Any) -> EvalRunReport:
        captured_kwargs.update(kwargs)
        return _make_fake_eval_report(passed=True, split="dev", mode="live")

    monkeypatch.setattr(cli, "run_eval", fake_run_eval)

    code = cli.main(
        [
            "eval",
            "--mode",
            "live",
            "--split",
            "dev",
            "--questions",
            str(questions),
            "--index-dir",
            str(index_dir),
            "--pinned-predictions",
            str(pinned_preds),
            "--pinned-results",
            str(pinned_res),
            "--write-pinned",
            "--output",
            str(out_path),
        ]
    )
    assert code == 0
    assert captured_kwargs == {
        "questions_path": questions,
        "index_dir": index_dir,
        "pinned_predictions_path": pinned_preds,
        "pinned_results_path": pinned_res,
        "mode": "live",
        "split": "dev",
        "write_pinned": True,
        "output_path": out_path,
    }
    out = capsys.readouterr().out
    assert "Evaluation Ablation (dev, mode=live, n=120)" in out
    assert "**GATE VERDICT: PASS**" in out


def test_cli_eval_returns_one_on_gate_fail(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli,
        "run_eval",
        lambda **kwargs: _make_fake_eval_report(passed=False, split="test", mode="pinned"),
    )

    code = cli.main(["eval", "--mode", "pinned", "--split", "test"])
    assert code == 1
    out = capsys.readouterr().out
    assert "**GATE VERDICT: FAIL**" in out


@pytest.mark.parametrize(
    ("exc_factory", "expected_msg"),
    [
        (lambda: EvalError("questions_sha256 mismatch"), "questions_sha256 mismatch"),
        (lambda: RetrievalError("corrupt query"), "corrupt query"),
        (lambda: IndexIntegrityError("stale index"), "stale index"),
        (lambda: ValueError("invalid split"), "invalid split"),
    ],
)
def test_cli_eval_errors_return_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc_factory: Any,
    expected_msg: str,
) -> None:
    def failing_run_eval(**kwargs: Any) -> EvalRunReport:
        raise exc_factory()

    monkeypatch.setattr(cli, "run_eval", failing_run_eval)

    code = cli.main(["eval", "--mode", "pinned"])
    assert code == 1
    err = capsys.readouterr().err
    assert "regrag eval:" in err
    assert expected_msg in err


def test_cli_gate_negative_forwards_flags_and_returns_zero_on_pass(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_kwargs: dict[str, Any] = {}
    questions = tmp_path / "questions.jsonl"
    index_dir = tmp_path / "index"
    pinned_preds = tmp_path / "pinned_predictions.jsonl"
    pinned_res = tmp_path / "pinned_results.json"

    def fake_run_gate_negative(**kwargs: Any) -> NegativeGateReport:
        captured_kwargs.update(kwargs)
        return _make_fake_negative_report(passed=True, split="dev")

    monkeypatch.setattr(cli, "run_gate_negative", fake_run_gate_negative)

    code = cli.main(
        [
            "gate-negative",
            "--mode",
            "pinned",
            "--split",
            "dev",
            "--questions",
            str(questions),
            "--index-dir",
            str(index_dir),
            "--pinned-predictions",
            str(pinned_preds),
            "--pinned-results",
            str(pinned_res),
        ]
    )
    assert code == 0
    assert captured_kwargs == {
        "questions_path": questions,
        "index_dir": index_dir,
        "pinned_predictions_path": pinned_preds,
        "pinned_results_path": pinned_res,
        "mode": "pinned",
        "split": "dev",
    }
    out = capsys.readouterr().out
    assert "NEGATIVE-CONTROL GATE: PASS (split=dev)" in out
    assert "bm25_fixed_as_candidate: PASS" in out
    assert "version_blind_sabotage: PASS" in out
    assert "mutation_precondition=True" in out


def test_cli_gate_negative_returns_one_on_fail(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli,
        "run_gate_negative",
        lambda **kwargs: _make_fake_negative_report(passed=False, split="test"),
    )

    code = cli.main(["gate-negative", "--mode", "pinned"])
    assert code == 1
    out = capsys.readouterr().out
    assert "NEGATIVE-CONTROL GATE: FAIL (split=test)" in out
    assert "bm25_fixed_as_candidate: FAIL" in out


@pytest.mark.parametrize(
    ("exc_factory", "expected_msg"),
    [
        (lambda: EvalError("missing pinned artifact"), "missing pinned artifact"),
        (lambda: RetrievalError("retriever failed"), "retriever failed"),
        (lambda: IndexIntegrityError("bad sqlite digest"), "bad sqlite digest"),
        (lambda: ValueError("bad threshold"), "bad threshold"),
    ],
)
def test_cli_gate_negative_errors_return_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc_factory: Any,
    expected_msg: str,
) -> None:
    def failing_run_gate_negative(**kwargs: Any) -> NegativeGateReport:
        raise exc_factory()

    monkeypatch.setattr(cli, "run_gate_negative", failing_run_gate_negative)

    code = cli.main(["gate-negative", "--mode", "pinned"])
    assert code == 1
    err = capsys.readouterr().err
    assert "regrag gate-negative:" in err
    assert expected_msg in err


def test_cli_serve_forwards_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured_kwargs: dict[str, Any] = {}
    index_dir = tmp_path / "index"
    manifest = tmp_path / "manifest.json"
    questions = tmp_path / "questions.jsonl"
    pinned_preds = tmp_path / "pinned_predictions.jsonl"
    pinned_res = tmp_path / "pinned_results.json"

    def fake_run_server(**kwargs: Any) -> None:
        captured_kwargs.update(kwargs)

    monkeypatch.setattr(cli, "run_server", fake_run_server)

    code = cli.main(
        [
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "9001",
            "--index-dir",
            str(index_dir),
            "--manifest",
            str(manifest),
            "--questions",
            str(questions),
            "--pinned-predictions",
            str(pinned_preds),
            "--pinned-results",
            str(pinned_res),
            "--log-level",
            "debug",
        ]
    )
    assert code == 0
    assert captured_kwargs == {
        "host": "0.0.0.0",
        "port": 9001,
        "index_dir": index_dir,
        "manifest_path": manifest,
        "questions_path": questions,
        "pinned_predictions_path": pinned_preds,
        "pinned_results_path": pinned_res,
        "log_level": "debug",
    }


@pytest.mark.parametrize(
    ("exc_factory", "expected_msg"),
    [
        (lambda: ServiceError("service initialization failed"), "service initialization failed"),
        (
            lambda: ValueError("port must be between 1 and 65535"),
            "port must be between 1 and 65535",
        ),
        (lambda: OSError("address already in use"), "address already in use"),
    ],
)
def test_cli_serve_errors_return_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc_factory: Any,
    expected_msg: str,
) -> None:
    def failing_run_server(**kwargs: Any) -> None:
        raise exc_factory()

    monkeypatch.setattr(cli, "run_server", failing_run_server)

    code = cli.main(["serve", "--port", "8000"])
    assert code == 1
    err = capsys.readouterr().err
    assert "regrag serve:" in err
    assert expected_msg in err


def test_run_module_as_main(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["regrag", "version"])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("regrag", run_name="__main__")
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == f"regrag {regrag.__version__}"


def test_run_cli_module_as_main(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["regrag", "version"])
    assert cli.__file__ is not None
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(cli.__file__, run_name="__main__")
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == f"regrag {regrag.__version__}"


def test_python_m_regrag_version_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "regrag", "version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == f"regrag {regrag.__version__}"


def test_python_m_regrag_cli_version_and_phase_gate_subprocess() -> None:
    version_proc = subprocess.run(
        [sys.executable, "-m", "regrag.cli", "version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert version_proc.returncode == 0
    assert version_proc.stdout.strip() == f"regrag {regrag.__version__}"

    serve_proc = subprocess.run(
        [sys.executable, "-m", "regrag.cli", "serve", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert serve_proc.returncode == 0
    assert "--host" in serve_proc.stdout
    assert "--port" in serve_proc.stdout


def test_console_script_entry_point() -> None:
    eps = importlib.metadata.entry_points(group="console_scripts")
    matches = [ep for ep in eps if ep.name == "regrag"]
    assert len(matches) == 1
    assert matches[0].value == "regrag.cli:main"


def test_installed_console_script_version_and_phase_gate() -> None:
    script_name = "regrag.exe" if sys.platform == "win32" else "regrag"
    script_path = Path(sys.executable).parent / script_name
    assert script_path.is_file(), f"Expected installed console script at {script_path}"

    version_proc = subprocess.run(
        [str(script_path), "version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert version_proc.returncode == 0
    assert version_proc.stdout.strip() == f"regrag {regrag.__version__}"

    serve_proc = subprocess.run(
        [str(script_path), "serve", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert serve_proc.returncode == 0
    assert "--host" in serve_proc.stdout
    assert "--port" in serve_proc.stdout


def test_makefile_help_and_docker_phase_gate(repo_root: Path) -> None:
    makefile_text = (repo_root / "Makefile").read_text(encoding="utf-8")
    assert not re.search(r"@echo[^\n]*\(P[0-9]\)", makefile_text), (
        "Makefile must not use unquoted @echo with parenthesized phase tags (breaks POSIX sh)"
    )
    assert "todo('P5', 'docker')" in makefile_text

    make_exe = shutil.which("make")
    if make_exe is not None:
        help_proc = subprocess.run(
            [make_exe, "-C", str(repo_root), "help"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert help_proc.returncode == 0, f"make help failed: {help_proc.stderr}"
        assert "regrag targets:" in help_proc.stdout
        assert "(P1)" in help_proc.stdout
        assert "(P5)" in help_proc.stdout

        docker_proc = subprocess.run(
            [make_exe, "-C", str(repo_root), "docker", f"PY={sys.executable}"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert docker_proc.returncode != 0
        docker_combined = docker_proc.stdout + docker_proc.stderr
        assert "P5" in docker_combined
        assert "docker" in docker_combined
        assert "is not implemented yet" in docker_combined


def test_cli_unknown_subcommand_exits_two() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["unknown-subcommand"])
    assert exc_info.value.code == 2


def test_cli_unimplemented_subcommands_empty() -> None:
    assert cli._UNIMPLEMENTED_PHASES == {}


@pytest.mark.parametrize(
    "module_name",
    [
        "regrag.corpus",
        "regrag.corpus.fetch",
        "regrag.corpus.parse",
        "regrag.index",
        "regrag.index.build",
        "regrag.retrieve",
        "regrag.answer",
        "regrag.eval",
        "regrag.eval.metrics",
        "regrag.eval.run",
        "regrag.serve",
    ],
)
def test_implemented_modules_export_public_api(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    exported = getattr(mod, "__all__", None)
    assert isinstance(exported, list) and len(exported) > 0
    for symbol in exported:
        assert hasattr(mod, symbol), f"{module_name}.__all__ lists missing symbol {symbol!r}"


def test_phase_todo_message_content() -> None:
    with pytest.raises(SystemExit) as exc_info:
        _phase.todo("P5", "docker")
    message = str(exc_info.value)
    assert "regrag:" in message
    assert "P5" in message
    assert "docker" in message
    assert "see README status table" in message
