"""Command-line interface for regrag."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from regrag import __version__
from regrag.corpus.fetch import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RAW_DIR,
    ChecksumMismatchError,
    FetchError,
    ManifestError,
    fetch_corpus,
)
from regrag.corpus.parse import (
    DEFAULT_PROCESSED_DIR,
    ParseError,
    parse_corpus,
)
from regrag.eval import (
    DEFAULT_PINNED_PREDICTIONS_PATH,
    DEFAULT_PINNED_RESULTS_PATH,
    DEFAULT_QUESTIONS_PATH,
    EvalError,
    format_ablation_markdown,
    run_eval,
    run_gate_negative,
)
from regrag.index.build import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EMBEDDER_MODEL,
    DEFAULT_FIXED_CHUNK_WORDS,
    DEFAULT_FIXED_OVERLAP_WORDS,
    DEFAULT_INDEX_DIR,
    IndexBuildError,
    IndexIntegrityError,
    build_index,
)
from regrag.retrieve import RetrievalError
from regrag.serve import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    ServiceError,
    run_server,
)

_UNIMPLEMENTED_PHASES: dict[str, str] = {}


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with wired P1/P2/P3/P4 subcommands."""
    parser = argparse.ArgumentParser(
        prog="regrag",
        description="Citation-grounded retrieval and evaluation over multi-year regulations.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    subparsers.add_parser("version", help="Print package version.")

    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Fetch and verify regulation PDFs declared in the corpus manifest.",
    )
    fetch_parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the corpus manifest JSON file.",
    )
    fetch_parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory where raw regulation PDFs are stored.",
    )
    fetch_parser.add_argument(
        "--doc-id",
        action="append",
        dest="doc_ids",
        default=None,
        help="Restrict fetching to specific doc_id (repeatable).",
    )
    fetch_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even when a verified local PDF already exists.",
    )

    parse_parser = subparsers.add_parser(
        "parse",
        help="Parse regulation PDFs into deterministic clause and page JSONL artifacts.",
    )
    parse_parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the corpus manifest JSON file.",
    )
    parse_parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing downloaded regulation PDFs.",
    )
    parse_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Output directory for clauses.jsonl, pages.jsonl, and parse_summary.json.",
    )
    parse_parser.add_argument(
        "--doc-id",
        action="append",
        dest="doc_ids",
        default=None,
        help="Restrict parsing to specific doc_id (repeatable).",
    )

    index_parser = subparsers.add_parser(
        "index",
        help="Build local SQLite FTS5 lexical and dense embedding retrieval indexes.",
    )
    index_parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the corpus manifest JSON file.",
    )
    index_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory containing parsed clauses.jsonl and pages.jsonl artifacts.",
    )
    index_parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Output directory for index.sqlite and index_meta.json.",
    )
    index_parser.add_argument(
        "--embedder",
        type=str,
        default=DEFAULT_EMBEDDER_MODEL,
        help="SentenceTransformer model identifier for dense clause embeddings.",
    )
    index_parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size used during dense embedding encoding.",
    )
    index_parser.add_argument(
        "--fixed-chunk-words",
        type=int,
        default=DEFAULT_FIXED_CHUNK_WORDS,
        help="Word window size for the fixed-chunk baseline.",
    )
    index_parser.add_argument(
        "--fixed-overlap-words",
        type=int,
        default=DEFAULT_FIXED_OVERLAP_WORDS,
        help="Word overlap between consecutive fixed-size chunks.",
    )

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run deterministic evaluation benchmark and gate.",
    )
    eval_parser.add_argument(
        "--mode",
        choices=["auto", "live", "pinned"],
        default="auto",
        help="Evaluation mode: auto (live if index exists else pinned), live, or pinned.",
    )
    eval_parser.add_argument(
        "--split",
        choices=["test", "dev", "all"],
        default="test",
        help="Question split to evaluate.",
    )
    eval_parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS_PATH,
        help="Path to the evaluation questions JSONL file.",
    )
    eval_parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Directory containing index.sqlite and index_meta.json for live evaluation.",
    )
    eval_parser.add_argument(
        "--pinned-predictions",
        type=Path,
        default=DEFAULT_PINNED_PREDICTIONS_PATH,
        help="Path to pinned predictions JSONL artifact.",
    )
    eval_parser.add_argument(
        "--pinned-results",
        type=Path,
        default=DEFAULT_PINNED_RESULTS_PATH,
        help="Path to pinned results JSON metadata artifact.",
    )
    eval_parser.add_argument(
        "--write-pinned",
        action="store_true",
        help="Persist pinned predictions and results digests after a live run.",
    )
    eval_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path (.md or .json) to write the evaluation report.",
    )

    gate_negative_parser = subparsers.add_parser(
        "gate-negative",
        help="Run negative-control evaluation gate checks.",
    )
    gate_negative_parser.add_argument(
        "--mode",
        choices=["auto", "live", "pinned"],
        default="auto",
        help="Evaluation mode: auto (live if index exists else pinned), live, or pinned.",
    )
    gate_negative_parser.add_argument(
        "--split",
        choices=["test", "dev"],
        default="test",
        help="Question split to verify with negative controls.",
    )
    gate_negative_parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS_PATH,
        help="Path to the evaluation questions JSONL file.",
    )
    gate_negative_parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Directory containing index.sqlite and index_meta.json for live evaluation.",
    )
    gate_negative_parser.add_argument(
        "--pinned-predictions",
        type=Path,
        default=DEFAULT_PINNED_PREDICTIONS_PATH,
        help="Path to pinned predictions JSONL artifact.",
    )
    gate_negative_parser.add_argument(
        "--pinned-results",
        type=Path,
        default=DEFAULT_PINNED_RESULTS_PATH,
        help="Path to pinned results JSON metadata artifact.",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Run citation-grounded QA API service.",
        description="Run citation-grounded QA API service.",
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_HOST,
        help="Host interface to bind the API server.",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="TCP port to bind the API server.",
    )
    serve_parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Directory containing index.sqlite and index_meta.json.",
    )
    serve_parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the corpus manifest JSON file.",
    )
    serve_parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS_PATH,
        help="Path to the evaluation questions JSONL file.",
    )
    serve_parser.add_argument(
        "--pinned-predictions",
        type=Path,
        default=DEFAULT_PINNED_PREDICTIONS_PATH,
        help="Path to pinned predictions JSONL artifact.",
    )
    serve_parser.add_argument(
        "--pinned-results",
        type=Path,
        default=DEFAULT_PINNED_RESULTS_PATH,
        help="Path to pinned results JSON metadata artifact.",
    )
    serve_parser.add_argument(
        "--log-level",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        default="info",
        help="Uvicorn logging verbosity level.",
    )
    serve_parser.add_argument(
        "--require-index",
        action="store_true",
        help="Fail startup verification if local index artifacts are missing or invalid.",
    )

    return parser


def _run_fetch(args: argparse.Namespace) -> int:
    try:
        results = fetch_corpus(
            manifest_path=args.manifest,
            raw_dir=args.raw_dir,
            doc_ids=args.doc_ids,
            force=args.force,
        )
    except (ManifestError, ChecksumMismatchError, FetchError) as exc:
        print(f"regrag fetch: {exc}", file=sys.stderr)
        return 1

    for result in results:
        print(
            f"{result.doc_id}: {result.status} "
            f"({result.size_bytes} bytes, attempts={result.attempts}, "
            f"sha256={result.sha256[:12]}) -> {result.path}"
        )
    return 0


def _run_parse(args: argparse.Namespace) -> int:
    try:
        report = parse_corpus(
            manifest_path=args.manifest,
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            doc_ids=args.doc_ids,
        )
    except (ManifestError, ParseError) as exc:
        print(f"regrag parse: {exc}", file=sys.stderr)
        return 1

    print(
        f"Parsed {report.documents_parsed} document(s): "
        f"{report.total_pages} pages, {report.total_clauses} clauses -> "
        f"{report.clauses_path} "
        f"(clauses_sha256={report.clauses_sha256[:12]}, "
        f"pages_sha256={report.pages_sha256[:12]})"
    )
    return 0


def _run_index(args: argparse.Namespace) -> int:
    try:
        report = build_index(
            processed_dir=args.processed_dir,
            manifest_path=args.manifest,
            index_dir=args.index_dir,
            embedder_model=args.embedder,
            batch_size=args.batch_size,
            fixed_chunk_words=args.fixed_chunk_words,
            fixed_overlap_words=args.fixed_overlap_words,
        )
    except (ManifestError, IndexBuildError, IndexIntegrityError, ValueError) as exc:
        print(f"regrag index: {exc}", file=sys.stderr)
        return 1

    print(
        f"Indexed {report.clause_count} clauses, {report.fixed_chunk_count} fixed chunks "
        f"(embedder={report.embedder_model}, dim={report.embedding_dim}, "
        f"content_sha256={report.content_sha256[:12]}, "
        f"index_sqlite_sha256={report.index_sqlite_sha256[:12]}) -> "
        f"{report.sqlite_path}, {report.meta_path}"
    )
    return 0


def _run_eval(args: argparse.Namespace) -> int:
    try:
        report = run_eval(
            questions_path=args.questions,
            index_dir=args.index_dir,
            pinned_predictions_path=args.pinned_predictions,
            pinned_results_path=args.pinned_results,
            mode=args.mode,
            split=args.split,
            write_pinned=args.write_pinned,
            output_path=args.output,
        )
    except (EvalError, RetrievalError, IndexIntegrityError, ValueError) as exc:
        print(f"regrag eval: {exc}", file=sys.stderr)
        return 1

    print(format_ablation_markdown(report))
    return 0 if report.gate_verdict.passed else 1


def _run_gate_negative(args: argparse.Namespace) -> int:
    try:
        neg_report = run_gate_negative(
            questions_path=args.questions,
            index_dir=args.index_dir,
            pinned_predictions_path=args.pinned_predictions,
            pinned_results_path=args.pinned_results,
            mode=args.mode,
            split=args.split,
        )
    except (EvalError, RetrievalError, IndexIntegrityError, ValueError) as exc:
        print(f"regrag gate-negative: {exc}", file=sys.stderr)
        return 1

    overall = "PASS" if neg_report.passed else "FAIL"
    print(f"NEGATIVE-CONTROL GATE: {overall} (split={neg_report.split})")
    for ctrl in neg_report.controls:
        status = "PASS" if ctrl.passed else "FAIL"
        verdict_label = "PASS" if ctrl.gate_verdict.passed else "FAIL"
        print(
            f"- {ctrl.name}: {status} "
            f"(mutation_precondition={ctrl.mutation_precondition}, "
            f"gate_verdict={verdict_label}; {ctrl.detail})"
        )
    return 0 if neg_report.passed else 1


def _run_serve(args: argparse.Namespace) -> int:
    try:
        run_server(
            host=args.host,
            port=args.port,
            index_dir=args.index_dir,
            manifest_path=args.manifest,
            questions_path=args.questions,
            pinned_predictions_path=args.pinned_predictions,
            pinned_results_path=args.pinned_results,
            log_level=args.log_level,
            require_index=args.require_index,
        )
    except (ServiceError, ValueError, OSError) as exc:
        print(f"regrag serve: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for regrag."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "version":
        print(f"regrag {__version__}")
        return 0
    if args.subcommand == "fetch":
        return _run_fetch(args)
    if args.subcommand == "parse":
        return _run_parse(args)
    if args.subcommand == "index":
        return _run_index(args)
    if args.subcommand == "eval":
        return _run_eval(args)
    if args.subcommand == "gate-negative":
        return _run_gate_negative(args)
    if args.subcommand == "serve":
        return _run_serve(args)

    raise RuntimeError(f"Unhandled subcommand: {args.subcommand!r}")


__all__ = ["build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
