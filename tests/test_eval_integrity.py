"""Repository hygiene and P0/P1/P2/P3/P4/P5/P6/P7 evaluation integrity checks."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from regrag.corpus.fetch import load_manifest
from regrag.eval import load_questions
from regrag.eval.metrics import (
    QuestionPrediction,
    score_question_citations,
    score_question_numeric,
    score_question_retrieval,
)

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

_VERIFIED_2024_TECH_SHA256 = "a940dd6c01b058c17f8da5392fb20b497b8967848c1c62905453b955b6d58c18"
_VERIFIED_2025_TECH_SHA256 = "454b76e2b388e61db50c0d116ff59477848a0b7e081f38142242808213dc0826"
_VERIFIED_2024_SPORT_SHA256 = "82f8048dcc2c86c26e8d69321f2700ea9b274346e28bade43815dea31a3993a3"
_VERIFIED_2025_SPORT_SHA256 = "525eef22a60f0755a4468281dd7c78c5ea5bd0eec38dc1b09cc31a0c0132854e"

_VALID_VERDICTS = {"PASS", "PARTIAL", "FAIL"}
_VALID_SECTION_KINDS = {"normative", "appendix", "amendment_preview"}
_FORBIDDEN_EXTENSIONS = (".pdf", ".sqlite", ".sqlite3", ".db", ".npy")
_FORBIDDEN_DIRS = ("data/raw", "data/processed", "data/cache", "data/index", "spike")
_NON_GIT_IGNORED_DIRS = (
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "data/raw",
    "data/processed",
    "data/cache",
    "data/index",
)
_REQUIRED_CORE_PACKAGES = {
    "pdfplumber",
    "sentence-transformers",
    "fastapi",
    "prometheus-client",
    "requests",
    "numpy",
    "pydantic",
    "uvicorn",
}
_FORBIDDEN_PACKAGE_PREFIXES = (
    "pymupdf",
    "fitz",
    "langchain",
    "llama-index",
    "pinecone",
    "weaviate",
    "qdrant",
    "chromadb",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _strip_leading_dot_slash(path: str) -> str:
    normalized = path.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _is_forbidden_repo_path(path: str) -> bool:
    lowered = _strip_leading_dot_slash(path).lower()
    if not lowered:
        return False
    basename = lowered.rsplit("/", 1)[-1]
    if basename == ".env" or basename.startswith(".env."):
        return True
    if any(lowered.endswith(ext) for ext in _FORBIDDEN_EXTENSIONS):
        return True
    return any(
        lowered == forbidden_dir or lowered.startswith(f"{forbidden_dir}/")
        for forbidden_dir in _FORBIDDEN_DIRS
    )


def _is_non_git_ignored(path: str) -> bool:
    lowered = _strip_leading_dot_slash(path).lower()
    return any(
        lowered == prefix or lowered.startswith(f"{prefix}/")
        for prefix in _NON_GIT_IGNORED_DIRS
    )


def _find_non_git_forbidden_files(root: Path) -> list[str]:
    return [
        rel.as_posix()
        for candidate in root.rglob("*")
        if candidate.is_file()
        for rel in (candidate.relative_to(root),)
        if not _is_non_git_ignored(rel.as_posix()) and _is_forbidden_repo_path(rel.as_posix())
    ]


def _normalize_pkg_name(spec: str) -> str:
    raw_name = re.split(r"[<>=!~;\[\s]", spec.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", raw_name).lower()


def _parse_leading_int(cell: str) -> int:
    cleaned = cell.replace("*", "").replace(",", "").strip()
    match = re.match(r"(\d+)", cleaned)
    assert match is not None, f"Expected leading integer in table cell {cell!r}"
    return int(match.group(1))


def _extract_markdown_section(content: str, heading: str, level: int = 2) -> str:
    assert heading in content, f"Missing heading {heading!r}"
    after = content.split(heading, maxsplit=1)[1]
    pattern = rf"\n#{{1,{level}}}\s+"
    return re.split(pattern, after, maxsplit=1)[0]


def test_gitignore_excludes_forbidden_artefacts(repo_root: Path) -> None:
    gitignore_path = repo_root / ".gitignore"
    assert gitignore_path.is_file(), ".gitignore must exist at repository root"

    lines = {line.strip() for line in gitignore_path.read_text(encoding="utf-8").splitlines()}
    required_entries = (
        "data/raw/",
        "data/processed/",
        "data/cache/",
        "data/index/",
        "*.pdf",
        "*.sqlite",
        "*.sqlite3",
        "*.db",
        "*.npy",
        ".env",
        "spike/",
    )
    for entry in required_entries:
        assert entry in lines, f".gitignore must exclude {entry}"


def test_zero_forbidden_files_tracked_or_unignored(repo_root: Path) -> None:
    git_dir = repo_root / ".git"
    if git_dir.exists():
        git_exe = shutil.which("git")
        if git_exe is None:
            pytest.skip("git binary not found on PATH; skipping git tracking check")

        tracked = subprocess.run(
            [git_exe, "-C", str(repo_root), "ls-files"],
            check=True,
            capture_output=True,
            text=True,
        )
        tracked_forbidden = [
            path for path in tracked.stdout.splitlines() if _is_forbidden_repo_path(path)
        ]
        assert tracked_forbidden == [], (
            f"Forbidden artefacts must never be tracked in git: {tracked_forbidden}"
        )

        untracked = subprocess.run(
            [git_exe, "-C", str(repo_root), "ls-files", "--others", "--exclude-standard"],
            check=True,
            capture_output=True,
            text=True,
        )
        untracked_forbidden = [
            path for path in untracked.stdout.splitlines() if _is_forbidden_repo_path(path)
        ]
        assert untracked_forbidden == [], (
            f"Unignored forbidden artefacts must not appear in git: {untracked_forbidden}"
        )
    else:
        leaked = _find_non_git_forbidden_files(repo_root)
        assert leaked == [], f"Forbidden artefacts found in non-git tree: {leaked}"


def test_non_git_scan_allows_runtime_data_dirs_and_rejects_stray_forbidden(tmp_path: Path) -> None:
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "fia.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "clauses.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "data" / "index").mkdir(parents=True)
    (tmp_path / "data" / "index" / "fts.sqlite").write_bytes(b"")
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "sample.pdf").write_bytes(b"")
    assert _find_non_git_forbidden_files(tmp_path) == []

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "leaked.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "spike").mkdir()
    (tmp_path / "spike" / "scratch.py").write_text("pass\n", encoding="utf-8")
    leaked = sorted(_find_non_git_forbidden_files(tmp_path))
    assert leaked == [".env", "spike/scratch.py", "src/leaked.pdf"]


def test_pyproject_dependency_contract(repo_root: Path) -> None:
    pyproject_path = repo_root / "pyproject.toml"
    assert pyproject_path.is_file(), "pyproject.toml must exist"

    data: dict[str, Any] = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]
    core_deps = {_normalize_pkg_name(dep) for dep in project.get("dependencies", [])}
    missing_core = sorted(_REQUIRED_CORE_PACKAGES - core_deps)
    assert missing_core == [], f"pyproject.toml missing required core dependencies: {missing_core}"

    all_deps = set(core_deps)
    for extra_deps in project.get("optional-dependencies", {}).values():
        all_deps.update(_normalize_pkg_name(dep) for dep in extra_deps)
    forbidden_present = sorted(
        dep
        for dep in all_deps
        if any(dep.startswith(prefix) for prefix in _FORBIDDEN_PACKAGE_PREFIXES)
    )
    assert forbidden_present == [], (
        f"pyproject.toml must not declare forbidden dependency families: {forbidden_present}"
    )


def test_corpus_manifest_schema_and_provenance(repo_root: Path) -> None:
    manifest_path = repo_root / "corpus" / "manifest.json"
    assert manifest_path.is_file(), "corpus/manifest.json must exist"

    manifest = load_manifest(manifest_path)
    assert manifest.manifest_version == 1
    assert manifest.corpus_name == "fia-f1-regulations"
    assert len(manifest.documents) == 4
    assert [doc.doc_id for doc in manifest.documents] == [
        "fia_2024_technical",
        "fia_2025_technical",
        "fia_2024_sporting",
        "fia_2025_sporting",
    ]

    for doc in manifest.documents:
        assert _SHA256_RE.fullmatch(doc.sha256), f"{doc.doc_id} sha256 must be 64 lowercase hex"
        assert doc.url.startswith("https://"), f"{doc.doc_id} url must use https://"
        assert doc.filename.endswith(".pdf")
        assert "/" not in doc.filename and "\\" not in doc.filename and ".." not in doc.filename
        assert doc.expected_bytes > 0
        assert doc.expected_pages > 0
        assert doc.year in {2024, 2025}
        assert doc.doc_type in {"technical", "sporting"}


def test_decisions_doc_contains_adrs_and_corpus_provenance(repo_root: Path) -> None:
    decisions_path = repo_root / "docs" / "decisions.md"
    assert decisions_path.is_file(), "docs/decisions.md must exist"

    content = decisions_path.read_text(encoding="utf-8")
    for adr_num in (
        "001",
        "002",
        "003",
        "004",
        "005",
        "006",
        "007",
        "008",
        "009",
        "010",
        "011",
        "012",
        "013",
        "014",
        "015",
        "016",
        "017",
        "018",
    ):
        assert re.search(rf"^## ADR-{adr_num}\b", content, flags=re.MULTILINE), (
            f"Missing '## ADR-{adr_num}' heading in docs/decisions.md"
        )

    adr_005_section = _extract_markdown_section(content, "## ADR-005", level=2)
    assert "fia_f1_regulations" in adr_005_section, "ADR-005 must reference fia_f1_regulations"
    assert _VERIFIED_2024_TECH_SHA256 in adr_005_section, (
        "ADR-005 must record the verified 2024 Technical Regulations SHA-256 digest"
    )
    assert _VERIFIED_2025_TECH_SHA256 in adr_005_section, (
        "ADR-005 must record the verified 2025 Technical Regulations SHA-256 digest"
    )

    adr_006_section = _extract_markdown_section(content, "## ADR-006", level=2)
    for sha in (
        _VERIFIED_2024_TECH_SHA256,
        _VERIFIED_2025_TECH_SHA256,
        _VERIFIED_2024_SPORT_SHA256,
        _VERIFIED_2025_SPORT_SHA256,
    ):
        assert sha in adr_006_section, f"ADR-006 missing verified manifest SHA-256 {sha}"

    adr_007_section = _extract_markdown_section(content, "## ADR-007", level=2)
    for required_token in ("clauses.jsonl", "pages.jsonl", "parse_summary.json", "data/processed/"):
        assert required_token in adr_007_section, f"ADR-007 missing {required_token!r}"

    for adr_id, expected_tokens in (
        ("ADR-008", ("Status: accepted", "intfloat/e5-small-v2")),
        (
            "ADR-009",
            (
                "Status: accepted",
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "bm25_fixed",
                "bm25_clause",
                "dense_clause",
                "hybrid_rrf",
                "hybrid_rerank",
            ),
        ),
        ("ADR-010", ("Status: accepted", "index.sqlite", "index_meta.json")),
        (
            "ADR-011",
            (
                "Status: accepted",
                "30 dev / 120 test",
                "questions.jsonl",
                "pinned_predictions.jsonl",
                "make gate-negative",
            ),
        ),
        (
            "ADR-012",
            (
                "Status: accepted",
                "extractive",
                "local",
                "hosted",
                "verify_answer_citations",
            ),
        ),
        (
            "ADR-013",
            (
                "Status: accepted",
                "REGRAG_RELOAD_TOKEN",
                "hmac.compare_digest",
                "GET /ready",
            ),
        ),
        (
            "ADR-014",
            (
                "Status: accepted",
                "CollectorRegistry",
                "GET /metrics",
            ),
        ),
        (
            "ADR-015",
            (
                "Status: accepted",
                "requirements.lock",
                "HF_HOME",
                "10001",
                "verify_startup_environment",
            ),
        ),
        (
            "ADR-016",
            (
                "Status: accepted",
                "ci.yml",
                "needs: gate",
                "10001",
            ),
        ),
        (
            "ADR-017",
            (
                "Status: accepted",
                "demo/p6-failing-eval-gate",
                "https://github.com/Dash3210/regrag/pull/1",
                "47686078065",
                "bm25_clause",
            ),
        ),
        (
            "ADR-018",
            (
                "Status: accepted",
                "docs/index.html",
                "docs/failures.md",
                "MODEL_CARD.md",
                "render.yaml",
                "zero-CDN",
            ),
        ),
    ):
        section = _extract_markdown_section(content, f"## {adr_id}", level=2)
        for token in expected_tokens:
            assert token in section, f"{adr_id} missing required token {token!r}"


def test_p0_corpus_spike_has_30_hand_verified_clauses(repo_root: Path) -> None:
    spike_path = repo_root / "docs" / "p0-corpus-spike.md"
    assert spike_path.is_file(), "docs/p0-corpus-spike.md must exist"

    content = spike_path.read_text(encoding="utf-8")

    # 1. Verify Section 1 provenance contains both verified SHA-256 digests
    sec1 = _extract_markdown_section(content, "## 1. Corpus Provenance", level=2)
    assert _VERIFIED_2024_TECH_SHA256 in sec1, "Section 1 missing verified 2024 SHA-256"
    assert _VERIFIED_2025_TECH_SHA256 in sec1, "Section 1 missing verified 2025 SHA-256"

    # 2. Parse Section 3 rows (1..30) and verify completeness & non-empty fields
    sec3 = _extract_markdown_section(
        content, "## 3. Complete 30-Row Hand-Verified Clause Table", level=2
    )
    rows: list[dict[str, Any]] = []
    for raw_line in sec3.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 9 or not cells[0].isdigit():
            continue
        row_num = int(cells[0])
        year = cells[1]
        page, clause_id, category, summary, num_check, verdict_raw, quirks = cells[2:9]
        assert year in {"2024", "2025"}, f"Row {row_num} has unexpected year {year!r}"
        for field_name, value in (
            ("Page", page),
            ("Clause ID", clause_id),
            ("Category", category),
            ("Raw / Extracted Summary", summary),
            ("Table / Numeric Check", num_check),
            ("Parser Quirk Notes", quirks),
        ):
            assert value != "", f"Row {row_num} has empty {field_name}"
        verdict = verdict_raw.strip("* ").upper()
        assert verdict in _VALID_VERDICTS, (
            f"Row {row_num} has invalid verdict {verdict_raw!r}; expected one of {_VALID_VERDICTS}"
        )
        categories = {tag.strip() for tag in category.split(",") if tag.strip()}
        rows.append(
            {
                "num": row_num,
                "year": year,
                "categories": categories,
                "verdict": verdict,
            }
        )

    assert [r["num"] for r in rows] == list(range(1, 31)), (
        f"Expected numbered rows 1..30 in Section 3, found {[r['num'] for r in rows]}"
    )
    assert sum(1 for r in rows if r["year"] == "2024") == 15
    assert sum(1 for r in rows if r["year"] == "2025") == 15

    # 3. Reconcile Section 2a (overall verdict distribution) exactly against Section 3
    sec2a = _extract_markdown_section(content, "### 2a. Overall Verdict Distribution", level=3)
    sec2a_checked: set[str] = set()
    for raw_line in sec2a.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 6 or cells[0].startswith("---") or "Scope" in cells[0]:
            continue
        scope_label = cells[0].replace("*", "").strip()
        if "2024" in scope_label:
            subset = [r for r in rows if r["year"] == "2024"]
            key = "2024"
        elif "2025" in scope_label:
            subset = [r for r in rows if r["year"] == "2025"]
            key = "2025"
        elif "Combined" in scope_label:
            subset = rows
            key = "Combined"
        else:
            continue
        sec2a_checked.add(key)
        assert _parse_leading_int(cells[1]) == len(subset), f"Section 2a {key} Total mismatch"
        assert _parse_leading_int(cells[2]) == sum(1 for r in subset if r["verdict"] == "PASS"), (
            f"Section 2a {key} PASS mismatch"
        )
        assert _parse_leading_int(cells[3]) == sum(
            1 for r in subset if r["verdict"] == "PARTIAL"
        ), f"Section 2a {key} PARTIAL mismatch"
        assert _parse_leading_int(cells[4]) == sum(1 for r in subset if r["verdict"] == "FAIL"), (
            f"Section 2a {key} FAIL mismatch"
        )
    assert sec2a_checked == {"2024", "2025", "Combined"}, (
        f"Expected 2024, 2025, and Combined rows in Section 2a; checked {sec2a_checked}"
    )

    # 4. Reconcile Section 2b (accuracy by verification axis) exactly against Section 3
    sec2b = _extract_markdown_section(content, "### 2b. Accuracy by Verification Axis", level=3)
    axis_map = (
        ("Nested", "Nested"),
        ("Numeric", "Numeric"),
        ("Cross-reference", "Cross-ref"),
        ("Year-on-year", "YoY-diff"),
        ("Multi-page", "Table"),
    )
    sec2b_checked: set[str] = set()
    for raw_line in sec2b.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 7 or cells[0].startswith("---") or "Verification Axis" in cells[0]:
            continue
        axis_label = cells[0].replace("*", "").strip()
        matched_tag = next((tag for prefix, tag in axis_map if axis_label.startswith(prefix)), None)
        if matched_tag is None:
            continue
        sec2b_checked.add(matched_tag)
        subset = [r for r in rows if matched_tag in r["categories"]]
        assert _parse_leading_int(cells[2]) == len(subset), (
            f"Section 2b {matched_tag} Verified Count mismatch"
        )
        assert _parse_leading_int(cells[3]) == sum(1 for r in subset if r["verdict"] == "PASS"), (
            f"Section 2b {matched_tag} PASS mismatch"
        )
        assert _parse_leading_int(cells[4]) == sum(
            1 for r in subset if r["verdict"] == "PARTIAL"
        ), f"Section 2b {matched_tag} PARTIAL mismatch"
        assert _parse_leading_int(cells[5]) == sum(1 for r in subset if r["verdict"] == "FAIL"), (
            f"Section 2b {matched_tag} FAIL mismatch"
        )
    assert sec2b_checked == {"Nested", "Numeric", "Cross-ref", "YoY-diff", "Table"}, (
        f"Expected all 5 axes in Section 2b; checked {sec2b_checked}"
    )


def test_p1_parse_accuracy_report_reconciles_tables(repo_root: Path) -> None:
    report_path = repo_root / "docs" / "p1-parse-accuracy.md"
    assert report_path.is_file(), "docs/p1-parse-accuracy.md must exist"

    content = report_path.read_text(encoding="utf-8")

    # 0. Reconcile Section 1: 4-PDF Parse Statistics aggregate sums vs per-doc rows
    sec1 = _extract_markdown_section(content, "## 1. 4-PDF Parse Statistics", level=2)
    doc_stats: list[dict[str, int | str]] = []
    total_row: dict[str, int] | None = None
    expected_doc_ids = {
        "fia_2024_technical",
        "fia_2025_technical",
        "fia_2024_sporting",
        "fia_2025_sporting",
    }
    for raw_line in sec1.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 11 or cells[0].startswith("---") or "doc_id" in cells[0]:
            continue
        label = cells[0].strip("*` ")
        xref_cell = cells[10]
        xref_mentions = _parse_leading_int(xref_cell)
        xref_paren = re.search(r"\(([\d,]+)\)", xref_cell)
        xref_clauses = int(xref_paren.group(1).replace(",", "")) if xref_paren else 0
        row_nums = {
            "pages": _parse_leading_int(cells[3]),
            "normative": _parse_leading_int(cells[4]),
            "appendix": _parse_leading_int(cells[5]),
            "amendment_preview": _parse_leading_int(cells[6]),
            "total_clauses": _parse_leading_int(cells[7]),
            "table_pages": _parse_leading_int(cells[8]),
            "diagram_pages": _parse_leading_int(cells[9]),
            "xref_mentions": xref_mentions,
            "xref_clauses": xref_clauses,
        }
        if label in expected_doc_ids:
            assert (
                row_nums["normative"] + row_nums["appendix"] + row_nums["amendment_preview"]
                == row_nums["total_clauses"]
            ), f"Section 1 {label} clause breakdown does not sum to Total Clauses"
            doc_stats.append({"doc_id": label, **row_nums})
        elif label.lower() == "total":
            total_row = row_nums

    assert {str(row["doc_id"]) for row in doc_stats} == expected_doc_ids, (
        f"Section 1 must list all 4 manifest doc_ids; found {[row['doc_id'] for row in doc_stats]}"
    )
    assert total_row is not None, "Section 1 missing Total aggregate row"
    for metric in (
        "pages",
        "normative",
        "appendix",
        "amendment_preview",
        "total_clauses",
        "table_pages",
        "diagram_pages",
        "xref_mentions",
        "xref_clauses",
    ):
        expected_sum = sum(int(row[metric]) for row in doc_stats)
        assert total_row[metric] == expected_sum, (
            f"Section 1 Total row mismatch for {metric}: "
            f"reported {total_row[metric]}, sum of per-doc rows is {expected_sum}"
        )

    # 1. Parse Section 3: 30-row P0-vs-P1 Comparison
    sec3 = _extract_markdown_section(content, "## 3. 30-Row P0-vs-P1 Comparison", level=2)
    comparison_rows: list[dict[str, Any]] = []
    for raw_line in sec3.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 8 or not cells[0].isdigit():
            continue
        row_num = int(cells[0])
        year = cells[1]
        clause = cells[2]
        p0_verdict = cells[3].strip("* ").upper()
        p1_verdict = cells[4].strip("* ").upper()
        chunk_id = cells[5]
        section_kind = cells[6].strip("` ")
        assert year in {"2024", "2025"}, f"P1 comparison row {row_num} has bad year {year!r}"
        assert clause != "", f"P1 comparison row {row_num} has empty clause"
        assert p0_verdict in _VALID_VERDICTS, f"Row {row_num} invalid P0 verdict {p0_verdict!r}"
        assert p1_verdict in _VALID_VERDICTS, f"Row {row_num} invalid P1 verdict {p1_verdict!r}"
        assert chunk_id != "", f"Row {row_num} has empty chunk_id"
        assert section_kind in _VALID_SECTION_KINDS, (
            f"Row {row_num} invalid section_kind {section_kind!r}"
        )
        comparison_rows.append(
            {
                "num": row_num,
                "year": year,
                "p0_verdict": p0_verdict,
                "p1_verdict": p1_verdict,
            }
        )

    assert [r["num"] for r in comparison_rows] == list(range(1, 31)), (
        f"Expected numbered rows 1..30 in Section 3, found {[r['num'] for r in comparison_rows]}"
    )
    assert sum(1 for r in comparison_rows if r["year"] == "2024") == 15
    assert sum(1 for r in comparison_rows if r["year"] == "2025") == 15

    # 2. Reconcile Section 2 summary counts against Section 3 rows
    sec2 = _extract_markdown_section(content, "## 2. Summary Delta", level=2)
    sec2_checked: set[str] = set()
    for raw_line in sec2.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 8 or cells[0].startswith("---") or "Scope" in cells[0]:
            continue
        scope_label = cells[0].replace("*", "").strip()
        if "2024" in scope_label:
            subset = [r for r in comparison_rows if r["year"] == "2024"]
            key = "2024"
        elif "2025" in scope_label:
            subset = [r for r in comparison_rows if r["year"] == "2025"]
            key = "2025"
        elif "Combined" in scope_label:
            subset = comparison_rows
            key = "Combined"
        else:
            continue
        sec2_checked.add(key)
        assert _parse_leading_int(cells[1]) == len(subset), f"P1 Sec 2 {key} Total mismatch"
        assert _parse_leading_int(cells[2]) == sum(
            1 for r in subset if r["p0_verdict"] == "PASS"
        ), f"P1 Sec 2 {key} P0 PASS mismatch"
        assert _parse_leading_int(cells[3]) == sum(
            1 for r in subset if r["p0_verdict"] == "PARTIAL"
        ), f"P1 Sec 2 {key} P0 PARTIAL mismatch"
        assert _parse_leading_int(cells[4]) == sum(
            1 for r in subset if r["p0_verdict"] == "FAIL"
        ), f"P1 Sec 2 {key} P0 FAIL mismatch"
        assert _parse_leading_int(cells[5]) == sum(
            1 for r in subset if r["p1_verdict"] == "PASS"
        ), f"P1 Sec 2 {key} P1 PASS mismatch"
        assert _parse_leading_int(cells[6]) == sum(
            1 for r in subset if r["p1_verdict"] == "PARTIAL"
        ), f"P1 Sec 2 {key} P1 PARTIAL mismatch"
        assert _parse_leading_int(cells[7]) == sum(
            1 for r in subset if r["p1_verdict"] == "FAIL"
        ), f"P1 Sec 2 {key} P1 FAIL mismatch"

    assert sec2_checked == {"2024", "2025", "Combined"}, (
        f"Expected 2024, 2025, and Combined rows in P1 Summary Delta; checked {sec2_checked}"
    )

    # 3. Parse Section 4: Sporting Regulations Spot-Check (>= 10 rows)
    sec4 = _extract_markdown_section(content, "## 4. Sporting Regulations Spot-Check", level=2)
    sporting_rows: list[dict[str, Any]] = []
    for raw_line in sec4.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 7 or not cells[0].isdigit():
            continue
        row_num = int(cells[0])
        year = cells[1]
        clause = cells[2]
        verdict = cells[3].strip("* ").upper()
        chunk_id = cells[4]
        section_kind = cells[5].strip("` ")
        assert year in {"2024", "2025"}, f"Sporting row {row_num} has bad year {year!r}"
        assert clause != "", f"Sporting row {row_num} has empty clause"
        assert verdict in _VALID_VERDICTS, f"Sporting row {row_num} invalid verdict {verdict!r}"
        assert chunk_id != "", f"Sporting row {row_num} has empty chunk_id"
        assert section_kind in _VALID_SECTION_KINDS, (
            f"Sporting row {row_num} invalid section_kind {section_kind!r}"
        )
        sporting_rows.append({"num": row_num, "year": year, "verdict": verdict})

    assert len(sporting_rows) >= 10, (
        f"Expected >= 10 Sporting spot-check rows, found {len(sporting_rows)}"
    )
    assert [r["num"] for r in sporting_rows] == list(range(1, len(sporting_rows) + 1)), (
        f"Expected sequential Sporting row numbers, found {[r['num'] for r in sporting_rows]}"
    )
    assert {r["year"] for r in sporting_rows} == {"2024", "2025"}


def test_eval_questions_stratification_and_gold_provenance(repo_root: Path) -> None:
    questions_path = repo_root / "src" / "regrag" / "eval" / "questions.jsonl"
    assert questions_path.is_file(), "src/regrag/eval/questions.jsonl must exist"

    raw_bytes = questions_path.read_bytes()
    assert b"\r" not in raw_bytes, "src/regrag/eval/questions.jsonl must use LF-only line endings"

    questions = load_questions(questions_path)
    assert len(questions) == 150, f"Expected 150 evaluation questions, found {len(questions)}"

    category_counts = Counter(q.category for q in questions)
    assert dict(category_counts) == {
        "numeric": 40,
        "definitional": 40,
        "procedural_cross_ref": 30,
        "unanswerable": 25,
        "version_sensitive": 15,
    }

    split_counts = Counter(q.split for q in questions)
    assert dict(split_counts) == {"dev": 30, "test": 120}

    split_category_counts = Counter((q.split, q.category) for q in questions)
    assert dict(split_category_counts) == {
        ("dev", "numeric"): 8,
        ("dev", "definitional"): 8,
        ("dev", "procedural_cross_ref"): 6,
        ("dev", "unanswerable"): 5,
        ("dev", "version_sensitive"): 3,
        ("test", "numeric"): 32,
        ("test", "definitional"): 32,
        ("test", "procedural_cross_ref"): 24,
        ("test", "unanswerable"): 20,
        ("test", "version_sensitive"): 12,
    }

    for q in questions:
        for cid in q.gold_chunk_ids:
            parts = cid.split("::")
            section_kind = parts[1] if len(parts) >= 2 else ""
            assert section_kind != "amendment_preview" and "::amendment_preview::" not in cid, (
                f"{q.question_id} must not target amendment_preview chunk {cid!r}"
            )

    clauses_path = repo_root / "data" / "processed" / "clauses.jsonl"
    if clauses_path.is_file():
        clause_section_by_id: dict[str, str] = {}
        for line in clauses_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            clause_section_by_id[str(row["chunk_id"])] = str(row.get("section_kind", ""))

        missing_gold: list[tuple[str, str]] = []
        preview_gold: list[tuple[str, str]] = []
        for q in questions:
            for cid in q.gold_chunk_ids:
                if cid not in clause_section_by_id:
                    missing_gold.append((q.question_id, cid))
                elif clause_section_by_id[cid] == "amendment_preview":
                    preview_gold.append((q.question_id, cid))

        assert missing_gold == [], (
            f"Gold chunk_ids missing from data/processed/clauses.jsonl: {missing_gold[:10]}"
        )
        assert preview_gold == [], (
            f"Gold chunk_ids resolved to amendment_preview in clauses.jsonl: {preview_gold[:10]}"
        )


def test_readme_contains_phase_status_table_and_corpus_links(repo_root: Path) -> None:
    readme_path = repo_root / "README.md"
    assert readme_path.is_file(), "README.md must exist"

    content = readme_path.read_text(encoding="utf-8")
    assert "## Phase Status" in content
    assert "| Phase | Scope | Status |" in content
    for phase in ("| P0 |", "| P1 |", "| P2 |", "| P3 |", "| P4 |", "| P5 |", "| P6 |", "| P7 |"):
        assert phase in content, f"Phase Status Table missing row for {phase}"
    assert "docs/p0-corpus-spike.md" in content, "README.md must link docs/p0-corpus-spike.md"
    assert "docs/p1-parse-accuracy.md" in content, "README.md must link docs/p1-parse-accuracy.md"
    assert "docs/p2-index-retrieval.md" in content, (
        "README.md must link docs/p2-index-retrieval.md"
    )
    assert "docs/p3-eval-report.md" in content, "README.md must link docs/p3-eval-report.md"
    assert "make index" in content, "README.md must document make index"
    assert "make eval" in content, "README.md must document make eval"
    assert "make gate-negative" in content, "README.md must document make gate-negative"
    assert "make serve" in content, "README.md must document make serve"
    assert "make docker" in content, "README.md must document make docker"
    assert "Dockerfile" in content, "README.md must document Dockerfile"
    assert "requirements.lock" in content, "README.md must document requirements.lock"
    assert ".github/workflows/ci.yml" in content, (
        "README.md must document .github/workflows/ci.yml"
    )
    for endpoint_path in ("/health", "/ready", "/query", "/metrics", "/eval", "/reload"):
        assert endpoint_path in content, f"README.md must document endpoint {endpoint_path!r}"
    for mode_name in ("extractive", "local", "hosted"):
        assert mode_name in content, f"README.md must document {mode_name!r} answer mode"
    assert "docs/decisions.md" in content, "README.md must link docs/decisions.md"
    assert "corpus/manifest.json" in content, "README.md must link corpus/manifest.json"
    assert "FIA Formula 1" in content, "README.md must name the FIA Formula 1 corpus"
    assert "https://github.com/Dash3210/regrag/pull/1" in content, (
        "README.md must link the P6 failing-gate PR #1"
    )
    assert "https://github.com/Dash3210/regrag/actions/runs/47686078065" in content, (
        "README.md must link the P6 red GitHub Actions CI run 47686078065"
    )
    assert b"\r" not in readme_path.read_bytes(), "README.md must use LF-only line endings"
    assert "workflows/ci.yml/badge.svg" in content, (
        "README.md must include the GitHub Actions CI badge"
    )
    assert "## Quickstart" in content, "README.md must include a Quickstart section"
    assert "bm25_fixed" in content and "extractive" in content, (
        "README.md must include the held-out ablation table"
    )
    assert content.index("bm25_fixed") < content.index("## Quickstart"), (
        "README.md must open with the ablation table before ## Quickstart"
    )
    assert "MODEL_CARD.md" in content, "README.md must link MODEL_CARD.md"
    assert "docs/failures.md" in content, "README.md must link docs/failures.md"
    assert "https://dash3210.github.io/regrag/" in content, (
        "README.md must link the live GitHub Pages report"
    )
    assert "(docs/index.html)" not in content, (
        "README.md must link the live GitHub Pages URL rather than raw docs/index.html"
    )
    assert "Retrieval-Augmented Generation (RAG)" in content, (
        "README.md must expand RAG on first mention"
    )
    assert "6,704" in content and "583" in content, (
        "README.md must state unified corpus stats (6,704 clauses across 583 pages)"
    )
    assert "render.yaml" in content, "README.md must link render.yaml"


_EXPECTED_P7_FAILURE_BUCKETS: dict[str, int] = {
    "cross_ref_multi_gold_partial": 13,
    "rerank_or_citation_selection_miss": 6,
    "snippet_numeric_extraction_miss": 6,
    "rerank_false_abstention": 5,
    "retrieval_miss_not_in_top5": 5,
    "version_comparison_partial": 4,
    "definitional_multi_gold_partial": 2,
    "rule_false_abstention": 1,
    "false_answer_on_unanswerable": 1,
}
_EXPECTED_TEST_EXTRACTIVE_METRICS: tuple[str, ...] = (
    "0.804",
    "0.748",
    "0.565",
    "0.726",
    "0.647",
    "0.760",
    "0.950",
)


def _recompute_test_extractive_failure_buckets(repo_root: Path) -> Counter[str]:
    questions = load_questions(
        repo_root / "src" / "regrag" / "eval" / "questions.jsonl", split="test"
    )
    preds_path = repo_root / "src" / "regrag" / "eval" / "pinned_predictions.jsonl"
    preds: dict[str, QuestionPrediction] = {}
    for line in preds_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["config"] != "extractive":
            continue
        preds[row["question_id"]] = QuestionPrediction(
            question_id=row["question_id"],
            config=row["config"],
            abstained=bool(row["abstained"]),
            abstention_reason=row["abstention_reason"],
            retrieved_chunk_ids=tuple(row["retrieved_chunk_ids"]),
            retrieved_clause_ids=tuple(row["retrieved_clause_ids"]),
            retrieved_doc_ids=tuple(row["retrieved_doc_ids"]),
            retrieved_years=tuple(row["retrieved_years"]),
            retrieved_section_kinds=tuple(row["retrieved_section_kinds"]),
            retrieved_page_ranges=tuple((int(a), int(b)) for a, b in row["retrieved_page_ranges"]),
            retrieved_fixed_matched_gold_ids=tuple(row["retrieved_fixed_matched_gold_ids"]),
            cited_chunk_ids=tuple(row["cited_chunk_ids"]),
            cited_clause_ids=tuple(row["cited_clause_ids"]),
            cited_doc_ids=tuple(row["cited_doc_ids"]),
            cited_years=tuple(row["cited_years"]),
            cited_section_kinds=tuple(row["cited_section_kinds"]),
            extracted_numbers=tuple((float(v), u) for v, u in row["extracted_numbers"]),
            answer_text=row["answer_text"],
            latency_ms=float(row["latency_ms"]),
            cost_usd=float(row["cost_usd"]),
        )

    buckets: Counter[str] = Counter()
    for q in questions:
        pred = preds[q.question_id]
        if not q.answerable:
            if not pred.abstained:
                buckets["false_answer_on_unanswerable"] += 1
            continue
        if pred.abstained:
            if pred.abstention_reason == "low_retrieval_score":
                buckets["rerank_false_abstention"] += 1
            else:
                buckets["rule_false_abstention"] += 1
            continue
        r5, _ = score_question_retrieval(q, pred)
        _, cr = score_question_citations(q, pred)
        num_ok = score_question_numeric(q, pred) if q.expected_number is not None else True
        if cr < 1.0 or not num_ok:
            if r5 == 0.0:
                buckets["retrieval_miss_not_in_top5"] += 1
            elif cr == 0.0:
                buckets["rerank_or_citation_selection_miss"] += 1
            elif cr < 1.0:
                if q.category == "procedural_cross_ref":
                    buckets["cross_ref_multi_gold_partial"] += 1
                elif q.category == "version_sensitive":
                    buckets["version_comparison_partial"] += 1
                else:
                    buckets["definitional_multi_gold_partial"] += 1
            else:
                buckets["snippet_numeric_extraction_miss"] += 1
    return buckets


def test_p7_failure_taxonomy_and_model_card_integrity(repo_root: Path) -> None:
    failures_path = repo_root / "docs" / "failures.md"
    model_card_path = repo_root / "MODEL_CARD.md"
    assert failures_path.is_file(), "docs/failures.md must exist"
    assert model_card_path.is_file(), "MODEL_CARD.md must exist"

    failures_bytes = failures_path.read_bytes()
    model_card_bytes = model_card_path.read_bytes()
    assert b"\r" not in failures_bytes, "docs/failures.md must use LF-only line endings"
    assert b"\r" not in model_card_bytes, "MODEL_CARD.md must use LF-only line endings"

    recomputed = _recompute_test_extractive_failure_buckets(repo_root)
    assert dict(recomputed) == _EXPECTED_P7_FAILURE_BUCKETS
    assert sum(recomputed.values()) == 43

    failures_text = failures_bytes.decode("utf-8")
    table_lines = [
        line.strip() for line in failures_text.splitlines() if line.strip().startswith("|")
    ]
    documented_counts: dict[str, int] = {}
    for bucket, expected_count in _EXPECTED_P7_FAILURE_BUCKETS.items():
        assert bucket in failures_text, f"docs/failures.md missing failure bucket {bucket!r}"
        matching_rows = [row for row in table_lines if bucket in row]
        assert matching_rows, f"docs/failures.md missing table row for {bucket!r}"
        matched = False
        for row in matching_rows:
            cells = [cell.strip() for cell in row.strip("|").split("|")]
            for cell in cells[1:]:
                cleaned = cell.replace("*", "").replace("`", "").strip()
                if cleaned.isdigit() and int(cleaned) == expected_count:
                    documented_counts[bucket] = int(cleaned)
                    matched = True
                    break
            if matched:
                break
        assert matched, (
            f"docs/failures.md table row for {bucket!r} must report exact count {expected_count}"
        )
    assert documented_counts == _EXPECTED_P7_FAILURE_BUCKETS
    assert sum(documented_counts.values()) == 43

    question_ids_cited = set(re.findall(r"\bQ\d{3}\b", failures_text))
    assert len(question_ids_cited) >= 20, (
        "docs/failures.md must include >= 20 verbatim Q### examples; "
        f"found {len(question_ids_cited)}"
    )
    assert re.search(r"(?im)^#{2,3}\s+.*blind\s*spot", failures_text), (
        "docs/failures.md must include a Blind Spots section"
    )

    model_card_text = model_card_bytes.decode("utf-8")
    for sha in (
        _VERIFIED_2024_TECH_SHA256,
        _VERIFIED_2025_TECH_SHA256,
        _VERIFIED_2024_SPORT_SHA256,
        _VERIFIED_2025_SPORT_SHA256,
    ):
        assert sha in model_card_text, f"MODEL_CARD.md missing verified corpus SHA-256 {sha}"
    for metric_str in _EXPECTED_TEST_EXTRACTIVE_METRICS:
        assert metric_str in model_card_text, (
            f"MODEL_CARD.md missing held-out test extractive metric {metric_str!r}"
        )
    assert "https://github.com/Dash3210/regrag/pull/1" in model_card_text, (
        "MODEL_CARD.md must link PR #1"
    )
    assert "blind spot" in model_card_text.lower(), (
        "MODEL_CARD.md must include honest blind spots"
    )


def test_p7_static_pages_report_and_render_blueprint(repo_root: Path) -> None:
    pages_path = repo_root / "docs" / "index.html"
    render_path = repo_root / "render.yaml"
    assert pages_path.is_file(), "docs/index.html must exist"
    assert render_path.is_file(), "render.yaml must exist"

    pages_bytes = pages_path.read_bytes()
    render_bytes = render_path.read_bytes()
    assert b"\r" not in pages_bytes, "docs/index.html must use LF-only line endings"
    assert b"\r" not in render_bytes, "render.yaml must use LF-only line endings"

    html = pages_bytes.decode("utf-8")
    html_lower = html.lower()
    assert not re.search(r"<script\b[^>]*\bsrc\s*=", html, flags=re.IGNORECASE), (
        "docs/index.html must not load scripts via <script src=...>"
    )
    assert "fetch(" not in html_lower, "docs/index.html must not call fetch()"
    assert "xmlhttprequest" not in html_lower, "docs/index.html must not use XMLHttpRequest"
    assert not re.search(r"<link\b[^>]*\bhref\s*=\s*[\"']https?:", html, flags=re.IGNORECASE), (
        "docs/index.html must not load external stylesheets/links"
    )
    assert "@import" not in html_lower, "docs/index.html must not use @import"
    for forbidden_dom_api in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert forbidden_dom_api not in html, (
            f"docs/index.html must not use unsafe DOM sink {forbidden_dom_api!r}"
        )
    assert "<svg" in html_lower, "docs/index.html must include inline <svg> charts"
    assert "0 / 90" in html, "docs/index.html must report 0 / 90 explicit-year version confusion"
    assert "0 / 113" not in html, (
        "docs/index.html must not report stale 0 / 113 explicit-year denominator"
    )
    assert "Retrieval-Augmented Generation (RAG)" in html, (
        "docs/index.html must expand RAG on first mention"
    )
    assert "chart-wrap" in html, "docs/index.html must wrap SVGs in responsive .chart-wrap"
    for metric_str in _EXPECTED_TEST_EXTRACTIVE_METRICS:
        assert metric_str in html, (
            f"docs/index.html missing held-out test extractive metric {metric_str!r}"
        )
    assert "https://github.com/Dash3210/regrag/pull/1" in html, (
        "docs/index.html must link PR #1"
    )

    recomputed_buckets = _recompute_test_extractive_failure_buckets(repo_root)
    assert dict(recomputed_buckets) == _EXPECTED_P7_FAILURE_BUCKETS
    html_bucket_counts: dict[str, int] = {}
    for bucket, expected_count in recomputed_buckets.items():
        row_match = re.search(
            rf"<td><code>{re.escape(bucket)}</code></td><td>(\d+)</td>",
            html,
        )
        assert row_match is not None, (
            f"docs/index.html taxonomy table missing row for {bucket!r}"
        )
        html_bucket_counts[bucket] = int(row_match.group(1))
        assert html_bucket_counts[bucket] == expected_count, (
            f"docs/index.html taxonomy count mismatch for {bucket!r}: "
            f"{html_bucket_counts[bucket]} != {expected_count}"
        )
    assert html_bucket_counts == dict(recomputed_buckets)
    assert sum(html_bucket_counts.values()) == 43

    blueprint = yaml.safe_load(render_bytes.decode("utf-8"))
    assert isinstance(blueprint, dict), "render.yaml must parse to a YAML mapping"
    services = blueprint.get("services")
    assert isinstance(services, list) and len(services) >= 1, (
        "render.yaml must declare at least one service"
    )
    primary = services[0]
    assert isinstance(primary, dict)
    assert primary.get("runtime") == "docker"
    assert primary.get("plan") == "free"
    assert primary.get("dockerfilePath") == "./Dockerfile"
    assert primary.get("healthCheckPath") == "/health"
