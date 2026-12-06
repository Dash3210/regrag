# Decisions

## ADR-001 — Makefile: POSIX-first common subset with quoted forward-slash paths
- Status: accepted
- Date: 2026-11-21
- Context: Local development runs on Windows where Make recipes may execute under `cmd.exe` or MSYS2/Git Bash `sh.exe`, while CI executes under `/bin/sh` on Linux. Paths may also contain spaces (e.g. `C:\Program Files\Python310\python.exe`). Unquoted forward-slash paths fail in `cmd.exe`, whereas unquoted backslashes are stripped by POSIX shells.
- Decision:
  1. Maintain a single POSIX-first `Makefile` using an `ifeq ($(OS),Windows_NT)` switch to set default `PYTHON` and `PY` paths (`PYTHON ?= python`, `PY ?= .venv/Scripts/python.exe` on Windows; `PYTHON ?= python3`, `PY ?= .venv/bin/python` elsewhere).
  2. Use forward slashes exclusively in interpreter paths and double-quote every `"$(PYTHON)"` and `"$(PY)"` expansion across all recipes.
  3. Restrict recipe bodies to the `cmd.exe`/`/bin/sh` common syntax subset and delegate conditional or destructive logic (venv creation, cleanup) to Python one-liners.
- Consequences: `make install`, `make test`, `make lint`, `make typecheck`, `make eval-integrity`, and `make check` run identically on local Windows workstations and Linux CI runners without PowerShell wrappers or task-runner indirection.
- Alternatives rejected: PowerShell build scripts (non-portable to Linux CI), Docker-wrapping every local target (slow iteration loop; containerisation arrives in P5), third-party task runners (extra dependency when Make is standard).

## ADR-002 — PDF parsing library: pdfplumber (MIT)
- Status: accepted
- Date: 2026-11-21
- Context: Regulatory documents (multi-year technical and sporting regulations) rely heavily on nested clause numbering, structured numeric-limit tables, running headers/footers, and revision markup. The parser library must extract both layout-preserving text and tabular boundaries reliably under a permissive license compatible with `regrag`'s MIT license.
- Decision: Use `pdfplumber>=0.11,<1` (MIT license, built on `pdfminer.six`) as the sole PDF parsing library. Evaluated via `clm_decide`:
  - Selected: `option_a_pdfplumber_mit` (confidence `0.9719`)
  - Candidate probabilities: `option_a_pdfplumber_mit=0.9789`, `option_d_pdfplumber_plus_pypdf_fallback=0.0201`, `option_b_pymupdf_agpl=0.0007`, `option_c_pypdf_only=0.0003`.
- Consequences: Permissive MIT licensing is preserved end-to-end; character-level coordinates, colors/lines, and `page.extract_tables()` are available directly for P1 clause/table parsing and revision-artifact filtering without introducing copyleft licensing risk or dual-parser maintenance burden.
- Alternatives rejected:
  - PyMuPDF / `fitz` (`option_b_pymupdf_agpl`, `0.0007`): AGPL-3.0 license is incompatible with an MIT-licensed codebase without purchasing a commercial license.
  - `pypdf` only (`option_c_pypdf_only`, `0.0003`): lacks native coordinate-aware table extraction required for numeric-limit regulatory tables.
  - `pdfplumber` + `pypdf` fallback (`option_d_pdfplumber_plus_pypdf_fallback`, `0.0201`): adds second parser surface area and inconsistent extraction semantics before any corpus failure justifies it.

## ADR-003 — Core dependency contract declared upfront in pyproject.toml
- Status: accepted
- Date: 2026-11-21
- Context: `regrag` spans PDF ingestion (P1), local hybrid lexical+dense retrieval (P2), offline evaluation (P3), and FastAPI serving with Prometheus metrics (P4). Declaring `sentence-transformers` and the rest of the runtime stack in P0 versus deferring ML dependencies to a P2 optional extra trades earlier installation time against verifying environment compatibility and avoiding later dependency churn.
- Decision: Declare the full runtime dependency stack upfront in `[project].dependencies` in `pyproject.toml`: `requests>=2.31,<3`, `pdfplumber>=0.11,<1`, `numpy>=2.0,<3`, `sentence-transformers>=3.0,<6`, `pydantic>=2.7,<3`, `fastapi>=0.110,<1`, `uvicorn>=0.30,<1`, and `prometheus-client>=0.20,<1`. Explicitly exclude LangChain, LlamaIndex, AGPL PDF libraries, and paid vector database SaaS SDKs. Evaluated via `clm_decide`:
  - Selected: `option_b_include_sentence_transformers_in_p0` (confidence `0.6741`)
  - Candidate probabilities: `option_b_include_sentence_transformers_in_p0=0.8370`, `option_a_lightweight_core_plus_p2_ml_extra=0.1630`.
- Consequences: `make install` validates the complete runtime dependency graph (including `pdfplumber`, `sentence-transformers`, `fastapi`, and `TestClient`) in P0 on the target Python 3.10+ environment, eliminating late-phase wheel or transitive-dependency surprises in P2 and P4.
- Dev-dependency note (`httpx2`): Verified against installed `fastapi==0.162.5` / `starlette==1.7.0` that `starlette.testclient` imports `httpx2 as httpx` (both under `TYPE_CHECKING` and as its primary runtime dependency). Declared `httpx2>=2.14,<3` directly in `[project.optional-dependencies].dev` instead of `httpx>=0.27,<1` so `from fastapi.testclient import TestClient` and `mypy` type-checking do not rely on a transitive dependency.
- Alternatives rejected:
  - Lightweight core with a deferred P2 ML optional extra (`option_a_lightweight_core_plus_p2_ml_extra`, `0.1630`): defers real dependency resolution risk until P2 and fragments install instructions across phases.
  - High-level RAG orchestration frameworks (LangChain, LlamaIndex) or hosted vector DB SaaS: obscure retrieval/citation mechanics and violate the inspectable `$0` local-first design.

## ADR-004 — Review scope: working-tree pre-commit review discipline
- Status: accepted
- Date: 2026-11-21
- Context: Phase quality gates run before commits are authored so defects are caught prior to entering git history. Treating uncommitted or unpushed repository state as a blocking review finding creates a circular deadlock where a phase cannot be committed until review passes, yet review fails because the phase is uncommitted.
- Decision:
  1. Reviewers of any phase gate assess the working tree only.
  2. Repository publication state — git commit status, push status, remote CI green status, or deployment — is explicitly out of scope for every pre-commit phase gate and can never be a blocking finding there (it may be noted as an observation).
  3. Post-gate commit, push, and fresh-clone verification happen strictly downstream after the pre-commit gate closes.
- Consequences: Pre-commit phase gates evaluate the actual code, documentation, and verification evidence cleanly without circular release deadlocks.
- Alternatives rejected:
  - Blocking pre-commit reviews on git commit/push/CI status (rejected: creates an unresolvable circular dependency).
  - Overriding reviewer verdicts manually to break the deadlock (rejected: undermines the integrity of independent review gates).

## ADR-005 — Corpus selection: FIA Formula 1 Regulations
- Status: accepted
- Date: 2026-11-21
- Context: `regrag` requires a publicly downloadable, multi-year regulatory corpus containing nested clause hierarchies, numeric-limit tables, cross-references, and concrete year-on-year rule changes to stress-test version-isolated retrieval and citation grounding without authentication walls or scraping fragility.
- Decision: Select **FIA Formula 1 Regulations** (`fia_f1_regulations`) as the project corpus, starting with the 2024 and 2025 Technical Regulations verified in [docs/p0-corpus-spike.md](p0-corpus-spike.md) (with 2024–2026 Sporting and Technical editions catalogued for P1 manifest planning). Evaluated via `clm_decide`:
  - Selected: `fia_f1_regulations` (confidence `0.3973`)
  - Candidate probabilities: `fia_f1_regulations=0.6987`, `mcc_icc_cricket_fallback=0.3013`.
- Verified P0 PDF Provenance (unauthenticated HTTP 200 `application/pdf`, stored in gitignored `data/raw/`):
  - **2024 FIA Formula 1 Technical Regulations — Issue 8 (2024-10-17)**: 178 pages, 2,247,377 bytes, SHA-256 `a940dd6c01b058c17f8da5392fb20b497b8967848c1c62905453b955b6d58c18`.
  - **2025 FIA Formula 1 Technical Regulations — Issue 3 (2025-04-07)**: 179 pages, 2,242,504 bytes, SHA-256 `454b76e2b388e61db50c0d116ff59477848a0b7e081f38142242808213dc0826`.
- Measured 30-Clause Raw `pdfplumber==0.11.10` Baseline (15 clauses from 2024 + 15 clauses from 2025, including 8 matched year-on-year changed clause pairs):
  - `PASS`: `19/30` (`63.3%`) — 2024: `9/15`, 2025: `10/15`
  - `PARTIAL`: `6/30` (`20.0%`) — 2024: `4/15`, 2025: `2/15`
  - `FAIL`: `5/30` (`16.7%`) — 2024: `2/15`, 2025: `3/15`
- Documented Parser Quirks & Concrete P1 Mitigations:
  1. **Revision strikethrough & colored amendment text** (2025 `3.15.17` `"0.5mm 2mm"`, 2025 `8.14` `"Medical Impact"`, 2024 Appendix 6 `"798kg 800kg"`): Apply a pre-extraction `page.filter()` removing characters overlapping thin horizontal strikethrough `rects`/`lines` (`height < 2.0pt`, midpoint within `±2.8pt`, covering narrow single-character/digit deletions down to `width >= 2pt`, e.g. `2.52pt` observed on 2024 p.178, rather than assuming `width > 4pt`).
  2. **Running footers & Appendix 6 future-year amendment previews**: Strip running 2-line FIA footers anywhere on the page (handling out-of-order PDF streams such as 2024 Appendix 3 p.160–164, or cropping `top > page.height - 65`) and isolate or exclude Appendix 6 (`"APPROVED CHANGES FOR 2025"`, e.g. `doc_section=amendment_preview`) so next-season draft values (`800kg`, `82kg`) never contaminate prior-year queries.
  3. **Coordinate subscripts & superscripts splitting across lines** (`X_A`, `X_F`, `X_R`, `X_C`, `CO_2`): Tune `extract_text(y_tolerance=6)` or merge small-font (`size < body_size * 0.85`) subscript tokens with the nearest preceding word within `|delta_y| <= 6pt` while guarding against merging separate bullet lines.
  4. **Multi-page & rotated tables (`Appendix 3`, `Appendix 5`)**: Stitch consecutive pages sharing table headers, append orphan continuation rows (empty `Ref.`/`Component` cells) onto the prior page's final row, and parse `Appendix 3` using explicit column x-intervals (`explicit_vertical_lines`) and canonical column headers.
  5. **Nested bullet continuity across page breaks & raster diagrams (`5.3.2`)**: Run a hierarchical clause state machine (`Article N` -> `N.M` -> `N.M.K` -> `a.`/`i.`) over the footer-stripped, page-stitched stream, and emit structured `[DIAGRAM_IMAGE: ...]` metadata markers when referenced diagrams are embedded raster images (`len(page.images) > 0`).
- Consequences: P1–P7 target a real, unauthenticated multi-year corpus with verified version-confusion deltas and empirically characterized PDF extraction hazards before writing parser code.
- Alternatives rejected:
  - `mcc_icc_cricket_fallback` (`0.3013`): MCC Laws of Cricket + ICC Playing Conditions was designated solely as a fallback in case `fia.com` blocked automated downloads; unnecessary once both official FIA PDFs downloaded cleanly with HTTP 200 and demonstrated dense numeric tables and year-on-year rule changes.

## ADR-006 — Corpus scope: 4 FIA PDFs (2024 & 2025 Technical + Sporting)
- Status: accepted
- Date: 2026-11-21
- Context: Expanding from the 2-PDF P0 spike to the full P1 corpus requires balancing cross-document retrieval realism (Technical <-> Sporting cross-references and year-on-year rule deltas) against deterministic parsing structure, offline CPU evaluation latency, and reserving an out-of-corpus season for abstention testing.
- Decision: Lock `corpus/manifest.json` (`fia-f1-regulations`, `manifest_version=1`) to **4 verified FIA Formula 1 PDFs** covering 2024 & 2025 Technical and Sporting Regulations (583 pages total). Evaluated via `clm_decide`:
  - Selected: `option_a_4_pdfs_2024_2025_tech_sporting` (confidence `0.3434`)
  - Candidate probabilities: `option_a_4_pdfs_2024_2025_tech_sporting=0.5623`, `option_b_2_pdfs_tech_only=0.4058`, `option_c_6_pdfs_2024_2025_2026=0.0319`.
- Verified Manifest Provenance (`corpus/manifest.json`, gitignored `data/raw/`):
  - `fia_2024_technical` (`Issue 8`, `2024-10-17`): 2,247,377 bytes, 178 pages, SHA-256 `a940dd6c01b058c17f8da5392fb20b497b8967848c1c62905453b955b6d58c18`.
  - `fia_2025_technical` (`Issue 3`, `2025-04-07`): 2,242,504 bytes, 179 pages, SHA-256 `454b76e2b388e61db50c0d116ff59477848a0b7e081f38142242808213dc0826`.
  - `fia_2024_sporting` (`Issue 7`, `2024-07-31`): 1,713,401 bytes, 107 pages, SHA-256 `82f8048dcc2c86c26e8d69321f2700ea9b274346e28bade43815dea31a3993a3`.
  - `fia_2025_sporting` (`Issue 5`, `2025-04-30`): 1,294,826 bytes, 119 pages, SHA-256 `525eef22a60f0755a4468281dd7c78c5ea5bd0eec38dc1b09cc31a0c0132854e`.
- Rationale & Consequences:
  1. Preserves consistent `Article N.M.K` clause hierarchy across both seasons and both document families while exercising genuine Technical <-> Sporting cross-references.
  2. Keeps full corpus parsing (~78s on CPU), indexing, and offline evaluation fast on standard developer hardware.
  3. Keeps 2026 regulations out of the indexed corpus so P2/P3 evaluation can test true missing-year abstention ("What is the 2026 minimum weight?") without synthetic redaction.
- Alternatives rejected:
  - `option_b_2_pdfs_tech_only` (`0.4058`): omits Sporting Regulations, forfeiting real cross-document references (`Sporting Regulations` / `Technical Regulations`) and multi-doc-type filtering.
  - `option_c_6_pdfs_2024_2025_2026` (`0.0319`): 2026 introduces a restructured regulatory taxonomy and removes the clean missing-year abstention test target while increasing CPU indexing time.

## ADR-007 — Parsed corpus contract: clauses.jsonl + pages.jsonl + parse_summary.json under gitignored data/processed/
- Status: accepted
- Date: 2026-11-21
- Context: Phase P1 produces parsed text from raw PDFs, while Phase P2 builds both a clause-aware retrieval index and a fixed-size chunk baseline for P3 ablation. If the two chunking strategies operated on differently cleaned text streams, or if P1 coupled directly to P2's SQLite schema, ablation comparisons would be confounded and phase boundaries blurred.
- Decision: Emit three deterministic, atomically written files under gitignored `data/processed/`:
  1. `clauses.jsonl`: one sorted-key JSON record per `ClauseRecord` with unique `chunk_id`, hierarchical breadcrumb, Markdown tables, extracted cross-references, `section_kind` (`normative` / `appendix` / `amendment_preview`), `has_diagram`, and `source_sha256`.
  2. `pages.jsonl`: one sorted-key JSON record per `CleanedPage` produced by the exact same footer-stripped, non-black-strikethrough-filtered, subscript-repaired pipeline.
  3. `parse_summary.json`: per-document and aggregate page/clause/table/diagram statistics plus deterministic SHA-256 digests of `clauses.jsonl`, `pages.jsonl`, and `corpus/manifest.json`.
  Evaluated via `clm_decide`:
  - Selected: `option_a_jsonl_clause_and_doc_stream` (confidence `0.7619`)
  - Candidate probabilities: `option_a_jsonl_clause_and_doc_stream=0.8412`, `option_b_clauses_jsonl_only=0.1382`, `option_c_sqlite_directly=0.0206`.
- Rationale & Consequences:
  1. **Fair fixed-vs-clause ablation**: P2's fixed-chunk baseline consumes `pages.jsonl` while the clause-aware index consumes `clauses.jsonl`, guaranteeing both share identical text cleaning and strikethrough filtering.
  2. **Clean P1/P2 boundary**: P1 owns deterministic PDF-to-JSONL normalization under gitignored `data/processed/`; P2 owns SQLite FTS5 and dense vector indexing under `data/index/`.
  3. **Inspectable determinism**: Repeat runs of `regrag parse` produce bitwise-identical `clauses.jsonl` and `pages.jsonl` SHA-256 digests.
- Alternatives rejected:
  - `option_b_clauses_jsonl_only` (`0.1382`): forces P2's fixed-chunk baseline either to re-parse PDFs (duplicating cleaning logic) or concatenate clause chunks (confounding clause boundaries into the baseline).
  - `option_c_sqlite_directly` (`0.0206`): couples P1 parsing to P2 storage schema and breaks human-inspectable line-oriented JSONL diffs.

## ADR-008 — CPU dense embedding model: `intfloat/e5-small-v2` (MIT)
- Status: accepted
- Date: 2026-11-27
- Context: Phase P2 requires a compact, permissively licensed dense text embedding model that runs deterministically on local CPU hardware without GPU dependencies or paid APIs, while preserving high retrieval accuracy on asymmetric regulatory questions versus dense technical clauses and numeric-limit tables.
- Decision: Standardize on **`intfloat/e5-small-v2`** (33M parameters, 384-dimensional embeddings, MIT license) using L2-normalized embeddings and E5's asymmetric `"passage: "` (index time) and `"query: "` (query time) prefixes, wrapped behind an injectable `DenseEncoder` protocol so unit tests run completely offline without model downloads. Evaluated via `clm_decide`:
  - Selected: `option_c_e5_small_v2` (confidence `0.8816`)
  - Candidate probabilities: `option_c_e5_small_v2=0.9211`, `option_b_all_minilm_l6_v2=0.0694`, `option_a_bge_small_en_v1_5=0.0095`.
- Consequences:
  1. Permissive MIT licensing matches `regrag` end-to-end while keeping the dense model footprint compact (~33M params, 384 dims) for fast local CPU indexing and query latency.
  2. Asymmetric `"passage: "` / `"query: "` prefixing aligns short regulatory queries with longer multi-sentence clauses and Markdown tables, and L2 normalization makes cosine similarity equivalent to a single dot product.
  3. Isolating encoding behind the injectable `DenseEncoder` protocol keeps the unit test suite deterministic, fast, and 100% offline.
- Alternatives rejected:
  - `sentence-transformers/all-MiniLM-L6-v2` (`option_b_all_minilm_l6_v2`, `0.0694`): smaller 22M symmetric encoder with weaker asymmetric retrieval precision on dense technical prose.
  - `BAAI/bge-small-en-v1.5` (`option_a_bge_small_en_v1_5`, `0.0095`): strong alternative, but `intfloat/e5-small-v2` was preferred by `clm_decide` for asymmetric passage/query retrieval balance and established CPU behavior.

## ADR-009 — Hybrid retrieval fusion and CPU reranking: RRF (`k=60`) + `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Status: accepted
- Date: 2026-11-27
- Context: Regulatory queries mix exact clause/identifier lookups (e.g., `Article 4.1`, `798kg`, `X_A`) where lexical BM25 excels with semantic paraphrases where dense retrieval excels. Combining incompatible BM25 and cosine score scales directly via linear weights is brittle across queries, while P3 ablation requires cleanly separating fixed-chunk, clause-chunk, lexical, dense, hybrid, and reranked retrieval modes alongside strict version/section isolation and reliable abstention.
- Decision: Implement Reciprocal Rank Fusion (**RRF**, `k=60`, equal lexical and dense weights `1.0`) across **5 retrieval configurations** (`bm25_fixed`, `bm25_clause`, `dense_clause`, `hybrid_rrf`, `hybrid_rerank`), paired with an optional CPU CrossEncoder **`cross-encoder/ms-marco-MiniLM-L-6-v2`** (~22M parameters, Apache-2.0 license) behind an injectable `Reranker` protocol reranking the top-20 RRF-fused candidates. Enforce strict SQL pre-filter version/section isolation (never post-filtering) and calibrated abstention thresholds. Evaluated via `clm_decide`:
  - Selected: `option_a_rrf_k60_plus_ms_marco_minilm_l6_v2` (confidence `0.6918`)
  - Candidate probabilities: `option_a_rrf_k60_plus_ms_marco_minilm_l6_v2=0.7945`, `option_b_rrf_k60_plus_bge_reranker_base=0.2048`, `option_c_weighted_linear_score_fusion_no_cross_encoder=0.0007`.
- Consequences:
  1. Rank-based RRF (`k=60`) fuses BM25 and dense cosine rankings without brittle per-query score normalization or tuning drift.
  2. Reranking only the top-20 fused candidates with the lightweight ~22M-parameter Apache-2.0 CrossEncoder improves top-k precision while keeping CPU query latency practical, and the injectable `Reranker` protocol keeps tests offline and deterministic.
  3. Exposing all 5 retrieval modes (`bm25_fixed`, `bm25_clause`, `dense_clause`, `hybrid_rrf`, `hybrid_rerank`) enables apples-to-apples P3 ablation, while strict pre-filter version/section isolation prevents cross-season or `amendment_preview` leakage and calibrated abstention gates out-of-corpus queries.
- Alternatives rejected:
  - RRF (`k=60`) + `BAAI/bge-reranker-base` (`option_b_rrf_k60_plus_bge_reranker_base`, `0.2048`): ~278M-parameter reranker adds roughly an order of magnitude more CPU latency per query on local developer hardware.
  - Weighted linear score fusion without a cross-encoder (`option_c_weighted_linear_score_fusion_no_cross_encoder`, `0.0007`): suffers from uncalibrated BM25-vs-cosine score scales and forfeits cross-attention reranking gains for fine-grained regulatory disambiguation.

## ADR-010 — Local index storage layout and fixed-chunk baseline: single atomic SQLite DB (`index.sqlite`) + `index_meta.json`
- Status: accepted
- Date: 2026-11-27
- Context: Phase P2 must store both clause-aware chunks (with FTS5 lexical search and dense vector embeddings) and a fixed-size chunk baseline (derived from P1's `pages.jsonl`) locally at `$0` cost, with atomic rebuilds, deterministic provenance digests, and zero risk of split-file drift between metadata, lexical indexes, and dense vectors.
- Decision: Persist the complete retrieval index in a **single atomic SQLite database** (`data/index/index.sqlite`) paired with an atomically written provenance sidecar (`data/index/index_meta.json`):
  1. `data/index/index.sqlite` contains:
     - `index_info`: index configuration, schema/model metadata, and provenance fields.
     - `chunks_clause` + external-content FTS5 virtual table `chunks_clause_fts` (`porter unicode61` tokenizer) + packed little-endian `<f4` L2-normalized `embedding_blob` vectors.
     - `chunks_fixed` + external-content FTS5 virtual table `chunks_fixed_fts` (`porter unicode61` tokenizer), built deterministically from `data/processed/pages.jsonl` using `300`-word windows with `60`-word overlap.
  2. `data/index/index_meta.json` records `manifest_sha256`, `clauses_sha256`, `pages_sha256`, `index_sqlite_sha256`, and `content_sha256` for end-to-end reproducibility and staleness checks.
  Evaluated via `clm_decide`:
  - Selected: `option_b_sqlite_only_with_blob_embeddings` (confidence `0.8255`)
  - Candidate probabilities: `option_b_sqlite_only_with_blob_embeddings=0.8837`, `option_a_sqlite_fts5_plus_npy_and_meta_json=0.1042`, `option_c_separate_sqlite_per_year=0.0121`.
- Consequences:
  1. Storing `<f4` L2-normalized `embedding_blob` rows alongside `chunks_clause` inside one SQLite file eliminates row-order or stale-file desynchronization between FTS5 tables and dense embeddings, and enables atomic temp-file-and-rename index swaps.
  2. Hosting `chunks_fixed` / `chunks_fixed_fts` (`300`-word windows, `60`-word overlap from `pages.jsonl`) in the same database guarantees fair, single-artifact P3 ablation against `chunks_clause`.
  3. Recording `manifest_sha256`, `clauses_sha256`, `pages_sha256`, `index_sqlite_sha256`, and `content_sha256` in `data/index/index_meta.json` gives P3/P4 fast integrity verification without opening or hashing external vector sidecars.
- Alternatives rejected:
  - SQLite FTS5 + separate `.npy` embedding array + `meta.json` (`option_a_sqlite_fts5_plus_npy_and_meta_json`, `0.1042`): splits coupled rows across multiple files, complicating atomic replacement and risking silent index-to-vector row misalignment.
  - Separate SQLite database per season/year (`option_c_separate_sqlite_per_year`, `0.0121`): fragments cross-year queries and schema/provenance management when indexed pre-filter columns in a single database already enforce strict season isolation cleanly.

## ADR-011 — Evaluation split (`30 dev / 120 test`), pre-registered external gate thresholds, and dual-mode CI verification
- Status: accepted
- Date: 2026-12-02
- Context: Phase P3 must verify end-to-end retrieval, grounding, version isolation, and abstention quality without overfitting thresholds to the evaluation set, without relying on non-deterministic LLM-as-a-judge scoring, and without redistributing copyrighted FIA PDF text inside the git repository so clean-clone CI can still audit metrics deterministically.
- Decision: Lock a stratified **`30 dev / 120 test` evaluation split** (`150` items in `src/regrag/eval/questions.jsonl`), pre-register six external held-out `test` gate rules before evaluating `test`, and support dual-mode (`live` and `pinned` / `auto`) evaluation alongside negative-control verification (`make gate-negative`):
  1. **Stratified `30 dev / 120 test` split (`src/regrag/eval/questions.jsonl`, 150 items total)**:
     - `dev` (`30` items, used for tuning and calibration): `8` `numeric`, `8` `definitional`, `6` `procedural_cross_ref`, `5` `unanswerable`, `3` `version_sensitive`.
     - `test` (`120` held-out items, locked for final gate verification): `32` `numeric`, `32` `definitional`, `24` `procedural_cross_ref`, `20` `unanswerable`, `12` `version_sensitive`.
  2. **Pre-registered held-out `test` gate rules** (locked prior to running `test`):
     1. `candidate.ndcg_at_10 - bm25_fixed.ndcg_at_10 >= 0.08`
     2. `candidate.citation_recall - bm25_fixed.citation_recall >= 0.08`
     3. `candidate.version_confusion_rate == 0.0`
     4. `candidate.abstention_precision >= 0.75` and `candidate.abstention_recall >= 0.80`
     5. `candidate.citation_precision >= 0.50`
     6. `candidate.numeric_exact_match >= 0.50`
  3. **Dual-mode evaluation and negative controls**:
     - `live` mode executes all retrieval and answer modes directly against local `data/index/index.sqlite` on CPU.
     - `pinned` / `auto` clean-clone CI mode verifies SHA-256 hashes of `questions.jsonl` and a compact, copyright-clean `pinned_predictions.jsonl` (without redistributing PDF prose) while recomputing all metrics and the final gate verdict live through `metrics.py`.
     - `make gate-negative` executes mandatory negative controls proving that both the `bm25_fixed` baseline and version-blind sabotage fail the gate.
  Evaluated via `clm_decide`:
  - Selected: `option_a_dev30_test120_preregistered_external_gate` (confidence `0.8066`)
  - Candidate probabilities: `option_a_dev30_test120_preregistered_external_gate=0.8711`, `option_c_llm_as_judge=0.0685`, `option_b_single_150_from_best=0.0604`.
- Consequences:
  1. Separating a 30-item tuning split (`dev`) from a 120-item held-out evaluation split (`test`) with pre-registered thresholds prevents post-hoc threshold gaming and yields statistically meaningful category coverage across all five question types.
  2. Dual-mode verification keeps clean-clone CI fast, deterministic, and copyright-compliant while still exercising the real `metrics.py` scoring and gate logic rather than trusting static precomputed scores.
  3. Running `make gate-negative` ensures the evaluation gate actively rejects regressed baselines (`bm25_fixed`) and broken version isolation rather than passing vacuously.
- Alternatives rejected:
  - LLM-as-a-judge evaluation (`option_c_llm_as_judge`, `0.0685`): introduces paid API dependencies, judge prompt drift, and non-deterministic pass/fail verdicts incompatible with `$0` local reproducibility.
  - Single 150-question pool tuned from the best run (`option_b_single_150_from_best`, `0.0604`): leaks evaluation items into tuning decisions and invalidates held-out generalization claims.

## ADR-012 — Answer modes (`extractive | local | hosted`) and strict deterministic citation verification (`src/regrag/answer.py`)
- Status: accepted
- Date: 2026-12-02
- Context: Phase P3 requires grounded answer synthesis over retrieved regulatory chunks that works offline at `$0.00` cost by default while optionally supporting local or hosted LLMs, without ever permitting fabricated clause references, wrong-year citations, or opaque orchestration frameworks.
- Decision: Implement `AnswerEngine` in `src/regrag/answer.py` behind a typed `LLMClient` protocol supporting three explicit answer modes (`extractive`, `local`, `hosted`), guarded unconditionally by a deterministic fail-closed citation verifier (`verify_answer_citations()`):
  1. **`extractive` (default, `$0.00`, offline)**: deterministic verbatim clause-span and table-row selector operating directly on retrieved evidence chunks with zero model or API cost.
  2. **`local` (Ollama HTTP adapter)**: typed `LLMClient` implementation calling a local Ollama HTTP endpoint for open-weights synthesis while keeping network traffic local.
  3. **`hosted` (OpenAI-compatible HTTPS adapter)**: typed `LLMClient` implementation targeting OpenAI-compatible HTTPS chat endpoints and reading credentials exclusively from `REGRAG_API_KEY` or `OPENAI_API_KEY` environment variables (never hardcoded).
  4. **Unconditional fail-closed citation verification**: every generated response across all three modes passes through `verify_answer_citations()`, which validates that every cited clause/year matches retrieved evidence and fails closed into abstention (`unverified_citations`) whenever an invented or wrong-year citation is detected.
  Evaluated via `clm_decide`:
  - Selected: `option_a_extractive_clause_span_plus_strict_citation_verifier` (confidence `0.9632`)
  - Candidate probabilities: `option_a_extractive_clause_span_plus_strict_citation_verifier=0.9755`, `option_c_langchain=0.0218`, `option_b_concat_only=0.0027`.
- Consequences:
  1. Default `extractive` mode enables deterministic, `$0.00`, offline CI and local evaluation with verbatim regulatory spans and numeric table rows.
  2. Behind the typed `LLMClient` protocol, `local` (Ollama) and `hosted` (OpenAI-compatible) backends swap cleanly without changing retrieval, prompt assembly, or verification contracts.
  3. Enforcing `verify_answer_citations()` unconditionally across all modes guarantees that hallucinated or cross-season citations fail closed into `unverified_citations` abstention rather than surfacing ungrounded answers.
- Alternatives rejected:
  - LangChain answer chain (`option_c_langchain`, `0.0218`): violates ADR-003's dependency contract and adds heavy abstraction layers that obscure prompt construction and deterministic citation verification.
  - Raw chunk concatenation only (`option_b_concat_only`, `0.0027`): returns noisy multi-clause dumps instead of concise verbatim spans/table rows and lacks an explicit fail-closed citation verification boundary.

## ADR-013 — FastAPI Service State, Readiness Checks, and Reload Authentication
- Status: accepted
- Date: 2026-12-02
- Context: Phase P4 exposes `regrag`'s citation-grounded retrieval and answer pipeline as a local FastAPI HTTP service (`src/regrag/serve.py`). The service must stay inspectable even when local `data/index/` artifacts are absent or corrupt at boot (e.g., on clean clones or before `make index`), serialize SQLite/retriever access cleanly against hot reloads, distinguish liveness from readiness, and protect hot-reload operations against unauthorized requests and corrupt index rollouts.
- Decision: Implement a `create_app()` FastAPI application factory backed by a thread-safe `ServiceState` (`threading.RLock()` with atomic snapshot swap and deterministic `HybridRetriever.close()` on swap/shutdown), resilient degraded startup, strict readiness verification, and token-authenticated hot reload:
  1. **Resilient degraded startup (`GET /health` vs `GET /ready`)**:
     - `GET /health` always returns HTTP `200` (`status="ok"` when loaded, `status="degraded"` with `ready=False` when `data/index/` is absent or corrupt) with sanitized `detail` that never leaks raw OS paths or stack traces.
     - `GET /ready` returns HTTP `200` only when the runtime is loaded, `clause_count > 0`, `index.sqlite` / `index_meta.json` / `corpus/manifest.json` exist on disk, live `manifest.json` and `index_meta.json` SHA-256 digests match loaded hashes, and a lightweight read-only SQLite probe succeeds; otherwise it returns HTTP `503` with sanitized `detail`.
  2. **Thread-safe `ServiceState` & atomic reload**:
     - `ServiceState` guards query execution and state transitions with `threading.RLock()` so active SQLite queries never race with a reload.
     - On `POST /reload`, candidate artifacts are validated off the active runtime (manifest validation, `verify_index_integrity`, `manifest_sha256` parity, and pinned eval verification) before atomically swapping the active snapshot and cleanly closing the prior `HybridRetriever`.
     - If candidate artifacts are invalid or corrupt, `POST /reload` returns sanitized HTTP `422` and rolls back cleanly while keeping the previous healthy runtime active.
  3. **Constant-time reload authentication (`REGRAG_RELOAD_TOKEN`)**:
     - `POST /reload` checks the `REGRAG_RELOAD_TOKEN` environment variable: if unset or blank, it fails closed with HTTP `503`.
     - Clients authenticate via `Authorization: Bearer <token>` or `X-Reload-Token: <token>`; missing, invalid, or conflicting dual headers are rejected with HTTP `401` (`WWW-Authenticate: Bearer`) using `hmac.compare_digest` for constant-time token comparison.
  Evaluated via `clm_decide`:
  - Selected: `option_a_lazy_resilient_state_atomic_reload` (confidence `0.9855`)
  - Candidate probabilities: `0.9904 / 0.0075 / 0.0022` (`option_a_lazy_resilient_state_atomic_reload=0.9904`).
- Consequences:
  1. Operators and container orchestrators get reliable liveness (`GET /health`) vs readiness (`GET /ready`) semantics without crash-looping when `data/index/` has not yet been built.
  2. Atomic swap plus `422` rollback guarantees zero-downtime hot reloads that never tear down a healthy index on corrupt input, and FastAPI lifespan shutdown closes SQLite connections cleanly.
  3. Constant-time `hmac.compare_digest` verification against `REGRAG_RELOAD_TOKEN` prevents unauthenticated reload abuse while failing closed (`503`) by default when no token is configured.
- Alternatives rejected:
  - Eager fail-fast startup refusing to boot when `data/index/` is absent (`0.0075`): prevents `/health`, `/eval`, `/metrics`, and the UI from running on clean clones or prior to initial indexing, and causes unnecessary container restart loops.
  - Per-request SQLite reopening / unauthenticated in-place reload (`0.0022`): adds per-query I/O overhead, exposes reload endpoints without authentication, and risks tearing down serving state on corrupt reload artifacts.

## ADR-014 — Isolated Prometheus Telemetry and Zero-CDN Static Query UI
- Status: accepted
- Date: 2026-12-02
- Context: Phase P4 requires Prometheus observability (`GET /metrics`) and an interactive static query UI (`GET /`) that preserve `regrag`'s `$0` offline-first, self-contained design without external CDN dependencies, XSS exposure, high-cardinality metric explosions, or global Prometheus registry collisions across multiple `create_app()` test instances.
- Decision: Pair an isolated per-app `prometheus_client.CollectorRegistry` on `GET /metrics` with a zero-CDN self-contained inline HTML/CSS/JS UI at `GET /`:
  1. **Isolated Prometheus registry & strictly bounded closed-enum labels (`GET /metrics`)**:
     - Each `create_app()` instance instantiates its own `prometheus_client.CollectorRegistry()` and serves Prometheus exposition format (`CONTENT_TYPE_LATEST`) on `GET /metrics`, avoiding process-global `REGISTRY` collisions in unit and integration tests.
     - Every metric label is strictly closed-enum (unknown HTTP routes collapse to `"other"`; abstention reasons are allowlisted with unknown values mapped to `"other"`), covering `regrag_http_requests_total`, `regrag_http_request_duration_seconds`, `regrag_queries_total`, `regrag_query_latency_seconds`, `regrag_abstention_ratio`, `regrag_index_ready`, `regrag_index_clauses`, `regrag_eval_metric`, and `regrag_eval_gate_passed`.
  2. **Zero-CDN self-contained static query UI (`GET /`)**:
     - Served directly from `src/regrag/serve.py` with inline HTML/CSS/JS and zero external `<script>`, `<link>`, or `@import` URLs so the UI works 100% offline.
     - Hardened with strict response security headers (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`) and `.textContent`-only DOM updates (no `innerHTML`) to prevent XSS when rendering regulatory clauses, answers, and citations.
     - Interacts exclusively with same-origin endpoints (`GET /health`, `GET /eval`, `POST /query`).
  Evaluated via `clm_decide`:
  - Selected: `option_a_isolated_prometheus_registry_and_inline_zero_cdn_ui` (confidence `0.7960`)
  - Candidate probabilities: `0.8640 / 0.0038 / 0.1321` (`option_a_isolated_prometheus_registry_and_inline_zero_cdn_ui=0.8640`).
- Consequences:
  1. Multiple `create_app()` instances run side-by-side in pytest without duplicate-collector errors, and bounded closed-enum labels prevent cardinality blowup from arbitrary request paths.
  2. The query UI loads immediately with zero Node.js build chain, zero third-party network calls, strong CSP/clickjacking headers, and `.textContent` XSS safety.
- Alternatives rejected:
  - Process-global default Prometheus `REGISTRY` (`0.0038`): causes collector re-registration collisions across isolated `create_app()` test apps and mixes telemetry state across instances.
  - Separate SPA frontend build or external CDN stylesheets/scripts (`0.1321`): violates offline-first `$0` self-containment, introduces Node/bundler toolchain overhead, and expands external supply-chain and CSP surface area.

## ADR-015 — Container Embedding-Cache Strategy and CPU-Slim Digest-Pinned Image
- Status: accepted
- Date: 2026-12-03
- Context: Phase P5 packages `regrag`'s FastAPI service into a reproducible, hardened production Docker image. Naive Python ML container builds pull multi-gigabyte CUDA/Triton `torch` wheels, float mutable base tags, run as `root`, or bake HuggingFace model weights and copyrighted FIA regulation artifacts directly into image layers, inflating image size and violating corpus redistribution boundaries.
- Decision: Build a multi-stage, digest-pinned, non-root CPU-only container image that mounts model caches and index artifacts at runtime rather than baking them into image layers:
  1. **Digest-pinned multi-stage base image & non-root runtime (`UID 10001`)**:
     - Pin both builder and runtime stages in `Dockerfile` to `python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d`.
     - Create an isolated virtual environment in the builder stage and copy only the runtime venv, package metadata, and pinned corpus/eval artifacts into the minimal runtime stage owned by non-root `UID 10001`.
  2. **Hash-pinned CPU-only `requirements.lock`**:
     - Lock Linux CPU-only dependencies in `requirements.lock` using `torch==2.14.1+cpu` with SHA-256 wheel hashes and zero CUDA or Triton packages, keeping the image compact and supply-chain verifiable.
  3. **Volume-mounted model cache (`HF_HOME`) and `data/index/`**:
     - Configure `HF_HOME=/app/data/cache/huggingface` and mount both the HuggingFace embedding/reranker cache and `data/index/` as runtime volumes (read-only `:ro` recommended for serving, paired with `-e HF_HUB_OFFLINE=1` so `huggingface_hub` does not attempt lockfile writes onto a read-only cache mount) — never baking model weights or copyrighted FIA corpus PDFs/indexes into container image layers.
  4. **Build-time startup verification and resilient degraded boot (refining `ADR-013`)**:
     - Execute `verify_startup_environment()` during `docker build` (and in `run_server()` at CLI boot) to fail fast if required packages, corpus manifest integrity, or pinned evaluation assets are missing or tampered.
     - Refine `ADR-013`'s degraded-boot contract at the CLI/container boundary: `create_app()` still boots degraded if `data/index/` is absent or corrupt (`GET /health` returns `200` with `status="degraded"`, `GET /ready` returns `503`), whereas `run_server()` and build-time `verify_startup_environment()` permit degraded startup when `data/index/` is absent (`require_index=False`) yet fail fast if present index artifacts are corrupt (with `regrag serve --require-index` also failing fast when `data/index/` is absent).
  Evaluated via `clm_decide`:
  - Selected: `option_a_mount_hf_cache_and_index_volume_cpu_slim` (confidence `0.9216`)
  - Candidate probabilities: `0.9477 / 0.0362 / 0.0161` (`option_a_mount_hf_cache_and_index_volume_cpu_slim=0.9477`).
- Consequences:
  1. Eliminating CUDA/Triton wheels and keeping weights/indexes out of image layers keeps the production image compact, fast to pull/build, and compliant with FIA corpus licensing boundaries.
  2. Digest-pinned `python:3.10-slim`, hash-pinned `requirements.lock`, build-time `verify_startup_environment()`, and non-root `UID 10001` execution harden the container supply chain and runtime blast radius.
  3. Operators can inspect `/health`, `/eval`, `/metrics`, and `/` immediately on an unmounted container or mount `./data/index` and `./data/cache/huggingface` read-only with `-e HF_HUB_OFFLINE=1` for full serving.
- Alternatives rejected:
  - Baking HuggingFace embedding/reranker weights into image layers (`0.0362`): bloats image layers, couples model refreshes to image rebuilds, and introduces network flakiness during `docker build`.
  - Shipping CUDA-enabled PyTorch wheels or baking `data/index/` into the image (`0.0161`): adds gigabytes of unused GPU binaries on CPU deployments and risks redistributing copyrighted FIA regulatory text inside container layers.

## ADR-016 — Sequential Hardened CI Gate and Container Smoke Workflow
- Status: accepted
- Date: 2026-12-03
- Context: Phase P5 requires an automated GitHub Actions CI gate (`.github/workflows/ci.yml`) that validates code quality, unit/integrity tests, deterministic pinned evaluation metrics, negative-control rejection, and the production Docker container on every push and pull request without wasting runner minutes, leaking credentials, or allowing silent working-tree drift.
- Decision: Implement a sequential two-job, least-privilege workflow in `.github/workflows/ci.yml` (`gate` -> `docker` with `needs: gate`):
  1. **Hardened workflow defaults**:
     - Restrict workflow permissions to `permissions: contents: read`.
     - Enable `concurrency` cancellation (`cancel-in-progress: true`) per ref/workflow so superseded commits do not queue redundant builds.
     - Checkout repositories with `persist-credentials: false` to prevent token leakage into build steps or Docker contexts.
  2. **`gate` job (quality, evaluation, and clean-tree verification)**:
     - Pre-install CPU-only `torch` into `.venv` before running `make install` so Linux CI runners avoid downloading multi-gigabyte CUDA wheels.
     - Run `make check` (`lint`, `typecheck`, `test`, `eval-integrity`), `make eval` (clean-clone pinned SHA-256 verification and live metric/gate recomputation), `make gate-negative` (mandatory negative-control rejection checks), and `git diff --exit-code` to guarantee zero unintended repository mutations.
  3. **`docker` job (`needs: gate`, container build and smoke verification)**:
     - Runs strictly after `gate` succeeds, building the image via `make docker`.
     - Verifies non-root runtime execution (`UID 10001`), CPU-only PyTorch (`torch.version.cuda is None`), pinned evaluation/negative-control gates inside the container, and an image size ceiling (`< 1500 MiB`) to catch accidental CUDA or weight/corpus bloat.
     - Verifies tampered `corpus/manifest.json` startup refusal by mounting a corrupt manifest made readable (`chmod 0644`) to non-root `UID 10001` and asserting `verify_startup_environment()` raises `ManifestError` schema rejection, then runs live container API smoke tests against `/health`, `/ready`, `/`, `/eval`, `/metrics`, `/query`, and `/reload` with `REGRAG_RELOAD_TOKEN` set (exercising unauthenticated `401` -> authenticated `422` missing-index rejection, complementing `tests/test_api.py`'s unset-token `503` fail-closed test).
  Evaluated via `clm_decide`:
  - Selected: `option_b_sequential_docker_after_gate` (confidence `0.7363`)
  - Candidate probabilities: `0.8242 / 0.1749 / 0.0009` (`option_b_sequential_docker_after_gate=0.8242`).
- Consequences:
  1. Gating `docker` behind `needs: gate` avoids expensive container builds on failing lint, type, test, or evaluation commits while still delivering full end-to-end container smoke coverage on green code.
  2. Least-privilege permissions (`contents: read`), `persist-credentials: false`, and `concurrency` cancellation harden the CI supply chain and keep runner utilization predictable.
  3. Enforcing non-root `UID 10001`, image size limits, tampered-manifest refusal, and live HTTP smoke checks in CI prevents container regressions from merging silently.
- Alternatives rejected:
  - Parallel `gate` and `docker` jobs (`0.1749`): burns Docker build minutes on commits that fail fast lint, mypy, pytest, or evaluation gate checks.
  - Skipping container smoke checks in CI or running only static Dockerfile linting (`0.0009`): fails to verify non-root runtime behavior, tampered-manifest refusal, and live HTTP endpoint health inside the built image.

## ADR-017 — Phase P6 Failing-Gate Pull Request and Unit-Test Fixture Isolation
- Status: accepted
- Date: 2026-12-06
- Context: Phase P6 must prove end-to-end on GitHub Actions that the automated evaluation gate catches a genuine, realistic retrieval/quality regression on a pull request while code quality checks remain green — without faking metrics, weakening `ADR-011` thresholds, or breaking unit tests on production evaluation artifacts. Two harness prerequisites surfaced during P6 preparation: `tests/test_api.py` previously asserted against the repository's live `pinned_predictions.jsonl` (causing unit tests to fail whenever a PR legitimately regenerated failing pinned predictions), and `.github/workflows/ci.yml` suppressed `EVAL_OUTPUT` when `make eval` exited non-zero, hiding the Markdown failure table in CI logs.
- Decision: Open a real, intentionally unmerged failing-gate pull request trading retrieval quality for latency, decouple API unit tests from production pinned artifacts, and surface evaluation output on CI failure:
  1. **Real latency-vs-quality regression PR (`demo/p6-failing-eval-gate`)**:
     - Evaluated via `clm_decide`:
       - Selected: `option_a_degrade_to_bm25_clause_latency_pr` (confidence `0.5354`)
       - Candidate probabilities: `0.6903 / 0.2902 / 0.0195` (`option_a_degrade_to_bm25_clause_latency_pr=0.6903`).
     - Switched the `extractive` candidate in `src/regrag/eval/run.py` from `hybrid_rerank` to lexical-only `bm25_clause`, cutting latency ~22x (`692.4 ms/q` -> `31.4 ms/q`), and regenerated `pinned_predictions.jsonl` (`predictions_sha256=9963e25c81a2d11d105cf57793353d8d2dccd819812ab7cd036bd2f3c7c2aa4a`) and `pinned_results.json` live against `data/index/index.sqlite` using the identical unmodified 150-question `questions.jsonl` (`50df94c5...`) and unmodified `ADR-011` gate thresholds.
  2. **Unit-test fixture isolation (`tests/test_api.py`)**:
     - Decouple `tests/test_api.py` from production `pinned_predictions.jsonl` by supplying a self-contained synthetic pinned-eval fixture, ensuring `make check` validates API behavior independently while `make eval` remains the single authoritative gate over production evaluation artifacts.
  3. **CI failure diagnostics (`.github/workflows/ci.yml`)**:
     - Echo `EVAL_OUTPUT` on non-zero exit in `.github/workflows/ci.yml` so the full Markdown ablation table and `GATE VERDICT: FAIL` check breakdown are printed directly in failing CI job logs.
  4. **Verified live P6 GitHub evidence (open, intentionally unmerged)**:
     - Pull Request: `https://github.com/Dash3210/regrag/pull/1` (branch `demo/p6-failing-eval-gate`, head SHA `a74e6fcb7827bc9cdb9133c99b8097f80f22945a`, state: open / intentionally unmerged).
     - Red `pull_request` CI run: `https://github.com/Dash3210/regrag/actions/runs/47686078065`:
       - Step 5 `Run quality gate checks` (`make check`): **`success`** (`ruff`, `mypy`, `432 passed`, `93.44%` coverage, `10` eval-integrity checks).
       - Step 6 `Run deterministic pinned evaluation gate` (`make eval`): **`failure`** (`GATE VERDICT: FAIL` on held-out `test`, `n=120`).
       - Job `Container Build & Runtime Smoke` (`needs: gate`): **`skipped`**.
     - Observed held-out `test` (`n=120`) regression caught by `make eval` (`extractive` degraded vs `main`):
       - `abstention_quality`: **FAIL** (`R=0.6500 < 0.80`, down from `0.9500`; `P=0.9286`).
       - `citation_precision`: **FAIL** (`0.4750 < 0.50`, down from `0.5650`).
       - `nDCG@10`: `0.669` (down from `0.748`; gain vs `bm25_fixed` `+0.0996`).
       - `citation_recall`: `0.556` (down from `0.726`; gain vs `bm25_fixed` `+0.1233`).
       - `numeric_exact_match`: `0.529` (down from `0.647`).
       - `version_confusion_rate`: `0.000` (unchanged).
- Consequences:
  1. GitHub Actions now has permanent, auditable proof (PR #1 + run `47686078065`) that a plausible ~22x latency optimization passes lint, typecheck, and unit tests (`make check`) yet is automatically blocked by `make eval` before container build or merge.
  2. Isolating `tests/test_api.py` onto a synthetic fixture cleanly separates API contract testing from production evaluation outcomes, while echoing `EVAL_OUTPUT` on failure makes red CI runs immediately diagnosable.
- Alternatives rejected:
  - Synthetic or hand-edited metric sabotage (`0.2902`): fails to demonstrate a realistic engineering trade-off and undermines confidence that real pipeline changes trigger the gate.
  - Hard-coding a forced failure flag or weakening CI checks (`0.0195`): proves only a trivial exit-code path rather than live metric recomputation against regenerated predictions.

## ADR-018 — Zero-CDN Static GitHub Pages Report, Failure Taxonomy, and Ship Artifacts
- Status: accepted
- Date: 2026-12-06
- Context: Phase P7 packages `regrag`'s evaluation results, error analysis, model documentation, and deployment blueprint into public ship artifacts. The public evaluation report must preserve `regrag`'s offline-first, `$0`, zero-CDN security posture without introducing a Node.js build chain or third-party script dependencies, while ensuring every published metric, failure count, and corpus digest is mechanically reconciled against the repository's ground-truth evaluation artifacts.
- Decision: Publish a zero-CDN static HTML/SVG evaluation report on GitHub Pages from `main /docs`, paired with a mutually exclusive failure taxonomy, a repository model card, a free-tier Render Docker blueprint, and automated reconciliation tests:
  1. **Zero-CDN static GitHub Pages report (`docs/index.html`)**:
     - Evaluated via `clm_decide`:
       - Selected: `option_a_zero_cdn_static_html_svg_on_main_docs` (`confidence=0.9584`)
       - Candidate probabilities: `0.9723 / 0.0109 / 0.0168` (`option_a_zero_cdn_static_html_svg_on_main_docs=0.9723`).
     - Self-contained single-file HTML/CSS/SVG/JS served directly from `main /docs` via GitHub Pages (`https://dash3210.github.io/regrag/`), with zero external `<script>`, `<link>`, or `@import` CDN URLs and strictly DOM-safe rendering (zero `innerHTML`, `outerHTML`, `insertAdjacentHTML`, or `document.write`).
     - Embeds inline `<svg>` charts for the held-out `test` (`n=120`) 6-config ablation comparison, the 9-bucket failure taxonomy, and the P6 failing-gate regression proof (`https://github.com/Dash3210/regrag/pull/1`).
  2. **Mutually exclusive failure taxonomy (`docs/failures.md`)**:
     - Partitions all `43 / 120` held-out `test` `extractive` failures (`77 / 120` clean pass) into 9 mutually exclusive buckets (`cross_ref_multi_gold_partial`: 13, `rerank_or_citation_selection_miss`: 6, `snippet_numeric_extraction_miss`: 6, `rerank_false_abstention`: 5, `retrieval_miss_not_in_top5`: 5, `version_comparison_partial`: 4, `definitional_multi_gold_partial`: 2, `rule_false_abstention`: 1, `false_answer_on_unanswerable`: 1), accompanied by 24 verbatim sampled failure traces and an explicit blind-spots section.
  3. **Model card & free-tier deployment blueprint (`MODEL_CARD.md`, `render.yaml`)**:
     - `MODEL_CARD.md` documents corpus SHA-256 provenance, held-out `test` `extractive` metrics, PR #1 regression proof, intended use, and honest blind spots.
     - `render.yaml` declares a free-plan Docker web service (`runtime: docker`, `plan: free`, `dockerfilePath: ./Dockerfile`, `healthCheckPath: /health`) aligned with `ADR-015`.
  4. **Automated reconciliation (`tests/test_eval_integrity.py`)**:
     - Enforces LF-only line endings, recomputes the 9 failure buckets directly from `questions.jsonl` + `pinned_predictions.jsonl` to reconcile `docs/failures.md`, verifies `MODEL_CARD.md` digests/metrics, audits `docs/index.html` zero-CDN and DOM-safety invariants, and validates `render.yaml` via `yaml.safe_load`.
- Consequences:
  1. Every public ship artifact (`README.md`, `docs/index.html`, `docs/failures.md`, `MODEL_CARD.md`, `render.yaml`) is continuously verified by `make check` against ground-truth evaluation artifacts, preventing documentation drift.
  2. Serving `docs/index.html` directly from `main /docs` requires zero external build pipelines, zero CDN runtime dependencies, and zero hosting cost.
- Alternatives rejected:
  - Separate JavaScript/SPA documentation site or CDN-hosted charting libraries (`0.0109`): violates `regrag`'s zero-CDN, pure-Python, offline-inspectable design and introduces supply-chain and build-pipeline overhead.
  - Generating static PNG/HTML artifacts on a separate `gh-pages` branch outside `main` (`0.0168`): decouples the published report from `main`'s pre-commit integrity test suite (`tests/test_eval_integrity.py`).
