# Model & System Card — `regrag`

`regrag` is a local-first, citation-grounded retrieval-augmented question-answering system and offline evaluation harness for multi-year **FIA Formula 1 Technical and Sporting Regulations** (`2024` & `2025`).

---

## 1. System Overview & Stack

`regrag` is implemented as an explicit, inspectable pure-Python package with **no LangChain, no LlamaIndex, no AGPL PDF parsers, and no paid vector database SaaS** (`ADR-002`, `ADR-003`, `ADR-008`–`ADR-012`):

| Component | Implementation / Model | License / Cost | Governing ADR |
| --- | --- | --- | --- |
| **PDF Ingestion & Clause Parser** | `pdfplumber` (`>=0.11,<1`) with non-black strikethrough filtering, footer stripping, subscript repair, and hierarchical `Article N.M.K` state machine | MIT / `$0.00` | `ADR-002`, `ADR-007` |
| **Storage & Lexical Index** | Single atomic SQLite database (`data/index/index.sqlite`) + SHA-256 provenance sidecar (`data/index/index_meta.json`); FTS5 BM25 (`porter unicode61`) over both `chunks_clause` and `chunks_fixed` (`300`-word windows, `60`-word overlap) | Built-in SQLite / `$0.00` | `ADR-010` |
| **Dense Embedding Model** | `intfloat/e5-small-v2` (33M parameters, 384-dim L2-normalized `<f4` embeddings stored inline in SQLite; asymmetric `"passage: "` / `"query: "` prefixes; CPU-only) | MIT / `$0.00` | `ADR-008` |
| **Hybrid Fusion & Version Isolation** | Reciprocal Rank Fusion (`RRF`, `k=60`, equal lexical/dense weights) with strict SQL pre-filter isolation by `year`, `doc_type`, and `section_kind` (excluding `amendment_preview` by default) | Local Python / `$0.00` | `ADR-009` |
| **Cross-Encoder Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` (~22M parameters, CPU) reranking the top-20 RRF candidates + calibrated `low_retrieval_score` abstention threshold | Apache-2.0 / `$0.00` | `ADR-009` |
| **Answer Engine & Verification** | `AnswerEngine` behind typed `LLMClient` protocol supporting 3 modes: `extractive` (default verbatim clause-span/table selector, `$0.00` offline), `local` (Ollama HTTP, `$0.00`), and `hosted` (OpenAI-compatible HTTPS via `REGRAG_API_KEY` / `OPENAI_API_KEY`). Every mode is unconditionally gated by deterministic fail-closed `verify_answer_citations()` (`unverified_citations` abstention on fabricated or cross-year citations). | Local Python / `$0.00` default | `ADR-012` |

---

## 2. Corpus Scope & Provenance

The corpus is locked in [corpus/manifest.json](corpus/manifest.json) (`corpus_name: "fia-f1-regulations"`, `manifest_version: 1`, SHA-256 `f6115d710074b369466865b04ca7bde5c115be9d36fd9b9fafb5fe6ce4c114cb`) to **4 official FIA Formula 1 PDFs** totaling **583 pages**, parsed into **6,704 unique clauses** (`chunks_clause`) and **1,216 fixed-window baseline chunks** (`chunks_fixed`):

| `doc_id` | Year | Type | Issue / Date | Pages | Bytes | SHA-256 |
| --- | ---: | --- | --- | ---: | ---: | --- |
| `fia_2024_technical` | 2024 | `technical` | Issue 8 (2024-10-17) | 178 | 2,247,377 | `a940dd6c01b058c17f8da5392fb20b497b8967848c1c62905453b955b6d58c18` |
| `fia_2025_technical` | 2025 | `technical` | Issue 3 (2025-04-07) | 179 | 2,242,504 | `454b76e2b388e61db50c0d116ff59477848a0b7e081f38142242808213dc0826` |
| `fia_2024_sporting` | 2024 | `sporting` | Issue 7 (2024-07-31) | 107 | 1,713,401 | `82f8048dcc2c86c26e8d69321f2700ea9b274346e28bade43815dea31a3993a3` |
| `fia_2025_sporting` | 2025 | `sporting` | Issue 5 (2025-04-30) | 119 | 1,294,826 | `525eef22a60f0755a4468281dd7c78c5ea5bd0eec38dc1b09cc31a0c0132854e` |

- **Copyright & Redistribution Boundary:** Source FIA PDFs (`data/raw/`), parsed JSONL streams (`data/processed/`), and local SQLite/embedding indexes (`data/index/`) are strictly gitignored and never baked into Docker image layers. Pinned CI predictions (`src/regrag/eval/pinned_predictions.jsonl`) store `answer_text: null` for all 900 records so no raw copyrighted FIA prose is redistributed.
- **Deliberate Out-of-Corpus Boundaries:** `2023` and `2026` seasons, FIA Financial Regulations, and non-F1 motorsport series are intentionally excluded to support out-of-corpus abstention evaluation (`ADR-006`).

---

## 3. Evaluation Results & Gate Verdicts

Benchmark provenance (`ADR-011`): `src/regrag/eval/questions.jsonl` (150 items: stratified `30 dev` / `120 test`; SHA-256 `50df94c5c0791254eedca87ea8c05ea79f7cf169bc6e17c14cb26202e12912aa`), `src/regrag/eval/pinned_predictions.jsonl` (900 records; SHA-256 `c641c62efae8e03a3229ef93b4e38d87963f16209fe2c24db156a306f677f543`), and `src/regrag/eval/pinned_results.json` (live CPU run `duration_s = 127.42 s`; SHA-256 `48879cd771ed0802dc755d93f8d4e9a966d4f29f6f1ed3c11600feb0de261fa4`).

### 3.1 Held-Out `test` Ablation Table (`n = 120`)

Reproduced via `regrag eval --mode pinned --split test` (all metrics recomputed live by `regrag.eval.metrics`):

| Config | `recall@5` | `nDCG@10` | Citation P / R | Numeric Acc | Abstain P / R | Ver Conf | ms/query (CPU) | $/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_fixed` | 0.624 | 0.569 | 0.280 / 0.432 | 0.559 | 0.929 / 0.650 | 0.000 | 10.3 | $0.00 |
| `bm25_clause` | 0.752 | 0.669 | 0.375 / 0.589 | 0.735 | 0.929 / 0.650 | 0.000 | 24.0 | $0.00 |
| `dense_clause` | 0.791 | 0.740 | 0.450 / 0.693 | 0.794 | 0.929 / 0.650 | 0.000 | 21.3 | $0.00 |
| `hybrid_rrf` | 0.791 | 0.741 | 0.465 / 0.721 | 0.824 | 0.929 / 0.650 | 0.000 | 47.9 | $0.00 |
| `hybrid_rerank` | 0.804 | 0.748 | 0.455 / 0.726 | 0.765 | 0.760 / 0.950 | 0.000 | 692.1 | $0.00 |
| **`extractive`** | **0.804** | **0.748** | **0.565 / 0.726** | **0.647** | **0.760 / 0.950** | **0.000** | **692.4** | **$0.00** |

### 3.2 `ADR-011` Pre-Registered Gate Verdict (`extractive` vs `bm25_fixed`, `test` `n = 120`)

**`GATE VERDICT: PASS` — 6 / 6 checks passed:**

| # | Check | Status | Actual | Threshold | Detail |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | `ndcg_gain_vs_baseline` | PASS | +0.1791 | `>= 0.0800` | `0.7482 - 0.5691 = +0.1791` |
| 2 | `citation_recall_gain_vs_baseline` | PASS | +0.2933 | `>= 0.0800` | `0.7258 - 0.4325 = +0.2933` |
| 3 | `version_confusion_rate` | PASS | 0.0000 | `<= 0.0000` | `0 / 90` explicit-year answerable items |
| 4 | `abstention_quality` | PASS | R = 0.9500 | `P >= 0.75, R >= 0.80` | `P = 0.7600` (`19/25`), `R = 0.9500` (`19/20`) |
| 5 | `citation_precision` | PASS | 0.5650 | `>= 0.5000` | `0.5650` |
| 6 | `numeric_exact_match` | PASS | 0.6471 | `>= 0.5000` | `22 / 34` numeric-scored `test` items |

### 3.3 Negative-Control Gate (`make gate-negative`)

Running `regrag gate-negative --mode pinned --split test` returns **`NEGATIVE-CONTROL GATE: PASS`**:
- `bm25_fixed_as_candidate`: **PASS** (`mutation_precondition=True`, `gate_verdict=FAIL`) — promoting the baseline fails the gate.
- `version_blind_sabotage`: **PASS** (`mutation_precondition=True`, `gate_verdict=FAIL`, `version_confusion_rate=0.0222`) — injecting wrong-year citations trips Check 3 (`<= 0.00`).

### 3.4 Failing-Gate Pull Request Proof (P6)

To demonstrate end-to-end CI enforcement on a realistic engineering regression rather than only synthetic controls, [PR #1 (`demo/p6-failing-eval-gate`)](https://github.com/Dash3210/regrag/pull/1) remains permanently open and unmerged ([GitHub Actions run `47686078065`](https://github.com/Dash3210/regrag/actions/runs/47686078065)):
- **Change:** Replaced `hybrid_rerank` with lexical-only `bm25_clause` inside `extractive` (~22x faster: `692.4 ms/q` -> `31.4 ms/q`) and regenerated `pinned_predictions.jsonl` live against `data/index/index.sqlite`.
- **CI Outcome:** `make check` (`ruff`, `mypy`, `432` tests, `93.44%` coverage, `10` eval-integrity checks) passed **green**, `make eval` failed **red** (`GATE VERDICT: FAIL`: `abstention_quality` `R=0.6500 < 0.80` and `citation_precision` `0.4750 < 0.50`), and the downstream `docker` job (`needs: gate`) was **skipped**.

---

## 4. Serving, Observability & Container Contract (`ADR-013`–`ADR-016`)

### 4.1 HTTP Service (`src/regrag/serve.py`)

`create_app()` exposes 7 HTTP endpoints backed by a thread-safe `ServiceState` (`threading.RLock`, atomic snapshot swap, deterministic `HybridRetriever.close()` on swap/shutdown):

| Endpoint | Contract |
| --- | --- |
| `GET /` | Zero-CDN self-contained inline HTML/CSS/JS query UI with strict CSP, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `.textContent`-only DOM rendering (no `innerHTML`). |
| `GET /health` | Liveness probe (always HTTP `200`; reports `status: "ok"` or `"degraded"` with sanitized detail and index provenance metadata). |
| `GET /ready` | Readiness probe (HTTP `200` only when runtime is loaded, `clause_count > 0`, live `manifest.json` and `index_meta.json` SHA-256 digests match loaded hashes, and read-only SQLite probe succeeds; HTTP `503` otherwise). |
| `POST /query` | Citation-grounded QA over `question` with optional `year`, `doc_type`, `mode`, `config`, `top_k`, and `max_citations`. |
| `GET /metrics` | Prometheus exposition format served from an isolated per-app `CollectorRegistry` with strictly bounded closed-enum labels (`regrag_http_requests_total`, `regrag_http_request_duration_seconds`, `regrag_queries_total`, `regrag_query_latency_seconds`, `regrag_abstention_ratio`, `regrag_index_ready`, `regrag_index_clauses`, `regrag_eval_metric`, `regrag_eval_gate_passed`). |
| `GET /eval` | Live-verified pinned held-out `test` evaluation report (`gate_verdict`, `metrics_by_config`, SHA-256 digests, and `failure_summary`). |
| `POST /reload` | Authenticated atomic hot-reload of index/manifest artifacts; fails closed with HTTP `503` when `REGRAG_RELOAD_TOKEN` is unset/blank, rejects missing/invalid/conflicting `Authorization: Bearer` or `X-Reload-Token` headers with HTTP `401` using constant-time `hmac.compare_digest`, and rolls back cleanly with HTTP `422` on corrupt candidate artifacts. |

### 4.2 Container & CI Hardening (`ADR-015`, `ADR-016`)

- **Image ([Dockerfile](Dockerfile)):** Multi-stage build digest-pinned to `python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d`, hash-pinned CPU-only [requirements.lock](requirements.lock) (`torch==2.14.1+cpu`, zero CUDA/Triton wheels), non-root runtime user `UID 10001`, build-time `verify_startup_environment()` assertion, and runtime volume mounts for `/app/data/index` and `HF_HOME=/app/data/cache/huggingface` (`-e HF_HUB_OFFLINE=1` recommended with `:ro` mounts).
- **CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)):** Two sequential jobs (`gate` -> `docker` with `needs: gate`), `permissions: contents: read`, `persist-credentials: false`, concurrency cancellation, image size ceiling (`< 1500 MiB`), tampered-manifest startup refusal check, and live container HTTP smoke verification.

---

## 5. Failure Taxonomy Summary

On the held-out `test` split (`n = 120`), the gated `extractive` candidate achieves **77 / 120 clean passes (`64.2%`)** and **43 / 120 failures (`35.8%`)** partitioned into nine mutually exclusive buckets — see [docs/failures.md](docs/failures.md) for the full table, cross-config breakdown, and 24 verbatim sampled failures:

| Failure Bucket | Count | % of 120 | % of 43 Failures |
| --- | ---: | ---: | ---: |
| `cross_ref_multi_gold_partial` | 13 | 10.8% | 30.2% |
| `rerank_or_citation_selection_miss` | 6 | 5.0% | 14.0% |
| `snippet_numeric_extraction_miss` | 6 | 5.0% | 14.0% |
| `rerank_false_abstention` | 5 | 4.2% | 11.6% |
| `retrieval_miss_not_in_top5` | 5 | 4.2% | 11.6% |
| `version_comparison_partial` | 4 | 3.3% | 9.3% |
| `definitional_multi_gold_partial` | 2 | 1.7% | 4.7% |
| `rule_false_abstention` | 1 | 0.8% | 2.3% |
| `false_answer_on_unanswerable` | 1 | 0.8% | 2.3% |
| **Total Failed** | **43** | **35.8%** | **100.0%** |

---

## 6. When Not to Use `regrag` & Evaluation Blind Spots

### When Not to Use `regrag`

- **Official legal, stewards', or FIA compliance rulings:** `regrag` is an engineering retrieval/citation prototype with a `35.8%` partial/miss rate on held-out `test` queries (`30.2%` of failures are partial multi-clause cross-references). Never rely on it as an authoritative regulatory or legal advisor.
- **2026+ or non-indexed FIA documents:** 2023/2026 regulations, FIA Financial Regulations, International Sporting Code appendices, and race-director event notes are out of corpus.
- **Sub-100ms high-throughput production SLAs on CPU:** The gated `extractive` path averages `~692 ms/query` on CPU due to CrossEncoder reranking; dropping the reranker (as proven in PR #1) breaks abstention recall and citation precision.
- **Visual/diagram-only technical specifications:** Embedded raster diagrams in FIA PDFs are tagged (`has_diagram`) rather than OCR'd or interpreted visually.
- **Multi-hop legal reasoning requiring 3+ cross-referenced clauses:** Citation selection currently caps at 2 citations per answer and does not perform cross-reference graph expansion.

### Evaluation Blind Spots (Summary)

Full details appear in [docs/p3-eval-report.md](docs/p3-eval-report.md#6-blind-spots-and-limits-of-this-evaluation) and [docs/failures.md](docs/failures.md#4-honest-evaluation-blind-spots--limitations):
1. **Single-author benchmark (no IAA / Cohen's kappa):** Gold clause sets and numeric tolerances were not independently double-annotated.
2. **Procedural, not blind, held-out split:** `test` (`n = 120`) was visible to system authors during P3 guard/verifier refinement; treat gate results as a regression discipline rather than a blind audit.
3. **Thin gate margins and small per-category `n`:** Abstention precision (`0.760` vs `0.750` floor) is one false abstention away from failing (`19/26 = 0.731`); no confidence intervals are reported.
4. **Numeric metric asymmetry:** Retrieval-only configs are scored on full top-2 chunk text while `extractive` is scored only on its concise verbatim snippet.
5. **Narrow `version_confusion_rate` denominator:** Measured on `90` explicit-year answerable `test` items; 10 two-year comparison items (`year = null`) are excluded by design.
6. **Regex-heavy abstention coverage:** `13/20` held-out unanswerables are caught by deterministic year/series guards rather than semantic scoring, and substring trivia rules caused `1` false abstention (`Q034`).
7. **Deterministic extractive-only gating:** `local` and `hosted` generative modes are verified for fail-closed citation integrity (`verify_answer_citations()`), not scored for prose fluency or LLM-as-judge faithfulness.
8. **Single-run CPU latency:** Latency figures reflect one live CPU run (`127.42 s` across `150 × 6`) with no hardware specification or tail percentiles.
