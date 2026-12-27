# regrag

[![CI](https://github.com/Dash3210/regrag/actions/workflows/ci.yml/badge.svg)](https://github.com/Dash3210/regrag/actions/workflows/ci.yml)
| [Live Evaluation Report (GitHub Pages)](https://dash3210.github.io/regrag/)
| [Failing-Gate PR #1](https://github.com/Dash3210/regrag/pull/1) ([Red CI Run](https://github.com/Dash3210/regrag/actions/runs/47686078065))
| [MODEL_CARD.md](MODEL_CARD.md)
| [Failure Taxonomy](docs/failures.md)

Citation-grounded Retrieval-Augmented Generation (RAG) over official **FIA Formula 1 Technical & Sporting Regulations** (`6,704` clauses across `583` pages in 4 verified 2024 & 2025 PDFs pinned by SHA-256 in [corpus/manifest.json](corpus/manifest.json)).

AI assistants frequently invent fake rule citations and mix up 2024 vs. 2025 regulations. `regrag` searches official Formula 1 rulebooks, cites the exact rule clause, refuses to guess when evidence is missing, and runs locally on CPU for `$0`. Every result below is measured on `120` held-out test questions with automated CI regression gates.

## Example Output

```text
Q (2025 Technical, Q045): What is the minimum overall mass of a Formula 1 power unit under the 2025 Technical Regulations?
A: 151 kg — cited: fia_2025_technical::normative::5.5.1 (Article 5.5.1, 2025 Technical Regulations)

Q (Out-of-scope, Q119): What is the maximum MGU-K electrical power output specified in the 2026 Formula 1 Technical Regulations?
A: Abstained (unsupported_year). No verified regulatory support found. (0 citations)
```

## Evaluation Results (Held-Out `test`, n = 120)

**How to read the numbers:**
- `recall@5`: Did the right rule clause land in the top 5 search results?
- `nDCG@10`: Ranking quality from `0` to `1` (higher means the right clause ranks nearer #1).
- `citation P/R`: Precision = cited clauses are actually right; Recall = none of the required clauses were missed.
- `abstain P/R`: Refusing to guess on unanswerable questions (Recall) without refusing answerable ones (Precision).

**Six tested configurations (simple baseline -> shipped `$0` system):**
- `bm25_fixed`: Keyword search (BM25) over fixed 300-word sliding windows.
- `bm25_clause`: Keyword search (BM25) over parsed regulatory clauses.
- `dense_clause`: Semantic vector search (`intfloat/e5-small-v2`) over clauses.
- `hybrid_rrf`: Reciprocal Rank Fusion combining keyword (`bm25_clause`) and semantic (`dense_clause`) search.
- `hybrid_rerank`: `hybrid_rrf` top-20 reranked with a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and calibrated abstention.
- `extractive`: Shipped `$0` system — `hybrid_rerank` plus sentence-level verbatim extraction and fail-closed citation verification.

| Config | recall@5 | nDCG@10 | citation P/R | numeric acc | abstain P/R | ver conf | ms/q | $/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_fixed` | 0.624 | 0.569 | 0.280 / 0.432 | 0.559 | 0.929 / 0.650 | 0.000 | 10.3 | $0.00 |
| `bm25_clause` | 0.752 | 0.669 | 0.375 / 0.589 | 0.735 | 0.929 / 0.650 | 0.000 | 24.0 | $0.00 |
| `dense_clause` | 0.791 | 0.740 | 0.450 / 0.693 | 0.794 | 0.929 / 0.650 | 0.000 | 21.3 | $0.00 |
| `hybrid_rrf` | 0.791 | 0.741 | 0.465 / 0.721 | 0.824 | 0.929 / 0.650 | 0.000 | 47.9 | $0.00 |
| `hybrid_rerank` | 0.804 | 0.748 | 0.455 / 0.726 | 0.765 | 0.760 / 0.950 | 0.000 | 692.1 | $0.00 |
| `extractive` | 0.804 | 0.748 | 0.565 / 0.726 | 0.647 | 0.760 / 0.950 | 0.000 | 692.4 | $0.00 |

- **Why `numeric acc` dropped (`0.824` -> `0.647`) and latency jumped (`47.9` -> `692.4 ms/q`):** Adding CPU cross-encoder reranking and strict sentence-level extraction traded speed and some numeric snippet extraction (short verbatim snippets can omit a value located in another sentence of the same cited clause) to push abstention recall from `0.650` to `0.950` (`19/20` unanswerable questions refused) and citation precision from `0.465` to `0.565`.
- **Why `ver conf` (Version Confusion) is `0.000` on every row:** This metric measures explicit-year answerable queries (`0 / 90` on held-out `test`) guarded by a hard SQL year pre-filter. Implicit or ambiguous-year queries are outside that denominator.
- **Pre-registered Gate (`ADR-011`, `extractive` vs `bm25_fixed`):** `GATE VERDICT: PASS (6/6)` — `nDCG@10` `+0.1791` (`>= 0.08`), `citation_recall` `+0.2933` (`>= 0.08`), `version_confusion_rate` `0.0000` (`<= 0.00`), `abstention_quality` `P=0.7600 / R=0.9500` (`P>=0.75, R>=0.80`), `citation_precision` `0.5650` (`>= 0.50`), `numeric_exact_match` `0.6471` (`>= 0.50`).
- **Live CI regression proof:** [PR #1 (`demo/p6-failing-eval-gate`)](https://github.com/Dash3210/regrag/pull/1) proves `make check` stays green while `make eval` fails on a degraded `bm25_clause` PR ([red CI run `47686078065`](https://github.com/Dash3210/regrag/actions/runs/47686078065)).

## Failure Taxonomy Summary (`test`, n = 120)

Mutually exclusive error partition of `extractive` on held-out `test` (`43 / 120` failed, `77 / 120` clean pass):

| Failure Bucket | Count | Share of Failures | Primary Cause |
| --- | ---: | ---: | --- |
| `cross_ref_multi_gold_partial` | 13 | 30.2% | Multi-clause cross-reference question cites a subset of gold clauses |
| `rerank_or_citation_selection_miss` | 6 | 14.0% | Gold clause is in top-5 retrieval but omitted from final cited span |
| `snippet_numeric_extraction_miss` | 6 | 14.0% | Gold clause cited, but extractive snippet misses or mismatches target number |
| `rerank_false_abstention` | 5 | 11.6% | Answerable query abstained via `low_retrieval_score` reranker threshold |
| `retrieval_miss_not_in_top5` | 5 | 11.6% | Gold clause absent from top-5 retrieved candidates |
| `version_comparison_partial` | 4 | 9.3% | Cross-year comparison cites only one season's gold clause |
| `definitional_multi_gold_partial` | 2 | 4.7% | Multi-gold definitional question cites partial gold set |
| `rule_false_abstention` | 1 | 2.3% | Answerable query abstained via `non_regulatory_query` rule |
| `false_answer_on_unanswerable` | 1 | 2.3% | Unanswerable item answered instead of abstaining |
| **Total Failed** | **43 / 120** | **100.0%** | **`77 / 120` (`64.2%`) clean pass** |

See [docs/failures.md](docs/failures.md) for 24 verbatim sampled failure traces and honest blind spots, and the [Live GitHub Pages Report](https://dash3210.github.io/regrag/) for interactive charts.

## Failing-Gate Pull Request (P6 Proof)

To prove the evaluation gate catches a real engineering regression on a live pull request rather than only in synthetic negative controls, [PR #1 (`demo/p6-failing-eval-gate`)](https://github.com/Dash3210/regrag/pull/1) remains intentionally open and unmerged as a permanent CI demonstration ([red GitHub Actions run `47686078065`](https://github.com/Dash3210/regrag/actions/runs/47686078065)):

- **Real latency-vs-quality regression:** Switched the `extractive` candidate in `src/regrag/eval/run.py` from `hybrid_rerank` to lexical-only `bm25_clause` (~22x faster: `692.4 ms/q` -> `31.4 ms/q`) and regenerated `pinned_predictions.jsonl` live against `data/index/index.sqlite` on the identical unmodified 150-question benchmark and `ADR-011` thresholds.
- **CI outcome on [run `47686078065`](https://github.com/Dash3210/regrag/actions/runs/47686078065):**
  - `make check` (`ruff`, `mypy`, `432 passed`, `93.44%` coverage, `10` eval-integrity checks): **green (`success`)**.
  - `make eval` (held-out `test`, `n=120`): **red (`failure`, `GATE VERDICT: FAIL`)** — caught `abstention_quality` (`R=0.6500 < 0.80`, down from `0.9500`) and `citation_precision` (`0.4750 < 0.50`, down from `0.5650`).
  - `docker` (`Container Build & Runtime Smoke`, `needs: gate`): **skipped**.

## Quickstart

**Prerequisites:** Python 3.10+ and GNU `make`. Run `make help` at any time to list all available targets.

Create the virtual environment and install `regrag` with dev dependencies:

```sh
make install
```

> **Note:** If Python 3.10+ is not the default `python`/`python3` on your `PATH`, override `PYTHON`:
>
> ```sh
> make install PYTHON=/path/to/python3.10
> ```
>
> To wipe and recreate `.venv` cleanly at any time, run `make clean` before `make install`.

Fetch the 4 official FIA regulation PDFs into gitignored `data/raw/` and parse them into deterministic JSONL artifacts under gitignored `data/processed/`:

```sh
make corpus
```

Or invoke the P1 CLI subcommands directly (both accept `--manifest`, `--raw-dir`, and repeatable `--doc-id` from `fia_2024_technical`, `fia_2025_technical`, `fia_2024_sporting`, `fia_2025_sporting`; `fetch` also supports `--force`, and `parse` accepts `--processed-dir`):

```sh
.venv/bin/regrag fetch            # Linux / macOS (idempotent SHA-256 verification)
.venv/bin/regrag parse            # Linux / macOS (writes clauses.jsonl, pages.jsonl, parse_summary.json)

.venv/Scripts/regrag.exe fetch    # Windows (Git Bash / MSYS2)
.venv\Scripts\regrag.exe fetch    # Windows (cmd.exe / PowerShell)
.venv\Scripts\regrag.exe parse    # Windows (cmd.exe / PowerShell)
```

> **Note:** Running `regrag parse --doc-id <id>` without a separate `--processed-dir` overwrites `data/processed/clauses.jsonl`, `pages.jsonl`, and `parse_summary.json` with only the selected document(s). Pass `--processed-dir <dir>` when inspecting a subset.

Build the local SQLite FTS5 lexical + dense embedding index (`index.sqlite` and `index_meta.json`) under gitignored `data/index/`:

```sh
make index
```

Or invoke `regrag index` directly (supports `--manifest`, `--processed-dir`, `--index-dir`, `--embedder`, `--batch-size`, `--fixed-chunk-words`, and `--fixed-overlap-words`; defaults to `intfloat/e5-small-v2`, `300`-word fixed chunks with `60`-word overlap):

```sh
.venv/bin/regrag index            # Linux / macOS (writes data/index/index.sqlite & index_meta.json)
.venv/Scripts/regrag.exe index    # Windows (Git Bash / MSYS2)
.venv\Scripts\regrag.exe index    # Windows (cmd.exe / PowerShell)
```

Run the deterministic 6-configuration evaluation benchmark and held-out ablation gate, plus the mandatory negative-control gate checks:

```sh
make eval
make gate-negative
```

Or invoke `regrag eval` and `regrag gate-negative` directly (`--mode auto|live|pinned`, `--split test|dev` — `eval` also accepts `--split all`, `--write-pinned`, and `--output <path>.md|.json`; both accept `--questions`, `--index-dir`, `--pinned-predictions`, and `--pinned-results`):

```sh
.venv/bin/regrag eval --mode auto --split test            # Linux / macOS
.venv/bin/regrag gate-negative --mode auto --split test   # Linux / macOS

.venv/Scripts/regrag.exe eval --mode auto --split test            # Windows (Git Bash / MSYS2)
.venv\Scripts\regrag.exe eval --mode auto --split test            # Windows (cmd.exe / PowerShell)
.venv\Scripts\regrag.exe gate-negative --mode auto --split test   # Windows (cmd.exe / PowerShell)
```

Run the full verification suite (`lint`, `typecheck`, `test`, `eval-integrity`):

```sh
make check
```

Check the installed CLI version:

```sh
.venv/bin/regrag version          # Linux / macOS
.venv/Scripts/regrag.exe version  # Windows (Git Bash / MSYS2)
.venv\Scripts\regrag.exe version  # Windows (cmd.exe / PowerShell)
```

Build the production container image with `make docker` (see [Containerisation & CI (`make docker`)](#containerisation--ci-make-docker) below).

## Indexing & Retrieval Configurations (P2)

`regrag index` persists both clause-aware chunks (`chunks_clause` + `chunks_clause_fts` + L2-normalized `<f4` `intfloat/e5-small-v2` embeddings) and the fixed-size sliding-window baseline (`chunks_fixed` + `chunks_fixed_fts`, built from `pages.jsonl`) inside a single atomic SQLite database (`data/index/index.sqlite`) with a SHA-256 provenance sidecar (`data/index/index_meta.json`).

`regrag.retrieve` exposes **5 retrieval configurations** for apples-to-apples ablation, enforcing strict SQL pre-filter version/section isolation (excluding `amendment_preview` by default) and calibrated out-of-corpus abstention:

| Config | Chunk Granularity | Scoring & Fusion |
|---|---|---|
| `bm25_fixed` | Fixed sliding-window chunks (`300` words, `60` overlap) | SQLite FTS5 BM25 |
| `bm25_clause` | Clause-aware chunks | SQLite FTS5 BM25 |
| `dense_clause` | Clause-aware chunks | Cosine similarity over `intfloat/e5-small-v2` embeddings |
| `hybrid_rrf` | Clause-aware chunks | Reciprocal Rank Fusion (`k=60`) over BM25 + dense |
| `hybrid_rerank` | Clause-aware chunks | `hybrid_rrf` top-20 reranked with `cross-encoder/ms-marco-MiniLM-L-6-v2` |

## Answer Modes & Offline Evaluation (P3)

`regrag.answer.AnswerEngine` supports **3 explicit answer modes** behind a typed `LLMClient` protocol, with every generated answer unconditionally guarded by deterministic fail-closed citation verification (`verify_answer_citations()`), abstaining with `unverified_citations` if any citation is missing, fabricated, or cross-year:

| Mode | Backend | Cost / Offline Support |
|---|---|---|
| `extractive` | Deterministic verbatim clause-span & table-row selector (default) | `$0.00`, fully offline |
| `local` | Local Ollama HTTP adapter (`http://127.0.0.1:11434`, e.g., `llama3.2:3b`) | `$0.00`, local network only |
| `hosted` | OpenAI-compatible HTTPS chat adapter (`REGRAG_API_KEY` or `OPENAI_API_KEY`) | Metered API, env-var credentials only |

Offline evaluation runs over the stratified 150-question benchmark (`src/regrag/eval/questions.jsonl`: `30 dev / 120 test` across `numeric`, `definitional`, `procedural_cross_ref`, `unanswerable`, and `version_sensitive` items) across 6 configurations (`bm25_fixed`, `bm25_clause`, `dense_clause`, `hybrid_rrf`, `hybrid_rerank`, `extractive`):

- **`--mode auto` (default):** runs `live` against local `data/index/index.sqlite` when present, or falls back to `pinned` clean-clone CI mode (verifying SHA-256 digests of `questions.jsonl` and copyright-clean `pinned_predictions.jsonl` while recomputing all metrics and gate checks live).
- **`make eval`:** prints the Markdown ablation table and pre-registered 6-check gate verdict (exits `0` on `PASS`, `1` on `FAIL`).
- **`make gate-negative`:** runs mandatory negative controls (`bm25_fixed_as_candidate` and `version_blind_sabotage`) verifying that degraded baselines and version-isolation failures are rejected by the gate.

## API Service (`make serve`)

Launch the local FastAPI citation-grounded QA service, zero-CDN static query UI, and Prometheus telemetry endpoint:

```sh
make serve
```

Or invoke `regrag serve` directly (supports `--host` default `127.0.0.1`, `--port` default `8000`, `--log-level` from `critical|error|warning|info|debug|trace` default `info`, `--require-index` to fail startup verification if local index artifacts are missing or invalid, `--index-dir`, `--manifest`, `--questions`, `--pinned-predictions`, and `--pinned-results`):

```sh
.venv/bin/regrag serve --host 127.0.0.1 --port 8000 --log-level info          # Linux / macOS
.venv/Scripts/regrag.exe serve --host 127.0.0.1 --port 8000 --log-level info  # Windows (Git Bash / MSYS2)
.venv\Scripts\regrag.exe serve --host 127.0.0.1 --port 8000 --log-level info  # Windows (cmd.exe / PowerShell)
```

### HTTP Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` | Zero-CDN self-contained HTML/CSS/JS query UI (CSP headers, `.textContent`-only rendering) |
| `GET /health` | Liveness and index provenance metadata (always `200`; reports `status: "ok"` or `"degraded"`) |
| `GET /ready` | Readiness probe (`200` when index, manifest/meta SHA-256 digests, and SQLite check pass; `503` otherwise) |
| `POST /query` | Citation-grounded QA over `question` with optional `year`, `doc_type`, `mode`, `config`, `top_k`, and `max_citations` |
| `GET /metrics` | Prometheus metrics from an isolated per-app `CollectorRegistry` with strictly bounded closed-enum labels |
| `GET /eval` | Live-verified pinned test evaluation report (`gate_verdict`, `metrics_by_config`, digests, and `failure_summary`) |
| `POST /reload` | Atomic hot-reload of index/manifest artifacts with integrity verification and `422` rollback on corrupt inputs |

### Reload Authentication (`REGRAG_RELOAD_TOKEN`)

`POST /reload` is protected by the `REGRAG_RELOAD_TOKEN` environment variable and fails closed with HTTP `503` whenever `REGRAG_RELOAD_TOKEN` is unset or blank. When configured, callers must supply the matching token via `Authorization: Bearer <token>` or `X-Reload-Token: <token>` (compared in constant time with `hmac.compare_digest`; missing, invalid, or conflicting headers return HTTP `401`). If candidate index or manifest artifacts fail integrity verification, `POST /reload` returns HTTP `422` and keeps the existing healthy runtime active.

## Containerisation & CI (`make docker`)

- **Hash-pinned CPU-only lockfile ([requirements.lock](requirements.lock)):** Pins Linux CPU-only wheels (`torch==2.14.1+cpu`, zero CUDA or Triton packages) with SHA-256 hashes for compact, reproducible container builds.
- **Hardened multi-stage image ([Dockerfile](Dockerfile)):** Digest-pinned to `python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d`, runs as non-root `UID 10001` with `HF_HOME=/app/data/cache/huggingface`, verifies dependencies and manifest integrity at build time via `verify_startup_environment()`, and never bakes HuggingFace weights or copyrighted FIA corpus indexes into image layers.
- **Free-tier Render blueprint ([render.yaml](render.yaml)):** Declares a free-plan Docker web service (`runtime: docker`, `plan: free`, `dockerfilePath: ./Dockerfile`, `healthCheckPath: /health`) for one-click degraded-mode deployment of `/`, `/health`, `/eval`, and `/metrics`.

Build the local production image (`DOCKER_IMAGE` defaults to `regrag:local`):

```sh
make docker
```

Run the container in degraded default mode (no mounted index; serves `/health`, `/eval`, `/metrics`, and `/`, while `/ready` returns `503`):

```sh
docker run --rm -p 8000:8000 regrag:local
```

Or mount local `./data/index` and the HuggingFace cache read-only alongside `REGRAG_RELOAD_TOKEN` and `HF_HUB_OFFLINE=1` (preventing `huggingface_hub` from attempting lockfile writes onto a read-only cache mount) for full citation-grounded serving:

```sh
docker run --rm -p 8000:8000 \
  -e HF_HUB_OFFLINE=1 \
  -e REGRAG_RELOAD_TOKEN="replace-with-strong-token" \
  -v "$(pwd)/data/index:/app/data/index:ro" \
  -v "$(pwd)/data/cache/huggingface:/app/data/cache/huggingface:ro" \
  regrag:local
```

To fail fast at container boot if the mounted index is missing or invalid, override the default command with `--require-index`:

```sh
docker run --rm -p 8000:8000 \
  -e HF_HUB_OFFLINE=1 \
  -e REGRAG_RELOAD_TOKEN="replace-with-strong-token" \
  -v "$(pwd)/data/index:/app/data/index:ro" \
  -v "$(pwd)/data/cache/huggingface:/app/data/cache/huggingface:ro" \
  regrag:local \
  regrag serve --host 0.0.0.0 --port 8000 --require-index
```

- **Sequential CI gate ([.github/workflows/ci.yml](.github/workflows/ci.yml)):** Runs two sequential jobs (`gate` -> `docker` with `needs: gate`) under least-privilege `permissions: contents: read`, `concurrency` cancellation, and `persist-credentials: false`. `gate` pre-installs CPU-only `torch` before `make install` and executes `make check`, `make eval`, `make gate-negative`, and `git diff --exit-code`; `docker` builds the image via `make docker` and verifies non-root `UID 10001`, image size ceiling, tampered-manifest startup refusal, and live container API smoke checks.

## Corpus Licensing & Provenance

The corpus comprises 4 official **FIA Formula 1 Technical & Sporting Regulations** PDFs (`fia_2024_technical`, `fia_2025_technical`, `fia_2024_sporting`, `fia_2025_sporting`; `6,704` clauses across `583` pages), pinned by exact HTTPS URL, byte size, page count, and SHA-256 digest in [corpus/manifest.json](corpus/manifest.json). `regrag fetch` verifies `%PDF-` headers, rejects HTTPS-to-HTTP redirect downgrades, and validates SHA-256 digests atomically before placing PDFs under gitignored `data/raw/`; `regrag parse` validates manifest provenance and writes deterministic JSONL outputs (`clauses.jsonl`, `pages.jsonl`, `parse_summary.json`) under gitignored `data/processed/`. Source regulation PDFs remain the property of the Fédération Internationale de l'Automobile (FIA) and are **never committed** to this repository.

## Documentation

- Model Card (capabilities, provenance, held-out metrics, blind spots): [MODEL_CARD.md](MODEL_CARD.md)
- Failure Taxonomy & 24 Verbatim Sampled Failures: [docs/failures.md](docs/failures.md)
- Live Static Evaluation Report (GitHub Pages): [https://dash3210.github.io/regrag/](https://dash3210.github.io/regrag/)
- Architecture Decision Records (`ADR-001`–`ADR-018`): [docs/decisions.md](docs/decisions.md)
- Phase P0 30-Clause PDF Corpus Spike: [docs/p0-corpus-spike.md](docs/p0-corpus-spike.md)
- Phase P1 Parse Accuracy & 30-Clause Comparison Report: [docs/p1-parse-accuracy.md](docs/p1-parse-accuracy.md)
- Phase P2 Hybrid Index & Retrieval Verification Report: [docs/p2-index-retrieval.md](docs/p2-index-retrieval.md)
- Phase P3 Evaluation & Ablation Gate Report: [docs/p3-eval-report.md](docs/p3-eval-report.md)
- Corpus Manifest (4 FIA PDFs with SHA-256 Provenance): [corpus/manifest.json](corpus/manifest.json)
- Free-Tier Render Docker Blueprint: [render.yaml](render.yaml)

## Phase Status

| Phase | Scope | Status |
|---|---|---|
| P0 | Setup & 30-Clause Corpus Spike | Complete |
| P1 | Corpus Fetch & Clause-Aware Parser | Complete |
| P2 | Hybrid Index, Retrieval & Version-Isolation Guards | Complete |
| P3 | Three Answer Modes, 150-Question Eval Harness & Ablation Gate | Complete |
| P4 | FastAPI Service, Static Query UI & Observability | Complete |
| P5 | Containerisation & CI Gate | Complete |
| P6 | The Failing-Gate Pull Request | Complete |
| P7 | Failure Taxonomy, Static Pages Report & Ship | Complete |
