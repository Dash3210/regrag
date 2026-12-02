# regrag

Citation-grounded retrieval and evaluation over multi-year **FIA Formula 1 Technical & Sporting Regulations** (4 verified 2024 & 2025 PDFs pinned by SHA-256 in [corpus/manifest.json](corpus/manifest.json)).

`regrag` is built with an explicit, inspectable Python stack — **no LangChain, no LlamaIndex, and no paid vector database SaaS** — starting from a deterministic, extractive-first `$0` baseline with version-aware citation verification and offline evaluation gates.

## Phase Status

| Phase | Scope | Status |
|---|---|---|
| P0 | Setup & 30-Clause Corpus Spike | Complete |
| P1 | Corpus Fetch & Clause-Aware Parser | Complete |
| P2 | Hybrid Index, Retrieval & Version-Isolation Guards | Complete |
| P3 | Three Answer Modes, 150-Question Eval Harness & Ablation Gate | Complete |
| P4 | FastAPI Service, Static Query UI & Observability | Complete |
| P5 | Containerisation & CI Gate | Planned |
| P6 | The Failing-Gate Pull Request | Planned |
| P7 | Failure Taxonomy, Static Pages Report & Ship | Planned |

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

Unimplemented phase targets (`make docker` in `P5`) intentionally fail loudly with the phase in which they arrive.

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

Or invoke `regrag serve` directly (supports `--host` default `127.0.0.1`, `--port` default `8000`, `--log-level` from `critical|error|warning|info|debug|trace` default `info`, `--index-dir`, `--manifest`, `--questions`, `--pinned-predictions`, and `--pinned-results`):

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

## Corpus Licensing & Provenance

The corpus comprises 4 official **FIA Formula 1 Technical & Sporting Regulations** PDFs (`fia_2024_technical`, `fia_2025_technical`, `fia_2024_sporting`, `fia_2025_sporting`; 583 pages total), pinned by exact HTTPS URL, byte size, page count, and SHA-256 digest in [corpus/manifest.json](corpus/manifest.json). `regrag fetch` verifies `%PDF-` headers, rejects HTTPS-to-HTTP redirect downgrades, and validates SHA-256 digests atomically before placing PDFs under gitignored `data/raw/`; `regrag parse` validates manifest provenance and writes deterministic JSONL outputs (`clauses.jsonl`, `pages.jsonl`, `parse_summary.json`) under gitignored `data/processed/`. Source regulation PDFs remain the property of the Fédération Internationale de l'Automobile (FIA) and are **never committed** to this repository.

## Documentation & Decisions

- Architecture Decision Records (`ADR-001`–`ADR-014`, including P2 `ADR-008`–`ADR-010`, P3 `ADR-011`–`ADR-012`, and P4 `ADR-013`–`ADR-014`): [docs/decisions.md](docs/decisions.md)
- Phase P0 30-Clause PDF Corpus Spike: [docs/p0-corpus-spike.md](docs/p0-corpus-spike.md)
- Phase P1 Parse Accuracy & 30-Clause Comparison Report: [docs/p1-parse-accuracy.md](docs/p1-parse-accuracy.md)
- Phase P2 Hybrid Index & Retrieval Verification Report: [docs/p2-index-retrieval.md](docs/p2-index-retrieval.md)
- Phase P3 Evaluation & Ablation Gate Report: [docs/p3-eval-report.md](docs/p3-eval-report.md)
- Corpus Manifest (4 FIA PDFs with SHA-256 Provenance): [corpus/manifest.json](corpus/manifest.json)
