# Phase P3 — Evaluation Report (ablation, pre-registered gate, negative controls)

Scope: `regrag` retrieval + extractive answering over the FIA Formula 1 2024/2025 Technical and Sporting Regulations (corpus of 4 PDFs; 2023 and 2026 are deliberately out-of-corpus for abstention tests). Governing decisions: **ADR-011** (split, pre-registered gate, dual-mode CI, negative controls) and **ADR-012** (answer modes, deterministic citation verification) in [decisions.md](decisions.md).

Every number below was produced by running the commands listed in each section on the files whose digests are in §1, or by computing directly from `pinned_predictions.jsonl` through `regrag.eval.metrics`. Nothing was copied from earlier agent summaries.

## 1. Provenance and SHA-256 digests

| Artifact | SHA-256 (full) | Bytes | CR bytes |
| --- | --- | ---: | ---: |
| `src/regrag/eval/questions.jsonl` | `50df94c5c0791254eedca87ea8c05ea79f7cf169bc6e17c14cb26202e12912aa` | 86384 | 0 |
| `src/regrag/eval/pinned_predictions.jsonl` | `c641c62efae8e03a3229ef93b4e38d87963f16209fe2c24db156a306f677f543` | 1506772 | 0 |
| `src/regrag/eval/pinned_results.json` | `48879cd771ed0802dc755d93f8d4e9a966d4f29f6f1ed3c11600feb0de261fa4` | 5410 | 0 |
| `corpus/manifest.json` | `f6115d710074b369466865b04ca7bde5c115be9d36fd9b9fafb5fe6ce4c114cb` | 2313 | 0 |
| `data/index/index_meta.json` | `54e142fec5e13994c09478564da809482b73a1a2c9729ac805177943ed66c301` | 891 | 0 |

Integrity facts observed on disk:

- `pinned_predictions.jsonl`: **900 lines** = 150 questions × 6 configs (`bm25_fixed`, `bm25_clause`, `dense_clause`, `hybrid_rrf`, `hybrid_rerank`, `extractive`); **0** records with a non-null `answer_text`, so no raw PDF prose is redistributed.
- `pinned_results.json` records `mode: live`, `split: all`, `questions_count: 150`, and embeds `questions_sha256` / `predictions_sha256` equal to the two digests above.
- **Live CPU evaluation duration recorded in `pinned_results.json`: `duration_s = 127.42324430000735` (127.42 s).** The coordinator brief quoted `129.16 s`; that figure does not appear in `pinned_results.json`, `decisions.md` or `README.md`, so the on-disk value is reported here. Hardware was not recorded in the artifacts.
- Split (ADR-011): `dev` 30 / `test` 120, stratified:

| Split | numeric | definitional | procedural_cross_ref | unanswerable | version_sensitive | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev` | 8 | 8 | 6 | 5 | 3 | 30 |
| `test` | 32 | 32 | 24 | 20 | 12 | 120 |

  Counts were re-derived from `questions.jsonl` and match ADR-011. All 150 `question` strings are unique.
- `pinned` mode re-verifies the two SHA-256 digests and recomputes every metric and the gate verdict through `metrics.py` on each invocation; it does not read cached scores.

## 2. Ablation tables

Commands (all run from `D:\Python\regrag`, all exit `0`):

```
.venv\Scripts\regrag.exe eval --mode pinned --split test
.venv\Scripts\regrag.exe eval --mode pinned --split dev
.venv\Scripts\regrag.exe eval --mode pinned --split all
```

Columns: `recall@5`, `nDCG@10`, citation precision / recall, `numeric acc` (= `numeric_exact_match`), abstention precision / recall, `ver conf` (= `version_confusion_rate`), mean latency ms/query, cost per 1k queries.

### 2.1 Held-out `test` (n = 120)

| Config | recall@5 | nDCG@10 | citation P/R | numeric acc | abstain P/R | ver conf | ms/q | $/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_fixed` | 0.624 | 0.569 | 0.280 / 0.432 | 0.559 | 0.929 / 0.650 | 0.000 | 10.3 | $0.00 |
| `bm25_clause` | 0.752 | 0.669 | 0.375 / 0.589 | 0.735 | 0.929 / 0.650 | 0.000 | 24.0 | $0.00 |
| `dense_clause` | 0.791 | 0.740 | 0.450 / 0.693 | 0.794 | 0.929 / 0.650 | 0.000 | 21.3 | $0.00 |
| `hybrid_rrf` | 0.791 | 0.741 | 0.465 / 0.721 | 0.824 | 0.929 / 0.650 | 0.000 | 47.9 | $0.00 |
| `hybrid_rerank` | 0.804 | 0.748 | 0.455 / 0.726 | 0.765 | 0.760 / 0.950 | 0.000 | 692.1 | $0.00 |
| `extractive` | 0.804 | 0.748 | 0.565 / 0.726 | 0.647 | 0.760 / 0.950 | 0.000 | 692.4 | $0.00 |

### 2.2 Tuning `dev` (n = 30)

| Config | recall@5 | nDCG@10 | citation P/R | numeric acc | abstain P/R | ver conf | ms/q | $/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_fixed` | 0.627 | 0.557 | 0.300 / 0.427 | 0.444 | 1.000 / 0.800 | 0.000 | 8.7 | $0.00 |
| `bm25_clause` | 0.727 | 0.668 | 0.380 / 0.547 | 0.667 | 1.000 / 0.800 | 0.000 | 22.2 | $0.00 |
| `dense_clause` | 0.833 | 0.738 | 0.420 / 0.693 | 0.778 | 1.000 / 0.800 | 0.000 | 264.9 | $0.00 |
| `hybrid_rrf` | 0.833 | 0.785 | 0.500 / 0.793 | 0.889 | 1.000 / 0.800 | 0.000 | 43.4 | $0.00 |
| `hybrid_rerank` | 0.793 | 0.761 | 0.460 / 0.753 | 0.889 | 0.800 / 0.800 | 0.000 | 697.7 | $0.00 |
| `extractive` | 0.793 | 0.761 | 0.540 / 0.733 | 0.889 | 0.833 / 1.000 | 0.000 | 698.0 | $0.00 |

The `dense_clause` 264.9 ms/q on `dev` versus 21.3 ms/q on `test` is a single-run, cold-start-dominated outlier (model load order inside one live run); latency columns are single-run CPU observations, not benchmarks.

### 2.3 Combined `all` (n = 150)

| Config | recall@5 | nDCG@10 | citation P/R | numeric acc | abstain P/R | ver conf | ms/q | $/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_fixed` | 0.625 | 0.567 | 0.284 / 0.431 | 0.535 | 0.944 / 0.680 | 0.000 | 10.0 | $0.00 |
| `bm25_clause` | 0.747 | 0.668 | 0.376 / 0.581 | 0.721 | 0.944 / 0.680 | 0.000 | 23.7 | $0.00 |
| `dense_clause` | 0.799 | 0.740 | 0.444 / 0.693 | 0.791 | 0.944 / 0.680 | 0.000 | 70.0 | $0.00 |
| `hybrid_rrf` | 0.799 | 0.750 | 0.472 / 0.735 | 0.837 | 0.944 / 0.680 | 0.000 | 47.0 | $0.00 |
| `hybrid_rerank` | 0.802 | 0.751 | 0.456 / 0.731 | 0.791 | 0.767 / 0.920 | 0.000 | 693.3 | $0.00 |
| `extractive` | 0.802 | 0.751 | 0.560 / 0.727 | 0.698 | 0.774 / 0.960 | 0.000 | 693.5 | $0.00 |

`dev` is not an independent confirmation: ADR-011 states `dev` was used for tuning and calibration. The `all` row mixes tuned and held-out items and is shown only because the CLI exposes it.

## 3. Pre-registered external gate (ADR-011)

Candidate `extractive` vs baseline `bm25_fixed`, held-out `test` (n = 120). Output of `eval --mode pinned --split test`:

**`GATE VERDICT: PASS`** — 6/6 checks passed.

| # | Check | Status | Actual | Threshold | Detail |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | `ndcg_gain_vs_baseline` | PASS | 0.1791 | >= 0.0800 | 0.7482 - 0.5691 = +0.1791 (>= 0.08) |
| 2 | `citation_recall_gain_vs_baseline` | PASS | 0.2933 | >= 0.0800 | 0.7258 - 0.4325 = +0.2933 (>= 0.08) |
| 3 | `version_confusion_rate` | PASS | 0.0000 | <= 0.0000 | 0.0000 (<= 0.00) |
| 4 | `abstention_quality` | PASS | 0.9500 | P >= 0.75, R >= 0.80 | P=0.7600 (>=0.75), R=0.9500 (>=0.80) |
| 5 | `citation_precision` | PASS | 0.5650 | >= 0.5000 | 0.5650 (>= 0.50) |
| 6 | `numeric_exact_match` | PASS | 0.6471 | >= 0.5000 | 0.6471 (>= 0.50) |

Margins are thin on three checks: abstention precision `0.76` vs `0.75` (19 true abstentions, 6 false; a single extra false abstention gives 19/26 = 0.731 and fails), citation precision `0.565` vs `0.50`, and numeric accuracy `0.647` vs `0.50` (22/34). The same gate also passes on `dev` (`numeric_exact_match 0.8889`, abstention `P=0.8333 R=1.0000`) and on `all` (6/6, abstention `P=0.7742 R=0.9600`). `hybrid_rrf` would **not** pass check 4 on `test` (abstention recall 0.650), which is why the reranker-gated `extractive` path is the candidate.

## 4. Negative controls (`gate-negative`)

Command: `.venv\Scripts\regrag.exe gate-negative --mode pinned --split test` (exit `0`). Verbatim output:

```
NEGATIVE-CONTROL GATE: PASS (split=test)
- bm25_fixed_as_candidate: PASS (mutation_precondition=True, gate_verdict=FAIL; precondition=True, gate_passed=False)
- version_blind_sabotage: PASS (mutation_precondition=True, gate_verdict=FAIL; version_confusion_rate=0.0222, precondition=True, gate_passed=False)
```

Meaning: promoting the baseline to candidate fails the gate (no gain over itself), and rewriting `extractive` predictions to cite the wrong year yields `version_confusion_rate = 0.0222` which trips check 3 (`<= 0.0`). The gate therefore rejects both a regressed system and broken version isolation rather than passing vacuously. Note `0.0222` corresponds to 2 of the 90 answerable `test` questions that carry an explicit `year` (the sabotage is a minimal mutation, not a worst case); the sabotage control proves check 3 is live, not that version isolation is broadly stress-tested (see §6).

## 5. Held-out `test` category breakdown

Computed with `score_question_retrieval`, `score_question_citations`, `score_question_numeric` and `_has_version_confusion` from `metrics.py` over the 120 `test` records of `pinned_predictions.jsonl` (macro over answerable questions in that category). The six-config aggregates reproduce §2.1.

| Category (n answerable) | Metric | `bm25_fixed` | `bm25_clause` | `dense_clause` | `hybrid_rrf` | `hybrid_rerank` | `extractive` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| numeric (32) | recall@5 | 0.719 | 0.844 | 0.875 | 0.906 | 0.875 | 0.875 |
| numeric (32) | citation R | 0.594 | 0.719 | 0.781 | 0.844 | 0.781 | 0.812 |
| numeric (32) | numeric hits | 18/32 | 23/32 | 25/32 | 26/32 | 24/32 | 21/32 |
| definitional (32) | recall@5 | 0.672 | 0.766 | 0.797 | 0.797 | 0.922 | 0.922 |
| definitional (32) | citation R | 0.359 | 0.562 | 0.688 | 0.734 | 0.875 | 0.875 |
| procedural_cross_ref (24) | recall@5 | 0.552 | 0.608 | 0.635 | 0.615 | 0.587 | 0.587 |
| procedural_cross_ref (24) | citation R | 0.378 | 0.420 | 0.517 | 0.531 | 0.510 | 0.490 |
| version_sensitive (12) | recall@5 | 0.389 | 0.757 | 0.861 | 0.819 | 0.736 | 0.736 |
| version_sensitive (12) | citation R | 0.306 | 0.653 | 0.819 | 0.736 | 0.611 | 0.569 |
| version_sensitive (12) | numeric hits | 1/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 |
| unanswerable (20) | correctly abstained | 13/20 | 13/20 | 13/20 | 13/20 | 19/20 | 19/20 |

Extractive citation precision by category: numeric 0.516, definitional 0.625, procedural_cross_ref 0.583, version_sensitive 0.500 (`hybrid_rrf`: 0.422 / 0.391 / 0.500 / 0.708). Version confusion is 0 in every config and category.

### 5.1 Why `bm25_fixed` lags

- Fixed windows carry no clause identity (`retrieved_clause_ids` is empty for all 150 `bm25_fixed` records) and are large: the mean number of numeric tokens extracted from the top-2 hits is 40.0 for `bm25_fixed` vs 5.5–7.2 for clause-aware configs. A window straddles neighbouring clauses, so the same hit text serves several unrelated questions and dilutes ranking and citation precision.
- Zero-recall@5 answerable questions: `bm25_fixed` 31/100, `bm25_clause` 18/100, `hybrid_rrf` 13/100. Of the 20 questions missed by fixed but not by clause chunking, 6 are `definitional`, 6 `version_sensitive`, 5 `numeric`, 3 `procedural_cross_ref`. Version-sensitive is the worst case (recall@5 0.389 vs 0.757) because year-only differences in near-duplicate clauses are lost when windows span clause boundaries.
- Matching for fixed windows is deliberately generous (`fixed_hit_matches_gold`: same doc/year/section kind, overlapping page range, and the gold clause token appearing in the window text), so the gap is not an artifact of a strict matcher. The baseline also gets the same year/doc pre-filters and the same rule-based abstention as the other lexical/dense configs.

### 5.2 Why `extractive` numeric accuracy is 0.647 while `hybrid_rrf` is 0.824

34 `test` questions carry an expected number (32 `numeric` + 2 `version_sensitive`); `extractive` hits 22, `hybrid_rrf` 28, `hybrid_rerank` 26. Decomposition of the failures (observed):

| | hit | abstained | cited wrong clause | right clause, number not in answer |
| --- | ---: | ---: | ---: | ---: |
| `extractive` | 22 | 3 | 3 | 6 |
| `hybrid_rrf` | 28 | 1 | 4 | 1 |

Three distinct causes, in order of importance:

1. **Metric asymmetry (design-level, not a retrieval defect).** For retrieval-only configs, `extracted_numbers` is parsed from the full text of the top-2 retrieved chunks (`run.py::_prediction_from_retrieval`); for `extractive` it is parsed only from the generated verbatim snippet (`extract_numeric_candidates(ans_res.answer)`, mean 3.0 numbers vs 6.0 for `hybrid_rrf`). The retrieval-only score therefore means "a cited gold clause's text contains a number within tolerance", an upper bound on answer quality, while `extractive` is graded on what it actually surfaced. Examples where `hybrid_rerank` hits with the same hits but `extractive` misses because the snippet dropped or replaced the number: `Q042` (expected 200 Nm; snippet kept `125000 rpm`), `Q051` (expected 15 kJ; snippet yielded `15 kN`), `Q053` (expected 18 points; snippet kept `6.4`/`6.9`), `Q054`, `Q142`. This is the dominant gap (right clause cited, 6 misses). The numeric gate (>= 0.50) is therefore a stricter test for `extractive` than for the baseline; the baseline's 0.559 is flattered by its 40-number windows.
2. **Reranker-calibrated abstention on answerable numeric questions.** `Q033` (oxidation stability, expected 360 min) and `Q040` (V-angle 90°) abstain with `low_retrieval_score`; `hybrid_rrf` answered both correctly (right clause `16.3` / `5.2.7`). The reranker's score threshold is tuned for unanswerables and costs 2 numeric hits.
3. **Rule-based false positive.** `Q034` (2025 final boiling point of fuel) is abstained as `non_regulatory_query` by every config. The trigger phrase `boiling point of` was added as a trivia marker (board #126) and collides with a legitimate regulatory limit in clause `16.3`. All six configs lose this item; it is the single abstention error that counts against retrieval-only precision (0.929 = 13/14).
4. Wrong clause: `Q041` (expected 7 kg) is cited from `4.1`/`5.3.4` instead of `5.3.3`.

### 5.3 False-positive and missed abstentions on `test`

- `extractive` / `hybrid_rerank` abstention: 19 true positives, 6 false positives, 1 false negative (precision 0.76, recall 0.95).
- False positives (answerable but abstained): `Q033`, `Q040`, `Q101` (non-compliant aero sensors, clause `8.15.1`), `Q140` (ballast density change, `4.4(d)`), `Q146` (rookie FP1 appearances, `32.4(c)`) — all `low_retrieval_score` — plus `Q034` (`non_regulatory_query`). Two of the six are `version_sensitive` year-comparison questions, which is why `version_sensitive` citation recall drops from 0.736 (`hybrid_rrf`) to 0.569 (`extractive`).
- False negative: `Q134` (Concorde Agreement prize money) is answered with citations to `App.4(i)` of both 2024 and 2025 because the appendix contains prize-fund vocabulary; it is the only unanswerable item that passes the reranker threshold.
- `hybrid_rrf` and the other three non-reranked configs catch only 13/20 unanswerables: the 10 missing-year items (`Q119`–`Q128`, `unsupported_year`) and 3 named-series items (`Q132`, `Q133`, `Q138`, `unsupported_domain`) are caught by rule-based guards; the 7 semantic/absent-premise items (`Q129`–`Q131`, `Q134`–`Q137`) require a retrieval-score signal that only the reranker path has.

### 5.4 Multi-clause `procedural_cross_ref` misses

`procedural_cross_ref` is the weakest category for every config (recall@5 0.552–0.635, citation recall 0.378–0.531). 20 of 24 questions need more than one gold clause (16×2, 3×3, 1×4 gold clauses overall in the category). Fully covered (citation recall 1.0): only 4/20 multi-gold questions for both `hybrid_rrf` and `extractive`; mean multi-gold citation recall is 0.487 for both. Observed mechanisms:

- **Only the top-2 hits are cited** (extractive mean 1.65 citations per answerable question), so questions with 3–4 gold clauses are capped at 0.67/0.50 recall (`Q103`, `Q116`, `Q118`: 3 gold, `Q112`: 4 gold, extractive recall 0.25). The ceiling imposed by 2 citations over all 100 answerable `test` questions is 0.977 and over the category 0.938, so the cap explains a small part of the gap; most is real retrieval miss.
- **Sibling instead of referenced clause.** The second citation lands on a neighbouring sub-clause rather than the cross-referenced one: `Q104` (gold `14.6.2` + `5.3.2`; cited `14.6.2`, `14.6.9`), `Q111` (gold `30.5(g)` + `30.2(a)(ii)`; cited `30.5(g)`, `30.5(i)(iv)`), `Q117` (gold `58.11` + `57.3`; cited `58.11`, `58.4`), `Q098` (gold `12.3.1` + `15.6.2`; cited `12.3.1`, `12.2.5(f)`).
- **Wrong sub-clause of the right section** (zero recall): `Q113` (gold `40.9(a)`, `44.2`; cited `40.9(b)`, `40.9`), `Q114` (gold `42.1`, `42.3`; cited `42.3(a)`, `42.3(d)`).
- **Cross-document references** (Technical definition referenced from Sporting rules and vice versa) fail hardest: `Q100` (gold `2.9.1` + `3.5.9`; cited `3.15.8(b)`, `3.15.8(a)`, recall 0.0), `Q107` (gold `3.3` + `31.1`; only `31.1`), `Q108` (gold `25.1` + `24.1`; only `25.1`).
- Retrieval-only top-2 citation uses no cross-reference expansion, so `hybrid_rrf` and `extractive` tie at 0.487. Single-gold cross-ref questions (n = 4) score 0.750 (`hybrid_rrf`) vs 0.500 (`extractive`), a difference of one question and not meaningful.

Year-comparison `version_sensitive` items show a related mixed-year pattern: `Q143`, `Q148`, `Q150` correctly cite both 2024 and 2025 versions of the same clause (citation recall 1.0), while `Q139` mixes `4.6.1` (2024) with `4.6.2` (2025) and `Q144`/`Q145` miss most gold clauses.

## 6. Blind spots and limits of this evaluation

1. **Single-author benchmark with no inter-annotator agreement.** All 150 questions, gold clause IDs, expected numbers and tolerances come from a single authoring source (checkable against the PDFs, but not independently re-annotated) with no second annotator, no adjudication and no IAA statistic (e.g. Cohen's kappa). Gold sets can be incomplete (a second valid clause counted as a miss) or over-specific; citation precision/recall inherit that noise.
2. **"Held-out" is procedural, not blind.** `test` items were visible to the same authors who built the retriever, guards and answer engine; ADR-011 pre-registers the thresholds but nothing prevents unconscious tuning. The rule-based guards (`retrieve.py`, board #126) and answer-side grounding checks (`answer.py`, board #125/#130) were added after `dev` sanity evaluations during P3. I could not verify from the artifacts whether any `test` failure informed them, so the `test` results should be read as a development-grade check, not as an independent audit.
3. **Small `n`.** 120 test items split into 5 categories (12 `version_sensitive`, 20 `unanswerable`, 34 numeric). One question moves `numeric_exact_match` by 2.9 points and abstention precision by about 3 points. No confidence intervals or significance tests are computed; differences below roughly 5 points between adjacent configs (e.g. `dense_clause` vs `hybrid_rrf` on recall@5, both 0.791) are not distinguishable.
4. **Version-confusion is weakly measured.** `version_confusion_rate` is computed only over answerable questions with an explicit `year` (90 of 100 on `test`); 10 of the 12 `version_sensitive` items are year-unspecified two-year comparisons ("how did X change between 2024 and 2025") and are excluded from the denominator, as they legitimately cite both years. The reported 0.0000 therefore supports "an explicit-year query never retrieved or cited another year or an `amendment_preview` chunk", which SQL pre-filtering (ADR-009) enforces structurally, and not more. Only the 2023/2026 missing-year behaviour is exercised as abstention, and only through a rule-based year guard.
5. **Numeric metric is not comparable across configs** (§5.2): `extractive` is scored on its snippet, others on cited-chunk text; the credit rule also accepts a unitless or unit-less-extracted number when units are missing, which can reward coincidental matches in long windows (`bm25_fixed`).
6. **Abstention evaluation is partly lexical.** 13 of 20 `unanswerable` items are caught by regex/keyword guards (missing year, named series), and the `Q034` false positive shows the keyword approach can reject real regulation text. Novel out-of-domain phrasings are not covered by this set.
7. **No end-to-end generation quality.** Only the deterministic `extractive` mode is gated; `local`/`hosted` generative modes (ADR-012) and answer fluency or faithfulness beyond citation verification are not scored, and no LLM-as-judge is used (rejected in ADR-011). Citation precision rewards fewer, accurate citations and counts an abstention on an answerable item as zero, so comparisons of `extractive` precision (0.565) with retrieval-only configs (always 2 citations) are not like-for-like.
8. **Latency/cost are indicative.** Mean latency comes from one CPU live run (127.42 s total for 150 questions × 6 configs); `$0.00` reflects local models only. No hardware, warm-up control or repeat runs are recorded.
9. **Corpus scope.** 4 PDFs (2024/2025 Technical and Sporting); Financial Regulations, other seasons and non-FIA sources are out of corpus by design, so results do not generalise to them.

## 7. Reproduction

```
cd D:\Python\regrag
.venv\Scripts\regrag.exe eval --mode pinned --split test
.venv\Scripts\regrag.exe gate-negative --mode pinned --split test
.venv\Scripts\regrag.exe eval --mode live --split all --write-pinned   # regenerates pinned files (needs data/index/index.sqlite; ~127 s on CPU)
```

`pinned` mode requires `questions.jsonl` and `pinned_predictions.jsonl` to match the digests recorded in `pinned_results.json` (§1); any tampering raises `EvalError`.
