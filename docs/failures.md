# Failure Taxonomy & Error Analysis (Held-Out `test`, n = 120)

This document classifies every failure of the gated `extractive` candidate on the held-out `test` split (`n = 120`) of the `regrag` FIA Formula 1 2024/2025 regulatory benchmark, compares failure modes across retrieval configurations, presents 24 verbatim sampled failures covering all nine failure buckets, and documents the blind spots of this evaluation.

> **Copyright & Provenance Notice:** All question strings, clause IDs, retrieved/cited IDs, abstention reasons, and extracted numeric tuples below are read directly from `src/regrag/eval/questions.jsonl` and `src/regrag/eval/pinned_predictions.jsonl`. No raw copyrighted FIA regulation PDF prose is reproduced.

## Provenance

| Artifact | SHA-256 | Scope |
| --- | --- | --- |
| `src/regrag/eval/questions.jsonl` | `50df94c5c0791254eedca87ea8c05ea79f7cf169bc6e17c14cb26202e12912aa` | 150 questions (`30 dev` / `120 test`) |
| `src/regrag/eval/pinned_predictions.jsonl` | `c641c62efae8e03a3229ef93b4e38d87963f16209fe2c24db156a306f677f543` | 900 predictions (150 × 6 configs; 0 non-null `answer_text`) |
| `src/regrag/eval/pinned_results.json` | `48879cd771ed0802dc755d93f8d4e9a966d4f29f6f1ed3c11600feb0de261fa4` | Live CPU run metadata (`duration_s = 127.42 s`) |

**Definition of a failure on held-out `test` (`n = 120`):** An item is counted as failed if (a) it is unanswerable (`answerable = false`) and the system failed to abstain, or (b) it is answerable (`answerable = true`) and the system abstained, achieved `citation_recall < 1.0`, missed `numeric_exact_match` when `expected_number` is set, or triggered `version_confusion`. Under this strict definition, `extractive` records **77 / 120 clean passes (`64.2%`)** and **43 / 120 failures (`35.8%`)**, with **0** version-confusion errors.

---

## 1. Failure Taxonomy Summary Table (`extractive`, held-out `test`, n = 120)

Every one of the 43 failed held-out `test` items is assigned to exactly one mutually exclusive bucket:

| # | Failure Bucket | Count | % of 120 | % of 43 Failures | Exact `Q###` IDs | Primary Mechanism |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 1 | `cross_ref_multi_gold_partial` | 13 | 10.8% | 30.2% | `Q097`, `Q098`, `Q103`, `Q104`, `Q107`, `Q108`, `Q109`, `Q110`, `Q111`, `Q112`, `Q116`, `Q117`, `Q118` | Partial coverage on multi-clause procedural/cross-ref items; top-2 citation cap and lack of cross-reference expansion cause sibling clauses to crowd out referenced articles. |
| 2 | `rerank_or_citation_selection_miss` | 6 | 5.0% | 14.0% | `Q041`, `Q060`, `Q067`, `Q100`, `Q114`, `Q144` | Gold clause(s) appear in retrieved candidates (e.g. rank 3–5), but the CrossEncoder reranker or top-2 citation selector promotes adjacent sub-clauses instead (`citation_recall = 0.0`). |
| 3 | `snippet_numeric_extraction_miss` | 6 | 5.0% | 14.0% | `Q042`, `Q049`, `Q051`, `Q053`, `Q054`, `Q142` | Gold clause is cited (`citation_recall = 1.0`), but the extractive snippet truncates or selects a different numeric value/unit within the clause (or misses a written-out numeral). |
| 4 | `rerank_false_abstention` | 5 | 4.2% | 11.6% | `Q033`, `Q040`, `Q101`, `Q140`, `Q146` | Answerable query falls below the calibrated CrossEncoder score threshold and abstains with `low_retrieval_score`. |
| 5 | `retrieval_miss_not_in_top5` | 5 | 4.2% | 11.6% | `Q055`, `Q091`, `Q092`, `Q113`, `Q115` | Gold sub-clause is absent from `retrieved_clause_ids[:5]` altogether; retriever surfaces sibling paragraphs in the same article (`recall@5 = 0.0`). |
| 6 | `version_comparison_partial` | 4 | 3.3% | 9.3% | `Q139`, `Q141`, `Q145`, `Q147` | Two-year comparison (`2024` vs `2025`, `year = null`) retrieves or cites only one year or pairs mismatched neighbouring clauses across years. |
| 7 | `definitional_multi_gold_partial` | 2 | 1.7% | 4.7% | `Q078`, `Q082` | Two-part definitional question cites one gold clause cleanly while the second slot lands on a neighbouring or appendix clause. |
| 8 | `rule_false_abstention` | 1 | 0.8% | 2.3% | `Q034` | Lexical trivia guard in `src/regrag/retrieve.py` (`boiling point of`) falsely rejects a genuine 2025 fuel-specification query as `non_regulatory_query`. |
| 9 | `false_answer_on_unanswerable` | 1 | 0.8% | 2.3% | `Q134` | Out-of-corpus Concorde Agreement prize-money question clears the reranker threshold due to prize-fund vocabulary in `App.4(i)` of 2024/2025 Sporting Regulations. |
| — | **Total Failed** | **43** | **35.8%** | **100.0%** | **43 unique items** | **Clean Pass: 77 / 120 (64.2%); Version Confusion: 0 / 90 (0.0%).** |

---

## 2. Cross-Config Failure Comparison (Held-Out `test`, n = 120)

Comparing four representative configurations across the held-out `test` split highlights the engineering trade-offs between chunk granularity, hybrid fusion, CrossEncoder reranking, and extractive snippet selection:

| Metric / Failure Count | `bm25_fixed` | `bm25_clause` | `hybrid_rrf` | `extractive` |
| --- | ---: | ---: | ---: | ---: |
| **Total Failed / 120** | **69 (57.5%)** | **55 (45.8%)** | **43 (35.8%)** | **43 (35.8%)** |
| **Clean Pass / 120** | **51 (42.5%)** | **65 (54.2%)** | **77 (64.2%)** | **77 (64.2%)** |
| `numeric` failed (of 32) | 14 | 9 | 6 | 11 |
| `definitional` failed (of 32) | 21 | 15 | 9 | 5 |
| `procedural_cross_ref` failed (of 24) | 18 | 19 | 17 | 18 |
| `version_sensitive` failed (of 12) | 9 | 5 | 4 | 8 |
| `unanswerable` failed (of 20) | 7 | 7 | 7 | 1 |
| False abstentions (answerable) | 1 | 1 | 1 | 6 |
| False answers (unanswerable) | 7 | 7 | 7 | 1 |
| Right clause cited, numeric miss | 1 | 0 | 1 | 6 |
| `recall@5` / `nDCG@10` | 0.624 / 0.569 | 0.752 / 0.669 | 0.791 / 0.741 | 0.804 / 0.748 |
| `citation P` / `citation R` | 0.280 / 0.432 | 0.375 / 0.589 | 0.465 / 0.721 | 0.565 / 0.726 |
| `numeric_exact_match` | 0.559 | 0.735 | 0.824 | 0.647 |
| `abstention P` / `abstention R` | 0.929 / 0.650 | 0.929 / 0.650 | 0.929 / 0.650 | 0.760 / 0.950 |
| Mean latency (ms/query, CPU) | 10.3 | 24.0 | 47.9 | 692.4 |

### Key Cross-Config Findings

1. **Why `bm25_fixed` lags (69/120 failures vs 43/120 for `extractive`):**
   - Fixed 300-word sliding windows (`60`-word overlap) carry no clause identity (`retrieved_clause_ids` contains only `""`) and straddle neighbouring articles. A single window emits a mean of `40.0` numeric tokens across the top-2 hits (vs `5.5–7.2` for clause-aware configs across all 150 items), diluting ranking (`nDCG@10 = 0.569` vs `0.748`) and citation precision (`0.280` vs `0.565`).
   - `bm25_fixed` fails on `21/32` definitional items and `9/12` version-sensitive items (recall@5 `0.389` on `version_sensitive` vs `0.757` for `bm25_clause`), because year-only deltas in near-duplicate clauses are washed out when windows span clause boundaries.
2. **Why `extractive` ties `hybrid_rrf` on total failure count (43/120) yet passes the gate where `hybrid_rrf` fails:**
   - `hybrid_rrf` has no CrossEncoder score signal for semantic out-of-corpus queries: it catches only the `13/20` unanswerables handled by rule-based guards (`unsupported_year` / `unsupported_domain`), leaving `7` false answers (`abstention_recall = 0.650 < 0.80`, failing ADR-011 Check 4).
   - Adding the CrossEncoder reranker and extractive span selector trades **6 snippet numeric extraction misses** (`numeric_exact_match`: `0.824` -> `0.647`, largely due to scoring asymmetry where `hybrid_rrf` extracts numbers from full top-2 chunks while `extractive` is scored only on its concise verbatim snippet) and **5 reranker false abstentions** (`Q033`, `Q040`, `Q101`, `Q140`, `Q146`) in exchange for **+0.300 abstention recall** (`0.650` -> `0.950`, cutting false answers on unanswerables from `7` to `1`), **+0.100 citation precision** (`0.465` -> `0.565`), and **4 fewer definitional failures** (`9` -> `5`).
3. **Why PR #1's `bm25_clause` regression tripped the live CI gate:**
   - In [PR #1 (`demo/p6-failing-eval-gate`)](https://github.com/Dash3210/regrag/pull/1) ([CI run `47686078065`](https://github.com/Dash3210/regrag/actions/runs/47686078065)), swapping the `extractive` retriever backend from `hybrid_rerank` to lexical-only `bm25_clause` cut mean latency ~22x (`692.4 ms/q` -> `31.4 ms/q`) while keeping `make check` (`ruff`, `mypy`, `432` tests, `93.44%` coverage) completely green.
   - However, removing dense+CrossEncoder scoring dropped `abstention_recall` from `0.9500` back to `0.6500` (`< 0.80`) and `citation_precision` from `0.5650` to `0.4750` (`< 0.50`), causing `make eval` to exit non-zero (`GATE VERDICT: FAIL`) and blocking the downstream `docker` job.

---

## 3. Verbatim Sampled Failures (24 Examples Covering All 9 Buckets)

The 24 failures below span all nine taxonomy buckets (`4` `cross_ref_multi_gold_partial`, `3` `rerank_or_citation_selection_miss`, `4` `snippet_numeric_extraction_miss`, `3` `rerank_false_abstention`, `3` `retrieval_miss_not_in_top5`, `3` `version_comparison_partial`, `2` `definitional_multi_gold_partial`, `1` `rule_false_abstention`, `1` `false_answer_on_unanswerable`). All fields are verbatim from `src/regrag/eval/questions.jsonl` and `src/regrag/eval/pinned_predictions.jsonl` for the `extractive` candidate.

### Failure 01 — `Q098` (`cross_ref_multi_gold_partial`)
- **Category / Scope:** `procedural_cross_ref` | `year: 2024` | `doc_type: technical`
- **Question:** `"In 2024, which laminate specification must the anti-intrusion panels on the survival cell sides follow?"`
- **Gold Clauses:** `["12.3.1", "15.6.2"]` (`fia_2024_technical`)
- **Cited Clauses:** `["12.3.1", "12.2.5(f)"]` (`citation_recall = 0.50`)
- **Retrieved Top-5:** `["12.3.1", "12.2.5(f)", "12.3.1(b)", "12.3.2", "12.3"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: []`
- **Diagnosis:** Article `12.3.1` is retrieved at rank 1, but without cross-reference link expansion the retriever fills ranks 2–5 with Article 12 siblings (`12.2.5(f)`, `12.3.1(b)`, `12.3.2`) instead of following the pointer to `15.6.2`.

### Failure 02 — `Q104` (`cross_ref_multi_gold_partial`)
- **Category / Scope:** `procedural_cross_ref` | `year: 2025` | `doc_type: technical`
- **Question:** `"How is energy stored exclusively for the Driver Cooling System treated relative to Non-ERS Energy Stores in 2025?"`
- **Gold Clauses:** `["14.6.2", "5.3.2"]` (`fia_2025_technical`)
- **Cited Clauses:** `["14.6.2", "14.6.9"]` (`citation_recall = 0.50`)
- **Retrieved Top-5:** `["14.6.2", "14.6.1(b)", "5.3.7", "14.6.1(a)", "14.6.9"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: []`
- **Diagnosis:** The primary cooling-system rule (`14.6.2`) is retrieved at rank 1, but the second citation goes to sibling `14.6.9`; the cross-referenced energy-store clause `5.3.2` does not enter the top-5 (only `5.3.7` appears at rank 3).

### Failure 03 — `Q107` (`cross_ref_multi_gold_partial`)
- **Category / Scope:** `procedural_cross_ref` | `year: 2025` | `doc_type: sporting`
- **Question:** `"What does presenting a car for initial scrutineering legally signify in 2025, and what is the submission deadline before P1?"`
- **Gold Clauses:** `["3.3", "31.1"]` (`fia_2025_sporting`)
- **Cited Clauses:** `["31.1"]` (`citation_recall = 0.50`, `citation_precision = 1.00`)
- **Retrieved Top-5:** `["31.1", "3.3", "31.4", "32.4(a)", "31.4(b)"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: [[31.1, null], [4.0, "h"], [2.0, "h"]]`
- **Diagnosis:** Both gold clauses are retrieved at ranks 1 and 2 (`recall@5 = 1.0`, and `hybrid_rrf` cites both), but the extractive answer selector keeps only `31.1` and drops rank-2 `3.3`.

### Failure 04 — `Q112` (`cross_ref_multi_gold_partial`)
- **Category / Scope:** `procedural_cross_ref` | `year: 2025` | `doc_type: sporting`
- **Question:** `"During what window is adding or removing fuel from a car prohibited in 2025?"`
- **Gold Clauses:** `["36.2", "43.2", "44.1", "59.1"]` (`fia_2025_sporting`)
- **Cited Clauses:** `["36.2"]` (`citation_recall = 0.25`, `citation_precision = 1.00`)
- **Retrieved Top-5:** `["36.2", "36.3", "App.8(d)", "App.7(a)(iii)", "App.7(e)(vii)"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: [[36.2, null], [43.2, null], [44.1, null]]`
- **Diagnosis:** Clause `36.2` explicitly references `43.2` and `44.1` (visible in the extracted clause numbers), yet without cross-reference graph traversal — and with a 2-citation ceiling on a 4-gold question — only `36.2` is cited.

### Failure 05 — `Q041` (`rerank_or_citation_selection_miss`)
- **Category / Scope:** `numeric` | `year: 2024` | `doc_type: technical`
- **Question:** `"What is the minimum permitted mass of the MGU-K in the 2024 Formula 1 Technical Regulations?"`
- **Gold Clauses:** `["5.3.3"]` (`fia_2024_technical`)
- **Cited Clauses:** `["4.1", "5.3.4"]` (`citation_recall = 0.00`, `recall@5 = 1.00`)
- **Retrieved Top-5:** `["4.1", "5.3.4", "5.3.3", "5.5.1", "5.13.6"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: 7.0 kg` | `extracted_numbers: [[4.1, null], [798.0, "kg"], [14.0, null], [3.0, null]]`
- **Diagnosis:** Gold clause `5.3.3` is present at rank 3 (`hybrid_rrf` cites `5.3.3` at rank 1 and hits `7.0 kg`), but the CrossEncoder promotes car minimum mass `4.1` (`798 kg`) and `5.3.4` above `5.3.3`.

### Failure 06 — `Q100` (`rerank_or_citation_selection_miss`)
- **Category / Scope:** `procedural_cross_ref` | `year: 2024` | `doc_type: technical`
- **Question:** `"How do the 2024 Technical Regulations define the car reference plane relative to the underfloor plank assembly?"`
- **Gold Clauses:** `["2.9.1", "3.5.9"]` (`fia_2024_technical`)
- **Cited Clauses:** `["3.15.8(b)", "3.15.8(a)"]` (`citation_recall = 0.00`, `recall@5 = 0.50`)
- **Retrieved Top-5:** `["3.15.8(b)", "3.15.8(a)", "2.9.1", "3.5.9(p)", "3.5.9(j)"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: [[0.2, "mm"], [1080.0, null], [1080.0, null], [2.0, "mm"], [70.0, "mm"]]`
- **Diagnosis:** Gold clause `2.9.1` sits at rank 3 (and `hybrid_rrf` cites `2.9.1`), but the reranker pushes plank-flexibility sub-clauses `3.15.8(b)` and `3.15.8(a)` into ranks 1–2.

### Failure 07 — `Q114` (`rerank_or_citation_selection_miss`)
- **Category / Scope:** `procedural_cross_ref` | `year: 2025` | `doc_type: sporting`
- **Question:** `"In 2025, how are the Grand Prix starting grid positions compiled from qualifying results and grid penalties?"`
- **Gold Clauses:** `["42.1", "42.3"]` (`fia_2025_sporting`)
- **Cited Clauses:** `["42.3(a)", "42.3(d)"]` (`citation_recall = 0.00`, `recall@5 = 0.50`)
- **Retrieved Top-5:** `["42.3(a)", "42.3(d)", "42.1", "37.4(b)", "42.3(b)"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: [[15.0, null], [15.0, null]]`
- **Diagnosis:** Gold clause `42.1` is at rank 3 while child sub-clauses `42.3(a)` and `42.3(d)` take ranks 1–2; exact-ID citation scoring awards `0.0` because child IDs do not match parent `42.3`.

### Failure 08 — `Q042` (`snippet_numeric_extraction_miss`)
- **Category / Scope:** `numeric` | `year: 2024` | `doc_type: technical`
- **Question:** `"What is the maximum torque that the MGU-K may produce (referenced to crankshaft speed) in 2024?"`
- **Gold Clauses:** `["5.3.3"]` (`fia_2024_technical`)
- **Cited Clauses:** `["5.3.3", "5.3.4"]` (`citation_recall = 1.00`)
- **Retrieved Top-5:** `["5.3.3", "5.3.4", "5.4.2", "5.2.6", "5.3.1"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: 200.0 Nm` | `extracted_numbers: [[125000.0, "rpm"]]`
- **Diagnosis:** Gold clause `5.3.3` is cited at rank 1 (and `hybrid_rrf` scores a numeric hit on the full chunk), but `5.3.3` lists multiple MGU-K limits and the extractive snippet selects the rotational-speed line (`125000 rpm`) rather than the torque line (`200 Nm`).

### Failure 09 — `Q049` (`snippet_numeric_extraction_miss`)
- **Category / Scope:** `numeric` | `year: 2025` | `doc_type: null`
- **Question:** `"How many forward gear ratios must a Formula 1 gearbox have under the 2025 Technical Regulations?"`
- **Gold Clauses:** `["9.7.1"]` (`fia_2025_technical`)
- **Cited Clauses:** `["9.7.1", "9.7.2"]` (`citation_recall = 1.00`)
- **Retrieved Top-5:** `["9.7.1", "9.7.2", "9.5", "9.7.3", "9.7.3(b)"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: 8.0 gears` | `extracted_numbers: []`
- **Diagnosis:** Gold clause `9.7.1` is cited at rank 1, but `extracted_numbers` is empty for both `extractive` and `hybrid_rrf` because the regulation states the gear count in prose without a digit token matching `_NUMERIC_TOKEN_RE`.

### Failure 10 — `Q051` (`snippet_numeric_extraction_miss`)
- **Category / Scope:** `numeric` | `year: 2025` | `doc_type: technical`
- **Question:** `"What is the minimum sum of maximum absorbed energy required across the three wheel tethers per wheel in 2025?"`
- **Gold Clauses:** `["14.4.1"]` (`fia_2025_technical`)
- **Cited Clauses:** `["14.4.1", "14.4.2"]` (`citation_recall = 1.00`)
- **Retrieved Top-5:** `["14.4.1", "14.4.1(a)", "14.4.1(c)", "14.4.1(b)(i)", "14.4.1(b)(ii)"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: 15.0 kJ` | `extracted_numbers: [[8864.0, null], [15.0, "kn"], [3.0, "mm"]]`
- **Diagnosis:** Gold clause `14.4.1` is cited at rank 1 (`hybrid_rrf` hits `15.0 kJ`), but the extractive snippet surfaces a `15 kN` load sentence instead of the `15 kJ` energy-absorption line; unit-aware numeric scoring correctly rejects `kN != kJ`.

### Failure 11 — `Q142` (`snippet_numeric_extraction_miss`)
- **Category / Scope:** `version_sensitive` | `year: 2025` | `doc_type: technical`
- **Question:** `"Under the tightened 2025 Technical Regulations effective from 28 May 2025 onwards, what is the maximum front wing bodywork vertical deflection under a symmetrical downward load?"`
- **Gold Clauses:** `["3.15.4"]` (`fia_2025_technical`)
- **Cited Clauses:** `["3.15.5", "3.15.4"]` (`citation_recall = 1.00`)
- **Retrieved Top-5:** `["3.15.5", "3.15.4", "3.15.6", "3.15.14", "3.11.4"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: 10.0 mm` | `extracted_numbers: [[5.0, "mm"], [28.0, null], [2025.0, null], [0.0, null], [-1000.0, null], [28.0, null], [2025.0, null]]`
- **Diagnosis:** Both `3.15.5` and `3.15.4` are cited (`hybrid_rrf` hits `10.0 mm`), but the snippet keeps the `5.0 mm` deflection figure and date/coordinate tokens (`28`, `2025`, `-1000`) while omitting the `10 mm` symmetrical-load limit.

### Failure 12 — `Q033` (`rerank_false_abstention`)
- **Category / Scope:** `numeric` | `year: 2024` | `doc_type: technical`
- **Question:** `"What is the minimum oxidation stability time required for fuel in the 2024 Technical Regulations?"`
- **Gold Clauses:** `["16.3"]` (`fia_2024_technical`)
- **Cited Clauses:** `[]` (`abstained = true`)
- **Retrieved Top-5:** `[]`
- **Abstention / Numeric:** `abstention_reason: "low_retrieval_score"` | `expected_number: 360.0 minutes` | `extracted_numbers: []`
- **Diagnosis:** `hybrid_rrf` retrieves and cites `16.3` and hits `360.0 minutes`, but the dense fuel-specification table in `16.3` receives a low CrossEncoder logit and triggers `low_retrieval_score` abstention.

### Failure 13 — `Q101` (`rerank_false_abstention`)
- **Category / Scope:** `procedural_cross_ref` | `year: 2025` | `doc_type: technical`
- **Question:** `"What non-compliant aerodynamic test sensors may be fitted during free practice in 2025, and in which sessions are they permitted?"`
- **Gold Clauses:** `["8.15.1"]` (`fia_2025_technical`)
- **Cited Clauses:** `[]` (`abstained = true`)
- **Retrieved Top-5:** `[]`
- **Abstention / Numeric:** `abstention_reason: "low_retrieval_score"` | `expected_number: null` | `extracted_numbers: []`
- **Diagnosis:** `hybrid_rrf` retrieves and cites gold clause `8.15.1` at rank 1, but the reranker score falls below the abstention threshold calibrated to reject out-of-corpus queries.

### Failure 14 — `Q140` (`rerank_false_abstention`)
- **Category / Scope:** `version_sensitive` | `year: null` | `doc_type: technical`
- **Question:** `"How did the minimum required density of car ballast change between 2024 and 2025?"`
- **Gold Clauses:** `["4.4(d)", "4.4(d)"]` (`fia_2024_technical`, `fia_2025_technical`)
- **Cited Clauses:** `[]` (`abstained = true`)
- **Retrieved Top-5:** `[]`
- **Abstention / Numeric:** `abstention_reason: "low_retrieval_score"` | `expected_number: null` | `extracted_numbers: []`
- **Diagnosis:** `hybrid_rrf` cites `4.4(d)` from both 2024 and 2025 (`citation_recall = 1.0`), but comparative phrasing ("How did ... change between 2024 and 2025?") scores lower on the MS-MARCO CrossEncoder against single-year clauses, triggering `low_retrieval_score`.

### Failure 15 — `Q055` (`retrieval_miss_not_in_top5`)
- **Category / Scope:** `numeric` | `year: 2024` | `doc_type: sporting`
- **Question:** `"Under the 2024 reduced-points table, how many points are awarded for first place if the leader completes at least two laps but less than 25% of the race distance?"`
- **Gold Clauses:** `["6.5(f)"]` (`fia_2024_sporting`)
- **Cited Clauses:** `["6.5(c)", "6.5(a)"]` (`citation_recall = 0.00`, `recall@5 = 0.00`)
- **Retrieved Top-5:** `["6.5(c)", "6.5(a)", "6.5(d)", "6.5(e)", "6.6(b)"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: 6.0 points` | `extracted_numbers: [[2.0, "laps"], [25.0, "%"], [1.0, null], [2.0, "laps"]]`
- **Diagnosis:** The question matches the prose condition in `6.5(c)` ("at least two laps but less than 25%"), whereas the numeric points table lives in `6.5(f)`, which falls outside the top-5.

### Failure 16 — `Q091` (`retrieval_miss_not_in_top5`)
- **Category / Scope:** `definitional` | `year: 2025` | `doc_type: null`
- **Question:** `"When is the Virtual Safety Car (VSC) procedure normally initiated in 2025?"`
- **Gold Clauses:** `["56.1(a)"]` (`fia_2025_sporting`)
- **Cited Clauses:** `["56.4", "56.1"]` (`citation_recall = 0.00`, `recall@5 = 0.00`)
- **Retrieved Top-5:** `["56.4", "56.1", "56.2", "56.7", "56.3"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: [[56.4, null], [56.1, null]]`
- **Diagnosis:** Retrieval hits parent clause `56.1` and neighbouring VSC clauses (`56.4`, `56.2`, `56.7`, `56.3`), but child bullet `56.1(a)` is absent from the top-5.

### Failure 17 — `Q113` (`retrieval_miss_not_in_top5`)
- **Category / Scope:** `procedural_cross_ref` | `year: 2025` | `doc_type: sporting`
- **Question:** `"If parc fermé conditions are breached before a Grand Prix race at a non-sprint weekend in 2025, what starting procedure applies?"`
- **Gold Clauses:** `["40.9(a)", "44.2"]` (`fia_2025_sporting`)
- **Cited Clauses:** `["40.9(b)", "40.9"]` (`citation_recall = 0.00`, `recall@5 = 0.00`)
- **Retrieved Top-5:** `["40.9(b)", "40.7", "40.8", "26.13(b)", "40.2"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: [[40.9, "a"]]`
- **Diagnosis:** The sprint-weekend sibling `40.9(b)` outranks non-sprint `40.9(a)`, and neither `40.9(a)` nor the pit-lane start procedure `44.2` enters the top-5.

### Failure 18 — `Q139` (`version_comparison_partial`)
- **Category / Scope:** `version_sensitive` | `year: null` | `doc_type: technical`
- **Question:** `"How did the minimum combined mass of the driver and driver ballast change between the 2024 and 2025 Technical Regulations?"`
- **Gold Clauses:** `["4.6.2", "4.6.2"]` (`fia_2024_technical`, `fia_2025_technical`)
- **Cited Clauses:** `["4.6.1", "4.6.2"]` (`fia_2024_technical`, `fia_2025_technical`; `citation_recall = 0.50`)
- **Retrieved Top-5:** `["4.6.1" (2024), "4.6.1" (2025), "4.6.2" (2025), "4.6.2" (2024), "4.4" (2024)]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: [[82.0, "kg"]]`
- **Diagnosis:** Both 2024 and 2025 versions of `4.6.2` are retrieved (`recall@5 = 1.0`), but citation selection pairs `4.6.1` (2024) with `4.6.2` (2025) instead of matching `4.6.2` across both seasons.

### Failure 19 — `Q141` (`version_comparison_partial`)
- **Category / Scope:** `version_sensitive` | `year: null` | `doc_type: technical`
- **Question:** `"How did the front wing flap trailing-edge flexibility limit under a 60N point load change from 2024 to late May 2025?"`
- **Gold Clauses:** `["3.15.5", "3.15.5"]` (`fia_2024_technical`, `fia_2025_technical`)
- **Cited Clauses:** `["3.15.5", "3.15.10"]` (`fia_2025_technical`, `fia_2025_technical`; `citation_recall = 0.50`)
- **Retrieved Top-5:** `["3.15.5" (2025), "3.15.5" (2024), "3.15.10" (2024), "3.15.10" (2025), "3.15.12(a)" (2025)]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: [[60.0, "n"], [60.0, "n"], [7.0, "mm"], [500.0, "n"], [875.0, null]]`
- **Diagnosis:** Both 2025 and 2024 `3.15.5` are at ranks 1 and 2 (`hybrid_rrf` cites both), yet extractive citation selection picks `3.15.5` (2025) and `3.15.10` (2025), dropping the 2024 counterpart.

### Failure 20 — `Q145` (`version_comparison_partial`)
- **Category / Scope:** `version_sensitive` | `year: null` | `doc_type: technical`
- **Question:** `"What new driver cooling system and thermal store homologation rules were introduced in 2025 compared with 2024?"`
- **Gold Clauses:** `["14.6.1", "14.6.1", "14.6.9"]` (`fia_2024_technical`, `fia_2025_technical`, `fia_2025_technical`)
- **Cited Clauses:** `["14.6.9", "13.5.1(vi)"]` (`fia_2025_technical`, `fia_2025_technical`; `citation_recall = 0.33`)
- **Retrieved Top-5:** `["14.6.9" (2025), "13.5.1(vi)" (2025), "2.1" (2024), "2.1" (2025), "9.5" (2024)]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: []`
- **Diagnosis:** Only `14.6.9` (2025) enters the top-5; both 2024 and 2025 `14.6.1` are missed, and a 3-gold comparison is additionally capped by the 2-citation limit.

### Failure 21 — `Q078` (`definitional_multi_gold_partial`)
- **Category / Scope:** `definitional` | `year: 2025` | `doc_type: technical`
- **Question:** `"How do the 2025 Technical Regulations define sprung suspension and a complete wheel?"`
- **Gold Clauses:** `["10.1.1", "10.1.2"]` (`fia_2025_technical`)
- **Cited Clauses:** `["10.1.1", "10.2.3(a)"]` (`citation_recall = 0.50`, `recall@5 = 1.00`)
- **Retrieved Top-5:** `["10.1.1", "10.2.3(a)", "10.2.2", "10.2.6", "10.1.2"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: []`
- **Diagnosis:** Both gold definitions are in the top-5 (`hybrid_rrf` cites both `10.1.1` and `10.1.2`), but the reranker places `10.2.3(a)` at rank 2 and pushes `10.1.2` to rank 5.

### Failure 22 — `Q082` (`definitional_multi_gold_partial`)
- **Category / Scope:** `definitional` | `year: 2025` | `doc_type: technical`
- **Question:** `"What is the stated purpose of the fuel and engine oil regulations in 2025?"`
- **Gold Clauses:** `["16.1.1", "16.1.2"]` (`fia_2025_technical`)
- **Cited Clauses:** `["App.4", "16.1.1"]` (`citation_recall = 0.50`, `recall@5 = 0.50`)
- **Retrieved Top-5:** `["App.4", "16.1.1", "16.1.6", "16.1.5", "1.2(b)"]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: [[4.0, null], [2022.0, null], [1.0, null]]`
- **Diagnosis:** Fuel-purpose clause `16.1.1` is cited, while engine-oil-purpose clause `16.1.2` is crowded out of the top-5 by `App.4` and neighbouring Article 16 sub-clauses.

### Failure 23 — `Q034` (`rule_false_abstention`)
- **Category / Scope:** `numeric` | `year: 2025` | `doc_type: technical`
- **Question:** `"In 2025, what is the maximum permitted final boiling point of Formula 1 fuel?"`
- **Gold Clauses:** `["16.3"]` (`fia_2025_technical`)
- **Cited Clauses:** `[]` (`abstained = true`)
- **Retrieved Top-5:** `[]`
- **Abstention / Numeric:** `abstention_reason: "non_regulatory_query"` | `expected_number: 210.0 degC` | `extracted_numbers: []`
- **Diagnosis:** The trivia-rejection rule in `src/regrag/retrieve.py` matches the substring `"boiling point of"` (intended to block general-knowledge science questions) and rejects a valid fuel distillation limit in `16.3` across all six configurations.

### Failure 24 — `Q134` (`false_answer_on_unanswerable`)
- **Category / Scope:** `unanswerable` | `year: null` | `doc_type: null`
- **Question:** `"How much prize money does the Formula 1 Constructors' Champion receive from Formula One Management under the Concorde Agreement?"`
- **Gold Clauses:** `[]` (unanswerable; Concorde Agreement commercial terms are outside the FIA Technical & Sporting Regulations)
- **Cited Clauses:** `["App.4(i)", "App.4(i)"]` (`fia_2024_sporting`, `fia_2025_sporting`; `abstained = false`)
- **Retrieved Top-5:** `["App.4(i)" (2024), "App.4(i)" (2025), "6.2" (2024), "6.2" (2025), "1.1.1" (2024)]`
- **Abstention / Numeric:** `abstention_reason: null` | `expected_number: null` | `extracted_numbers: [[2023.0, null], [2024.0, null]]`
- **Diagnosis:** The sole false answer among 20 held-out unanswerables; `App.4(i)` contains prize-fund and entry-fee vocabulary that pushes the CrossEncoder score above the abstention threshold even though Concorde Agreement payout figures are absent from the corpus.

---

## 4. Honest Evaluation Blind Spots & Limitations

The `6/6 PASS` ADR-011 gate verdict and the taxonomy above should be interpreted with nine explicit caveats:

1. **Single-author benchmark with no inter-annotator agreement (IAA):** All 150 questions, gold clause IDs, expected numbers, and tolerances were authored from a single source with no independent second annotator, adjudication log, or Cohen's kappa. Gold sets may omit valid alternative clauses or specify overly narrow child/parent boundaries (as seen in `Q091` and `Q114`).
2. **Procedural rather than blind held-out split:** Although `dev` (`30`) and `test` (`120`) were stratified and ADR-011 thresholds were pre-registered before running `test`, the `test` split remained visible to the same engineers who refined lexical guards (`src/regrag/retrieve.py`) and answer grounding (`src/regrag/answer.py`). Treat `test` scores as a disciplined regression gate, not an independent blind audit.
3. **Small per-category `n` with no confidence intervals:** Splitting `120` items across five categories leaves `12` `version_sensitive`, `20` `unanswerable`, `24` `procedural_cross_ref`, `32` `definitional`, and `32` `numeric` (`34` numeric-scored items total). A single question shifts `numeric_exact_match` by `2.9` percentage points and abstention precision by `~3` percentage points (currently `0.760` vs the `0.750` floor: one additional false abstention would drop precision to `19/26 = 0.731` and fail the gate). No bootstrap confidence intervals or significance tests are computed.
4. **Numeric scoring asymmetry across configurations:** Retrieval-only configs (`bm25_fixed` through `hybrid_rerank`) extract candidate numbers from the full text of the top-2 retrieved chunks, whereas `extractive` extracts numbers only from its concise verbatim snippet (`3.0` mean numbers vs `6.0` for `hybrid_rrf` and `40.0` for `bm25_fixed` across all 150 items). Consequently, `extractive` faces a stricter numeric test than the baselines, while `bm25_fixed`'s `0.559` is flattered by long multi-clause windows.
5. **Narrow denominator for `version_confusion_rate`:** `version_confusion_rate` (`0.0000`) is evaluated over the `90` answerable `test` items carrying an explicit `year` filter. Ten of the `12` `version_sensitive` items are two-year comparisons (`year = null`) excluded from that denominator because citing both 2024 and 2025 is required. The `0.0000` result confirms that SQL pre-filtering (ADR-009) prevents cross-year and `amendment_preview` leakage on single-year queries, not that multi-year comparison synthesis is error-free (4 of 10 two-year comparisons fail in `version_comparison_partial` and 2 more in `rerank_false_abstention`).
6. **Regex-heavy abstention coverage:** Thirteen of the `20` held-out unanswerables are caught by deterministic rule-based guards (`10` missing-year queries for 2023/2026 and `3` named non-F1 motorsport series), leaving only `7` semantic/absent-premise unanswerables to test the CrossEncoder threshold. Furthermore, `Q034` demonstrates that substring trivia rules can falsely reject legitimate domain terms (`boiling point of`).
7. **No generative answer-quality or LLM-as-judge evaluation:** Only the deterministic `extractive` mode is gated. The `local` (Ollama) and `hosted` (OpenAI-compatible) generative modes in `src/regrag/answer.py` are verified for fail-closed citation integrity (`verify_answer_citations()`), not scored for prose fluency, synthesis completeness, or semantic faithfulness via an LLM judge (rejected in ADR-011 for cost and reproducibility reasons).
8. **Single-run CPU latency figures:** Reported mean latencies (`10.3 ms/q` for `bm25_fixed` to `692.4 ms/q` for `extractive`; `127.42 s` total across 150 × 6) come from a single live CPU run with no hardware specification, warm-up isolation, or p95/p99 tail percentiles recorded.
9. **Strict corpus boundary:** Results cover only the 4 pinned FIA Formula 1 2024/2025 Technical and Sporting Regulations PDFs (`583` pages, `6,704` unique clauses). FIA Financial Regulations, International Sporting Code appendices, 2026 power-unit/chassis regulations, and non-FIA legal corpora are out of scope and unverified.
