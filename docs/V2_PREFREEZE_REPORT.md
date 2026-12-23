# S2AFF v2.0 · Astra pre-freeze report

**Gate C approved · 22 December 2026.** Sergey approved the [frozen v2.0 release](../../../artifacts/s2aff-v2.0/freeze.json) at revision `42d5e85`. The separate labeling thread owns all 29,000 rows. The measurements here use only the unsealed suites.

**[H100 Single Qwen addendum](#h100-single-qwen-addendum)** · All 16 runs are verified. Single Qwen reached 62.4 lists/s eager and 114.2 with CUDA Graphs. The tables below preserve the [original Gate C snapshot](../scratch/astra_gate_c/report_gate_snapshot.md), including the two measurements that were pending at review.

[Gate 1](#gate-1-on-certified-candidate-lists) · [Four risks](#four-risks-to-review) · [Speed and parity](#end-to-end-performance) · [Hardware differences](#what-changes-across-hardware) · [Provenance](#provenance-certificate) · [Beaker](#beaker-closeout)

**Approved Step 3.4 deviation · 22 December 2026.** Sergey authorized Gate C review with 14 of 16 measurements. H100 `single_qwen` eager and graph are **pending** after two preemptions on `ai2/jupiter` because `ai2/s2aff_v2` has no allocation there. No interrupted result enters the comparison. [The two replacement jobs](https://beaker.org/ex/01MAFT9D1HEZM58VY1MVYVCKKJ) are independent of sign-off.

## Decision summary

**Accurate has the strongest quality case.** Fast and Accurate have no significant losses against their eligible competitors. Balanced is the configured default. Its DataCite deficit against R11 persists on both GPUs. Single Qwen trails on four old-test populations. The results support separate choices for speed and accuracy, with explicit review of those deficits before freeze.

Exact match is in percent on the certified Gate B lists. The three counts cover 36 Gate 1 populations per preset. H100 and L40S columns show measured end-to-end lists/s in eager / CUDA graph order.

| Preset | Old micro | Old macro | T2 kept | Prod kept | S2 dev | Pass / lag / fail | H100 | L40S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 97.990 | 98.028 | 98.269 | 98.411 | 96.258 | 34 / 2 / 0 | 341.5 / 498.9 | 220.9 / 354.4 |
| Balanced | 98.559 | 98.436 | 98.764 | 98.952 | 97.193 | 24 / 11 / 1 | 194.4 / 376.5 | 157.8 / 251.6 |
| Accurate | 98.669 | 98.540 | 98.764 | 98.986 | 97.468 | 27 / 9 / 0 | 168.0 / 317.7 | 119.3 / 193.0 |
| Single Qwen | 98.392 | 98.307 | 98.640 | 98.513 | 97.303 | 13 / 19 / 4 | pending / pending | 29.9 / 61.0 |

**What the second Qwen seed buys.** Accurate gained 60 net old-test matches over Balanced, with 106 wins and 46 losses. Paired 95% intervals in percentage points are +0.110 [+0.066, +0.156] for micro and +0.104 [+0.025, +0.185] for macro. S2 dev gained five with no losses, +0.275 [+0.055, +0.550]. T2 kept tied and production kept gained one. The Link F1 changes on those two kept subsets were slightly negative and their intervals include zero. With graphs enabled, Accurate’s throughput fell below Balanced’s by 15.6% on H100 and 23.3% on L40S. Its measured peak allocation rose by 3.36 GiB on each device.

**Serving check.** Across the verified runs there were zero answer, rank, route or probability differences against same-hardware offline replay, between singleton and batched requests, or between graph and eager execution. Hardware still matters. H100 and L40S differ on 24 Balanced and 14 Accurate answer sets out of 62,711.

**Candidate.** Certified `r5_clean` +rr retrieves candidates for v1 `qcards@64`. Fast uses H2 mm16 at K8. Balanced sends a row to H2 qw16 at K12 when any mmBERT probability is strictly between 0.02 and 0.98. Accurate averages qw16 and qw17 probabilities at K12 on those rows. Single Qwen runs qw16 on every row. Every preset returns all RORs with probability ≥ 0.50. Temperatures are 1.0. The comparison excludes v25a, v25b and adaptive K.

The [candidate manifest](../scratch/astra_gate_c/astra/manifest.json) has SHA-256 `d000d7565916492593990a09ee655c86e6e0ccefd84437494860c63a466d3f51`. The bundle and linked evidence under `scratch/` are local, outside Git. All reported quality and speed measurements use unsealed inputs.

## Gate 1 on certified candidate lists

Cells give exact match (EM) / Link F1 in percent. Micro weights each row equally. Macro averages the 11 unrounded source scores, including each source’s own F1. T2 kept excludes 43 rows and production kept excludes 42 by the benchmark masks. The timing population includes all of them.

| System | Old micro | Old macro | T2 kept | Prod kept | S2 dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 97.990 / 98.942 | 98.028 / 98.815 | 98.269 / 99.119 | 98.411 / 99.231 | 96.258 / 97.822 |
| Balanced | 98.559 / 99.255 | 98.436 / 99.016 | 98.764 / 99.336 | 98.952 / 99.497 | 97.193 / 98.347 |
| Accurate | 98.669 / 99.310 | 98.540 / 99.062 | 98.764 / 99.321 | 98.986 / 99.481 | 97.468 / 98.455 |
| Single Qwen | 98.392 / 99.173 | 98.307 / 98.923 | 98.640 / 99.249 | 98.513 / 99.293 | 97.303 / 98.429 |
| R11 | 98.376 / 99.151 | 98.343 / 99.034 | 98.794 / 99.353 | 98.648 / 99.325 | — |
| Aug | 98.444 / 99.164 | 98.343 / 98.886 | 98.485 / 99.191 | 98.884 / 99.466 | 96.313 / 97.892 |
| v0.300 | 74.637 / 82.702 | 72.657 / 82.917 | 74.158 / 82.779 | 74.544 / 82.865 | 70.006 / 77.748 |

R11 is `r11_qwen17` on SPECTER3 round 4. Aug is `qcards_aug_qwen17` on Gemma2 round 2. Both use K12. R11 has no archived S2 result. Aug on S2 dev uses the checked replay on the original prefixes. A dash means no complete comparable run. The v0.300 comparison uses archived CUDA old-test answers and a [release-checked replay](../scratch/readers/references/v0300_release/selection.json) on the development suites.

### Strongest prior scores

Fast exceeds Setpoint Full 2.17 on all five headline EM scores. Aug and R11 set the higher bar. Balanced and Accurate both exceed the best prior EM on four of five populations. Both trail R11 by one exact match on T2 kept. The production advantage over Aug remains uncertain.

Each row compares Accurate to the highest fully covered prior point estimate for that metric, chosen before rounding. Differences are percentage points with paired 95% intervals. The old macro scores for Aug and R11 round to the same value. Accurate’s macro EM improvement clears zero against Aug and narrowly includes zero against R11.

| Population | Best prior EM | Accurate Δ EM | Best prior F1 | Accurate Δ F1 |
| --- | ---: | ---: | ---: | ---: |
| Old · micro | Aug 98.444 | +0.225 [+0.125, +0.326] | Aug 99.164 | +0.146 [+0.092, +0.198] |
| Old · macro | Aug 98.343 | +0.197 [+0.021, +0.383] | R11 99.034 | +0.028 [-0.097, +0.144] |
| T2 · kept | R11 98.794 | -0.031 [-0.464, +0.402] | R11 99.353 | -0.031 [-0.246, +0.181] |
| Prod · kept | Aug 98.884 | +0.101 [-0.203, +0.439] | Aug 99.466 | +0.015 [-0.158, +0.189] |
| S2 dev | Aug 96.313 | +1.156 [+0.385, +1.926] | Aug 97.892 | +0.562 [+0.063, +1.077] |

<details>
<summary>Other baselines and the limits of the speed comparison</summary>

Setpoint Full 2.17 has the highest headline EM outside the earlier neural readers. The two v0.300 operating points, both public OpenAlex variants, Setpoint Fast 2.17 and affro trail it on all five populations. The six older or partial-coverage systems below use only rows available to both sides. A system can still win on an individual source.

| System | Matched N | Prior EM | Fast | Balanced | Accurate |
| --- | ---: | ---: | ---: | ---: | ---: |
| SP Full 2.14 | 32,836 | 96.930 | 98.027 | 98.578 | 98.672 |
| SP Fast 2.14 | 32,836 | 96.656 | 98.027 | 98.578 | 98.672 |
| OA v3 shipped | 30,874 | 91.961 | 97.953 | 98.539 | 98.627 |
| OA 2023 | 48,065 | 74.986 | 97.922 | 98.537 | 98.635 |
| ROR single | 6,615 | 62.464 | 98.141 | 98.655 | 98.655 |
| ROR 2023 | 6,963 | 65.029 | 98.291 | 98.736 | 98.794 |

The live speed comparison covers Astra only, with three presets on H100 and four on L40S at this checkpoint. The [earlier benchmark](../../../RESULTS.md) timed about 38,000 strings on an RTX 3080. Setpoint Fast took 155 seconds, Setpoint Full 532, v0.300 about 1,160 and OpenAlex public 1,595. AffRo took 68 seconds on eight CPU workers. Different hardware, inputs and timing procedures preclude a joint speed ranking.

</details>

### Where the candidate trails

An upper 95% confidence bound below zero triggers FAIL for a tier on that population. Seven metric losses give five failed tier–population comparisons. Balanced loses 10 net exact matches on DataCite. The other four failures concern Single Qwen.

| Slice | Preset | Rival | Metric | Astra | Rival score | Δ pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old · `springer_nature_2023` | Single Qwen | R11 | F1 | 99.339 | 99.550 | -0.2118 [-0.4227, -0.0023] |
| Old · `setpoint_affiliations` | Single Qwen | Aug | EM | 96.600 | 97.436 | -0.8361 [-1.6165, -0.0557] |
| Old · `setpoint_datacite` | Balanced | R11 | EM | 99.392 | 99.750 | -0.3578 [-0.7156, -0.0358] |
| Old · `setpoint_datacite` | Balanced | R11 | F1 | 99.697 | 99.876 | -0.1785 [-0.3403, -0.0181] |
| Old · `setpoint_datacite` | Single Qwen | R11 | EM | 99.284 | 99.750 | -0.4651 [-0.8229, -0.1073] |
| Old · `setpoint_datacite` | Single Qwen | R11 | F1 | 99.608 | 99.876 | -0.2677 [-0.4666, -0.0729] |
| Old · setpoint_nl | Single Qwen | Aug | EM | 95.097 | 96.731 | -1.6345 [-3.1204, -0.1486] |

A LAG is a lower point estimate with an interval including zero, provided no other metric in the cell triggers FAIL. PASS means no measured deficit among eligible rivals. These are per-comparison intervals. No family-wise adjustment or claim of superiority follows from a PASS. Fast is gated against the two SP Fast versions, v0.300 with and without the cutoff, and affro where covered. The other presets use all covered competitors.

### Complete slice matrix

P, L and F denote PASS, LAG and FAIL. Routed counts are shared by the two cascades. The six coverage rows restrict all systems to the indicated rival’s old-test IDs. Extended S2 combines the 1,817 dev rows with 106 knowledge and 22 context-empty rows. Those 128 additional examples appear only in quality diagnostics. Rows overlap across slices.

| Population | N | Routed | Fast | Balanced | Accurate | Single Qwen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old · micro | 54,616 | 3,840 | 97.99 / 98.94 P | 98.56 / 99.25 P | 98.67 / 99.31 P | 98.39 / 99.17 L |
| Old · macro | 54,616 | 3,840 | 98.03 / 98.82 P | 98.44 / 99.02 L | 98.54 / 99.06 P | 98.31 / 98.92 L |
| Old · `s2aff_gold` | 613 | 32 | 98.86 / 99.37 P | 98.86 / 99.37 L | 99.18 / 99.53 L | 98.86 / 99.37 L |
| Old · `openalex_test_v2` | 17,296 | 1,294 | 97.75 / 98.77 P | 98.42 / 99.14 P | 98.55 / 99.22 P | 98.24 / 99.06 L |
| Old · `crossref_2024` | 2,829 | 195 | 98.09 / 98.95 P | 98.69 / 99.27 P | 98.66 / 99.24 P | 98.52 / 99.19 P |
| Old · `springer_nature_2023` | 2,922 | 142 | 98.43 / 99.31 P | 98.70 / 99.40 L | 98.77 / 99.43 L | 98.63 / 99.34 **F** |
| Old · `cwts` | 864 | 72 | 97.34 / 99.31 P | 98.38 / 99.60 L | 98.26 / 99.57 L | 98.73 / 99.71 L |
| Old · `ror_api_logs_2023` | 632 | 88 | 96.36 / 95.86 P | 96.36 / 95.79 L | 96.36 / 95.79 L | 96.04 / 95.50 L |
| Old · `crossref_publisher_2023` | 6,331 | 404 | 98.48 / 99.32 P | 98.97 / 99.56 P | 99.04 / 99.59 P | 98.78 / 99.48 L |
| Old · `affrodb` | 1,349 | 47 | 99.33 / 99.67 P | 99.33 / 99.70 L | 99.48 / 99.77 P | 99.33 / 99.70 L |
| Old · `openalex_test_v1` | 17,191 | 1,219 | 97.87 / 98.84 P | 98.53 / 99.24 P | 98.65 / 99.31 P | 98.36 / 99.15 L |
| Old · `setpoint_affiliations` | 1,794 | 217 | 96.60 / 97.97 P | 97.16 / 98.40 L | 97.49 / 98.48 P | 96.60 / 98.04 **F** |
| Old · `setpoint_datacite` | 2,795 | 130 | 99.21 / 99.61 P | 99.39 / 99.70 **F** | 99.50 / 99.75 L | 99.28 / 99.61 **F** |
| Old · setpoint_nl | 673 | 122 | 94.80 / 96.09 P | 95.84 / 97.09 L | 96.29 / 97.09 L | 95.10 / 96.60 **F** |
| Old · former | 117 | 47 | 75.21 / 61.54 P | 83.76 / 70.42 P | 84.62 / 73.24 P | 87.18 / 76.47 P |
| Old · SP Full 2.14 coverage | 32,836 | 2,274 | 98.03 / 98.99 P | 98.58 / 99.27 P | 98.67 / 99.32 P | 98.43 / 99.20 L |
| Old · SP Fast 2.14 coverage | 32,836 | 2,274 | 98.03 / 98.99 P | 98.58 / 99.27 P | 98.67 / 99.32 P | 98.43 / 99.20 L |
| Old · OA v3 shipped coverage | 30,874 | 2,195 | 97.95 / 98.95 P | 98.54 / 99.25 P | 98.63 / 99.29 P | 98.38 / 99.18 L |
| Old · OA 2023 coverage | 48,065 | 3,414 | 97.92 / 98.91 P | 98.54 / 99.24 P | 98.64 / 99.30 P | 98.38 / 99.17 L |
| Old · ROR single coverage | 6,615 | 409 | 98.14 / 99.18 P | 98.65 / 99.40 P | 98.65 / 99.39 P | 98.59 / 99.37 P |
| Old · ROR 2023 coverage | 6,963 | 492 | 98.29 / 99.10 P | 98.74 / 99.32 P | 98.79 / 99.35 P | 98.54 / 99.23 L |
| T2 | 3,278 | 229 | 97.83 / 98.91 P | 98.29 / 99.09 L | 98.29 / 99.08 L | 98.14 / 98.99 L |
| T2 · kept | 3,235 | 208 | 98.27 / 99.12 P | 98.76 / 99.34 L | 98.76 / 99.32 L | 98.64 / 99.25 L |
| Prod | 3,000 | 243 | 97.97 / 99.01 P | 98.43 / 99.23 P | 98.50 / 99.23 P | 98.00 / 99.03 L |
| Prod · kept | 2,958 | 218 | 98.41 / 99.23 P | 98.95 / 99.50 P | 98.99 / 99.48 P | 98.51 / 99.29 L |
| S2 dev | 1,817 | 219 | 96.26 / 97.82 P | 97.19 / 98.35 P | 97.47 / 98.45 P | 97.30 / 98.43 P |
| S2 dev · pdf | 1,066 | 147 | 94.93 / 97.10 P | 96.90 / 98.19 P | 97.28 / 98.28 P | 97.28 / 98.42 P |
| S2 dev · metadata | 751 | 72 | 98.14 / 98.94 P | 97.60 / 98.59 P | 97.74 / 98.73 P | 97.34 / 98.44 P |
| S2 dev · non_latin | 616 | 86 | 95.78 / 97.22 P | 96.59 / 97.69 P | 96.75 / 97.78 P | 96.43 / 97.69 P |
| S2 dev · pdf_non_latin | 304 | 52 | 94.41 / 96.46 P | 96.71 / 97.76 P | 97.04 / 97.75 P | 96.71 / 97.94 P |
| S2 dev · long_pdf | 62 | 24 | 88.71 / 93.72 P | 91.94 / 95.73 P | 91.94 / 95.24 P | 91.94 / 95.73 P |
| S2 dev · multiline_pdf | 189 | 29 | 94.71 / 97.06 L | 98.41 / 99.01 P | 98.41 / 99.01 P | 98.41 / 99.01 P |
| S2 extended | 1,945 | 285 | 93.93 / 96.54 P | 95.06 / 97.21 P | 95.32 / 97.28 P | 95.17 / 97.26 P |
| S2 extended · gold | 1,817 | 219 | 96.26 / 97.82 P | 97.19 / 98.35 P | 97.47 / 98.45 P | 97.30 / 98.43 P |
| S2 extended · knowledge | 106 | 50 | 68.87 / 84.82 P | 70.75 / 86.49 P | 70.75 / 86.05 P | 69.81 / 85.93 P |
| S2 extended · context_empty | 22 | 16 | 22.73 / 0.00 L | 36.36 / 0.00 L | 36.36 / 0.00 L | 40.91 / 0.00 L |

### Four risks to review

Counts below are exact matches. CWTS with at least four distinct required RORs after successor resolution is a diagnostic subset of CWTS. It adds no vote to the 36-slice gate.

| Subset | N | Fast | Balanced | Accurate | Single Qwen | Reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DataCite | 2,795 | 2773 | 2778 | 2781 | 2775 | 2788 (R11) |
| CWTS with ≥4 required RORs | 52 | 40 | 46 | 48 | 48 | 43 (R11) |
| Multiline PDF | 189 | 179 | 186 | 186 | 186 | 182 (SP Fast 2.17) |
| Empty context | 22 | 5 | 8 | 8 | 9 | 8 (SP Fast 2.17) |

**DataCite.** Balanced won 6 and lost 16 rows against R11. Fourteen of its 17 errors were false abstentions. The final list already held all required RORs in 13 of those 14 cases. Twelve of the 14 went to Qwen. The deficit and its paired intervals were identical on the archive, H100 and L40S.

**Multiple organizations and PDF.** Accurate recovered eight net exact matches over Fast on the 52 long organization lists. Fast trailed SP Fast by three rows on multiline PDF. Its paired EM interval covers zero. All required RORs were available in Fast’s final lists on that PDF subset.

**Empty context.** Balanced and Accurate each made false links on 14 of 22 rows. Every preset made at least one false link on this slice with no required positives, giving each zero pooled Link F1. The 22 rows give a limited estimate of abstention quality.

<details>
<summary>Error counts and paired EM differences on the four risks</summary>

A false abstention has a required link and an empty answer. False link counts are rows with at least one disallowed link. An incomplete list misses a required ID at the final reader’s K. Error categories can overlap. Δ is against the reference in the table above.

| Subset | Preset | Errors | False abstentions | False link rows | Incomplete lists | Δ pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DataCite | Fast | 22 | 17 | 4 | 1 | -0.54 [-0.89, -0.18] |
| DataCite | Balanced | 17 | 14 | 3 | 1 | -0.36 [-0.72, -0.04] |
| DataCite | Accurate | 14 | 12 | 2 | 1 | -0.25 [-0.57, +0.07] |
| DataCite | Single Qwen | 20 | 15 | 5 | 1 | -0.47 [-0.82, -0.11] |
| CWTS with ≥4 required RORs | Fast | 12 | 0 | 6 | 3 | -5.77 [-13.46, +1.92] |
| CWTS with ≥4 required RORs | Balanced | 6 | 0 | 3 | 2 | +5.77 [-1.92, +15.38] |
| CWTS with ≥4 required RORs | Accurate | 4 | 0 | 1 | 2 | +9.62 [+0.00, +21.15] |
| CWTS with ≥4 required RORs | Single Qwen | 4 | 0 | 2 | 2 | +9.62 [+1.92, +17.36] |
| Multiline PDF | Fast | 10 | 1 | 5 | 0 | -1.59 [-4.23, +0.53] |
| Multiline PDF | Balanced | 3 | 0 | 1 | 0 | +2.12 [+0.53, +4.23] |
| Multiline PDF | Accurate | 3 | 0 | 1 | 0 | +2.12 [+0.53, +4.23] |
| Multiline PDF | Single Qwen | 3 | 0 | 1 | 0 | +2.12 [+0.53, +4.23] |
| Empty context | Fast | 17 | 0 | 17 | 0 | -13.64 [-31.82, +4.55] |
| Empty context | Balanced | 14 | 0 | 14 | 0 | +0.00 [-22.73, +22.73] |
| Empty context | Accurate | 14 | 0 | 14 | 0 | +0.00 [-22.73, +22.73] |
| Empty context | Single Qwen | 13 | 0 | 13 | 0 | +4.55 [-18.18, +27.27] |

[Underlying counts and F1](../scratch/astra_gate_c/focus.json) · [Subset check](../scratch/astra_gate_c/focus.py)

</details>

<details>
<summary>Scoring rules and reproducibility</summary>

For EM a prediction must contain all required RORs and no ID outside required and optional. Link F1 pools true positives, false positives and misses by row and resolved ROR. Optional-only links are neutral. The scorer applies the benchmark successor map. With no required links and no false positives, Link F1 is 100%. Paired percentile intervals resample rows 2,000 times with seed 0. Macro resampling stays within source. Deltas use unrounded scores.

The unsealed archive recount verified ordered list prefixes, ID coverage and saved predictions for both retr5 variants, then compared point scores, paired deltas, intervals, EM wins and losses, and verdicts against the earlier all-competitor audit. All 12,596 numeric checks and 144 verdicts matched.

[All paired cells and input hashes](../scratch/astra_gate_c/gate1_all.json) · [Recount code](../scratch/astra_gate_c/recount.py) · [Verification log](../scratch/astra_gate_c/recount.log) · [Scorer](../s2aff/v2/eval.py)

</details>

<details>
<summary>All 15 competitors on every covered population · 362 score pairs</summary>

Cells give EM / Link F1 in percent. SP means Setpoint and OA means OpenAlex. R11 and Aug denote the published K12 endpoints. The v0.300 cut column drops the top prediction below 0.50. The public OA ROR-only variant retains only ROR identifiers. Each block omits populations with no covered system in that block.

| Population | R11 | Aug | v0.300 | v0.300 cut | SP Fast 2.17 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old · micro | 98.38 / 99.15 | 98.44 / 99.16 | 74.64 / 82.70 | 75.93 / 83.49 | 97.37 / 98.61 |
| Old · macro | 98.34 / 99.03 | 98.34 / 98.89 | 72.66 / 82.92 | 73.57 / 83.55 | 97.26 / 98.37 |
| Old · `s2aff_gold` | 99.02 / 99.45 | 99.18 / 99.61 | 88.42 / 92.57 | 87.11 / 91.89 | 98.37 / 99.06 |
| Old · `openalex_test_v2` | 98.04 / 98.91 | 98.36 / 99.09 | 73.07 / 81.04 | 74.81 / 82.06 | 97.11 / 98.43 |
| Old · `crossref_2024` | 98.41 / 99.09 | 98.16 / 98.95 | 78.93 / 85.54 | 79.18 / 85.78 | 97.67 / 98.75 |
| Old · `springer_nature_2023` | 99.04 / 99.55 | 98.84 / 99.44 | 82.41 / 88.96 | 82.07 / 89.04 | 97.67 / 98.88 |
| Old · `cwts` | 96.99 / 99.28 | 97.45 / 99.41 | 5.44 / 60.32 | 5.44 / 60.13 | 96.53 / 99.11 |
| Old · `ror_api_logs_2023` | 96.52 / 96.37 | 96.52 / 94.99 | 74.37 / 76.41 | 79.91 / 79.83 | 94.46 / 94.11 |
| Old · `crossref_publisher_2023` | 98.89 / 99.51 | 98.77 / 99.46 | 77.68 / 85.43 | 77.43 / 85.41 | 97.65 / 98.96 |
| Old · `affrodb` | 99.41 / 99.73 | 99.33 / 99.70 | 87.55 / 91.63 | 86.73 / 91.30 | 98.81 / 99.47 |
| Old · `openalex_test_v1` | 98.32 / 99.13 | 98.37 / 99.14 | 73.04 / 81.19 | 75.03 / 82.31 | 97.38 / 98.54 |
| Old · `setpoint_affiliations` | 97.38 / 98.48 | 97.44 / 98.37 | 65.44 / 73.95 | 68.06 / 75.95 | 95.48 / 97.45 |
| Old · `setpoint_datacite` | 99.75 / 99.88 | 99.36 / 99.59 | 92.88 / 95.06 | 93.45 / 95.40 | 98.75 / 99.32 |
| Old · setpoint_nl | 96.73 / 97.65 | 96.73 / 97.28 | 52.60 / 58.99 | 56.61 / 61.62 | 94.06 / 95.95 |
| Old · former | 78.63 / 64.94 | 83.76 / 69.57 | 18.80 / 15.38 | 26.50 / 17.09 | 6.84 / 29.63 |
| Old · SP Full 2.14 coverage | 98.34 / 99.14 | 98.46 / 99.18 | 74.42 / 82.83 | 75.33 / 83.39 | 97.34 / 98.64 |
| Old · SP Fast 2.14 coverage | 98.34 / 99.14 | 98.46 / 99.18 | 74.42 / 82.83 | 75.33 / 83.39 | 97.34 / 98.64 |
| Old · OA v3 shipped coverage | 98.28 / 99.10 | 98.41 / 99.15 | 73.57 / 82.24 | 74.60 / 82.85 | 97.26 / 98.60 |
| Old · OA 2023 coverage | 98.30 / 99.11 | 98.39 / 99.15 | 73.38 / 81.88 | 74.76 / 82.67 | 97.30 / 98.58 |
| Old · ROR single coverage | 98.50 / 99.32 | 98.37 / 99.26 | 70.87 / 82.26 | 70.82 / 82.30 | 97.52 / 98.89 |
| Old · ROR 2023 coverage | 98.68 / 99.31 | 98.56 / 99.18 | 77.38 / 84.82 | 77.65 / 85.05 | 97.36 / 98.67 |
| T2 | 98.41 / 99.17 | 98.14 / 99.04 | 73.67 / 82.40 | 74.59 / 83.05 | 96.92 / 98.45 |
| T2 · kept | 98.79 / 99.35 | 98.49 / 99.19 | 74.16 / 82.78 | 75.12 / 83.48 | 97.47 / 98.74 |
| Prod | 98.10 / 99.03 | 98.40 / 99.21 | 73.93 / 82.26 | 74.87 / 82.81 | 96.57 / 98.18 |
| Prod · kept | 98.65 / 99.33 | 98.88 / 99.47 | 74.54 / 82.86 | 75.35 / 83.29 | 97.16 / 98.50 |
| S2 dev | — | 96.31 / 97.89 | 70.01 / 77.75 | 72.43 / 79.61 | 94.94 / 96.84 |
| S2 dev · pdf | — | 95.97 / 97.68 | 71.76 / 79.59 | 73.73 / 80.81 | 94.47 / 96.36 |
| S2 dev · metadata | — | 96.80 / 98.22 | 67.51 / 74.96 | 70.57 / 77.75 | 95.61 / 97.59 |
| S2 dev · non_latin | — | 95.45 / 96.89 | 62.99 / 68.79 | 67.37 / 72.82 | 93.83 / 95.76 |
| S2 dev · pdf_non_latin | — | 95.07 / 96.59 | 68.09 / 73.66 | 71.38 / 76.25 | 93.42 / 95.08 |
| S2 dev · long_pdf | — | 82.26 / 93.27 | 40.32 / 63.03 | 41.94 / 63.75 | 80.65 / 89.22 |
| S2 dev · multiline_pdf | — | 96.83 / 98.28 | 80.42 / 86.17 | 79.37 / 85.64 | 96.30 / 97.55 |
| S2 extended | — | — | 66.99 / 75.09 | 68.95 / 76.87 | 92.13 / 95.24 |
| S2 extended · gold | — | — | 70.01 / 77.75 | 72.43 / 79.61 | 94.94 / 96.84 |
| S2 extended · knowledge | — | — | 26.42 / 40.18 | 19.81 / 37.70 | 55.66 / 77.24 |
| S2 extended · context_empty | — | — | 13.64 / 0.00 | 18.18 / 0.00 | 36.36 / 0.00 |

| Population | SP Full 2.17 | affro | OA v3 public | OA ROR-only | SP Fast 2.14 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old · micro | 97.64 / 98.78 | 78.04 / 85.62 | 89.32 / 93.99 | 89.32 / 93.99 | — |
| Old · macro | 97.71 / 98.61 | 78.17 / 85.82 | 89.27 / 94.05 | 89.27 / 94.05 | — |
| Old · `s2aff_gold` | 98.86 / 99.45 | 79.77 / 86.63 | 93.31 / 96.23 | 93.31 / 96.23 | 98.04 / 98.90 |
| Old · `openalex_test_v2` | 97.39 / 98.58 | 75.91 / 83.39 | 88.63 / 93.39 | 88.63 / 93.39 | 96.50 / 98.07 |
| Old · `crossref_2024` | 97.67 / 98.78 | 80.77 / 87.08 | 90.88 / 94.77 | 90.88 / 94.77 | 97.21 / 98.49 |
| Old · `springer_nature_2023` | 98.08 / 99.08 | 84.67 / 90.87 | 91.58 / 95.72 | 91.58 / 95.72 | 97.13 / 98.61 |
| Old · `cwts` | 98.84 / 99.73 | 63.77 / 86.10 | 77.66 / 92.41 | 77.66 / 92.41 | 96.30 / 99.06 |
| Old · `ror_api_logs_2023` | 94.78 / 94.73 | 75.32 / 78.02 | 87.82 / 89.39 | 87.82 / 89.39 | 93.20 / 93.00 |
| Old · `crossref_publisher_2023` | 97.92 / 99.07 | 82.10 / 89.29 | 89.01 / 94.44 | 89.01 / 94.44 | 96.57 / 98.56 |
| Old · `affrodb` | 98.67 / 99.37 | 89.70 / 93.72 | 93.48 / 96.57 | 93.48 / 96.57 | 98.15 / 99.13 |
| Old · `openalex_test_v1` | 97.61 / 98.74 | 76.69 / 84.14 | 89.06 / 93.66 | 89.06 / 93.66 | — |
| Old · `setpoint_affiliations` | 96.21 / 97.85 | 59.64 / 70.07 | 84.23 / 90.30 | 84.23 / 90.30 | — |
| Old · `setpoint_datacite` | 98.75 / 99.34 | 91.52 / 94.76 | 96.31 / 97.67 | 96.31 / 97.67 | — |
| Old · setpoint_nl | 94.95 / 96.46 | 32.39 / 22.19 | 79.49 / 84.38 | 79.49 / 84.38 | — |
| Old · former | 5.13 / 28.74 | 41.03 / 28.83 | 22.22 / 27.27 | 22.22 / 27.27 | — |
| Old · SP Full 2.14 coverage | 97.64 / 98.80 | 78.61 / 86.25 | 89.14 / 94.03 | 89.14 / 94.03 | 96.66 / 98.30 |
| Old · SP Fast 2.14 coverage | 97.64 / 98.80 | 78.61 / 86.25 | 89.14 / 94.03 | 89.14 / 94.03 | 96.66 / 98.30 |
| Old · OA v3 shipped coverage | 97.57 / 98.76 | 78.10 / 85.90 | 88.87 / 93.87 | 88.87 / 93.87 | 96.56 / 98.25 |
| Old · OA 2023 coverage | 97.59 / 98.75 | 77.60 / 85.31 | 88.94 / 93.80 | 88.94 / 93.80 | — |
| Old · ROR single coverage | 98.00 / 99.12 | 80.27 / 88.45 | 89.46 / 94.63 | 89.46 / 94.63 | 97.05 / 98.67 |
| Old · ROR 2023 coverage | 97.63 / 98.81 | 81.49 / 88.63 | 88.90 / 94.13 | 88.90 / 94.13 | 96.27 / 98.22 |
| T2 | 97.47 / 98.79 | 75.84 / 84.51 | 86.76 / 92.70 | 86.76 / 92.70 | — |
| T2 · kept | 97.81 / 98.94 | 76.23 / 84.84 | 87.36 / 93.01 | 87.36 / 93.01 | — |
| Prod | 96.90 / 98.51 | 75.03 / 83.97 | 86.47 / 92.30 | 86.47 / 92.30 | — |
| Prod · kept | 97.36 / 98.72 | 75.49 / 84.35 | 86.95 / 92.67 | 86.95 / 92.67 | — |
| S2 dev | 95.21 / 97.28 | 60.43 / 69.06 | 85.53 / 90.94 | 85.53 / 90.94 | — |
| S2 dev · pdf | 95.22 / 97.35 | 62.38 / 70.04 | 85.46 / 90.86 | 85.46 / 90.86 | — |
| S2 dev · metadata | 95.21 / 97.19 | 57.66 / 67.44 | 85.62 / 91.06 | 85.62 / 91.06 | — |
| S2 dev · non_latin | 93.83 / 95.99 | 39.45 / 39.30 | 82.31 / 87.34 | 82.31 / 87.34 | — |
| S2 dev · pdf_non_latin | 94.08 / 96.25 | 47.04 / 51.83 | 81.25 / 86.72 | 81.25 / 86.72 | — |
| S2 dev · long_pdf | 83.87 / 94.01 | 35.48 / 56.22 | 77.42 / 87.76 | 77.42 / 87.76 | — |
| S2 dev · multiline_pdf | 95.77 / 97.30 | 67.72 / 74.51 | 85.19 / 91.58 | 85.19 / 91.58 | — |
| S2 extended | 92.70 / 95.88 | 57.22 / 66.39 | 82.37 / 89.04 | 82.37 / 89.04 | — |
| S2 extended · gold | 95.21 / 97.28 | 60.43 / 69.06 | 85.53 / 90.94 | 85.53 / 90.94 | — |
| S2 extended · knowledge | 57.55 / 79.37 | 7.55 / 27.93 | 38.68 / 65.09 | 38.68 / 65.09 | — |
| S2 extended · context_empty | 54.55 / 0.00 | 31.82 / 0.00 | 31.82 / 0.00 | 31.82 / 0.00 | — |

| Population | SP Full 2.14 | OA v3 shipped | OA 2023 | ROR single | ROR 2023 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old · `s2aff_gold` | 98.69 / 99.37 | — | — | — | — |
| Old · `openalex_test_v2` | 96.76 / 98.24 | 91.79 / 95.62 | 74.72 / 83.54 | — | — |
| Old · `crossref_2024` | 97.14 / 98.54 | 93.00 / 96.34 | 81.69 / 88.95 | 70.20 / 79.66 | — |
| Old · `springer_nature_2023` | 97.54 / 98.82 | 93.57 / 96.97 | 75.60 / 85.30 | 72.25 / 83.13 | — |
| Old · `cwts` | 98.50 / 99.65 | 82.41 / 95.26 | 51.62 / 80.82 | 4.05 / 56.94 | — |
| Old · `ror_api_logs_2023` | 93.67 / 93.99 | 90.66 / 92.32 | 58.23 / 59.09 | — | 67.25 / 63.24 |
| Old · `crossref_publisher_2023` | 96.78 / 98.66 | 92.66 / 96.67 | 79.12 / 88.92 | — | 64.81 / 71.08 |
| Old · `affrodb` | 97.85 / 98.96 | — | — | — | — |
| Old · `openalex_test_v1` | — | — | 74.32 / 83.16 | — | — |
| Old · SP Full 2.14 coverage | 96.93 / 98.47 | — | — | — | — |
| Old · SP Fast 2.14 coverage | 96.93 / 98.47 | — | — | — | — |
| Old · OA v3 shipped coverage | 96.85 / 98.43 | 91.96 / 95.99 | 75.36 / 84.99 | — | — |
| Old · OA 2023 coverage | — | — | 74.99 / 84.36 | — | — |
| Old · ROR single coverage | 97.49 / 98.91 | 91.87 / 96.36 | 75.07 / 85.72 | 62.46 / 76.67 | — |
| Old · ROR 2023 coverage | 96.50 / 98.37 | 92.47 / 96.41 | 77.22 / 87.39 | — | 65.03 / 70.62 |

</details>

<details>
<summary>All 110 negative contrasts with intervals including zero</summary>

A tier can also have a significant loss on the same population. This table includes the remaining negative contrasts in such cells.

| Slice | Preset | Rival | Metric | Astra | Rival score | Δ pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old · micro | Single Qwen | Aug | EM | 98.392 | 98.444 | -0.0513 [-0.1538, +0.0568] |
| Old · macro | Balanced | R11 | F1 | 99.016 | 99.034 | -0.0184 [-0.1428, +0.1028] |
| Old · macro | Single Qwen | R11 | EM | 98.307 | 98.343 | -0.0358 [-0.2413, +0.1714] |
| Old · macro | Single Qwen | R11 | F1 | 98.923 | 99.034 | -0.1107 [-0.2359, +0.0157] |
| Old · macro | Single Qwen | Aug | EM | 98.307 | 98.343 | -0.0363 [-0.2351, +0.1520] |
| Old · `s2aff_gold` | Balanced | R11 | EM | 98.858 | 99.021 | -0.1631 [-1.3051, +0.9788] |
| Old · `s2aff_gold` | Balanced | R11 | F1 | 99.373 | 99.454 | -0.0805 [-0.7750, +0.5416] |
| Old · `s2aff_gold` | Balanced | Aug | EM | 98.858 | 99.184 | -0.3263 [-1.1419, +0.4894] |
| Old · `s2aff_gold` | Balanced | Aug | F1 | 99.373 | 99.609 | -0.2360 [-0.7192, +0.1591] |
| Old · `s2aff_gold` | Balanced | SP Full 2.17 | F1 | 99.373 | 99.449 | -0.0762 [-0.6297, +0.4673] |
| Old · `s2aff_gold` | Accurate | Aug | F1 | 99.529 | 99.609 | -0.0800 [-0.5553, +0.3190] |
| Old · `s2aff_gold` | Single Qwen | R11 | EM | 98.858 | 99.021 | -0.1631 [-1.3051, +0.9788] |
| Old · `s2aff_gold` | Single Qwen | R11 | F1 | 99.374 | 99.454 | -0.0795 [-0.7630, +0.5475] |
| Old · `s2aff_gold` | Single Qwen | Aug | EM | 98.858 | 99.184 | -0.3263 [-1.1419, +0.4894] |
| Old · `s2aff_gold` | Single Qwen | Aug | F1 | 99.374 | 99.609 | -0.2350 [-0.7198, +0.2261] |
| Old · `s2aff_gold` | Single Qwen | SP Full 2.17 | F1 | 99.374 | 99.449 | -0.0752 [-0.6353, +0.4836] |
| Old · `openalex_test_v2` | Single Qwen | Aug | EM | 98.242 | 98.364 | -0.1214 [-0.3296, +0.0694] |
| Old · `openalex_test_v2` | Single Qwen | Aug | F1 | 99.062 | 99.087 | -0.0254 [-0.1356, +0.0800] |
| Old · `springer_nature_2023` | Balanced | R11 | EM | 98.700 | 99.042 | -0.3422 [-0.7187, +0.0342] |
| Old · `springer_nature_2023` | Balanced | R11 | F1 | 99.399 | 99.550 | -0.1510 [-0.3292, +0.0292] |
| Old · `springer_nature_2023` | Balanced | Aug | EM | 98.700 | 98.836 | -0.1369 [-0.4791, +0.2053] |
| Old · `springer_nature_2023` | Balanced | Aug | F1 | 99.399 | 99.445 | -0.0453 [-0.1952, +0.1045] |
| Old · `springer_nature_2023` | Accurate | R11 | EM | 98.768 | 99.042 | -0.2738 [-0.6160, +0.1027] |
| Old · `springer_nature_2023` | Accurate | R11 | F1 | 99.429 | 99.550 | -0.1209 [-0.2984, +0.0435] |
| Old · `springer_nature_2023` | Accurate | Aug | EM | 98.768 | 98.836 | -0.0684 [-0.4107, +0.2738] |
| Old · `springer_nature_2023` | Accurate | Aug | F1 | 99.429 | 99.445 | -0.0153 [-0.1652, +0.1350] |
| Old · `springer_nature_2023` | Single Qwen | R11 | EM | 98.631 | 99.042 | -0.4107 [-0.8214, +0.0342] |
| Old · `springer_nature_2023` | Single Qwen | Aug | EM | 98.631 | 98.836 | -0.2053 [-0.5818, +0.1711] |
| Old · `springer_nature_2023` | Single Qwen | Aug | F1 | 99.339 | 99.445 | -0.1061 [-0.2859, +0.0732] |
| Old · `cwts` | Balanced | SP Full 2.14 | EM | 98.380 | 98.495 | -0.1157 [-1.2731, +1.0417] |
| Old · `cwts` | Balanced | SP Full 2.14 | F1 | 99.599 | 99.651 | -0.0526 [-0.3197, +0.2190] |
| Old · `cwts` | Balanced | SP Full 2.17 | EM | 98.380 | 98.843 | -0.4630 [-1.5046, +0.6944] |
| Old · `cwts` | Balanced | SP Full 2.17 | F1 | 99.599 | 99.732 | -0.1331 [-0.3922, +0.1336] |
| Old · `cwts` | Accurate | SP Full 2.14 | EM | 98.264 | 98.495 | -0.2315 [-1.3889, +0.9259] |
| Old · `cwts` | Accurate | SP Full 2.14 | F1 | 99.572 | 99.651 | -0.0796 [-0.3706, +0.1903] |
| Old · `cwts` | Accurate | SP Full 2.17 | EM | 98.264 | 98.843 | -0.5787 [-1.6204, +0.5787] |
| Old · `cwts` | Accurate | SP Full 2.17 | F1 | 99.572 | 99.732 | -0.1602 [-0.4292, +0.1063] |
| Old · `cwts` | Single Qwen | SP Full 2.17 | EM | 98.727 | 98.843 | -0.1157 [-1.0417, +0.9259] |
| Old · `cwts` | Single Qwen | SP Full 2.17 | F1 | 99.706 | 99.732 | -0.0263 [-0.2642, +0.2165] |
| Old · `ror_api_logs_2023` | Balanced | R11 | EM | 96.361 | 96.519 | -0.1582 [-1.2658, +0.9494] |
| Old · `ror_api_logs_2023` | Balanced | R11 | F1 | 95.793 | 96.367 | -0.5736 [-1.5903, +0.2954] |
| Old · `ror_api_logs_2023` | Balanced | Aug | EM | 96.361 | 96.519 | -0.1582 [-1.4241, +1.1076] |
| Old · `ror_api_logs_2023` | Accurate | R11 | EM | 96.361 | 96.519 | -0.1582 [-1.2658, +0.9494] |
| Old · `ror_api_logs_2023` | Accurate | R11 | F1 | 95.793 | 96.367 | -0.5736 [-1.5903, +0.2954] |
| Old · `ror_api_logs_2023` | Accurate | Aug | EM | 96.361 | 96.519 | -0.1582 [-1.4241, +1.1076] |
| Old · `ror_api_logs_2023` | Single Qwen | R11 | EM | 96.044 | 96.519 | -0.4747 [-1.5823, +0.6329] |
| Old · `ror_api_logs_2023` | Single Qwen | R11 | F1 | 95.502 | 96.367 | -0.8647 [-1.8952, +0.0851] |
| Old · `ror_api_logs_2023` | Single Qwen | Aug | EM | 96.044 | 96.519 | -0.4747 [-1.7405, +0.7911] |
| Old · `crossref_publisher_2023` | Single Qwen | R11 | EM | 98.784 | 98.894 | -0.1106 [-0.4107, +0.1737] |
| Old · `crossref_publisher_2023` | Single Qwen | R11 | F1 | 99.484 | 99.510 | -0.0264 [-0.1547, +0.1083] |
| Old · `affrodb` | Balanced | R11 | EM | 99.333 | 99.407 | -0.0741 [-0.5930, +0.4448] |
| Old · `affrodb` | Balanced | R11 | F1 | 99.701 | 99.735 | -0.0337 [-0.2714, +0.1988] |
| Old · `affrodb` | Single Qwen | R11 | EM | 99.333 | 99.407 | -0.0741 [-0.5930, +0.4448] |
| Old · `affrodb` | Single Qwen | R11 | F1 | 99.701 | 99.735 | -0.0337 [-0.2680, +0.1982] |
| Old · `openalex_test_v1` | Single Qwen | Aug | EM | 98.360 | 98.365 | -0.0058 [-0.2094, +0.1921] |
| Old · `setpoint_affiliations` | Balanced | R11 | EM | 97.157 | 97.380 | -0.2230 [-1.0591, +0.6132] |
| Old · `setpoint_affiliations` | Balanced | R11 | F1 | 98.395 | 98.485 | -0.0898 [-0.5321, +0.3446] |
| Old · `setpoint_affiliations` | Balanced | Aug | EM | 97.157 | 97.436 | -0.2787 [-1.0033, +0.5017] |
| Old · `setpoint_affiliations` | Single Qwen | R11 | EM | 96.600 | 97.380 | -0.7804 [-1.6165, +0.0557] |
| Old · `setpoint_affiliations` | Single Qwen | R11 | F1 | 98.042 | 98.485 | -0.4433 [-0.9073, +0.0256] |
| Old · `setpoint_affiliations` | Single Qwen | Aug | F1 | 98.042 | 98.368 | -0.3268 [-0.7640, +0.1625] |
| Old · `setpoint_datacite` | Accurate | R11 | EM | 99.499 | 99.750 | -0.2504 [-0.5725, +0.0716] |
| Old · `setpoint_datacite` | Accurate | R11 | F1 | 99.751 | 99.876 | -0.1250 [-0.2712, +0.0176] |
| Old · `setpoint_datacite` | Single Qwen | Aug | EM | 99.284 | 99.356 | -0.0716 [-0.3936, +0.2504] |
| Old · setpoint_nl | Balanced | R11 | EM | 95.840 | 96.731 | -0.8915 [-2.5260, +0.7429] |
| Old · setpoint_nl | Balanced | R11 | F1 | 97.089 | 97.653 | -0.5634 [-1.6959, +0.5326] |
| Old · setpoint_nl | Balanced | Aug | EM | 95.840 | 96.731 | -0.8915 [-2.3774, +0.5944] |
| Old · setpoint_nl | Balanced | Aug | F1 | 97.089 | 97.282 | -0.1929 [-1.2330, +0.8583] |
| Old · setpoint_nl | Accurate | R11 | EM | 96.285 | 96.731 | -0.4458 [-1.9316, +1.1887] |
| Old · setpoint_nl | Accurate | R11 | F1 | 97.095 | 97.653 | -0.5579 [-1.7793, +0.5587] |
| Old · setpoint_nl | Accurate | Aug | EM | 96.285 | 96.731 | -0.4458 [-1.7831, +0.8915] |
| Old · setpoint_nl | Accurate | Aug | F1 | 97.095 | 97.282 | -0.1874 [-1.1951, +0.8498] |
| Old · setpoint_nl | Single Qwen | R11 | EM | 95.097 | 96.731 | -1.6345 [-3.2689, +0.0000] |
| Old · setpoint_nl | Single Qwen | R11 | F1 | 96.604 | 97.653 | -1.0488 [-2.2757, +0.0857] |
| Old · setpoint_nl | Single Qwen | Aug | F1 | 96.604 | 97.282 | -0.6783 [-1.7576, +0.3995] |
| Old · SP Full 2.14 coverage | Single Qwen | Aug | EM | 98.432 | 98.462 | -0.0305 [-0.1645, +0.1035] |
| Old · SP Fast 2.14 coverage | Single Qwen | Aug | EM | 98.432 | 98.462 | -0.0305 [-0.1645, +0.1035] |
| Old · OA v3 shipped coverage | Single Qwen | Aug | EM | 98.384 | 98.410 | -0.0259 [-0.1652, +0.1198] |
| Old · OA 2023 coverage | Single Qwen | Aug | EM | 98.375 | 98.394 | -0.0187 [-0.1332, +0.0936] |
| Old · ROR 2023 coverage | Single Qwen | R11 | EM | 98.535 | 98.679 | -0.1436 [-0.4452, +0.1296] |
| Old · ROR 2023 coverage | Single Qwen | R11 | F1 | 99.235 | 99.314 | -0.0790 [-0.2091, +0.0584] |
| Old · ROR 2023 coverage | Single Qwen | Aug | EM | 98.535 | 98.564 | -0.0287 [-0.3016, +0.2298] |
| T2 | Balanced | R11 | EM | 98.292 | 98.414 | -0.1220 [-0.5796, +0.3661] |
| T2 | Balanced | R11 | F1 | 99.092 | 99.166 | -0.0739 [-0.3212, +0.1807] |
| T2 | Accurate | R11 | EM | 98.292 | 98.414 | -0.1220 [-0.5491, +0.3356] |
| T2 | Accurate | R11 | F1 | 99.078 | 99.166 | -0.0882 [-0.3316, +0.1525] |
| T2 | Single Qwen | R11 | EM | 98.139 | 98.414 | -0.2746 [-0.7627, +0.2441] |
| T2 | Single Qwen | R11 | F1 | 98.993 | 99.166 | -0.1733 [-0.4387, +0.0951] |
| T2 | Single Qwen | Aug | F1 | 98.993 | 99.035 | -0.0421 [-0.2978, +0.1987] |
| T2 · kept | Balanced | R11 | EM | 98.764 | 98.794 | -0.0309 [-0.4637, +0.4328] |
| T2 · kept | Balanced | R11 | F1 | 99.336 | 99.353 | -0.0168 [-0.2433, +0.2130] |
| T2 · kept | Accurate | R11 | EM | 98.764 | 98.794 | -0.0309 [-0.4637, +0.4019] |
| T2 · kept | Accurate | R11 | F1 | 99.321 | 99.353 | -0.0311 [-0.2456, +0.1814] |
| T2 · kept | Single Qwen | R11 | EM | 98.640 | 98.794 | -0.1546 [-0.5873, +0.3091] |
| T2 · kept | Single Qwen | R11 | F1 | 99.249 | 99.353 | -0.1032 [-0.3356, +0.1408] |
| Prod | Single Qwen | R11 | EM | 98.000 | 98.100 | -0.1000 [-0.6000, +0.4000] |
| Prod | Single Qwen | R11 | F1 | 99.026 | 99.027 | -0.0012 [-0.2513, +0.2492] |
| Prod | Single Qwen | Aug | EM | 98.000 | 98.400 | -0.4000 [-0.8333, +0.0333] |
| Prod | Single Qwen | Aug | F1 | 99.026 | 99.212 | -0.1860 [-0.4001, +0.0146] |
| Prod · kept | Single Qwen | R11 | EM | 98.513 | 98.648 | -0.1352 [-0.5747, +0.3381] |
| Prod · kept | Single Qwen | R11 | F1 | 99.293 | 99.325 | -0.0327 [-0.2662, +0.2036] |
| Prod · kept | Single Qwen | Aug | EM | 98.513 | 98.884 | -0.3719 [-0.7776, +0.0338] |
| Prod · kept | Single Qwen | Aug | F1 | 99.293 | 99.466 | -0.1733 [-0.3634, +0.0302] |
| S2 dev · multiline_pdf | Fast | SP Fast 2.17 | EM | 94.709 | 96.296 | -1.5873 [-4.2328, +0.5291] |
| S2 dev · multiline_pdf | Fast | SP Fast 2.17 | F1 | 97.059 | 97.549 | -0.4902 [-1.7185, +0.6898] |
| S2 extended · context_empty | Fast | SP Fast 2.17 | EM | 22.727 | 36.364 | -13.6364 [-31.8182, +4.5455] |
| S2 extended · context_empty | Fast | affro | EM | 22.727 | 31.818 | -9.0909 [-36.3636, +18.1818] |
| S2 extended · context_empty | Balanced | SP Full 2.17 | EM | 36.364 | 54.545 | -18.1818 [-36.3636, +0.0000] |
| S2 extended · context_empty | Accurate | SP Full 2.17 | EM | 36.364 | 54.545 | -18.1818 [-36.3636, +0.0000] |
| S2 extended · context_empty | Single Qwen | SP Full 2.17 | EM | 40.909 | 54.545 | -13.6364 [-36.3636, +9.0909] |

</details>

<details>
<summary>Preset trade-offs and paired comparisons with R11, Aug and the v0.300 release</summary>

Each difference is first minus second. Wins and losses count rows that changed EM. Macro counts refer to the same old-test rows, while macro differences give each source equal weight.

| Population | Contrast | Won / lost | EM Δ [95% CI] | F1 Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Old · micro | Balanced − Fast | 547 / 236 | +0.569 [+0.467, +0.666] | +0.312 [+0.259, +0.366] |
| Old · micro | Accurate − Balanced | 106 / 46 | +0.110 [+0.066, +0.156] | +0.055 [+0.033, +0.077] |
| Old · micro | Accurate − Single Qwen | 303 / 152 | +0.276 [+0.198, +0.350] | +0.137 [+0.099, +0.176] |
| Old · macro | Balanced − Fast | 547 / 236 | +0.407 [+0.214, +0.599] | +0.201 [+0.087, +0.322] |
| Old · macro | Accurate − Balanced | 106 / 46 | +0.104 [+0.025, +0.185] | +0.046 [+0.011, +0.081] |
| Old · macro | Accurate − Single Qwen | 303 / 152 | +0.233 [+0.103, +0.360] | +0.138 [+0.072, +0.203] |
| T2 | Balanced − Fast | 31 / 16 | +0.458 [+0.061, +0.854] | +0.184 [-0.028, +0.385] |
| T2 | Accurate − Balanced | 4 / 4 | +0.000 [-0.183, +0.183] | -0.014 [-0.100, +0.070] |
| T2 | Accurate − Single Qwen | 17 / 12 | +0.153 [-0.153, +0.488] | +0.085 [-0.072, +0.242] |
| T2 · kept | Balanced − Fast | 28 / 12 | +0.495 [+0.124, +0.896] | +0.217 [+0.029, +0.410] |
| T2 · kept | Accurate − Balanced | 3 / 3 | +0.000 [-0.155, +0.155] | -0.014 [-0.087, +0.058] |
| T2 · kept | Accurate − Single Qwen | 14 / 10 | +0.124 [-0.185, +0.433] | +0.072 [-0.086, +0.220] |
| Prod | Balanced − Fast | 25 / 11 | +0.467 [+0.067, +0.867] | +0.215 [+0.030, +0.412] |
| Prod | Accurate − Balanced | 4 / 2 | +0.067 [-0.100, +0.233] | +0.000 [-0.092, +0.091] |
| Prod | Accurate − Single Qwen | 22 / 7 | +0.500 [+0.166, +0.867] | +0.201 [+0.031, +0.370] |
| Prod · kept | Balanced − Fast | 24 / 8 | +0.541 [+0.169, +0.947] | +0.266 [+0.093, +0.459] |
| Prod · kept | Accurate − Balanced | 3 / 2 | +0.034 [-0.101, +0.203] | -0.016 [-0.096, +0.063] |
| Prod · kept | Accurate − Single Qwen | 19 / 5 | +0.473 [+0.135, +0.811] | +0.189 [+0.047, +0.345] |
| S2 dev | Balanced − Fast | 32 / 15 | +0.936 [+0.220, +1.651] | +0.525 [+0.088, +0.964] |
| S2 dev | Accurate − Balanced | 5 / 0 | +0.275 [+0.055, +0.550] | +0.108 [-0.032, +0.267] |
| S2 dev | Accurate − Single Qwen | 8 / 5 | +0.165 [-0.220, +0.550] | +0.025 [-0.198, +0.247] |

| Population | Astra | Rival | Won / lost | EM Δ [95% CI] | F1 Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old · micro | Fast | R11 | 451 / 662 | -0.386 [-0.504, -0.269] | -0.208 [-0.271, -0.145] |
| Old · micro | Fast | Aug | 412 / 660 | -0.454 [-0.569, -0.339] | -0.221 [-0.284, -0.162] |
| Old · micro | Fast | v0.300 | 13160 / 406 | +23.352 [+22.995, +23.724] | +16.240 [+15.982, +16.504] |
| Old · micro | Balanced | R11 | 524 / 424 | +0.183 [+0.077, +0.287] | +0.104 [+0.045, +0.163] |
| Old · micro | Balanced | Aug | 456 / 393 | +0.115 [+0.015, +0.216] | +0.091 [+0.035, +0.145] |
| Old · micro | Balanced | v0.300 | 13347 / 282 | +23.922 [+23.563, +24.299] | +16.552 [+16.300, +16.816] |
| Old · micro | Accurate | R11 | 526 / 366 | +0.293 [+0.187, +0.399] | +0.159 [+0.103, +0.215] |
| Old · micro | Accurate | Aug | 470 / 347 | +0.225 [+0.125, +0.326] | +0.146 [+0.092, +0.198] |
| Old · micro | Accurate | v0.300 | 13376 / 251 | +24.031 [+23.662, +24.407] | +16.607 [+16.351, +16.869] |
| Old · micro | Single Qwen | R11 | 529 / 520 | +0.016 [-0.097, +0.130] | +0.022 [-0.041, +0.081] |
| Old · micro | Single Qwen | Aug | 437 / 465 | -0.051 [-0.154, +0.057] | +0.009 [-0.049, +0.066] |
| Old · micro | Single Qwen | v0.300 | 13318 / 344 | +23.755 [+23.400, +24.129] | +16.471 [+16.212, +16.738] |
| Old · macro | Fast | R11 | 451 / 662 | -0.314 [-0.523, -0.115] | -0.219 [-0.337, -0.102] |
| Old · macro | Fast | Aug | 412 / 660 | -0.315 [-0.528, -0.116] | -0.070 [-0.229, +0.111] |
| Old · macro | Fast | v0.300 | 13160 / 406 | +25.371 [+24.834, +25.902] | +15.898 [+15.469, +16.340] |
| Old · macro | Balanced | R11 | 524 / 424 | +0.093 [-0.106, +0.296] | -0.018 [-0.143, +0.103] |
| Old · macro | Balanced | Aug | 456 / 393 | +0.093 [-0.100, +0.283] | +0.130 [-0.006, +0.284] |
| Old · macro | Balanced | v0.300 | 13347 / 282 | +25.779 [+25.223, +26.320] | +16.099 [+15.670, +16.546] |
| Old · macro | Accurate | R11 | 526 / 366 | +0.197 [-0.004, +0.401] | +0.028 [-0.097, +0.144] |
| Old · macro | Accurate | Aug | 470 / 347 | +0.197 [+0.021, +0.383] | +0.176 [+0.040, +0.330] |
| Old · macro | Accurate | v0.300 | 13376 / 251 | +25.883 [+25.299, +26.439] | +16.145 [+15.721, +16.590] |
| Old · macro | Single Qwen | R11 | 529 / 520 | -0.036 [-0.241, +0.171] | -0.111 [-0.236, +0.016] |
| Old · macro | Single Qwen | Aug | 437 / 465 | -0.036 [-0.235, +0.152] | +0.038 [-0.096, +0.189] |
| Old · macro | Single Qwen | v0.300 | 13318 / 344 | +25.650 [+25.105, +26.190] | +16.006 [+15.575, +16.455] |
| T2 | Fast | R11 | 27 / 46 | -0.580 [-1.098, -0.061] | -0.258 [-0.519, -0.003] |
| T2 | Fast | Aug | 29 / 39 | -0.305 [-0.793, +0.183] | -0.127 [-0.365, +0.128] |
| T2 | Fast | v0.300 | 815 / 23 | +24.161 [+22.605, +25.717] | +16.504 [+15.424, +17.550] |
| T2 | Balanced | R11 | 30 / 34 | -0.122 [-0.580, +0.366] | -0.074 [-0.321, +0.181] |
| T2 | Balanced | Aug | 30 / 25 | +0.153 [-0.305, +0.549] | +0.057 [-0.170, +0.288] |
| T2 | Balanced | v0.300 | 822 / 15 | +24.619 [+23.124, +26.144] | +16.689 [+15.620, +17.758] |
| T2 | Accurate | R11 | 27 / 31 | -0.122 [-0.549, +0.336] | -0.088 [-0.332, +0.152] |
| T2 | Accurate | Aug | 29 / 24 | +0.153 [-0.275, +0.610] | +0.043 [-0.198, +0.273] |
| T2 | Accurate | v0.300 | 822 / 15 | +24.619 [+23.124, +26.144] | +16.674 [+15.603, +17.747] |
| T2 | Single Qwen | R11 | 30 / 39 | -0.275 [-0.763, +0.244] | -0.173 [-0.439, +0.095] |
| T2 | Single Qwen | Aug | 31 / 31 | +0.000 [-0.458, +0.458] | -0.042 [-0.298, +0.199] |
| T2 | Single Qwen | v0.300 | 819 / 17 | +24.466 [+22.971, +25.991] | +16.589 [+15.515, +17.672] |
| T2 · kept | Fast | R11 | 23 / 40 | -0.526 [-0.989, -0.031] | -0.234 [-0.472, -0.001] |
| T2 · kept | Fast | Aug | 23 / 30 | -0.216 [-0.649, +0.247] | -0.073 [-0.291, +0.155] |
| T2 · kept | Fast | v0.300 | 798 / 18 | +24.111 [+22.658, +25.596] | +16.340 [+15.236, +17.415] |
| T2 · kept | Balanced | R11 | 26 / 27 | -0.031 [-0.464, +0.433] | -0.017 [-0.243, +0.213] |
| T2 · kept | Balanced | Aug | 26 / 17 | +0.278 [-0.124, +0.680] | +0.144 [-0.059, +0.333] |
| T2 · kept | Balanced | v0.300 | 805 / 9 | +24.606 [+23.152, +26.121] | +16.557 [+15.470, +17.631] |
| T2 · kept | Accurate | R11 | 24 / 25 | -0.031 [-0.464, +0.402] | -0.031 [-0.246, +0.181] |
| T2 · kept | Accurate | Aug | 25 / 16 | +0.278 [-0.124, +0.680] | +0.130 [-0.072, +0.331] |
| T2 · kept | Accurate | v0.300 | 805 / 9 | +24.606 [+23.152, +26.121] | +16.542 [+15.458, +17.617] |
| T2 · kept | Single Qwen | R11 | 26 / 31 | -0.155 [-0.587, +0.309] | -0.103 [-0.336, +0.141] |
| T2 · kept | Single Qwen | Aug | 28 / 23 | +0.155 [-0.278, +0.587] | +0.058 [-0.160, +0.287] |
| T2 · kept | Single Qwen | v0.300 | 804 / 12 | +24.482 [+23.060, +25.997] | +16.470 [+15.369, +17.544] |
| Prod | Fast | R11 | 31 / 35 | -0.133 [-0.667, +0.400] | -0.015 [-0.263, +0.248] |
| Prod | Fast | Aug | 18 / 31 | -0.433 [-0.867, +0.033] | -0.200 [-0.426, +0.017] |
| Prod | Fast | v0.300 | 738 / 17 | +24.033 [+22.467, +25.600] | +16.749 [+15.606, +17.825] |
| Prod | Balanced | R11 | 30 / 20 | +0.333 [-0.133, +0.767] | +0.200 [-0.018, +0.436] |
| Prod | Balanced | Aug | 15 / 14 | +0.033 [-0.300, +0.400] | +0.015 [-0.169, +0.199] |
| Prod | Balanced | v0.300 | 745 / 10 | +24.500 [+22.933, +26.067] | +16.963 [+15.849, +18.054] |
| Prod | Accurate | R11 | 31 / 19 | +0.400 [-0.034, +0.834] | +0.200 [-0.032, +0.433] |
| Prod | Accurate | Aug | 16 / 13 | +0.100 [-0.233, +0.467] | +0.015 [-0.172, +0.203] |
| Prod | Accurate | v0.300 | 746 / 9 | +24.567 [+23.000, +26.133] | +16.963 [+15.842, +18.053] |
| Prod | Single Qwen | R11 | 29 / 32 | -0.100 [-0.600, +0.400] | -0.001 [-0.251, +0.249] |
| Prod | Single Qwen | Aug | 15 / 27 | -0.400 [-0.833, +0.033] | -0.186 [-0.400, +0.015] |
| Prod | Single Qwen | v0.300 | 739 / 17 | +24.067 [+22.500, +25.633] | +16.762 [+15.637, +17.893] |
| Prod · kept | Fast | R11 | 24 / 31 | -0.237 [-0.710, +0.270] | -0.094 [-0.333, +0.142] |
| Prod · kept | Fast | Aug | 14 / 28 | -0.473 [-0.913, -0.034] | -0.235 [-0.462, -0.015] |
| Prod · kept | Fast | v0.300 | 718 / 12 | +23.867 [+22.211, +25.389] | +16.366 [+15.272, +17.446] |
| Prod · kept | Balanced | R11 | 24 / 15 | +0.304 [-0.101, +0.744] | +0.172 [-0.034, +0.391] |
| Prod · kept | Balanced | Aug | 13 / 11 | +0.068 [-0.270, +0.406] | +0.031 [-0.140, +0.200] |
| Prod · kept | Balanced | v0.300 | 726 / 4 | +24.408 [+22.819, +25.963] | +16.632 [+15.552, +17.732] |
| Prod · kept | Accurate | R11 | 24 / 14 | +0.338 [-0.068, +0.745] | +0.156 [-0.050, +0.376] |
| Prod · kept | Accurate | Aug | 13 / 10 | +0.101 [-0.203, +0.439] | +0.015 [-0.158, +0.189] |
| Prod · kept | Accurate | v0.300 | 727 / 4 | +24.442 [+22.853, +25.997] | +16.616 [+15.521, +17.716] |
| Prod · kept | Single Qwen | R11 | 22 / 26 | -0.135 [-0.575, +0.338] | -0.033 [-0.266, +0.204] |
| Prod · kept | Single Qwen | Aug | 12 / 23 | -0.372 [-0.778, +0.034] | -0.173 [-0.363, +0.030] |
| Prod · kept | Single Qwen | v0.300 | 720 / 11 | +23.969 [+22.379, +25.525] | +16.428 [+15.341, +17.524] |
| S2 dev | Fast | Aug | 29 / 30 | -0.055 [-0.881, +0.826] | -0.071 [-0.607, +0.447] |
| S2 dev | Fast | v0.300 | 490 / 13 | +26.252 [+24.106, +28.398] | +20.073 [+18.461, +21.745] |
| S2 dev | Balanced | Aug | 34 / 18 | +0.881 [+0.110, +1.651] | +0.455 [-0.022, +0.938] |
| S2 dev | Balanced | v0.300 | 501 / 7 | +27.188 [+25.041, +29.279] | +20.599 [+18.945, +22.301] |
| S2 dev | Accurate | Aug | 36 / 15 | +1.156 [+0.385, +1.926] | +0.562 [+0.063, +1.077] |
| S2 dev | Accurate | v0.300 | 505 / 6 | +27.463 [+25.371, +29.556] | +20.706 [+19.103, +22.364] |
| S2 dev | Single Qwen | Aug | 34 / 16 | +0.991 [+0.275, +1.706] | +0.537 [+0.063, +1.017] |
| S2 dev | Single Qwen | v0.300 | 503 / 7 | +27.298 [+25.205, +29.389] | +20.681 [+19.017, +22.384] |

</details>

<details>
<summary>Plain retr5 versus +rr and individual seed checks</summary>

EM / Link F1 use the same H2 readers. Deltas show +rr minus plain. Only +rr is the requested serving candidate. On S2 dev, plain retrieval is numerically better for all four presets.

| Population | Preset | Plain | +rr | EM Δ [95% CI] | F1 Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old · micro | Fast | 97.969 / 98.929 | 97.990 / 98.942 | +0.020 [+0.002, +0.040] | +0.014 [+0.002, +0.027] |
| Old · micro | Balanced | 98.550 / 99.245 | 98.559 / 99.255 | +0.009 [-0.005, +0.026] | +0.010 [-0.006, +0.028] |
| Old · micro | Accurate | 98.656 / 99.297 | 98.669 / 99.310 | +0.013 [-0.004, +0.029] | +0.013 [-0.003, +0.031] |
| Old · micro | Single Qwen | 98.385 / 99.167 | 98.392 / 99.173 | +0.007 [+0.000, +0.016] | +0.006 [-0.005, +0.019] |
| Old · macro | Fast | 98.011 / 98.823 | 98.028 / 98.815 | +0.018 [-0.006, +0.053] | -0.007 [-0.037, +0.022] |
| Old · macro | Balanced | 98.426 / 99.041 | 98.436 / 99.016 | +0.010 [-0.018, +0.049] | -0.026 [-0.098, +0.023] |
| Old · macro | Accurate | 98.529 / 99.086 | 98.540 / 99.062 | +0.011 [-0.017, +0.051] | -0.025 [-0.097, +0.024] |
| Old · macro | Single Qwen | 98.305 / 98.955 | 98.307 / 98.923 | +0.002 [-0.000, +0.005] | -0.031 [-0.097, +0.005] |
| T2 | Fast | 97.895 / 98.937 | 97.834 / 98.908 | -0.061 [-0.153, +0.000] | -0.029 [-0.072, +0.000] |
| T2 | Balanced | 98.322 / 99.107 | 98.292 / 99.092 | -0.031 [-0.122, +0.061] | -0.015 [-0.071, +0.028] |
| T2 | Accurate | 98.322 / 99.092 | 98.292 / 99.078 | -0.031 [-0.092, +0.000] | -0.014 [-0.044, +0.000] |
| T2 | Single Qwen | 98.139 / 98.993 | 98.139 / 98.993 | +0.000 [-0.092, +0.092] | -0.000 [-0.043, +0.042] |
| T2 · kept | Fast | 98.331 / 99.148 | 98.269 / 99.119 | -0.062 [-0.155, +0.000] | -0.029 [-0.073, +0.000] |
| T2 · kept | Balanced | 98.794 / 99.351 | 98.764 / 99.336 | -0.031 [-0.124, +0.062] | -0.015 [-0.059, +0.029] |
| T2 · kept | Accurate | 98.794 / 99.336 | 98.764 / 99.321 | -0.031 [-0.093, +0.000] | -0.015 [-0.044, +0.000] |
| T2 · kept | Single Qwen | 98.640 / 99.250 | 98.640 / 99.249 | +0.000 [-0.093, +0.093] | -0.000 [-0.044, +0.043] |
| Prod | Fast | 97.933 / 98.996 | 97.967 / 99.012 | +0.033 [-0.067, +0.167] | +0.016 [-0.032, +0.076] |
| Prod | Balanced | 98.433 / 99.227 | 98.433 / 99.227 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Prod | Accurate | 98.533 / 99.243 | 98.500 / 99.227 | -0.033 [-0.100, +0.000] | -0.016 [-0.047, +0.000] |
| Prod | Single Qwen | 98.000 / 99.026 | 98.000 / 99.026 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Prod · kept | Fast | 98.377 / 99.215 | 98.411 / 99.231 | +0.034 [-0.068, +0.169] | +0.016 [-0.032, +0.078] |
| Prod · kept | Balanced | 98.952 / 99.497 | 98.952 / 99.497 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Prod · kept | Accurate | 98.986 / 99.481 | 98.986 / 99.481 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Prod · kept | Single Qwen | 98.513 / 99.293 | 98.513 / 99.293 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| S2 dev | Fast | 96.533 / 98.044 | 96.258 / 97.822 | -0.275 [-0.660, +0.110] | -0.222 [-0.422, -0.027] |
| S2 dev | Balanced | 97.358 / 98.429 | 97.193 / 98.347 | -0.165 [-0.440, +0.055] | -0.082 [-0.223, +0.055] |
| S2 dev | Accurate | 97.578 / 98.565 | 97.468 / 98.455 | -0.110 [-0.275, +0.000] | -0.110 [-0.225, -0.027] |
| S2 dev | Single Qwen | 97.358 / 98.428 | 97.303 / 98.429 | -0.055 [-0.220, +0.110] | +0.001 [-0.108, +0.110] |

Standalone reader EM on certified +rr lists. Pairs average probabilities before the cutoff. The seed rule selects 20261216 for every one-seed stage. The mmBERT pair and the standalone Qwen pair are diagnostics.

| Population | mm16 | mm17 | mm pair | qw16 | qw17 | Q pair | qw17 − qw16 [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old · micro | 97.990 | 97.847 | 98.085 | 98.392 | 98.522 | 98.632 | +0.130 [+0.044, +0.214] |
| Old · macro | 98.028 | 97.811 | 98.059 | 98.307 | 98.486 | 98.511 | +0.179 [+0.045, +0.314] |
| T2 | 97.834 | 97.895 | 98.017 | 98.139 | 98.261 | 98.322 | +0.122 [-0.214, +0.488] |
| T2 · kept | 98.269 | 98.300 | 98.362 | 98.640 | 98.702 | 98.825 | +0.062 [-0.247, +0.371] |
| Prod | 97.967 | 97.833 | 98.033 | 98.000 | 98.267 | 98.267 | +0.267 [-0.100, +0.667] |
| Prod · kept | 98.411 | 98.310 | 98.513 | 98.513 | 98.648 | 98.715 | +0.135 [-0.203, +0.473] |
| S2 dev | 96.258 | 96.203 | 96.258 | 97.303 | 97.468 | 97.633 | +0.165 [-0.330, +0.715] |

</details>

<details>
<summary>Identical K12 lists for R11, Aug and the certified Qwen readers</summary>

These controls isolate the reader. Every candidate and rank matches on the 60,894 rows where R11 exists. All rows use the same 0.50 decision rule. Pair denotes the mean of the two Qwen probabilities at each rank. It scores every row and differs from the Accurate cascade.

**Round 4 SPECTER3 lists, EM %**

| Population | R11 | Aug | qw16 | qw17 | Pair | Pair − R11 [95% CI] | Pair − Aug [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old · micro | 98.376 | 98.380 | 98.391 | 98.449 | 98.623 | +0.247 [+0.143, +0.352] | +0.244 [+0.143, +0.341] |
| Old · macro | 98.343 | 98.290 | 98.312 | 98.364 | 98.466 | +0.123 [-0.057, +0.310] | +0.175 [-0.032, +0.376] |
| T2 | 98.414 | 98.353 | 98.170 | 98.261 | 98.414 | +0.000 [-0.428, +0.458] | +0.061 [-0.366, +0.488] |
| T2 · kept | 98.794 | 98.702 | 98.640 | 98.702 | 98.887 | +0.093 [-0.309, +0.495] | +0.185 [-0.185, +0.587] |
| Prod | 98.100 | 98.100 | 97.867 | 98.200 | 98.300 | +0.200 [-0.267, +0.667] | +0.200 [-0.233, +0.667] |
| Prod · kept | 98.648 | 98.715 | 98.479 | 98.580 | 98.749 | +0.101 [-0.338, +0.541] | +0.034 [-0.372, +0.439] |
| S2 dev | — | 96.258 | 97.138 | 97.358 | 97.468 | — | +1.211 [+0.550, +1.981] |

**Certified round 5 +rr lists, EM %**

| Population | Aug | qw16 | Pair | qw16 − Aug [95% CI] | Pair − Aug [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old · micro | 98.391 | 98.392 | 98.632 | +0.002 [-0.097, +0.104] | +0.242 [+0.141, +0.337] |
| Old · macro | 98.251 | 98.307 | 98.511 | +0.056 [-0.153, +0.256] | +0.259 [+0.072, +0.444] |
| T2 | 98.170 | 98.139 | 98.322 | -0.031 [-0.488, +0.427] | +0.153 [-0.275, +0.610] |
| T2 · kept | 98.609 | 98.640 | 98.825 | +0.031 [-0.402, +0.495] | +0.216 [-0.216, +0.649] |
| Prod | 98.200 | 98.000 | 98.267 | -0.200 [-0.633, +0.234] | +0.067 [-0.367, +0.500] |
| Prod · kept | 98.749 | 98.513 | 98.715 | -0.237 [-0.642, +0.203] | -0.034 [-0.406, +0.372] |
| S2 dev | 96.423 | 97.303 | 97.633 | +0.881 [+0.165, +1.596] | +1.211 [+0.550, +1.981] |

The [archived R11 audit](../scratch/scoring/RECONCILIATION.md) explains the earlier discrepancy. The same 53,729 correct answers give 98.376% row-weighted and 98.343% equal-source accuracy. The previous summary also rounded before averaging. No constant correction was applied. See the [K12 paired recount](../scratch/astra_gate_c/paired_final.json).

</details>

<details>
<summary>H1 versus no S2 · historical sensitivity only</summary>

Historically, the three-seed mean favored H1 over no S2 on all four primary suites, with both plain lists and +rr. On +rr the EM gains reach +0.133 pp old micro, +0.112 macro and +0.440 on S2 dev. The mean-difference intervals for `setpoint_nl`, PDF and non-Latin cross zero. Those +rr slices also favor the first two H1 seeds as a pair, with intervals spanning zero. These external comparisons used a cohort containing T041070. The approved H2 amendment superseded both arms.

The first two score columns show EM mean ± sample SD across seeds 20261216–18. Pair columns average the probabilities of seeds 16 and 17 before thresholding. Both deltas subtract the no-S2 result. The 2,000 bootstrap draws resample rows jointly across seeds. [Historical score pins](../scratch/readers/historical_h1.json).

| Population | No S2 | H1 | Mean Δ [95% CI] | No S2 pair | H1 pair | Pair Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old · micro +rr | 98.356 ± 0.060 | 98.489 ± 0.023 | +0.133 [+0.083, +0.184] | 98.550 | 98.654 | +0.104 [+0.033, +0.176] |
| Old · macro +rr | 98.308 ± 0.051 | 98.420 ± 0.018 | +0.112 [+0.021, +0.199] | 98.496 | 98.595 | +0.099 [-0.014, +0.210] |
| Old · setpoint_nl +rr | 96.087 ± 0.309 | 96.285 ± 0.393 | +0.198 [-0.545, +0.942] | 96.137 | 96.434 | +0.297 [-0.594, +1.337] |
| Old · former +rr | 82.051 ± 0.855 | 86.040 ± 1.306 | +3.989 [+0.563, +7.692] | 81.197 | 86.325 | +5.128 [+1.709, +9.402] |
| T2 +rr | 98.159 ± 0.123 | 98.373 ± 0.070 | +0.214 [+0.010, +0.407] | 98.383 | 98.414 | +0.031 [-0.244, +0.305] |
| T2 · kept +rr | 98.609 ± 0.142 | 98.846 ± 0.064 | +0.237 [+0.041, +0.422] | 98.794 | 98.856 | +0.062 [-0.185, +0.340] |
| Prod +rr | 98.111 ± 0.019 | 98.178 ± 0.126 | +0.067 [-0.122, +0.267] | 98.300 | 98.433 | +0.133 [-0.200, +0.467] |
| Prod · kept +rr | 98.569 ± 0.020 | 98.648 ± 0.117 | +0.079 [-0.113, +0.259] | 98.715 | 98.918 | +0.203 [-0.101, +0.507] |
| S2 dev +rr | 96.698 ± 0.191 | 97.138 ± 0.146 | +0.440 [+0.037, +0.844] | 96.863 | 97.248 | +0.385 [-0.110, +0.936] |
| S2 dev · pdf +rr | 96.248 ± 0.430 | 96.748 ± 0.271 | +0.500 [-0.063, +1.126] | 96.435 | 97.092 | +0.657 [-0.094, +1.501] |
| S2 dev · non_latin +rr | 95.400 ± 0.187 | 95.996 ± 0.248 | +0.595 [-0.271, +1.569] | 95.455 | 96.266 | +0.812 [-0.162, +1.948] |
| Old · micro plain | 98.343 ± 0.060 | 98.477 ± 0.025 | +0.134 [+0.081, +0.187] | 98.537 | 98.645 | +0.108 [+0.037, +0.181] |
| Old · macro plain | 98.307 ± 0.054 | 98.423 ± 0.014 | +0.117 [+0.026, +0.210] | 98.483 | 98.597 | +0.114 [-0.001, +0.227] |
| Old · setpoint_nl plain | 96.137 ± 0.393 | 96.384 ± 0.309 | +0.248 [-0.495, +0.991] | 95.988 | 96.582 | +0.594 [-0.446, +1.634] |
| Old · former plain | 82.336 ± 0.493 | 86.040 ± 1.306 | +3.704 [-0.000, +7.407] | 81.197 | 86.325 | +5.128 [+1.709, +9.402] |
| T2 plain | 98.180 ± 0.127 | 98.363 ± 0.064 | +0.183 [-0.020, +0.386] | 98.383 | 98.414 | +0.031 [-0.244, +0.305] |
| T2 · kept plain | 98.630 ± 0.146 | 98.836 ± 0.071 | +0.206 [+0.010, +0.392] | 98.794 | 98.856 | +0.062 [-0.185, +0.340] |
| Prod plain | 98.144 ± 0.019 | 98.211 ± 0.158 | +0.067 [-0.133, +0.278] | 98.333 | 98.467 | +0.133 [-0.200, +0.467] |
| Prod · kept plain | 98.603 ± 0.039 | 98.682 ± 0.147 | +0.079 [-0.113, +0.259] | 98.749 | 98.952 | +0.203 [-0.101, +0.507] |
| S2 dev plain | 96.716 ± 0.127 | 97.101 ± 0.222 | +0.385 [-0.018, +0.771] | 96.753 | 97.248 | +0.495 [-0.055, +1.046] |
| S2 dev · pdf plain | 96.279 ± 0.195 | 96.685 ± 0.391 | +0.407 [-0.125, +0.969] | 96.248 | 97.092 | +0.844 [+0.000, +1.689] |
| S2 dev · non_latin plain | 95.292 ± 0.162 | 95.942 ± 0.430 | +0.649 [-0.164, +1.569] | 95.455 | 96.266 | +0.812 [-0.162, +1.948] |

</details>

<details>
<summary>Recipe and challenger decisions</summary>

The [v2.2 ablation](../../../exp_neon/v22_final_ablation/REPORT.md) selected Arm 2 for both backbones. Its unrounded mean improvement was +0.0625 pp for mmBERT and +0.1760 for Qwen. Qwen Arm 3 failed the old-micro veto with −0.123 [−0.214, −0.031]. Only the recipe carried forward. Both backbones were trained anew using corrected rankings and pseudo-labels. [Arm decision evidence](../scratch/readers/report/evidence.md).

The v2.3 readers were compared at K8 and K12 on the same 62,711 certified +rr lists, with each prediction file checked against its archived digest. The challenger had to clear a positive lower bound on the equal-weight Balanced mean over old micro, T2 kept, production kept and S2 dev, with no negative upper bound on any of those suites. All three available contrasts include zero. Only seed 16 was trained, so an Accurate comparison is unavailable.

| Population | Astra B | v2.3 B | Fast Δ [95% CI] | Balanced Δ [95% CI] | Single Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old · micro | 98.559 | 98.541 | -0.031 [-0.125, +0.062] | -0.018 [-0.097, +0.060] | +0.000 [-0.088, +0.088] |
| Old · macro | 98.436 | 98.414 | -0.117 [-0.304, +0.057] | -0.022 [-0.173, +0.125] | -0.021 [-0.181, +0.137] |
| T2 | 98.292 | 98.536 | +0.092 [-0.306, +0.519] | +0.244 [-0.061, +0.550] | +0.061 [-0.244, +0.366] |
| T2 · kept | 98.764 | 98.980 | +0.062 [-0.310, +0.464] | +0.216 [-0.062, +0.495] | +0.031 [-0.247, +0.309] |
| Prod | 98.433 | 98.267 | -0.467 [-0.933, +0.000] | -0.167 [-0.500, +0.200] | +0.100 [-0.233, +0.467] |
| Prod · kept | 98.952 | 98.817 | -0.270 [-0.710, +0.169] | -0.135 [-0.439, +0.169] | +0.034 [-0.270, +0.372] |
| S2 dev | 97.193 | 97.413 | +0.220 [-0.387, +0.881] | +0.220 [-0.330, +0.771] | +0.330 [-0.220, +0.881] |
| Four-suite mean | — | — | -0.005 [-0.228, +0.202] | +0.071 [-0.109, +0.245] | +0.099 [-0.083, +0.271] |

Deltas are v2.3 minus Astra in EM points. B denotes Balanced. The [paired reader check](../scratch/astra_gate_c/v23.json) and the [separate retrieval study](../../../exp_neon/v23_enrichment_train/REPORT.md) support keeping retr5 and v1 cards. v25a, v25b and adaptive K were excluded by the project decision.

</details>

## End-to-end performance

Each measured row covers the same 62,711 inputs on one GPU. Gain compares graph throughput to the eager job for that preset. Latencies include every singleton, including routed rows. Peak and reserved are PyTorch CUDA allocator maxima in GiB. They exclude memory outside that allocator.

### H100

| Preset | Mode | Lists/s | Gain | p50 ms | p95 ms | p99 ms | Peak GiB | Reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | Eager | 341.5 | — | 43.78 | 50.78 | 74.36 | 4.36 | 4.40 |
| Fast | Graphs | 498.9 | +46.1% | 26.39 | 28.25 | 45.49 | 4.66 | 5.96 |
| Balanced | Eager | 194.4 | — | 51.10 | 81.41 | 99.49 | 7.57 | 7.62 |
| Balanced | Graphs | 376.5 | +93.7% | 26.42 | 41.40 | 46.07 | 8.02 | 9.97 |
| Accurate | Eager | 168.0 | — | 49.02 | 101.90 | 111.48 | 10.77 | 10.82 |
| Accurate | Graphs | 317.7 | +89.1% | 25.20 | 50.96 | 54.88 | 11.38 | 13.96 |
| Single Qwen | Eager | **pending** | — | — | — | — | — | — |
| Single Qwen | Graphs | **pending** | — | — | — | — | — | — |

### L40S

| Preset | Mode | Lists/s | Gain | p50 ms | p95 ms | p99 ms | Peak GiB | Reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | Eager | 220.9 | — | 68.71 | 122.65 | 185.30 | 4.36 | 4.43 |
| Fast | Graphs | 354.4 | +60.4% | 39.11 | 41.25 | 69.22 | 4.66 | 5.96 |
| Balanced | Eager | 157.8 | — | 66.27 | 108.21 | 125.60 | 7.56 | 7.63 |
| Balanced | Graphs | 251.6 | +59.5% | 39.14 | 65.72 | 70.01 | 8.02 | 9.97 |
| Accurate | Eager | 119.3 | — | 67.14 | 148.43 | 155.54 | 10.77 | 10.84 |
| Accurate | Graphs | 193.0 | +61.8% | 39.42 | 87.84 | 95.77 | 11.38 | 13.96 |
| Single Qwen | Eager | 29.9 | — | 86.08 | 132.08 | 172.63 | 6.98 | 7.10 |
| Single Qwen | Graphs | 61.0 | +103.8% | 53.63 | 69.47 | 86.68 | 7.27 | 8.77 |

### Speed and quality trade-offs

A preset is on this measured frontier when no other preset on the same GPU in the same mode matches or exceeds its throughput and all five exact-match scores in the summary, with at least one strict improvement. This uses point estimates. Memory and tail latency are separate deployment constraints. All differences below use Balanced as the baseline.

| GPU | Mode | Frontier | Accurate lists/s Δ | Accurate p95 Δ ms | Accurate peak Δ GiB | Single p95 Δ ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | Eager | Fast, Balanced, Accurate | -13.6% | +20.48 | +3.21 | pending |
| H100 | Graphs | Fast, Balanced, Accurate | -15.6% | +9.56 | +3.36 | pending |
| L40S | Eager | Fast, Balanced, Accurate | -24.4% | +40.22 | +3.21 | +23.86 |
| L40S | Graphs | Fast, Balanced, Accurate | -23.3% | +22.12 | +3.36 | +3.74 |

The 14 timed jobs used 10 workers. In 7 of 7 comparisons, eager and graph measurements ran on different nodes. Throughput gains describe the measured jobs. Worker placement, other workloads and CPU speed can also affect the difference.

<details>
<summary>Worker environments and repeated rates</summary>

| GPU | Device GiB | Python | PyTorch | CUDA | Transformers |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA H100 80GB HBM3 | 79.18 | 3.12.8 | 2.10.0+cu128 | 12.8 | 4.57.6 |
| NVIDIA L40S | 44.40 | 3.12.8 | 2.10.0+cu128 | 12.8 | 4.57.6 |

Each pass combines all four suites. The range reflects within-worker repeatability. Different modes ran in separate jobs.

| GPU | Preset | Mode | Pass 1 | Pass 2 | Pass 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| H100 | Fast | Eager | 337.48 | 346.83 | 341.54 |
| H100 | Fast | Graphs | 502.94 | 498.89 | 497.42 |
| H100 | Balanced | Eager | 171.33 | 195.52 | 194.38 |
| H100 | Balanced | Graphs | 381.07 | 376.49 | 374.76 |
| H100 | Accurate | Eager | 166.04 | 167.97 | 169.92 |
| H100 | Accurate | Graphs | 318.63 | 317.38 | 317.68 |
| L40S | Fast | Eager | 220.32 | 220.92 | 222.25 |
| L40S | Fast | Graphs | 354.98 | 354.41 | 353.72 |
| L40S | Balanced | Eager | 157.80 | 157.90 | 157.49 |
| L40S | Balanced | Graphs | 251.65 | 251.80 | 251.33 |
| L40S | Accurate | Eager | 120.71 | 119.26 | 118.84 |
| L40S | Accurate | Graphs | 193.00 | 192.97 | 192.09 |
| L40S | Single Qwen | Eager | 32.48 | 29.95 | 28.94 |
| L40S | Single Qwen | Graphs | 60.76 | 61.03 | 61.10 |

</details>

<details>
<summary>Singleton latency by route and timing variability</summary>

Every latency includes retrieval. The first three percentile columns cover rows handled entirely by mmBERT. The last three cover rows that also used Qwen. Values are milliseconds. For each family, all four cascade runs routed the same IDs. This split describes the requests handled by each path. Their input mix also differs.

| GPU | Preset | Mode | Routed | mm p50 | mm p95 | mm p99 | Routed p50 | Routed p95 | Routed p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | Balanced | Eager | 4,544 | 50.79 | 67.97 | 87.30 | 80.29 | 106.36 | 134.24 |
| H100 | Balanced | Graphs | 4,544 | 26.37 | 28.12 | 45.37 | 40.18 | 57.88 | 75.74 |
| H100 | Accurate | Eager | 4,544 | 48.71 | 54.47 | 82.93 | 103.81 | 130.94 | 161.09 |
| H100 | Accurate | Graphs | 4,544 | 25.17 | 26.30 | 43.50 | 51.62 | 67.41 | 85.40 |
| L40S | Balanced | Eager | 4,539 | 66.15 | 73.00 | 117.22 | 106.45 | 149.85 | 194.81 |
| L40S | Balanced | Graphs | 4,539 | 39.08 | 41.09 | 68.98 | 63.24 | 88.07 | 116.49 |
| L40S | Accurate | Eager | 4,539 | 67.05 | 73.07 | 114.47 | 149.23 | 193.99 | 239.27 |
| L40S | Accurate | Graphs | 4,539 | 39.34 | 41.81 | 69.57 | 89.14 | 108.35 | 136.72 |

Fast never sends a row to Qwen, yet its L40S eager run had a long latency tail. Across five consecutive, nearly equal blocks of old-test requests, the Fast p95 ranged from 77.7–131.8 ms for eager and 40.3–41.1 ms for graphs. The blocks have different input mixes. The measurements alone cannot isolate worker load from the effect of the execution mode. All samples, including outliers, enter the reported percentiles.

[Timing vector checks](../scratch/astra_gate_c/report_latency.py)

</details>

### Serving parity

Across 14 verified full runs, 877,954 live predictions matched the offline cascades on the same GPU family. The same count of batch-one calls matched batched execution. In 7 graph runs, all 438,977 predictions also matched the eager control inside the job. Each check covers answers, candidate order, routing and every probability. The separately scheduled eager and graph jobs also wrote identical prediction files.

The first two comparison columns count answer differences in eager / graph order. Graph vs eager is the in-process comparison. SHA matches count the four per-suite output pairs from separate jobs.

| GPU | Preset | Rows per mode | Routed | vs offline | Single vs batch | Graph vs eager | SHA matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | Fast | 62,711 | 0 | 0 / 0 | 0 / 0 | 0 | 4 / 4 |
| H100 | Balanced | 62,711 | 4,544 | 0 / 0 | 0 / 0 | 0 | 4 / 4 |
| H100 | Accurate | 62,711 | 4,544 | 0 / 0 | 0 / 0 | 0 | 4 / 4 |
| H100 | Single Qwen | pending | — | pending | pending | pending | pending |
| L40S | Fast | 62,711 | 0 | 0 / 0 | 0 / 0 | 0 | 4 / 4 |
| L40S | Balanced | 62,711 | 4,539 | 0 / 0 | 0 / 0 | 0 | 4 / 4 |
| L40S | Accurate | 62,711 | 4,539 | 0 / 0 | 0 / 0 | 0 | 4 / 4 |
| L40S | Single Qwen | 62,711 | 0 | 0 / 0 | 0 / 0 | 0 | 4 / 4 |

<details>
<summary>Timing, warm-up, GPU references and API checks</summary>

Each GPU family independently regenerated +rr rankings in three reader jobs, then saved mm16 at K8 and qw16 and qw17 at K12 for all four unsealed suites. All three ranking hashes agreed within each suite and family. The full benchmark loads only the preset’s weights. It joins saved reader outputs by row ID and replays the cascade independently of live retrieval. A separate local check reconstructs and compares the ordered prediction records again.

Before full measurement, an Accurate smoke run per GPU family sampled 200 rows per suite with seed 0 and one timed pass. A fresh public API process checked all 800 graph-mode results per family, plus the first 16 singleton requests per suite, against the benchmark. Each full command used committed `bench.py` with an external wrapper retaining raw timing vectors at percentile calculation time. The `--cuda-graphs` option warms graphs and runs the eager comparator outside the timed region.

End-to-end timing includes preparation, retrieval, card construction, reader inference, routing and synchronization. It excludes startup, model load, integrity checks, graph warm-up, output serialization and network service time. Batches contain up to 512 affiliations per call, with internal token budgets. For each of three passes, overall lists/s equals 62,711 divided by the sum of the four measured suite durations. Tables show the median of those three rates. The singleton percentiles pool all 62,711 timed requests. Peak columns take maxima across suites. Per-suite captures count cached shapes for retrieval, then each active reader in execution order. Dynamic shapes can still fall back to eager execution.

The graph job also executes an eager pass on that worker. It is an untimed parity control. The performance comparison uses the separately scheduled eager job.

[Benchmark](../s2aff/v2/bench.py) · [Worker commands](../scratch/astra_gate_c/control/job.sh) · [Timing collector](../scratch/astra_gate_c/control/timed.py) · [Independent verifier](../scratch/astra_gate_c/check.py) · [Throughput, latency, memory and digests](../scratch/astra_gate_c/speed14.json)

</details>

<details>
<summary>H100 per-suite timings</summary>

| Preset | Mode | Suite | N | Routed | Lists/s | p50 | p95 | p99 | Peak | Reserved | Captures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | Eager | Old | 54,616 | 0 | 344.7 | 43.93 | 49.73 | 73.93 | 4.36 | 4.40 | — |
| Fast | Eager | T2 | 3,278 | 0 | 356.4 | 42.27 | 46.89 | 70.31 | 4.32 | 4.40 | — |
| Fast | Eager | Prod | 3,000 | 0 | 347.1 | 42.28 | 47.51 | 70.60 | 4.32 | 4.40 | — |
| Fast | Eager | S2 dev | 1,817 | 0 | 243.8 | 44.36 | 91.55 | 99.78 | 4.33 | 4.40 | — |
| Fast | Graphs | Old | 54,616 | 0 | 507.9 | 26.41 | 27.83 | 45.28 | 3.66 | 5.71 | 12/10 |
| Fast | Graphs | T2 | 3,278 | 0 | 506.4 | 26.18 | 27.50 | 45.05 | 3.65 | 4.57 | 4/6 |
| Fast | Graphs | Prod | 3,000 | 0 | 506.0 | 26.11 | 27.48 | 44.96 | 3.71 | 4.63 | 4/6 |
| Fast | Graphs | S2 dev | 1,817 | 0 | 343.9 | 27.12 | 46.88 | 63.41 | 4.66 | 5.96 | 6/8 |
| Balanced | Eager | Old | 54,616 | 3849 | 193.4 | 51.43 | 81.80 | 95.22 | 7.57 | 7.62 | — |
| Balanced | Eager | T2 | 3,278 | 231 | 230.7 | 45.57 | 72.37 | 81.74 | 7.53 | 7.62 | — |
| Balanced | Eager | Prod | 3,000 | 246 | 223.2 | 44.98 | 72.00 | 77.11 | 7.53 | 7.62 | — |
| Balanced | Eager | S2 dev | 1,817 | 218 | 154.6 | 49.62 | 104.79 | 132.02 | 7.54 | 7.62 | — |
| Balanced | Graphs | Old | 54,616 | 3849 | 382.5 | 26.44 | 40.72 | 45.49 | 6.95 | 9.72 | 12/10/11 |
| Balanced | Graphs | T2 | 3,278 | 231 | 393.2 | 26.21 | 40.54 | 45.15 | 6.94 | 8.35 | 4/6/8 |
| Balanced | Graphs | Prod | 3,000 | 246 | 374.4 | 26.18 | 40.94 | 45.15 | 7.03 | 8.44 | 4/6/8 |
| Balanced | Graphs | S2 dev | 1,817 | 218 | 247.9 | 27.54 | 61.33 | 77.57 | 8.02 | 9.97 | 6/8/10 |
| Accurate | Eager | Old | 54,616 | 3849 | 172.0 | 49.06 | 101.50 | 110.64 | 10.77 | 10.81 | — |
| Accurate | Eager | T2 | 3,278 | 231 | 172.6 | 47.82 | 99.46 | 107.23 | 10.73 | 10.81 | — |
| Accurate | Eager | Prod | 3,000 | 246 | 152.8 | 48.59 | 101.63 | 109.81 | 10.73 | 10.81 | — |
| Accurate | Eager | S2 dev | 1,817 | 218 | 109.6 | 51.76 | 130.32 | 166.59 | 10.74 | 10.82 | — |
| Accurate | Graphs | Old | 54,616 | 3849 | 325.0 | 25.20 | 50.70 | 53.95 | 10.22 | 13.70 | 12/10/11/11 |
| Accurate | Graphs | T2 | 3,278 | 231 | 332.9 | 25.10 | 49.15 | 53.54 | 10.23 | 12.15 | 4/6/8/8 |
| Accurate | Graphs | Prod | 3,000 | 246 | 307.4 | 25.11 | 50.95 | 53.46 | 10.36 | 12.27 | 4/6/8/8 |
| Accurate | Graphs | S2 dev | 1,817 | 218 | 198.4 | 26.34 | 67.81 | 88.49 | 11.38 | 13.96 | 6/8/10/10 |

</details>

<details>
<summary>L40S per-suite timings</summary>

| Preset | Mode | Suite | N | Routed | Lists/s | p50 | p95 | p99 | Peak | Reserved | Captures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | Eager | Old | 54,616 | 0 | 229.1 | 68.45 | 116.58 | 178.86 | 4.36 | 4.43 | — |
| Fast | Eager | T2 | 3,278 | 0 | 206.3 | 83.13 | 134.86 | 182.73 | 4.32 | 4.43 | — |
| Fast | Eager | Prod | 3,000 | 0 | 217.6 | 70.37 | 118.39 | 179.70 | 4.32 | 4.43 | — |
| Fast | Eager | S2 dev | 1,817 | 0 | 145.8 | 86.22 | 210.16 | 294.64 | 4.33 | 4.43 | — |
| Fast | Graphs | Old | 54,616 | 0 | 361.2 | 39.12 | 40.60 | 68.79 | 3.66 | 5.71 | 12/10 |
| Fast | Graphs | T2 | 3,278 | 0 | 366.7 | 38.76 | 40.42 | 68.26 | 3.65 | 4.57 | 4/6 |
| Fast | Graphs | Prod | 3,000 | 0 | 362.1 | 39.09 | 41.59 | 69.26 | 3.71 | 4.63 | 4/6 |
| Fast | Graphs | S2 dev | 1,817 | 0 | 218.6 | 40.66 | 72.05 | 98.26 | 4.66 | 5.96 | 6/8 |
| Balanced | Eager | Old | 54,616 | 3846 | 160.5 | 66.23 | 106.91 | 113.82 | 7.56 | 7.63 | — |
| Balanced | Eager | T2 | 3,278 | 230 | 169.1 | 65.94 | 106.45 | 112.21 | 7.53 | 7.63 | — |
| Balanced | Eager | Prod | 3,000 | 243 | 157.9 | 66.33 | 107.92 | 114.04 | 7.53 | 7.63 | — |
| Balanced | Eager | S2 dev | 1,817 | 220 | 95.5 | 75.74 | 163.74 | 206.80 | 7.54 | 7.63 | — |
| Balanced | Graphs | Old | 54,616 | 3846 | 257.0 | 39.16 | 64.67 | 68.98 | 6.95 | 9.72 | 12/10/11 |
| Balanced | Graphs | T2 | 3,278 | 230 | 262.1 | 38.73 | 64.64 | 68.77 | 6.94 | 8.35 | 4/6/8 |
| Balanced | Graphs | Prod | 3,000 | 243 | 246.2 | 38.81 | 65.09 | 68.51 | 7.03 | 8.44 | 4/6/8 |
| Balanced | Graphs | S2 dev | 1,817 | 220 | 150.0 | 41.27 | 95.05 | 121.58 | 8.02 | 9.97 | 6/8/10 |
| Accurate | Eager | Old | 54,616 | 3846 | 122.2 | 67.09 | 148.15 | 154.08 | 10.77 | 10.84 | — |
| Accurate | Eager | T2 | 3,278 | 230 | 123.0 | 67.17 | 148.04 | 153.52 | 10.73 | 10.84 | — |
| Accurate | Eager | Prod | 3,000 | 243 | 113.5 | 67.48 | 149.38 | 152.89 | 10.73 | 10.84 | — |
| Accurate | Eager | S2 dev | 1,817 | 220 | 72.4 | 70.44 | 195.60 | 242.28 | 10.74 | 10.84 | — |
| Accurate | Graphs | Old | 54,616 | 3846 | 197.7 | 39.36 | 86.94 | 95.23 | 10.22 | 13.70 | 12/10/11/11 |
| Accurate | Graphs | T2 | 3,278 | 230 | 200.6 | 39.66 | 84.31 | 95.23 | 10.23 | 12.15 | 4/6/8/8 |
| Accurate | Graphs | Prod | 3,000 | 243 | 185.2 | 39.59 | 88.64 | 95.43 | 10.36 | 12.27 | 4/6/8/8 |
| Accurate | Graphs | S2 dev | 1,817 | 220 | 112.4 | 41.69 | 109.03 | 150.82 | 11.38 | 13.96 | 6/8/10/10 |
| Single Qwen | Eager | Old | 54,616 | 0 | 29.2 | 86.25 | 132.28 | 172.42 | 6.98 | 7.04 | — |
| Single Qwen | Eager | T2 | 3,278 | 0 | 38.1 | 85.67 | 91.91 | 133.43 | 6.94 | 7.04 | — |
| Single Qwen | Eager | Prod | 3,000 | 0 | 36.9 | 85.24 | 91.16 | 132.18 | 6.94 | 7.04 | — |
| Single Qwen | Eager | S2 dev | 1,817 | 0 | 32.8 | 87.76 | 141.45 | 177.51 | 6.96 | 7.10 | — |
| Single Qwen | Graphs | Old | 54,616 | 0 | 61.3 | 53.57 | 65.45 | 85.32 | 6.29 | 8.45 | 12/12 |
| Single Qwen | Graphs | T2 | 3,278 | 0 | 61.2 | 54.15 | 67.12 | 86.67 | 6.26 | 7.30 | 4/9 |
| Single Qwen | Graphs | Prod | 3,000 | 0 | 62.2 | 53.41 | 57.99 | 85.74 | 6.33 | 7.44 | 4/10 |
| Single Qwen | Graphs | S2 dev | 1,817 | 0 | 53.3 | 57.02 | 105.04 | 119.69 | 7.27 | 8.77 | 6/11 |

</details>

### What changes across hardware

This section uses only the independently verified offline reader outputs, including for Single Qwen. It excludes every interrupted live job. The archived Gate B lists remain the common basis for the quality decision. The [pipeline protocol](V2_PIPELINE.md) separately compares each live deployment with a fresh offline cascade on that GPU family. Cross-device or archive comparisons do not test batch invariance. The table counts changed rows out of 62,711, once per comparison and preset.

| Comparison | Preset | Answer changes | Route changes | Final list changes | Probability vector changes | Answer changes on equal lists | Answer agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 vs archive | Fast | 20 | 0 | 7,961 | 7,961 | 0 | 99.97% |
| H100 vs archive | Balanced | 20 | 55 | 8,637 | 8,637 | 0 | 99.97% |
| H100 vs archive | Accurate | 10 | 55 | 8,637 | 8,637 | 0 | 99.98% |
| H100 vs archive | Single Qwen | 19 | 0 | 17,233 | 17,233 | 0 | 99.97% |
| L40S vs archive | Fast | 6 | 0 | 376 | 62,711 | 5 | 99.99% |
| L40S vs archive | Balanced | 8 | 20 | 413 | 62,711 | 6 | 99.99% |
| L40S vs archive | Accurate | 4 | 20 | 413 | 62,711 | 2 | 99.99% |
| L40S vs archive | Single Qwen | 9 | 0 | 725 | 62,711 | 7 | 99.99% |
| H100 vs L40S | Fast | 26 | 0 | 7,958 | 62,711 | 5 | 99.96% |
| H100 vs L40S | Balanced | 24 | 63 | 8,643 | 62,711 | 4 | 99.96% |
| H100 vs L40S | Accurate | 14 | 63 | 8,643 | 62,711 | 2 | 99.98% |
| H100 vs L40S | Single Qwen | 24 | 0 | 17,205 | 62,711 | 5 | 99.96% |

Each family reproduced its own earlier K24 files byte for byte. The older Gate B files used to compare readers are a separate reference. Against those files, every H100 answer change coincided with a different ordered final list. The L40S also changed answers on equal lists, including six Balanced rows. Probability comparisons test exact vector equality, so even a difference below the decision threshold counts.

| Cascade reference | Old | T2 | Prod | S2 dev | Total routed | Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate B archive | 3,840 | 229 | 243 | 219 | 4,531 | 7.23% |
| H100 | 3,849 | 231 | 246 | 218 | 4,544 | 7.25% |
| L40S | 3,846 | 230 | 243 | 220 | 4,539 | 7.24% |

Between H100 and L40S, 63 rows changed route. Balanced changed 24 answer sets and Accurate changed 14. Reproducing individual answers requires pinning the hardware family as well as the bundle. The Balanced DataCite deficit persists on both devices. Neither device adds a significant loss for Fast or Accurate.

<details>
<summary>Retrieval prefix differences and quality sensitivity</summary>

Rows where the ordered top K differed, across the four primary suites. At K8 and K12 the table compares all retrieved prefixes, including rows that the cascade did not send to Qwen.

| Comparison | K1 | K8 | K12 | K24 |
| --- | ---: | ---: | ---: | ---: |
| H100 vs archive | 67 | 7,961 | 17,233 | 45,260 |
| L40S vs archive | 4 | 376 | 725 | 1,721 |
| H100 vs L40S | 63 | 7,958 | 17,205 | 45,235 |

Fresh hardware-specific exact match / Link F1, scored on the same gold with the same ID and successor rules.

| GPU | Preset | Old micro | Old macro | T2 kept | Prod kept | S2 dev |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H100 | Fast | 97.988 / 98.944 | 98.040 / 98.829 | 98.300 / 99.133 | 98.411 / 99.231 | 96.258 / 97.822 |
| H100 | Balanced | 98.554 / 99.250 | 98.427 / 99.010 | 98.794 / 99.350 | 98.918 / 99.481 | 97.193 / 98.347 |
| H100 | Accurate | 98.669 / 99.306 | 98.536 / 99.058 | 98.794 / 99.336 | 98.986 / 99.481 | 97.468 / 98.455 |
| H100 | Single Qwen | 98.389 / 99.173 | 98.322 / 98.931 | 98.640 / 99.249 | 98.513 / 99.293 | 97.248 / 98.402 |
| L40S | Fast | 97.988 / 98.941 | 98.028 / 98.815 | 98.269 / 99.119 | 98.445 / 99.247 | 96.203 / 97.795 |
| L40S | Balanced | 98.552 / 99.251 | 98.419 / 99.008 | 98.764 / 99.365 | 98.952 / 99.497 | 97.193 / 98.347 |
| L40S | Accurate | 98.669 / 99.309 | 98.540 / 99.061 | 98.764 / 99.365 | 98.986 / 99.481 | 97.468 / 98.455 |
| L40S | Single Qwen | 98.385 / 99.170 | 98.295 / 98.918 | 98.640 / 99.278 | 98.513 / 99.293 | 97.303 / 98.429 |

Diagnostic verdicts for the 36 slices. The extension adds the same 128 certified-list examples per family and remains separate from the speed denominator.

| GPU | Preset | Pass | Lag | Fail |
| --- | ---: | ---: | ---: | ---: |
| H100 | Fast | 34 | 2 | 0 |
| H100 | Balanced | 23 | 12 | 1 |
| H100 | Accurate | 26 | 10 | 0 |
| H100 | Single Qwen | 13 | 20 | 3 |
| L40S | Fast | 34 | 2 | 0 |
| L40S | Balanced | 24 | 11 | 1 |
| L40S | Accurate | 27 | 9 | 0 |
| L40S | Single Qwen | 13 | 19 | 4 |

| GPU | Preset | Slice | Archive | Hardware |
| --- | ---: | ---: | ---: | ---: |
| H100 | Balanced | Prod | PASS | LAG |
| H100 | Accurate | Old · `setpoint_affiliations` | PASS | LAG |
| H100 | Single Qwen | Old · `setpoint_affiliations` | FAIL | LAG |

[Per-device scorecards and paired intervals](../scratch/astra_gate_c/diagnostics.json) · [Recomputation code](../scratch/astra_gate_c/diagnostics.py)

</details>

## Provenance certificate

**Training used zero Setpoint labels.** The cleaned gold, the teacher output and the H2 guard each record zero remaining holdout collisions. The certified reader rebuild also records zero silver label fields. The stored historical guard covered the 29,000 blind rows by hash. During Steps 3.4–3.5 the sealed input was never opened, hashed, scored or labeled. Setpoint labels appear only in evaluation.

| Pool | Intake | Shared paper removed | After papers | Fold exclusions | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gold | 53,952 | 17 | 53,935 | 17 | 53,918 |
| Unlabeled production | 30,000 | 24 | 29,976 | 10 | 29,966 |

A second spelling associated T041070 with an evaluation paper. It is absent from the eligible inputs, the 27,421 retained pseudo-labels and the 83,704 H2 rows. The earlier external retriever and affected reader checkpoints are ineligible. The pre-freeze check matched the saved training configurations and data hashes inside retr5, mm16, qw16 and qw17.

See the [verified provenance chain](../scratch/astra_gate_c/certificate.json), [input audit](../scratch/v2_clean/manifest.json), [teacher manifest](../scratch/pseudo_stage0/manifest.json) and [H2 guard](../scratch/readers/h2/certified/data/guard.json).

<details>
<summary>Training lineage, audit scope and limitations</summary>

The two teachers retained 27,421 / 29,966 examples (91.51%), including 1,853 abstentions and 5,422 examples with optional ancestors. The corrected full retriever trained on 72,196 positive queries, with 36,043 and 36,153 in the two disjoint training cohorts. [Cross-fit manifest](../scratch/r5_clean/xfit5_wdx/manifest.json) checksums bind 83,884 held-out rankings, including the raw unlabeled pool.

The [Arm 2 rebuild](../scratch/readers/h2/certified/data/provenance.json) used 2,080 audit patches, 3,507 T2 relabels, 6,739 balanced S2 examples and 1,500 synthetic former affiliations. It added 149 context negatives and 511 knowledge positives after excluding 54 knowledge rows missing a positive at K24. The final 83,704 training lists include 81,159 cross-fit rankings and 2,545 newly retrieved +rr rankings. Four training-only positive insertions are a subset of these rows.

The [fold audit](../scratch/readers/challenger/fold_recheck.json) found eight held-out training queries with an equivalent query and identical targets in the opposite fold. This limits independence within the training data. The audit found no corresponding evaluation overlap. The original holdout certificate covers old test, T2, production, S2 dev, validation, the 1,945-row extension and the blind hash guard.

The [retriever jobs](https://beaker.org/ex/01MACQNMS0PQKVHRNT8VEMMA2A) used SPECTER3-base with 512-token queries, 256-token passages, fp32 weights and bf16 autocast. ROR v2.17-2026-12-14 supplies 152,391 indexed organizations after 1,467 withdrawals. The reader jobs ran three epochs. Qwen3-1.7B uses rank 32, alpha 64, dropout 0.05 and learning rate 0.0001. Each one-seed stage uses 20261216. Accurate adds Qwen 20261217. Seed 17 mmBERT remains a replicate.

| Training run | Beaker job | Rows |
| --- | ---: | ---: |
| r5 | `01MACQNMWGABWTB1J4SP4849T7` | 72,196 |
| mm16 | `01MAD96CHZ1MJSA3H843AZSSYQ` | 83,704 |
| qw16 | `01MAD982RW3T4XH9DHTGKBDNAM` | 83,704 |
| qw17 | `01MAD982W0W0XRHBB0NDFPTMZ2` | 83,704 |

</details>

<details>
<summary>Gate B completeness and retrieval trade-offs</summary>

At K8 the count gate permits at most 27 net losses on old micro and requires a positive net change on S2 PDF. The selected retr5 +rr gained 12 and 3 respectively against plain retr4. Both intervals include zero. Plain retr5 had better PDF coverage than +rr. The score below is the percentage of lists containing all required RORs, including vacuously complete empty targets. [Original gate record](../scratch/gate_b.json).

| Population | N | R4 K8 | R5 K8 | R5 +rr K8 | Won / lost | Δ vs R4 [95% CI] | +rr K12 | +rr K24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old · micro | 54,616 | 99.857 | 99.866 | 99.879 | 43 / 31 | +0.022 [-0.009, +0.053] | 99.927 | 99.969 |
| Old · macro | 54,616 | 99.834 | 99.846 | 99.850 | 43 / 31 | +0.016 [-0.056, +0.082] | 99.908 | 99.944 |
| T2 | 3,278 | 99.847 | 99.847 | 99.817 | 3 / 4 | -0.031 [-0.183, +0.122] | 99.939 | 100.000 |
| T2 · kept | 3,235 | 99.845 | 99.845 | 99.815 | 3 / 4 | -0.031 [-0.185, +0.124] | 99.938 | 100.000 |
| Prod | 3,000 | 99.800 | 99.867 | 99.833 | 3 / 2 | +0.033 [-0.100, +0.200] | 99.867 | 99.967 |
| Prod · kept | 2,958 | 99.865 | 99.932 | 99.932 | 2 / 0 | +0.068 [+0.000, +0.169] | 99.932 | 99.966 |
| S2 dev | 1,817 | 99.340 | 99.670 | 99.505 | 8 / 5 | +0.165 [-0.220, +0.550] | 99.780 | 99.890 |
| S2 dev · pdf | 1,066 | 99.062 | 99.625 | 99.343 | 7 / 4 | +0.281 [-0.281, +0.938] | 99.812 | 99.812 |
| S2 dev · non_latin | 616 | 99.026 | 99.188 | 99.188 | 3 / 2 | +0.162 [-0.487, +0.974] | 99.351 | 99.675 |

</details>

### Exported candidate

SHA-256 of [manifest.json](../scratch/astra_gate_c/astra/manifest.json) is `d000d7565916492593990a09ee655c86e6e0ccefd84437494860c63a466d3f51`. The local bundle contains 20 files totaling 11,231,338,603 bytes. It lives under `scratch/astra_gate_c/astra/` outside Git. Code revision `42d5e8502b324b3d3680ed528e2b71a3f1c067c5` on `v2-neural-pipeline` produced it.

The export merged each Qwen adapter in fp32 and checked fp16 serving against the unmerged reader with fp32 heads. On the same 200 T2 dev rows sampled with seed 0, both individual readers and their probability mean changed zero answers. This is a sample check. The live comparisons use the resulting fp16 readers for both paths.

| Merge check | Answer flips | Max absolute Δp |
| --- | ---: | ---: |
| qw16 | 0 / 200 | 0.00790027 |
| qw17 | 0 / 200 | 0.00206956 |
| Pair | 0 / 200 | 0.00394983 |

No fitted temperature file accompanied the certified checkpoints. All three temperatures are explicitly 1.0, preserving the original probabilities. No probability calibration claim is made. The threshold stays at 0.50.

<details>
<summary>Checkpoint digests and export command</summary>

| Component | SHA-256 |
| --- | ---: |
| `retriever.pt` | `66c5ce6622c7819889945d74abb522045e5e42fc28838e182cde4f950e73a166` |
| `mmbert.pt` | `4277c2305d6ce2e99a1607830a8eab99104c35025cbb17eac935a394c27c3dfd` |
| `qwen.pt` | `cdf692aaf2870d2ad9be313ee40992195a63ee7717c212d8d69ee173e8e71476` |
| `qwen2.pt` | `d947736e05c9f1ac51a87cf37bcca4f0b7076f8d5b7684a41f09f2e021354920` |
| `registry/manifest.json` | `dcfc4f9e6faafec7a6637ce78008bf796c3b8dddf9c60633c6a60eda132a7820` |
| `registry/index.pt` | `830ae18d3ada2e545cfd0f7df74f888dbc5010d58155413ed87c4ad9f6f5c192` |
| `registry/ror_rich.jsonl` | `34b557a61770b1eaddcb6926c93330a0bb0dfeeeaff77cebd05b62564ca72063` |
| qw16 LoRA source | `4e8376ea839b3a9428fa3beda9620a12e0ba6e9e11f1442931d756ace9faf43c` |
| qw17 LoRA source | `bee2bf24ba27e2de2b3c819faf503af87c0a6be1d95044c7cbd3dc1934de6849` |

Run from the repository root with the pinned offline model cache. Use a fresh output directory when reproducing this export. The sample used an RTX 3080 and PyTorch 2.12.1+cu126.

```bash
python -m s2aff.v2.export \
    --models scratch/models \
    --bench ../.. \
    --retriever scratch/r5_recovery/results/train/01MACQNMS4H2CSE235R5TZFZAZ/full/train/model.weights.pt \
    --retriever-sha256 66c5ce6622c7819889945d74abb522045e5e42fc28838e182cde4f950e73a166 \
    --release scratch/r5_clean/registry \
    --mm scratch/readers/h2m/results/train/01MAD96CEE9WWSBES9BYC1DB5A/mm16/train/model.weights.pt \
    --qwen scratch/readers/h2q/results/train/01MAD982NN3NKYWJZXV61PYA9A/qw16/train/reader.adapter.pt \
    --qwen scratch/readers/h2q/results/train/01MAD982RZX0AD4M46H6B5QCXD/qw17/train/reader.adapter.pt \
    --temperatures scratch/astra_gate_c/temperatures.json \
    --device cuda \
    --out scratch/astra_gate_c/astra
```

[Export invocation](../scratch/astra_gate_c/export.json) · [Local verification](../scratch/astra_gate_c/verify_export.log) · [Remote manifest](../scratch/astra_gate_c/astra_files.json) · [Control inventory](../scratch/astra_gate_c/control_files.json)

</details>

## Beaker closeout

At 2026-12-22 21:44:51 UTC the only active Astra jobs were the two approved `hj3` measurements. All other jobs were finalized. Six offline references, two smoke checks and fourteen full runs passed. The audit found 21 preemptions and one L40S worker fault (Xid 31). All interrupted outputs are excluded.

Beaker confirmed 38 of this run’s 48 temporary datasets removed after verification. The 10 still present are the two pending results, six offline references and two input datasets. They are recorded for the post-run cleanup check. Local copies are retained.

<details>
<summary>Job IDs, individual outcomes and supporting records</summary>

The jobs used free capacity at normal priority in `ai2/s2aff_v2` on the prepaid `ai2/asta` budget. Each submission checked the available slots first.

| Experiment | Cluster | Task | Job ID | Outcome |
| --- | ---: | ---: | ---: | ---: |
| [rl](https://beaker.org/ex/01MAFAG5WVWCJ47BGZ63QQ673Q) | neptune | `refl40sqw16` | `01MAFAG62KWBC6ASWB1R413MM9` | Verified |
| [rl](https://beaker.org/ex/01MAFAG5WVWCJ47BGZ63QQ673Q) | neptune | `refl40sqw17` | `01MAFAG680Q4015NJ37Z049HC3` | Verified |
| [rl](https://beaker.org/ex/01MAFAG5WVWCJ47BGZ63QQ673Q) | neptune | `refl40smm16` | `01MAFAG6D8P5S2GQC43QNJE02B` | Verified |
| [rha](https://beaker.org/ex/01MAFAJD57TCAN0KBEG9NX0RGZ) | jupiter | `refh100qw16` | `01MAFAJDA547XE8JHQACEZMZS9` | Preempted |
| [rhbc](https://beaker.org/ex/01MAFAJYAB50QSHTF2QERYYQSY) | jupiter | `refh100qw17` | `01MAFAJYE9SPNWYZ7K1RPQ05HY` | Preempted |
| [rhbc](https://beaker.org/ex/01MAFAJYAB50QSHTF2QERYYQSY) | jupiter | `refh100mm16` | `01MAFAJYHV67TAM0XVNVB0P0C7` | Preempted |
| [rha2](https://beaker.org/ex/01MAFAQMZV8JBAXEB820WG4PH1) | jupiter | `refh100qw16` | `01MAFAQN3FXEE4SN11PN53P6ZM` | Preempted |
| [rh](https://beaker.org/ex/01MAFBBA7NJVN43B83MSR6QBFX) | jupiter | `refh100qw16` | `01MAFBBACA5BJHDPR4XK9FS3ZT` | Preempted |
| [rh](https://beaker.org/ex/01MAFBBA7NJVN43B83MSR6QBFX) | jupiter | `refh100qw17` | `01MAFBBAG34G8Z7XYSTTAVRJ27` | Preempted |
| [rh](https://beaker.org/ex/01MAFBBA7NJVN43B83MSR6QBFX) | jupiter | `refh100mm16` | `01MAFBBAM7B0D61J5EDXRK8T6T` | Preempted |
| [hc16](https://beaker.org/ex/01MAFCH8NS2RGFM77ZRKFW648K) | ceres | `refh100qw16` | `01MAFCH8S5RGR8WXZMJW6N049Y` | Verified |
| [hcb](https://beaker.org/ex/01MAFCM3M915AJAXVQYK1PBXVT) | ceres | `refh100qw17` | `01MAFCM3QX6MDYM4AWDV7DVHVC` | Verified |
| [hcb](https://beaker.org/ex/01MAFCM3M915AJAXVQYK1PBXVT) | ceres | `refh100mm16` | `01MAFCM3VB7GDPEDYPQ4B8THRH` | Verified |
| [sh](https://beaker.org/ex/01MAFEFAN4XDAJ24PRAY1Q6JS3) | ceres | `smokeh100` | `01MAFEFARQYC6H03TKRAG8BQFH` | Verified |
| [he](https://beaker.org/ex/01MAFERHKE37QB31DJ0MA3EZHM) | ceres | `h100esingle` | `01MAFERHPZDB7TVZBGHWVE1X9D` | Preempted |
| [he](https://beaker.org/ex/01MAFERHKE37QB31DJ0MA3EZHM) | ceres | `h100eaccurate` | `01MAFERHTMZDRBCC1T5PJJDPWA` | Preempted |
| [he](https://beaker.org/ex/01MAFERHKE37QB31DJ0MA3EZHM) | ceres | `h100ebalanced` | `01MAFERHY31TXXB72M3HB929WP` | Preempted |
| [he](https://beaker.org/ex/01MAFERHKE37QB31DJ0MA3EZHM) | ceres | `h100efast` | `01MAFERJ1MPT5VFXATTJN75R6W` | Preempted |
| [hg](https://beaker.org/ex/01MAFERXQ9PC6MY1DNV898ZK9R) | ceres | `h100gsingle` | `01MAFERXV0XT9AWB3EYSGJRSJE` | Preempted |
| [hg](https://beaker.org/ex/01MAFERXQ9PC6MY1DNV898ZK9R) | ceres | `h100gaccurate` | `01MAFERXYJB0PPAAP5K56WKY6J` | Preempted |
| [hg](https://beaker.org/ex/01MAFERXQ9PC6MY1DNV898ZK9R) | ceres | `h100gbalanced` | `01MAFERY221BCHB0BRNDJ11K46` | Preempted |
| [hg](https://beaker.org/ex/01MAFERXQ9PC6MY1DNV898ZK9R) | ceres | `h100gfast` | `01MAFERY5P7ZE4XS6J99HAEWM4` | Preempted |
| [sl](https://beaker.org/ex/01MAFF3DDM9W0P8536PM36H0VG) | neptune | `smokel40s` | `01MAFF3DH88DPA95XATRKH06HD` | Verified |
| [le](https://beaker.org/ex/01MAFFET6TVXDMETA5B9PZ1RS1) | neptune | `l40sesingle` | `01MAFFETAQ6PQ6DBQ5EXM07K6B` | Verified |
| [le](https://beaker.org/ex/01MAFFET6TVXDMETA5B9PZ1RS1) | neptune | `l40seaccurate` | `01MAFFETEEZEDPHN3X3ZNJYE3F` | Verified |
| [le](https://beaker.org/ex/01MAFFET6TVXDMETA5B9PZ1RS1) | neptune | `l40sebalanced` | `01MAFFETJ5HH4HRGHG49KANGFK` | GPU fault |
| [le](https://beaker.org/ex/01MAFFET6TVXDMETA5B9PZ1RS1) | neptune | `l40sefast` | `01MAFFETNSNWF3QPFKEKKYESVT` | Verified |
| [lg](https://beaker.org/ex/01MAFFFC9EVVDW1KTHSCREX32R) | neptune | `l40sgsingle` | `01MAFFFCD4DQHJ7ER68J2CW01B` | Verified |
| [lg](https://beaker.org/ex/01MAFFFC9EVVDW1KTHSCREX32R) | neptune | `l40sgaccurate` | `01MAFFFCGWKJ2V24PP4DWH3YJG` | Verified |
| [lg](https://beaker.org/ex/01MAFFFC9EVVDW1KTHSCREX32R) | neptune | `l40sgbalanced` | `01MAFFFCMR5TRA0RA054X72SAA` | Verified |
| [lg](https://beaker.org/ex/01MAFFFC9EVVDW1KTHSCREX32R) | neptune | `l40sgfast` | `01MAFFFCSPXEBNDMTHBJEDDG3G` | Verified |
| [hg2](https://beaker.org/ex/01MAFFG7HMYPSJX6C6QGQGZR02) | ceres | `h100gbalanced` | `01MAFFG7NAWVTHA301EZWVQ9CD` | Preempted |
| [hg2](https://beaker.org/ex/01MAFFG7HMYPSJX6C6QGQGZR02) | ceres | `h100gfast` | `01MAFFG7RS9CH4T7TKYCB90YN7` | Preempted |
| [h3](https://beaker.org/ex/01MAFGAD5C1KM75BEJ27QYXVN4) | ceres | `h100esingle` | `01MAFGAD948D1QB2830JYZ5BN5` | Preempted |
| [h3](https://beaker.org/ex/01MAFGAD5C1KM75BEJ27QYXVN4) | jupiter | `h100gbalanced` | `01MAFGADCPEEEFNP6FK77N7P3R` | Verified |
| [h3](https://beaker.org/ex/01MAFGAD5C1KM75BEJ27QYXVN4) | jupiter | `h100gfast` | `01MAFGADGQ5W5CFN11T9N4S4RH` | Verified |
| [h4](https://beaker.org/ex/01MAFGD17BEAGS19GR6WCVYTHX) | ceres | `h100esingle` | `01MAFGD1B0BCRABXDMDQNSA9Q3` | Preempted |
| [hj](https://beaker.org/ex/01MAFGVTZE7V6D9VVQQEN8E5PV) | jupiter | `h100gsingle` | `01MAFGVV3GNASBRWETEM1HFXPP` | Preempted |
| [hj](https://beaker.org/ex/01MAFGVTZE7V6D9VVQQEN8E5PV) | jupiter | `h100gaccurate` | `01MAFGVV6XSBJC0X45DMFBFH2M` | Verified |
| [hj](https://beaker.org/ex/01MAFGVTZE7V6D9VVQQEN8E5PV) | jupiter | `h100ebalanced` | `01MAFGVVA5ZTTD03JDW0BWTPKE` | Verified |
| [hj](https://beaker.org/ex/01MAFGVTZE7V6D9VVQQEN8E5PV) | jupiter | `h100efast` | `01MAFGVVDNDFZQ9NYPW6V9ZF1E` | Verified |
| [hj2](https://beaker.org/ex/01MAFK3FQKTR923X1C7XSY197Z) | jupiter | `h100esingle` | `01MAFK3FTZ53KS67J62E8HC0YP` | Preempted |
| [hj2](https://beaker.org/ex/01MAFK3FQKTR923X1C7XSY197Z) | jupiter | `h100eaccurate` | `01MAFK3FY9BNEY9M0BKS1HR673` | Verified |
| [le2](https://beaker.org/ex/01MAFK3Q5XNQBX6KVCZEQ1N0TP) | neptune | `l40sebalanced` | `01MAFK3Q9GSBK3BX2RR1Y6GH5H` | Verified |
| [hj3](https://beaker.org/ex/01MAFT9D1HEZM58VY1MVYVCKKJ) | jupiter | `h100esingle` | `01MAFT9D560BG78VCW7HXBV058` | pending |
| [hj3](https://beaker.org/ex/01MAFT9D1HEZM58VY1MVYVCKKJ) | jupiter | `h100gsingle` | `01MAFT9D8QJF4FJA00TJEHXFX5` | pending |

[Gate C inventory](../scratch/astra_gate_c/inventory_gate.json) · [Worker assignments](../scratch/astra_gate_c/placement_gate.json) · [Verified local copies](../scratch/astra_gate_c/results/) · [Capacity checks](../scratch/astra_gate_c/availability.jsonl) · [Removal receipts](../scratch/astra_gate_c/cleanup.jsonl)

</details>

## H100 Single Qwen addendum

**2026-12-23 00:29:25 UTC.** Both deferred measurements passed on the original bundle. Beaker preempted `01MAFT9D560BG78VCW7HXBV058` and `01MAFT9D8QJF4FJA00TJEHXFX5`. Each affected mode was retried once. Only completed runs contribute. Both jobs used H100s on the same Ceres host.

| Mode | Lists/s | Gain | p50 ms | p95 ms | p99 ms | Peak GiB | Reserved GiB | Experiment and job ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 62.4 | — | 58.19 | 62.31 | 90.40 | 6.98 | 7.10 | [h4e](https://beaker.org/ex/01MAFY5HGD8BRWVTA1SCAF9AQP) `01MAFY5HKYRDEJ0J64MMV1R9GW` |
| Graphs | 114.2 | +83.0% | 31.56 | 33.62 | 50.96 | 7.27 | 8.77 | [h4g](https://beaker.org/ex/01MAFXWQJZHSAK6WYY50Z036VG) `01MAFXWQPDYTAP2N7A6GJSEFDA` |

Accurate was faster in both modes and scored higher on all five headline exact-match measures. With graphs enabled, Single Qwen used 4.11 GiB less peak allocated memory than Accurate. The Fast, Balanced and Accurate frontier is unchanged.

On all 62,711 rows, both runs matched the H100 offline replay, single-input calls matched batches, and graphs matched eager. All four pairs of prediction files were byte-identical. Across all 16 runs, there were zero differences in answers, ranks, routes or probabilities over 1,003,376 live versus offline comparisons, 1,003,376 singleton versus batch comparisons and 501,688 graph versus eager comparisons. All 32 file pairs matched.

The final Beaker audit found zero active Astra jobs and confirmed all 50 temporary datasets from the Gate C run absent after local verification. The local bundle and results are retained. The approved release is unchanged.

[All timings and parity results](../scratch/astra_gate_c/speed.json) · [Worker assignments](../scratch/astra_gate_c/placement_final.json) · [Completed jobs](../scratch/astra_gate_c/inventory_finish.json) · [Final Beaker audit](../scratch/astra_gate_c/clean_beaker.json)
