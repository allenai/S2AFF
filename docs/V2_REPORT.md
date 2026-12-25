# S2AFF v2.0.1 Technical Report

This report documents the end-to-end evaluation of **S2AFF v2.0.1**: the production-aligned strict linking convention, the construction and multi-pass blind labeling of the collective 28,916-row retained v4 test set and 200,000-row production follow-up, apples-to-apples NVIDIA L40S throughput benchmarking (including a lossless speedup of legacy S2AFF v0.300), comprehensive development and test results with all post-hoc rules explicitly separated from base model outputs, and per-metric Pareto frontiers.

[(a) Labeling convention](#a-labeling-convention-and-blind-adjudication) · [(b) Collective test set](#b-collective-test-set-construction) · [(c) Hardware & timing setup](#c-hardware-timing-protocol-and-system-configurations) · [(d) Dev & test results](#d-development-and-test-results-with-post-hoc-rules-broken-out) · [(e) Metric definitions & Pareto plots](#e-metric-definitions-and-apples-to-apples-pareto-frontiers)

> Related docs: [Quickstart & presets](../README.md#neural-quickstart) · [Test report](V2_TEST_REPORT.md) · [Serving performance & parity](V2_PERFORMANCE.md) · [Serving guide](V2_SERVING.md) · [Offline pipeline](V2_PIPELINE.md) · [Pre-freeze development audit](V2_PREFREEZE_REPORT.md)

## Executive summary

- **Architecture:** S2AFF v2.0.1 links free-text scholarly affiliation strings to zero, one, or multiple [Research Organization Registry (ROR)](https://ror.org/) IDs (pinned to `v2.17-2026-12-14`, manifest SHA-256 `a63c61120badfe3b00bcd982b00771fd06a7d2a324fe89f2056c5601683d4a76`). All three presets retrieve candidates with a fine-tuned SPECTER3 bi-encoder (`+rr` whole-string plus segment round-robin) and score the top 8 with an mmBERT listwise cross-encoder (**Fast**). When any mmBERT probability lies strictly in `(0.02, 0.98)` (8.86% occurrence-weighted production traffic; 8.98% of the timing cohort), **Balanced** re-scores the top 12 candidates with one Qwen3-1.7B listwise reader and **Accurate** averages two independent Qwen3-1.7B seeds concurrently on two CUDA streams.
- **L40S throughput (same SKU and 8×512 protocol, sibling cluster nodes):** On 1× NVIDIA L40S (46 GB, 16 pinned EPYC 7713 cores, 4,096-string warm protocol, measured at commit `54717d6` on `triton-cs-aus-454`), the default [packed and fused CUDA engine](V2_SERVING.md#packed-and-fused-cuda-inference) delivers **1,045.3 lists/s (Fast)**, **459.0 lists/s (Balanced)**, and **306.1 lists/s (Accurate)** — **4.89× / 3.41× / 2.78×** faster than the original eager Python default, with zero batch-size, shuffle, repeat, or graph-vs-eager differences. Under the same L40S SKU and 8×512 protocol on sibling node `triton-cs-aus-455`, Setpoint Fast 2.17 runs at **855.6–937.0 lists/s** across two runs (reaching 1,106–1,221 lists/s in an extra single 4,096-string call), Setpoint Full 2.17 at **211.2–213.4 lists/s**, OpenAlex v3 public at **67.1 lists/s**, and maximized lossless S2AFF v0.300 (16-process pipelined Rust+GPU) at **128.4 lists/s** (up from 44.5 stock Rust and 0.73 Python-only).
- **Pareto dominance on linking accuracy:** On the **28,916-row retained v4 test set** (excluding all post-hoc rules), S2AFF v2.0.1 spans the entire Pareto frontier on Weighted Holdout Exact Match (**96.838% / 97.386% / 97.479%** vs. Setpoint Full **96.291%**, Setpoint Fast **95.782%**, OpenAlex v3 **86.868%**, and S2AFF v0.300 **74.921%**), Weighted Holdout Link F1 (**98.350% / 98.673% / 98.732%**), Pooled 28,916 Exact (**95.722% / 96.334% / 96.490%**), and Non-Latin Exact (**93.199% / 93.779% / 94.079%**). Even **S2AFF v2.0.1 Fast** is comparable to or faster than Setpoint Fast under the 8×512 protocol (**1,045.3** vs. **855.6–937.0 lists/s**) while beating Setpoint Full by **+0.547 pp Exact** (*p* = 0.0002).
- **Abstention trade-off:** On empty-allowed rows in the retained holdout, S2AFF v2.0.1 **Balanced (88.665%)** and **Accurate (88.567%)** are statistically tied with Setpoint Full (**89.276%**, Accurate Δ = −0.709 [−2.980, +1.287]; confirmed on the 200,000-row follow-up at **89.22%** vs. **89.75%**, Δ = −0.54 [−2.03, +0.66]), while cutting false abstentions on linkable rows by more than half (**0.399–0.414%** vs. **0.893%** for Setpoint Full, **1.082%** for Setpoint Fast, and **5.285%** for OpenAlex v3). **S2AFF v2.0.1 Fast (86.653%)** trails Setpoint Full (−2.623 [−4.629, −0.722] on holdout; −1.98 [−3.29, −0.89] on follow-up) and Setpoint Fast (−2.743 [−5.004, −0.305] on holdout; tied at −1.01 [−2.30, +0.53] on follow-up) on empty rows while keeping False Empty low (**0.417%**).

---

## (a) Labeling convention and blind adjudication

Every evaluation dataset in this report is labeled under the **production-aligned strict v2.1 linking convention**. For a given raw affiliation string, each candidate ROR record belongs to exactly one of five mutually exclusive classes:

| Label class | Judge token | Scoring treatment | Production meaning |
| --- | --- | --- | --- |
| **Required** (`R`) | `yes` | Must be predicted; missing it is a False Negative and fails Exact Match | Unambiguously named as a present affiliation in its own right |
| **Optional** (`O`) | `part` (or Rule 6 ID) | Neutral — allowed if predicted, not penalized if omitted | Named only inside another organization's name, as a qualifying sponsor/designation, or via a written ROR/GRID ID |
| **Former** | `former` | Error if predicted (False Positive; fails Exact Match) | Named strictly as past biography, obtained degree, or honorary society distinction |
| **Abstain** | `ambiguous` | Error if predicted (False Positive; fails Exact Match) | Plausibly fits a mention that cannot be uniquely resolved from permitted evidence |
| **Wrong** | `no` | Error if predicted (False Positive; fails Exact Match) | Not named by the string, contradicted by location, or withdrawn |

A system's predicted set `A` is **Exact** if and only if `R ⊆ A ⊆ R ∪ O` — it contains every required ROR ID and nothing outside `R ∪ O`. Returning any `former`, `abstain`, or `wrong` record is always an error.

### Core rules of the v2.1 strict convention

1. **Named records only and limits on external knowledge (Rule 1).** A record counts only when words in the string name it (primary name, alias, acronym, translation, or obvious typo). Unnamed parents, children, successors, neighbors, and `withdrawn` records are `no`. Records with ROR status `inactive` (closed, merged, or renamed organizations such as *Tokyo Institute of Technology* or *Université Paris Diderot*) are judged like active records when the string names them; their `successor` is `no` unless separately written. External `knowledge` may confirm what written words denote (an acronym expansion, brand/former name, or location) but may **never** add an unnamed parent, resolve a shared-name collision, or infer an institution from a person's name. Non-affiliation text (funding clauses, publisher/conference notices, email addresses, `c/o`, campus-only postal addresses) names nothing.
2. **Required vs. Optional (Rules 2 & 3).**
   - **Required (`yes`):** An organization standing as its own element in the string, or serving as the home of a named internal unit (department, faculty, school, college, campus, branch, laboratory, or unit code such as `INSERM U1163` or `CNRS UMR 8197`). A parent written as a separate element is `yes` beside its child (*"The Third Affiliated Hospital, Zhengzhou University"* requires both).
   - **Optional (`part`):** An organization appearing only inside the name of another organization named by the string (joined by *"of"*, *"at"*, *"de"*, hyphenation, or directly prefixed/suffixed). An academy written directly in front of its institute with no separator in any script (*"中国科学院植物研究所"*, *"ՀՀ ԳԱԱ … ինստիտուտ"*) is `part`; written after the institute or separated by punctuation it is `yes`. Punctuation belongs to a single name (making the wider entity `part`) for campus/branch phrases (*"University of California, Berkeley"*), member brackets (*"Indian Institute of Technology (BHU)"*), multi-partner *"of ..."* lists, and federated university display names (*"Birkbeck, University of London"*).
   - **Restricted promotion (Rule 3a):** When a string has **no** required record, an unambiguously named embedded `part` organization is promoted to `required` **only if** its enclosing organization is established to lack an eligible registry record. Sponsors, designations, written IDs, `former` records, `abstain` records, and organizations embedded inside an `ambiguous` enclosing organization are **never** promoted. When two eligible optional records are nested, only the nearer one promotes.
3. **Role-based sponsors and designations (Rule 4).** Government owners, sponsors, funders, ministries, and regulators in an operated laboratory or unit designation (`DOE`/`USDOE`/`NNSA` with a national lab, a ministry in a *"Key Laboratory of ..., Ministry of Education"* title, `IRCCS` status labels, or `"NHS"` in a trust/board name) are `part` **only when** the unit/lab/trust itself resolves to `yes`, and `no` otherwise — regardless of whether a comma separates them. True employers via unit codes (`INSERM`, `CNRS`), parent academies written separately, and research-umbrella memberships (*"Member of the Leibniz Association"*) remain `yes`.
4. **Former biography vs. present affiliation (Rule 5) and written IDs (Rule 6).** Explicit past-post wording (*"formerly"*, *"retired"*, *"previously at"*), completed degrees (*"PhD from"*, *"BA (Oxon)"*), and honorary fellowships (*"Fellow of the Royal Society"*) map to `former` (unless the same organization is also named as a present affiliation, in which case present takes precedence). Written ROR/GRID identifiers are ignored by judges; post-processing adds active written IDs to `optional` (never promoted) unless already `required`, `former`, or `abstain`.
5. **Strict per-record ambiguity → `abstain` (Rule 7).** No popularity or dominance override is used. Every mention is judged independently (so an unresolved mention never collapses intact organizations elsewhere in the same string to empty). A plausible card is marked `ambiguous` (mapped 1:1 to `abstain`) with one of five structured reasons:
   - `shared`: the written name, alias, or acronym matches two or more active ROR records **not** connected by ROR `parent`/`child`/`related` links, with no disambiguating context (*"Philadelphia University"*, *"Western University"*, bare *"UCSF"*).
   - `generic`: a bare descriptive name with no distinctive proper/place/brand token (e.g., *"Children's Hospital"*, *"University of Education"*, *"Graduate School of Engineering"*), **except** when a deterministic code-computed registry check (`sole_exact_name`) proves that (i) exactly one active ROR record owns that exact normalized name/label/alias and (ii) no other unrelated active record contains it as a phrase (allowing *"International Monetary Fund"* and *"Small Business Administration"* while keeping *"University of Education"* and *"Children's Hospital"* ambiguous).
   - `acronym`: a bare 2–3 letter acronym or any bare acronym not uniquely mapped in the frozen registry (whereas registry-unique ≥4-letter acronyms like `CERN`, `INRIA`, `INSERM`, `KAIST`, `RIKEN` are linkable).
   - `place`: an explicit location in the string contradicts the card.
   - `cut`: decisive truncation or garbling, including a clipped trailing fragment at Semantic Scholar's 200-character upstream cap that prefixes multiple unrelated active RORs.
6. **Multi-country companies (Rule 9).** For a company family split by country in ROR (records matching after stripping trailing `(Country)` and normalizing `&`/`+`/`-`, without crossing to differently named corporate parents such as *Bausch Health* for *Bausch + Lomb*), at most one card is linked, resolved in strict precedence order: (1) matching the string's country, else (2) the unique same-name ROR parent, else (3) the verified headquarters record in a frozen pre-registered mapping (`company_main.tsv`), else (4) `ambiguous` for every fitting card of that company.
7. **Deterministic packet cues & 200-char truncation provenance (Rule 11).** Upstream Semantic Scholar metadata (`resolved_affiliations`) caps raw affiliation strings at 200 characters (whereas GROBID PDF spans exceed 2,000 characters). Every judge packet carries code-computed registry cues — `cut_at_limit`, `prefix_fits`, `also_named_exact` (injecting up to 8 missing unrelated namesakes so judges never infer uniqueness from retrieval top-K), `sole_exact_name`, `matched_aliases`, `company_main`, and `unique_acronym` — so deterministic registry facts are never guessed by a judge.

### Blind multi-pass labeling and adjudication pipeline

Every test and follow-up row is labeled strictly **blind** to system identities, source-bearing IDs, and model scores, with no web access:

1. **Candidate packet assembly:** Candidate cards for each string are the deduplicated union of predictions from all evaluated systems (8 systems on the 29k test set; 5 on the 200k follow-up; shuffled into random order, with `inactive` records included in v3/v4 and follow-up) plus registry name-search candidates on strings where all systems abstained, plus code-computed Rule 7/9/11 registry cues.
2. **Pass 1 & Pass 2 independent blind readings:**
   - On the 29,000-row collective test set, **Pass 1** ran **Claude Opus 5.5 (`low`)** on all 29,000 rows.
   - **Pass 2** initially ran **Astra 6.3 (`medium`)** on **13,112 rows** (12,276 escalated rows where systems disagreed or Pass 1 flagged ambiguity/no-link/knowledge, plus an 836-row random 5% check).
   - For v4, the remaining **15,867** retained single-reading rows (where all systems agreed and Pass 1 raised no escalation flag) received a blind second reading from **Claude Opus 5.5 (`high`)**, agreeing with Pass 1 on 15,762 / 15,867 rows (99.34%). Thus 45.1% of retained rows received cross-family Pass 1/Pass 2 readings (Opus 5.5 + Astra 6.3) and 54.9% received same-family blind readings at different effort tiers (Opus 5.5 `low` + Opus 5.5 `high`).
   - On the 200,000-row follow-up, every newly labeled row received Opus 5.5 (`low`) Pass 1 and Astra 6.3 (`medium`) Pass 2.
3. **Pass 3 tie-break, relabel loop, and adjudication:**
   - Any Pass 1 vs. Pass 2 disagreement escalated to **Claude Fable 5.2 (`medium`)** as Pass 3 tie-break (1,274 initial rows + 105 v4 second-reading disagreements + 79 missing-card relabel rows + 58 inactive-card relabel rows).
   - Rows where judges named an unlisted organization matching a registry record entered a relabel loop with added cards (`358` rows / `545` added records in `test29k_fix`, changing required sets on `58` rows).
   - Three-way splits and unconfirmed `knowledge` rows went to **Claude Opus 5.5 (`high`)** adjudication with lettered, shuffled, model-anonymized earlier readings treated as claims rather than votes (179 initial adjudications = 74 three-way splits + 105 unconfirmed `knowledge` rows; plus 1 three-way split in v4 and 7 in inactive relabeling).
4. **External-knowledge verification:** All `580` initial `basis = knowledge` rows underwent a blind reread by **Claude Opus 5.5 (`high`)** (475 confirmed unchanged; 105 unconfirmed). The 105 unconfirmed rows were routed to Opus 5.5 (`high`) adjudication rather than automatically rejected: 62 sided with the blind reread, 40 retained the settled label, and 3 took a new verdict (27 moved from link to no-link and 17 from link to abstain). Nothing is silently set aside or defaulted to empty.

---

## (b) Collective test set construction

The collective S2 evaluation benchmark was assembled from **29,000 distinct affiliation strings** drawn across **three disjoint, zero-overlap sub-populations** so that live unseen production traffic, field/extraction-source parity, and non-Latin script robustness can each be measured without distorting one another:

| Sub-population | Original rows | Moved to validation | Retained v4 rows | Weighting & intended interpretation |
| --- | ---: | ---: | ---: | --- |
| **1. Unseen Production Holdout** | 12,000 | 37 | **11,963** | Occurrence-weighted (`test_weight`, Kish effective *N* = 10,004 on 12,000 / **9,987** on 11,963 retained) headline estimate of unseen S2 traffic; also reported with `test_string_weight` (distinct-string) and equal row weights |
| **2. Balanced Field & Source Panel** | 12,000 | 46 | **11,954** | Equal-weight diagnostic across 19 first-listed S2 fields + unclassified (20 × 600): `Metadata with PDF` (3,986), `Metadata without PDF` (3,968), and verbatim `GROBID PDF extractions` (4,000) |
| **3. Additional Non-Latin Panel** | 5,000 | 1 | **4,999** | Equal-weight non-Latin script diagnostic across 18 script groups (≥4 letters and ≥20% alphabetic characters in a non-Latin script after NFKC): `Non-Latin GROBID` (2,500) and `Non-Latin metadata without PDF` (2,499) |
| **Collective Total** | **29,000** | **84** | **28,916** | Pooled scores weight all 28,916 retained rows equally (oversamples rare scripts and GROBID; reported as a supplementary aggregate, never as live traffic) |

### Sampling frames and leak-prevention guarantees

- **Unseen Holdout (12,000 → 11,963):** Sampled from a 0.5% uniform hash frame of the **21 October 2026** Semantic Scholar snapshot (`1,634,385` nonblank author-affiliation occurrences across `1,587,788` papers). After excluding all strings appearing in 20 prior benchmark, training, development, and teacher files (leaving an estimated **72.8%** of frame occurrences in the unseen pool), 12,000 unique alphanumeric keys across 11,997 papers (`8,468` with PDF, `3,532` without PDF; all 31 eligible affiliation sources and 19 fields + unclassified) were drawn via systematic sampling (`90%` key occurrence mass + `10%` uniform with probability floors for small fields and source × PDF cells; max weighted share gap ≤ 0.30 pp against the eligible pool).
- **Balanced Field & Source Panel (12,000 → 11,954):** For each of 19 first-listed S2 fields plus unclassified, 600 disjoint papers were selected: 200 verbatim **S2ORC GROBID** spans (12 Dec 2026 release; verbatim parser noise and internal newlines preserved, 191 strings > 200 chars, 11 > 512 chars, max 2,342 chars), 200 resolved S2 metadata affiliations on papers with an acquired PDF (`pdf_processed = true`), and 200 on papers without an acquired PDF (`pdf_processed = false`), spanning 6,193 journals and 1,388 DOI prefixes.
- **Additional Non-Latin Panel (5,000 → 4,999):** Exactly 2,500 verbatim S2ORC GROBID spans and 2,500 resolved metadata affiliations (`pdf_processed = false`, 2,236 from Crossref) passing an independent Unicode non-Latin script check across 18 writing-system groups, 19 fields, and 1,539 journals.
- **Zero-overlap verification:** Automated hash checks verified zero overlap across all 20 prior files, training/dev/replay pools, and across the three sub-populations by NFKC case-folded alphanumeric key, loose key, paper ID, and PDF hash.

### Label lifecycle (v1 → v2 → v3 → v4) and removal of 84 shared-name rows

1. **v1 → v2 (academy-prefix clarification, before scoring):** After making the academy-before-institute prefix rule explicit in the brief, **127 pattern-selected rows** (105 Armenian ԳԱԱ, 17 CJK 科学院, 5 other) were re-read by Opus 5.5 (`high`), changing **50 labels** (49 `yes` → `part`, 1 `part` → `yes`; 31 rows moved from link to no-link where the institute lacked a card).
2. **v2 → v3 (inactive ROR card restoration, after first scoring):** First scoring exposed that the initial packet builder had filtered out `inactive` ROR records before Pass 1, unlike training and dev gold. Row selection for restoration was strictly mechanical and score-free: every row whose pre-label system answer union held an `inactive` ROR record (**541 rows**, **573 inactive cards**; 22 withdrawn-only rows left untouched) was blind-labeled through the full Pass 1/Pass 2/Pass 3/knowledge/adjudication stack, updating 448 required sets and 29 optional sets. On identical frozen predictions, Accurate rose from 95.76% to 97.26% Weighted Exact and Setpoint Full rose from 94.68% to 96.16% ([blind 29k record](V2_TEST_REPORT_29K.md)).
3. **Post-scoring removal of 84 shared-name rows (29,000 → 28,916):** After scoring the 29,000 v3 rows, we adopted the deterministic [shared-name abstention rule](V2_SERVING.md#shared-name-abstention) for v2.0.1. Because that rule was selected after viewing the 29k results and matched exactly **84 rows** (37 holdout, 46 balanced panel, 1 non-Latin panel — all 84 allowing only an empty answer), all 84 IDs were permanently removed from the test set and moved into validation (`s2aff.v2.eval.inputs(..., "validation")`, growing validation from 2,271 to 2,355 rows). On the **28,916 retained rows**, turning the shared-name rule off vs. on changes **zero** predictions for any preset.
4. **v3 → v4 (100% double-blind reading, after scoring):** All **15,867** retained rows that had previously been settled on a single unanimous pass received a blind second reading from Opus 5.5 (`high`), with Fable 5.2 (`medium`) tie-breaking the 105 disagreements and Opus 5.5 (`high`) adjudicating 1 three-way split. Only **30 labels** changed across 15,867 rows (0.19%); on the 11 affected holdout rows, every evaluated system recorded identically 6 losses, 1 gain, and 4 ties (−0.04073 pp Weighted Exact across every system, leaving all paired deltas and CIs unchanged).

The final retained v4 label file (`SHA-256: 75a7b9e12a264995dc63bb2ecee66af91278a85566c78a9e4a98b8f43c3771f8`) has the following exact composition across its 28,916 rows:

| Composition property | Retained v4 count | Share of 28,916 |
| --- | ---: | ---: |
| Rows with ≥2 independent blind readings (2 passes / 3 passes) | 28,916 (27,544 / 1,372) | 100.0% |
| Rows adjudicated by senior adjudicator | 222 | 0.77% |
| Rows where evaluated systems disagreed | 10,604 | 36.67% |
| Empty-allowed rows (`required = []` and `optional = []`) | 4,109 | 14.21% |
| Single required organization (`required` count = 1) | 21,105 | 72.99% |
| Multi-organization rows (`required` count ≥ 2) | 3,385 | 11.71% |
| Rows with ≥1 `optional` record (`optional`-only: 317) | 1,623 | 5.61% |
| Rows with ≥1 `abstain` (`ambiguous`) record / ≥1 `former` record | 378 / 59 | 1.31% / 0.20% |
| Rows truncated at 200-char upstream production cap (`cut_at_limit`) | 885 | 3.06% |
| Evidence `basis`: `string` / `translation` / verified `knowledge` | 27,495 / 847 / 574 | 95.09% / 2.93% / 1.99% |

### Pre-registered 200,000-row unseen production follow-up

Because only 87 holdout rows separated Accurate and Setpoint Full on `Empty correct` (giving a 4.3-point 95% CI width), we pre-registered and ran a **200,000-row** equal-weight unseen production sample (`174,735` distinct strings, drawn from the same 0.5% frame excluding all training, tuning, dev, old-benchmark, and shared-name-rule strings; `inputs.jsonl` SHA-256 `0cfd2002…91dc7ed`). Note on overlap: strings from the 29,000-row collective test set were intentionally kept in the sampling frame so the sample represents all unseen-as-of-23-Dec traffic — **25,746 of the 200,000 rows** share a string with the 29,000 test inputs, and **605** labeled follow-up strings reuse their existing test labels without re-judging. All five systems (S2AFF v2.0.1 Fast/Balanced/Accurate at revision `0675ec2` and Setpoint Fast/Full 2.17) were run once each; blind labels were collected for **100% of rows where any of the five systems disagreed on empty vs. non-empty**, plus random calibration checks of 1,000 all-empty and 3,000 all-non-empty rows (`10,522` selected rows / `9,413` distinct labeled strings). Empty rows account for an estimated **8.96%** of production traffic (17,920 / 200,000). Follow-up results are reported side-by-side and never pooled with the 28,916-row retained test set.

---

## (c) Hardware, timing protocol, and system configurations

Every system was benchmarked end-to-end on the same NVIDIA L40S GPU SKU and identical CPU pinning, RAM limit, and 8×512 batching protocol.

### Standardized L40S environment and warm timing protocol

- **Hardware:** 1× **NVIDIA L40S (46 GB, SM 8.9)**, driver `570.124.06`, CUDA `12.8`, **16 pinned physical AMD EPYC 7713 CPU cores** (`taskset`), 80 GiB RAM, 8 GiB `/dev/shm`, Ubuntu 22.04.5, `HF_HUB_OFFLINE=1`. S2AFF v2.0.1 was measured at commit `54717d6` on `triton-cs-aus-454` (one unreplicated job; subsequent commits `0fba26f`, `b3a25d6`, and `e78fb47` stripped the temporary toggle, hardened CUDA locking/runtime guards, and fixed a CPU-only test `bfloat16` crash without changing CUDA kernels or re-timing on L40S). All competitor and legacy runs ran sequentially in isolated fresh processes on sibling node `triton-cs-aus-455` (same L40S SKU and 16-core pinning; replication pass `r2` ran on the same GPU UUID).
- **Input cohort (non-test):** 4,096 distinct affiliation strings (`1,603` T2 dev, `1,491` Prod dev, `1,002` S2 gap dev; SHA-256 `a94d52ba…`). No test-set file was read during timing. Note on route rate: Balanced and Accurate routed **8.98%** (368 / 4,096) of the timing cohort to Qwen, matching the **8.86%** occurrence-weighted production holdout rate; on noisier **GROBID PDF** inputs the route rate rises to **16.8%**, so Balanced and Accurate throughput is lower on pure PDF-extraction workloads than on normal mixed traffic.
- **Pass structure:** (1) one full observe pass over all 4,096 strings to warm models/caches/graphs and record reference outputs; (2) one warm-up pass over 200 singletons; (3) `torch.cuda.reset_peak_memory_stats()`; (4) **three timed passes** of `8 × 512`-string requests (forward, reverse, forward) with CUDA synchronization, reporting **median lists/s (min–max)**; (5) **200 single-string requests** (`random.Random(20261223)` sample) reporting **p50 / p95 / p99 ms**. Every timed pass verified **0 repeat mismatches** against the observe pass for every system.
- **Cross-hardware reference (S2AFF v2.0.1):** On 1× **NVIDIA H100 80 GB** (same 4,096-string protocol, prototype packed+fused kernels), S2AFF v2.0.1 reached **1,758.6 lists/s** (Fast, p99 17.7 ms), **872.6 lists/s** (Balanced, p99 25.0 ms), and **633.3 lists/s** (Accurate, p99 34.4 ms) with 0 invariance diffs. On a consumer **10 GB RTX 3080** under WSL2 with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, it reached **381.0 lists/s** (Fast, 4.96 GiB reserved), **158.5–160.9 lists/s** (Balanced, 8.26 GiB reserved), and **108.2 lists/s** (Accurate path, 8.66 GiB reserved); see [V2_PERFORMANCE.md](V2_PERFORMANCE.md).

### Exact per-system configurations and optimizations

- **S2AFF v2.0.1 (Fast / Balanced / Accurate):** Default [packed and fused CUDA engine](V2_SERVING.md#packed-and-fused-cuda-inference) (`54717d6`, `torch 2.10.0+cu128`, `transformers 4.57.6`, `triton 3.6.0`, `RAYON_NUM_THREADS=16`, `TOKENIZERS_PARALLELISM=true`): packed FlashAttention varlen retrieval + prefix KV reuse, packed mmBERT, bf16 index scan with fp32 top-64 rescoring, fused fp16 Qwen QKV and gate/up projections, two-stream concurrent Accurate scoring, and CUDA graphs enabled by default.
- **Setpoint Fast & Full 2.17:** `ror-set-point-matching` (`d8ef4ed`), Python 3.12.13 (`uv sync --frozen --extra gpu`), `torch 2.6.0+cu124`, `flash-attn 2.7.4.post1`, packed FlashAttention path and `torch.compile` active, 16-worker `LexicalIndex.pool` forked before CUDA, prebuilt record-vector caches (`fast_index.safetensors` / `record_vectors.pt`), `batch_tokens=65536`. Both modes were replicated in a second run (`r2`); Setpoint Fast showed ~9% run-to-run variance on the same GPU (937.0 in `r1`, 855.6 in `r2`), plotted as its horizontal spread.
- **OpenAlex v3 public:** `openalex-affiliation-matcher` (`722ee08`), `torch 2.10.0+cu128`, `transformers 4.57.6`, `sentence-transformers 5.7.0`, 16 forked lexical workers, fp16 `multilingual-e5-base` dense retrieval + bf16 student cross-encoder (8 DataLoader workers) + frozen `decide_many` chooser. **One lossless serving fix:** the dense encoder and name-embedding matrix were kept GPU-resident across requests instead of reloading from disk per call (512/512 identical dense ranks verified).
- **S2AFF v0.300 (Legacy, maximized with zero answer changes):** `S2AFF` (`29a1d31`), `s2aff_rust 0.300`, `LightGBM 4.6.0`, `simpletransformers 0.70.5`, `S2AFF_ROR_VERSION=v2.17-2026-12-14`, `PYTHONHASHSEED=0`, prebuilt Rust index caches, NER eval batch 8 fp16 on GPU.
  - **Python-only stages 1–2 (`pipeline="python"`):** **0.73 lists/s** (capped at 128 strings; 61× slower than stock Rust).
  - **Stock Rust+GPU (`S2AFF(use_cuda=True)`):** **44.5 lists/s**. Profiling revealed it is CPU/GIL-bound (on 512 strings: NER takes 1.45 s on GPU vs. 9.57 s for stages 1+2).
  - **Maximized lossless Rust+GPU (`mp8_pipe64_c8`):** **128.4 lists/s** (**2.89×** cross-run vs. `r1` stock Rust, **2.48×** on the same-run `r2` 1,024-row screen, **176×** Python-only, with **0 full-record diffs and 0 top-1 diffs** across all 4,096 strings and 200 singletons). Achieved by forking 16 copy-on-write worker processes before CUDA/Rayon/OpenMP init (`RAYON_NUM_THREADS=1`, LightGBM `num_threads=1`, 10.75 GiB host PSS), running unmodified batch-8 GPU NER in the main process on 64-string sub-blocks (preserving exact NER batch composition), and pipelining 8-string chunks to workers via `map_async` so GPU NER overlaps CPU stages 1+2. Larger NER batch sizes (128/512) and fp16 NER weights were screened and rejected because each altered 1–3 records per 1,024 rows.

### Apples-to-apples L40S speed, latency, protocol VRAM, and invariance

Memory columns report **like-for-like PyTorch peak allocated / peak reserved VRAM during the timed `8 × 512` protocol passes** for every system (`batch_mem`), excluding out-of-protocol whole-cohort calls.

| System | L40S lists/s, median (min–max) | 1-request 4,096 lists/s | Singleton p50 / p95 / p99 (ms) | Protocol peak alloc (GiB) | Protocol peak reserved (GiB) | Repeat / Singleton answer diffs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **S2AFF v2.0.1 Fast** (`aus-454`) | **1,045.3** (1,044.6–1,048.0) | — | **23.3 / 23.9 / 24.1** | 4.74 | 4.94 | **0 / 0** |
| **S2AFF v2.0.1 Balanced** (`aus-454`) | **459.0** (459.0–464.2) | — | **23.4 / 39.2 / 43.3** | 7.99 | 8.74 | **0 / 0** |
| **S2AFF v2.0.1 Accurate** (`aus-454`) | **306.1** (305.9–306.7) | — | **23.6 / 51.0 / 62.7** | 11.42 | 12.97 | **0 / 0** |
| Setpoint Fast 2.17 (r1 / r2, `aus-455`) | 937.0 (934.4–942.9) / 855.6 (848.8–869.4) | 1,221.2 / 1,105.7 | 36.9 / 55.9 / 63.9 (r2: 35.6 / 52.4 / 56.0) | 4.86 | 5.58 | 0 / 0 (14 score diffs) |
| Setpoint Full 2.17 (r1 / r2, `aus-455`) | 213.4 (213.3–213.5) / 211.2 (210.1–215.0) | 219.2 / 221.1 | 25.2 / 37.6 / 44.7 (r2: 24.4 / 26.0 / 26.5) | 3.53 | 5.64 | 0 / 2 (123 score diffs) |
| OpenAlex v3 public (`aus-455`) | 67.1 (66.6–67.6) | 75.6 | 620.1* / 810.4 / 892.4 | 4.14 | 12.87 | 0 / 4 record diffs |
| S2AFF v0.300 (opt. Rust+GPU, `aus-455`) | **128.4** (120.6–129.1) | — | 103.5 / 174.3 / 210.5 | 1.92 | 1.95 | **0 / 0** |
| S2AFF v0.300 (stock Rust+GPU, `aus-455`) | 44.5 (44.0–44.6) | — | 120.5 / 205.9 / 250.1 | 1.92 | 1.95 | 0 / 0 |
| S2AFF v0.300 (Python-only, `aus-455`) | 0.73 (128-row cap) | — | — | — | — | — |

Notes: (1) Under the separate out-of-protocol `1-request 4,096` call (not run for S2AFF v2.0.1), peak allocated / reserved / `nvidia-smi` memory rises to `7.59 / 9.18 / 9.70` GiB for Setpoint Fast and `4.30 / 14.91 / 15.42` GiB for OpenAlex v3 (Setpoint Full stays `3.53 / 5.64 / 6.16` GiB; S2AFF v0.300 stays `1.92 / 1.95 / 2.45` GiB GPU + `10.75` GiB host RAM PSS for the 16-process optimized variant). (2) *OpenAlex singleton latency (`620.1 ms` p50) runs with `student_workers=8`, which spawns a fresh 8-worker PyTorch `DataLoader` per call in `matcher/student.py`; singletons were not re-timed with `workers=0`. (3) Under the `8 × 512` protocol, S2AFF v2.0.1 Fast (`1,045.3 lists/s` in one run on `aus-454`) is comparable to or faster than Setpoint Fast (`855.6–937.0 lists/s` across two runs on `aus-455`, ~9% run-to-run spread).

---

## (d) Development and test results (with post-hoc rules broken out)

Two post-hoc rules exist in the evaluation record and are explicitly separated from raw model outputs below:

1. **All post-hoc rules on top of S2AFF v2.0.1 outputs (lumped):** S2AFF v2.0.1 adds exactly one post-hoc layer on top of the frozen v2.0 neural reader probabilities — the **[shared-name abstention rule](V2_SERVING.md#shared-name-abstention)** (abstaining on bare names/acronyms matching unrelated active ROR records, with a Rule 9 multi-country company exemption; the preregistered generic-name branch was evaluated and intentionally **not** shipped because it caused 7–8 regressions on the 29k selection sample).
2. **S2AFF v0.300 post-hoc threshold:** Legacy v0.300 can be evaluated raw (`v0.300 raw`) or with a post-hoc `0.50` LightGBM score cutoff (`v0.300 + 0.50 cut`) that converts low-confidence predictions into abstentions.

### D1. Development suites — base models (post-hoc rules excluded)

All cells report **Exact Match / Link F1 (%)** on the five development suites from the [pre-freeze evaluation](V2_PREFREEZE_REPORT.md) (scored on certified candidate lists): `Old micro` (54,616 rows across 11 public benchmarks), `Old macro` (equal average across the 11 sources), `T2 kept` (3,235 rows), `Prod kept` (2,958 rows), and `S2 gap dev` (1,817 rows; note: L40S live Fast is `96.203` vs. `96.258` on certified lists). S2AFF v2.0 rows below are base neural outputs **without** the v2.0.1 shared-name rule; `v0.300 + 0.50 cut` is shown in its own row to separate its post-hoc cutoff.

| System | Old micro (54,616) | Old macro (11 src) | T2 kept (3,235) | Prod kept (2,958) | S2 gap dev (1,817) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **S2AFF v2.0 Fast (base)** | 97.990 / 98.942 | 98.028 / 98.815 | 98.269 / 99.119 | 98.411 / 99.231 | 96.258 / 97.822 |
| **S2AFF v2.0 Balanced (base)** | 98.559 / 99.255 | 98.436 / 99.016 | 98.764 / 99.336 | 98.952 / 99.497 | 97.193 / 98.347 |
| **S2AFF v2.0 Accurate (base)** | **98.669 / 99.310** | **98.540 / 99.062** | **98.764 / 99.321** | **98.986 / 99.481** | **97.468 / 98.455** |
| Setpoint Full 2.17 | 97.64 / 98.78 | 97.71 / 98.61 | 97.81 / 98.94 | 97.36 / 98.72 | 95.21 / 97.28 |
| Setpoint Fast 2.17 | 97.37 / 98.61 | 97.26 / 98.37 | 97.47 / 98.74 | 97.16 / 98.50 | 94.94 / 96.84 |
| OpenAlex v3 public | 89.32 / 93.99 | 89.27 / 94.05 | 87.36 / 93.01 | 86.95 / 92.67 | 85.53 / 90.94 |
| S2AFF v0.300 (raw) | 74.64 / 82.70 | 72.66 / 82.92 | 74.16 / 82.78 | 74.54 / 82.86 | 70.01 / 77.75 |
| S2AFF v0.300 (+0.50 cutoff) | 75.93 / 83.49 | 73.57 / 83.55 | 75.12 / 83.48 | 75.35 / 83.29 | 72.43 / 79.61 |

### D2. Explicit breakout of all post-hoc rules on top of S2AFF v2.0.1 outputs

The table below isolates the exact effect of the lumped v2.0.1 post-hoc layer (`shared_name_guard=False` vs. `shared_name_guard=True`) across every development, validation, and test population:

| Dataset (rows) | Rule fires | Preset | Base (no post-hoc) | +Post-hoc (shared-name rule) | Δ Exact (pp) / Outcome |
| --- | ---: | --- | ---: | ---: | --- |
| **Old test micro** (54,616, L40S exact) | 17 | Fast / Bal / Acc | 97.988 / 98.552 / 98.669 | 97.964 / 98.528 / 98.645 | **−0.024** each (4 already empty, 13 correct → wrong); packed+fused default with rule on: 97.968 / 98.530 / 98.651 |
| **T2 dev** (3,278) & **Prod dev** (3,000) | 1 each | Fast / Bal / Acc | — | −1 correct on each | **−0.03** pp on each suite |
| **S2 gap dev** (1,817, certified / L40S live) | 0 | Fast / Bal / Acc | 96.258 (96.203 live) / 97.193 / 97.468 | 96.258 (96.203 live) / 97.193 / 97.468 | **±0.000** (no fires) |
| **Moved validation slice** (84) | 84 | Fast / Bal / Acc | 47.6 / 41.7 / 45.2 | **100.0 / 100.0 / 100.0** | **+44 / +49 / +46 fixed, 0 broken** (40 / 35 / 38 already empty) |
| **Retained v4 test set** (28,916) | **0** | Fast / Bal / Acc | **96.838 / 97.386 / 97.479** | **96.838 / 97.386 / 97.479** | **±0.000** (all 84 firing rows moved out of test; off == on) |
| **All 29,000 rows** (v3 selection sample, weighted 12k holdout) | 84 | Fast / Bal / Acc | 96.72 / 97.16 / 97.26 | 96.91 / 97.45 / 97.54 | **+0.192** [0.111, 0.283] / **+0.293** [0.164, 0.450] / **+0.276** [0.149, 0.431] (44 / 49 / 46 fixed, 0 broken) |

*Note on rejected generic-name guard:* In the original blind 29k selection experiment ([V2_TEST_REPORT_29K.md](V2_TEST_REPORT_29K.md)), an extended preregistered guard that also abstained on generic descriptions fired 232 times and raised Accurate weighted Exact to 97.67% (83 fixes, 7 breaks; empty correct 86.56% → 91.28%), but all 7–8 regressions came from the generic branch. Only the 0-break shared-name rule was shipped in v2.0.1.

### D3. Retained 28,916-row v4 test set — headline unseen holdout (post-hoc rules excluded)

All scores below are percentages on the **11,963-row retained unseen holdout** (v4 labels, SHA-256 `75a7b9e1…`; 10,000 stratified paper-bootstrap draws, seed 0). All post-hoc rules are excluded (v2.0.1 shared-name rule has 0 fires on the 28,916 retained rows; S2AFF v0.300 is evaluated raw). S2AFF v2.0.1 rows use the default packed and fused CUDA engine (`54717d6`); competitor CIs match [V2_TEST_REPORT.md](V2_TEST_REPORT.md) (`eval-v4` 10,000-draw bootstrap; Stage 2 paired resamples differ by ≤ 0.02 pp from RNG draw order).

| System | Weighted Exact [95% CI] | Weighted Link F1 [95% CI] | Link P | Link R | P@1 | Empty correct [95% CI] | False empty ↓ | Abstain P / R | Distinct-str Exact | Raw Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S2AFF v2.0.1 Fast** | **96.838** [96.514, 97.161] | **98.350** [98.163, 98.536] | 97.930 | 98.775 | 98.648 | 86.653 [84.420, 88.817] | 0.417 | 95.441 / 79.558 | 96.220 | 96.707 |
| **S2AFF v2.0.1 Balanced** | **97.386** [97.065, 97.691] | **98.673** [98.496, 98.844] | 98.507 | 98.840 | 98.805 | 88.665 [86.324, 90.912] | **0.399** | **95.733** / 81.511 | 97.062 | 97.308 |
| **S2AFF v2.0.1 Accurate** | **97.479** [97.166, 97.777] | **98.732** [98.557, 98.896] | **98.539** | **98.926** | **98.807** | 88.567 [86.179, 90.778] | 0.414 | 95.575 / 81.449 | **97.235** | **97.425** |
| Setpoint Full 2.17 | 96.291 [95.939, 96.625] | 98.081 [97.884, 98.266] | 98.238 | 97.923 | 98.545 | 89.276 [87.348, 91.145] | 0.893 | 91.321 / 85.539 | 95.629 | 96.055 |
| Setpoint Fast 2.17 | 95.782 [95.388, 96.168] | 97.767 [97.532, 97.990] | 98.173 | 97.363 | 98.238 | 89.396 [87.015, 91.598] | 1.082 | 89.719 / **85.994** | 95.126 | 95.653 |
| OpenAlex v3 public | 86.868 [86.242, 87.481] | 92.487 [92.093, 92.882] | 97.349 | 88.088 | 93.340 | **90.637** [88.363, 92.694] | 5.285 | — | 84.130 | 86.274 |
| S2AFF v0.300 (raw) | 74.921 [74.130, 75.751] | 83.414 [82.839, 84.001] | 90.134 | 77.625 | 92.162 | 43.086 [40.093, 46.168] | 2.338 | — | 69.217 | 73.761 |

*Fallback fixed-shape parity note:* Compared to the archived fallback fixed-shape v2.0.1 predictions (Weighted Exact `96.861 / 97.402 / 97.487`), the default packed and fused CUDA engine (`54717d6`) changed only `16 / 12 / 14` answer sets across all 28,916 retained rows (`0/3`, `0/2`, `0/1` W/L on the 11,963-row unseen holdout; paired ΔExact `−0.024 / −0.016 / −0.008` pp; every McNemar *p* ≥ 0.125 across every panel and source, and 0.000 pp change on Empty Correct for all three presets).

**Paired comparisons on the 11,963-row weighted unseen holdout:**

| Comparison | Δ Weighted Exact [95% CI] | Δ Weighted Link F1 [95% CI] | Δ Empty correct [95% CI] | Raw W / L / T | McNemar *p* |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v2.0.1 Fast − Setpoint Fast 2.17** | **+1.056** [+0.684, +1.447] | **+0.584** [+0.385, +0.791] | −2.743 [−5.004, −0.305] | 302 / 176 / 11,485 | 8.9 × 10⁻⁹ |
| **v2.0.1 Fast − Setpoint Full 2.17** | **+0.547** [+0.214, +0.891] | **+0.270** [+0.087, +0.455] | −2.623 [−4.629, −0.722] | 254 / 176 / 11,533 | 2.0 × 10⁻⁴ |
| **v2.0.1 Balanced − Setpoint Full 2.17** | **+1.096** [+0.738, +1.451] | **+0.593** [+0.406, +0.775] | −0.611 [−2.919, +1.421] | 291 / 141 / 11,531 | 4.4 × 10⁻¹³ |
| **v2.0.1 Accurate − Setpoint Full 2.17** | **+1.188** [+0.834, +1.537] | **+0.651** [+0.469, +0.832] | −0.709 [−2.980, +1.287] | 293 / 129 / 11,541 | 9.2 × 10⁻¹⁶ |
| **v2.0.1 Accurate − Setpoint Fast 2.17** | **+1.697** [+1.350, +2.049] | **+0.965** [+0.781, +1.155] | −0.829 [−2.421, +0.726] | 336 / 124 / 11,503 | 1.2 × 10⁻²³ |

### D4. Source, script, and pooled panels on the retained 28,916-row v4 test set

Cells report **Exact Match / Link F1 (%)** (post-hoc rules excluded). S2AFF v2.0.1 widens its margin on the hardest production slices — **+2.55 pp Exact over Setpoint Full on GROBID PDF extractions** (`96.25%` vs. `93.70%`, *p* = 1.6 × 10⁻¹¹) and **+2.34 pp Exact on the 4,999-row non-Latin panel** (`94.08%` vs. `91.74%`, *p* = 2.4 × 10⁻⁸), where Accurate also leads Setpoint Full on Empty Correct by **+6.01 pp** (`95.30%` vs. `89.29%`).

| Panel / Source | Rows | v2.0.1 Fast | v2.0.1 Balanced | v2.0.1 Accurate | Setpoint Full 2.17 | Setpoint Fast 2.17 | OpenAlex v3 | S2AFF v0.300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pooled collective (all retained)** | 28,916 | 95.72 / 97.59 | 96.33 / 97.96 | **96.49 / 98.04** | 94.84 / 97.09 | 94.59 / 96.88 | 85.08 / 90.77 | 71.28 / 79.24 |
| **Balanced field & source panel** | 11,954 | 95.79 / 97.62 | 96.43 / 98.03 | **96.56 / 98.07** | 94.93 / 97.09 | 94.63 / 96.89 | 86.96 / 91.74 | 74.33 / 81.46 |
| ↳ Metadata with PDF | 3,986 | 96.21 / 98.01 | 96.81 / 98.40 | **96.91 / 98.41** | 95.84 / 97.81 | 95.13 / 97.52 | 87.26 / 92.48 | 75.09 / 82.76 |
| ↳ Metadata without PDF | 3,968 | 95.84 / 97.56 | 96.27 / 97.81 | **96.52 / 97.96** | 95.26 / 97.26 | 95.36 / 97.31 | 88.46 / 92.63 | 75.35 / 82.72 |
| ↳ GROBID PDF extractions | 4,000 | 95.33 / 97.28 | 96.20 / 97.86 | **96.25 / 97.84** | 93.70 / 96.23 | 93.40 / 95.90 | 85.17 / 90.20 | 72.55 / 78.99 |
| **Additional non-Latin panel** | 4,999 | 93.20 / 95.36 | 93.78 / 95.71 | **94.08 / 95.93** | 91.74 / 94.49 | 91.96 / 94.36 | 77.74 / 83.34 | 58.07 / 63.22 |
| ↳ Non-Latin GROBID | 2,500 | 93.16 / 95.74 | 93.84 / 96.32 | **93.92 / 96.38** | 91.96 / 95.08 | 92.08 / 94.81 | 78.04 / 84.89 | 58.84 / 66.45 |
| ↳ Non-Latin metadata w/o PDF | 2,499 | 93.24 / 94.90 | 93.72 / 94.95 | **94.24 / 95.37** | 91.52 / 93.78 | 91.84 / 93.81 | 77.43 / 81.36 | 57.30 / 59.36 |

### D5. Pre-registered 200,000-row unseen production follow-up

S2AFF v2.0.1 predictions on the follow-up used commit `0675ec2` (the fallback fixed-shape engine with the v2.0.1 shared-name rule active; shared-name rows were already excluded at sample draw, matching the retained test set), 5,000 distinct-string bootstrap draws, seed `20261223`. As noted in Section (b), 25,746 of 200,000 rows share a string with the 29k test inputs and 605 labeled strings reuse test labels.

| System | Empty correct [95% CI] | Exact [95% CI] | Primary / secondary paired contrasts vs. Setpoint |
| --- | ---: | ---: | --- |
| **S2AFF v2.0.1 Fast** (`0675ec2`) | 87.78 [85.10, 90.40] | 96.81 [96.31, 97.28] | vs. SP Full: Empty **−1.98** [−3.29, −0.89] (behind), Exact +0.42 [−0.03, +0.87]; vs. SP Fast: Empty −1.01 [−2.30, +0.53] (tied), Exact **+1.12** [+0.62, +1.64] |
| **S2AFF v2.0.1 Balanced** (`0675ec2`) | 89.22 [86.45, 91.93] | 97.33 [96.88, 97.77] | vs. SP Full: Empty −0.54 [−2.04, +0.67] (tied), Exact **+0.95** [+0.50, +1.41] |
| **S2AFF v2.0.1 Accurate** (`0675ec2`) | 89.22 [86.47, 91.93] | **97.39** [96.94, 97.82] | vs. SP Full (primary): Empty −0.54 [−2.03, +0.66] (tied), Exact **+1.01** [+0.56, +1.46] |
| Setpoint Full 2.17 | **89.75** [87.24, 92.12] | 96.38 [95.88, 96.86] | Reference |
| Setpoint Fast 2.17 | 88.79 [86.11, 91.42] | 95.69 [95.10, 96.24] | Reference |

---

## (e) Metric definitions and apples-to-apples Pareto frontiers

### Metric definitions

Let `A_i` be a system's predicted set of ROR IDs on row `i` (on the retained v4 test set, no successor canonicalization is applied because Rule 1 treats `inactive` records as distinct targets; only the legacy dev scorer `s2aff.v2.eval` applies an optional successor map), `R_i` be the row's set of **required** ROR IDs, `O_i` be its set of **optional** ROR IDs, and `w_i` be the row's weight (`test_weight` for the occurrence-weighted holdout, `test_string_weight` for distinct-string estimates, or `1` for equal-weight panels and pooled scores):

- **Exact Match (Exact):** The weighted fraction of rows satisfying `R_i ⊆ A_i ⊆ R_i ∪ O_i`. Every required organization must be returned, optional organizations are neither required nor penalized, and returning any `former`, `abstain`, or `wrong` ID fails Exact Match. On empty-allowed rows (`R_i = ∅, O_i = ∅`), Exact Match requires `A_i = ∅`.
- **Link Precision, Link Recall, and Link F1:** Pooled micro link-level metrics ignoring optional predictions. For each row `i`, let `TP_i = count(A_i ∩ R_i)`, `FP_i = count(A_i \ (R_i ∪ O_i))`, and `FN_i = count(R_i \ A_i)`. Aggregating weighted counts `TP = Σ w_i TP_i`, `FP = Σ w_i FP_i`, `FN = Σ w_i FN_i`:
  - `Link Precision = TP / (TP + FP)`
  - `Link Recall = TP / (TP + FN)`
  - `Link F1 = 2·TP / (2·TP + FP + FN)`
  On FP-only slices (`TP = FN = 0, FP > 0`), `Link F1 = 0`. When `2·TP + FP + FN = 0` (no required links and no false positives), the test scorer returns `NaN` (evaluated via `Empty correct` and `Exact`) while the dev scorer (`s2aff.v2.eval`) reports `100%`.
- **Precision@1 (P@1):** Conditional on rows requiring at least one link (`R_i ≠ ∅`), the weighted fraction whose first-ranked predicted ROR ID lies in `R_i` (`top_required / required_rows`). Abstaining on a linkable row counts as a miss, and optional-only top-1 predictions do not count.
- **Empty Correct (Abstention Rate on Empty Rows):** Conditional on rows allowing **no** links (`R_i = ∅` and `O_i = ∅`; 1,163 rows in the retained holdout), the weighted fraction on which the system returns `A_i = ∅`.
- **False Empty (↓ lower is better):** Conditional on rows requiring **at least one** link (`R_i ≠ ∅`; 10,685 rows in the retained holdout), the weighted fraction on which the system mistakenly abstains (`A_i = ∅`).
- **Abstain Precision & Abstain Recall:** Treating abstention (`A_i = ∅`) as the positive class over all rows: `Abstain Precision` is the weighted fraction of system abstentions that occur on rows with `R_i = ∅` (no required links), and `Abstain Recall` is the weighted fraction of `R_i = ∅` rows on which the system abstains.
- **Confidence Intervals:** All retained-test 95% CIs use **10,000 paired paper-cluster bootstrap draws** within design strata (seed 0), preserving within-paper correlation and re-evaluating ratios (`Link F1`, conditional rates) inside every bootstrap replicate.

### Apples-to-apples Pareto plots (28,916 retained v4 test set vs. L40S speed)

Every plot below pairs a single metric on the **28,916-row retained v4 test set** (**post-hoc rules excluded** — v2.0.1 has 0 shared-name fires on retained rows; v0.300 is plotted raw) against **1× NVIDIA L40S throughput (`lists/s`, log scale)** under the same `8 × 512` protocol across sibling cluster nodes (`triton-cs-aus-454` for S2AFF v2.0.1 at `54717d6`; `triton-cs-aus-455` for competitors). Vertical error bars show 95% bootstrap CIs (where smaller than the marker on high-accuracy plots, exact CI bounds are in Table D3); horizontal bars show the measured `r1–r2` or min–max throughput range anchored at each system's measured headline `r1` median. The **neutral dark-slate step curve** traces the empirical Pareto frontier by point estimate (independent of model family). Dashed arrows connect stock S2AFF v0.300 Rust+GPU (`44.5 lists/s`) to its lossless optimized counterpart (`128.4 lists/s`, identical predictions).

#### 1. Weighted Holdout Exact Match (11,963 unseen occurrence-weighted rows)

![Pareto Frontier: Weighted Holdout Exact Match vs. L40S Speed](assets/pareto_weighted_exact.png)

*Vector version:* [pareto_weighted_exact.svg](assets/pareto_weighted_exact.svg) · **Takeaway:** All three S2AFF v2.0.1 presets form the entire Pareto frontier. **Fast** (`1,045.3 lists/s`, `96.84%`) is comparable to or faster than Setpoint Fast (`856–937 lists/s`, `95.78%`) under the 8×512 protocol and `+0.55 pp` more accurate than Setpoint Full (`211–213 lists/s`, `96.29%`). **Balanced** (`459.0 lists/s`, `97.39%`) is `2.15×` faster and `+1.10 pp` more accurate than Setpoint Full; **Accurate** (`306.1 lists/s`, `97.48%`) pushes Exact Match another `+0.09 pp` higher while remaining `1.43×` faster than Setpoint Full.

#### 2. Weighted Holdout Link F1 (11,963 unseen occurrence-weighted rows)

![Pareto Frontier: Weighted Holdout Link F1 vs. L40S Speed](assets/pareto_weighted_link_f1.png)

*Vector version:* [pareto_weighted_link_f1.svg](assets/pareto_weighted_link_f1.svg) · **Takeaway:** S2AFF v2.0.1 again occupies the entire Pareto frontier (`98.35% / 98.67% / 98.73%`), reducing link-level error rate by **34% relative to Setpoint Full** (`1.27%` vs. `1.92%` error for Accurate vs. Setpoint Full) while improving both Link Precision (`98.54%` vs. `98.24%`) and Link Recall (`98.93%` vs. `97.92%`).

#### 3. Pooled Collective Exact Match (all 28,916 retained v4 rows)

![Pareto Frontier: Pooled Collective Test Exact Match vs. L40S Speed](assets/pareto_pooled_exact.png)

*Vector version:* [pareto_pooled_exact.svg](assets/pareto_pooled_exact.svg) · **Takeaway:** When oversampled GROBID PDF extractions and non-Latin strings are pooled alongside the unseen holdout, S2AFF v2.0.1's lead widens further — **Accurate (`96.49%`)** leads Setpoint Full (`94.84%`) by **+1.65 pp** (*p* = 1.6 × 10⁻³⁷) and **Balanced (`96.33%`)** leads by **+1.49 pp**.

#### 4. Non-Latin Panel Exact Match (4,999 non-Latin rows across 18 script groups)

![Pareto Frontier: Non-Latin Panel Exact Match vs. L40S Speed](assets/pareto_nonlatin_exact.png)

*Vector version:* [pareto_nonlatin_exact.svg](assets/pareto_nonlatin_exact.svg) · **Takeaway:** Non-Latin scripts exhibit the largest gap between neural multilingual architectures and legacy systems. S2AFF v2.0.1 spans the full frontier (**93.20% / 93.78% / 94.08%**), leading Setpoint Full (`91.74%`) by **+2.34 pp**, Setpoint Fast (`91.96%`) by **+2.12 pp**, OpenAlex v3 (`77.74%`) by **+16.34 pp**, and legacy S2AFF v0.300 (`58.07%`) by **+36.01 pp**.

#### 5. Abstention — Empty Correct and False Empty (1,163 empty-allowed holdout rows)

![Pareto Frontier: Abstention (Empty Correct) vs. L40S Speed](assets/pareto_empty_correct.png)

*Vector version:* [pareto_empty_correct.svg](assets/pareto_empty_correct.svg) · **Takeaway:** Empty Correct is the only metric where non-S2AFF systems sit on the empirical point-estimate frontier (**OpenAlex v3 → Setpoint Fast → S2AFF v2.0.1 Fast**, though the top five systems' ±2 pp 95% CIs overlap substantially), because abstaining more aggressively raises Empty Correct at the direct cost of **False Empty** (`FE`) on linkable rows. OpenAlex v3 reaches `90.64%` Empty Correct only by abstaining erroneously on **5.29%** of linkable rows (`88.09%` Link Recall); Setpoint Fast (`89.40%`) and Setpoint Full (`89.28%`) carry **1.08%** and **0.89%** False Empty rates. S2AFF v2.0.1 Balanced (**88.67%**) and Accurate (**88.57%**) stay statistically tied with Setpoint Full on Empty Correct (confirmed on the 200k follow-up) while holding False Empty to **0.40–0.41%** (Abstain Precision **95.6–95.7%** vs. **91.3%** for Setpoint Full); Fast (**86.65%**) trades roughly 2–2.6 pp of Empty Correct for higher speed while keeping False Empty at **0.42%**.
