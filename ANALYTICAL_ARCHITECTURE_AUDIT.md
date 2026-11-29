# Lyon Mobility Intelligence analytical pipeline audit

## Scope and deployment status

The baseline was commit `4fd1949ec7ecf26b0773475a2215f9ab23ac1695`. The changes in this report are local. The validated GIS data was unchanged. All Gemini plans in the new tests came from controlled transport fixtures. No live provider calls were made for this change.

## What failed and where

Both dashboard modes call the same assistant panel and consensus coordinator. The dashboard operated on a different contract from the separate Gemini tool-calling client. The tool registry already supported a bounded set of joins, grouped counts, numeric aggregates and arithmetic on evidence references. The dashboard's three-agent schema represented a single named operation and the independent language router selected just one branch. Neither could express the relationship between a ranked selection and its citywide denominator.

On an archived baseline, the first exact question returned 45. The top-three share and the minimum question both yielded no number. An English comparison that requested the difference returned just the two underlying counts. A density-and-coverage question returned only coverage. The legacy fallback could run an unsupported query through another parser, which could drop the request's qualifiers or explain the limits of a different operation. The former backend label also conflated verified local execution with provider availability and plan rejection.

The prior dedicated ranking logic explicitly refused ascending order, K and a combined share. A list of all nine district IDs in a Gemini plan would also exceed the eight-scope schema bound. The city scope remains a single validated identifier, and the executor expands it to the nine districts.

## Local changes

1. **Typed plans.** Three Gemini strategies still produce declarative plans. The strict schema now carries ranking direction, K, the requested same-mode share, an allowlisted set of measures, and a bounded comparison operation. Extra fields, duplicate items and invalid combinations are rejected. The provider never supplies a number, a formula string, a column name to execute, or a winning district.
2. **Scope and compilation.** The local language router resolves explicit scope before using selected or prior IRIS. A citywide district ranking clears incidental reference areas. Contradictory explicit scope, ambiguous aliases and unsupported filters are withheld. The compiler maps admitted requests onto the existing read-only operators. Composed comparisons preserve the order of named areas so a difference or ratio cannot be reversed through plan normalization.
3. **Verification.** The primary executor and source replay compare geographic arguments, units, values, source digests, stop identities and operands. A spatial count compares the projected primary join against a WGS84 source-polygon replay. Ranked counts verify each district's ID digest, including empty districts, before independently checking the cutoff and combined share. For validated scopes, the source replay checks every returned measure. If model plans disagree or unanimously contradict the admitted intent, deterministic verification still governs the answer. The existing blind NumPy path adjudicates district rank discrepancies. For composed comparisons, the alternate replay uses the original question and a frozen source manifest, reuses the local interpretation contract and uses SQLite for indicator sums. It is an alternate execution check, not a separate language parser.
4. **Response and provenance.** The downloadable report separates query state, provider state, plan alignment and numeric authority. It includes the full district ranking, selected districts and numerator/denominator when requested, or an ordered composition ledger and independent operands. Simple and Expert use the same answer and report. Expert adds the method and evidence. Typed requests no longer fall through to the legacy snapshot path. Existing static indicators and legacy follow-ups retain the snapshot path with explicit provenance and a separate authority label. They do not receive an independent-GIS label.

## Supported scope

| Operation | Supported combinations |
| --- | --- |
| Filter and resolve geography | Allowlisted city, district, municipality and IRIS identifiers. Two explicitly resolved areas for composed comparisons. Existing single-operation limits remain. |
| Filter transport | All stops or one supported TCL mode. A selected mode must not silently apply to area or PMR indicators. Mixed stop-and-indicator queries must explicitly identify the indicators as all-mode if a mode is named. |
| Spatial join and counts | Distinct stop IDs using validated IRIS assignment, or an explicit boundary-inclusive spatial join. Missing or duplicate IDs withhold a result. |
| Grouping, sorting, ranking | Lyon district stop counts, ascending or descending, top or bottom 1–9, and full grouping. Include all ties at the cutoff. Empty districts retain zero counts. |
| Sum, minimum, maximum, average | Approved per-IRIS stop counts from the validated indicator snapshot. Also sum two disjoint geographic stop counts. |
| Ratios, percentages and comparisons | Per-area mode shares, ordered area differences and ratios on one measure, percentages of the second area, and the combined share of a ranked selection within its same-mode Lyon total. |
| Coverage, density and accessibility | Coverage at 300 m and 500 m, stop density using total area, and PMR-positive share among known statuses. Operands are verified separately. |
| Multiple measures | Up to five allowlisted measures, at most two scopes and eight executor steps. Existing verified single-purpose graph and optimization operations remain available. |

Unsupported requests include arbitrary expressions or columns, arbitrary GROUP BY, unrestricted nesting, time and service-day filters, platform amenities, physical station inference, multiple mode filters in one plan, and mode-specific area coverage or PMR. The ranking composer supports a combined share of the citywide same-mode total or an explicitly requested citywide all-mode total. Shares across arbitrary compound geographies are withheld. Zero or missing denominators do not produce a percentage. The parser supports bounded French and English forms. It cannot establish that every out-of-vocabulary clause in unrestricted prose was understood. Ordinary stored-assignment counts rely on the validated IRIS join, while an explicit spatial join replays geometry at query time. Independent methods share the same source snapshot and cannot diagnose an error common to the source.

## Regression acceptance

| Exact regression | Local result |
| --- | --- |
| Most Lyon tram stop points | Lyon 8, 45 distinct IDs |
| Top three and combined share | Lyon 8, 7 and 3 with 45, 25 and 22. Their disjoint sets contain 92 of the city's 106 matched IDs, or 86.79245283018868%. |
| Fewest Lyon tram stop points | Lyon 1, 4, 5 and 9 tied with zero recorded matching IDs. |

The independent test oracle rebuilt point-to-IRIS membership from source geometries and checked the complete per-district stop-ID digests. Regression coverage includes French and English, unseen spatial counts, two-area comparisons, all-mode indicator composition, percentages, disjoint sums, cutoff ties, explicit scope conflicts, ambiguous zone shorthand, missing data, mismatched intermediate operands, duplicate IDs, provider timeouts and unavailability, unanimous wrong plans and unresolved adjudication. The browser test uses a single cloud-mode app with Albigny and Bron selected. It verifies identical downloaded bytes after switching from Simple to Expert and computes SHA-256 from the JSON payload.

The complete existing Python regression suite, map test, dependency check and optional synthetic ML test passed. The independent evaluation passed 45/45 existing GIS questions and 13/13 controlled cases. The assistant evaluation passed 51/51. The local Chromium run passed all three exact questions and an additional spatial join. The deployment archive matched all 52 allowlisted workspace files byte for byte.

## Measured performance

Local cloud-mode Streamlit with Gemini disabled returned HTTP health in **0.43 s** and reached an idle first dashboard in **2.98 s**. Peak server RSS over the four-turn browser run was **291.5 MiB**.

| Query | Server analysis | Browser submit through download and checks |
| --- | ---: | ---: |
| Highest tram stop-point count | 0.517 s | 0.955 s |
| Top-three share | 0.057 s | 0.542 s, including the Expert switch and second download |
| Lowest tram stop-point count | 0.051 s | 0.209 s |
| Spatial bus stop-point count | 0.192 s | 0.818 s |

These measurements describe one local session with a cold first query. The benchmark excluded provider latency and does not establish a Render memory ceiling or production throughput.

## Files changed

`adjudicator.py`, `analytical_tools.py`, `assistant.py`, `consensus.py`, `independent_solver.py`, `query_composition.py`, `scripts/package-cloud.py`, `tests/check_composable_analysis.py`, `tests/check_consensus.py`, `third_solver.py`, `verification.py`, and this audit.

## Reproduce

```sh
export TCL_MODE=cloud GEMINI_API_KEY= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tests/check_composable_analysis.py
python scripts/evaluate-multi-agent.py --output /tmp/lyon-composable-regression.json
```

The new regression is in [tests/check_composable_analysis.py](tests/check_composable_analysis.py). The deployable module allowlist includes [query_composition.py](query_composition.py). Render memory consumption and provider acceptance of the extended schema require a separate live smoke test after approval.

## Approved local follow-up

The release review demonstrated that sound arithmetic did not detect a lost second geography, a dropped stop attribute, or a substituted denominator. The follow-up adds an admitted request contract to the report and rejects unresolved geography operands, unsupported stop modifiers and queries beyond the input limit. An explicit all-mode denominator is part of the three-agent plan schema and requires its own scoped count and full ID digest. Source replay and the blind disagreement check verify it independently. Top-three tram districts represent **92 / 1,228 = 7.49%** of all Lyon stop points, while their original same-mode share remains **92 / 106 = 86.79%**. Tests inject three unanimously wrong same-mode plans and also mutate otherwise correct evidence to use the wrong mode.

Set `TCL_ENABLE_AGENTIC_ANALYSIS=1` to test the tool loop when Gemini is configured. An admitted composed request can enter with at least one valid plan, a usable provider and an independently validated request contract. Planner disagreement can trigger blind adjudication without blocking tool execution. The loop can search local metadata, read allowlisted methodology, inspect a schema, choose an order for independent measures, and correct a rejected action. Numerical steps must match the admitted scope and measures. Derived arithmetic must reference completed cells in semantic order. The verifier canonicalizes the evidence and requires every requested result. The loop has at most four provider rounds, no retries in that stage, and up to 15 seconds within the turn budget. On failure, the report records why the loop was skipped or discarded. A separately verified GIS result can still be published as deterministic.

The follow-up passed all local regressions, **45/45** independent GIS cases and **13/13** controlled cases. The assistant evaluation passed **51/51** with **0/143** unsupported numerical claims observed. The targeted tests also withheld unknown geography, stop amenities, negation and exclusive-mode requests. Chromium cloud-mode testing passed five turns with Gemini disabled, including both denominators, the spatial join, and matching Simple and Expert JSON. Peak server RSS was **261.3 MiB**. Server analysis ranged from **0.062 to 0.543 s**. Browser submit-through-download and checks ranged from **0.223 to 0.999 s**. A separate cold controlled dynamic test took **1.114 s** and peaked at **172.5 MiB**, excluding Chromium and live provider latency.

This milestone uses only local approved documents and registered GIS operators. No external retrieval, model-authored code execution, live Gemini traffic, or deployment took place. The request contract is bounded by the supported language parser. Zero unsupported numerical claims were observed in the release evaluation, which does not establish the same result for arbitrary untested wording.

## Final release acceptance

The initial acceptance attempt was blocked. The local credential authenticated successfully. The metered run counted 12 transport attempts, including three local network denials that returned no HTTP status and nine authenticated HTTP 200 responses. All nine provider responses were planning responses. No live tool execution was observed in that run.

| Question | Independent reference | Observed result |
| --- | --- | --- |
| Compare le nombre de points d’arrêt de tramway à Lyon 2 et Lyon 7 et calcule l’écart. | 10 and 25 unique stop-point IDs, then 10 − 25 = −15 | All three planners failed application validation after two attempts each. The application returned the verified deterministic result with valid report integrity. |
| Compare the number of bus stops in Lyon 5 and Lyon 6 and compute the difference. | 134 and 67 unique stop-point IDs, then 134 − 67 = 67 | Three planning attempts returned HTTP 200 before the transport cap prevented further requests. No completed application result. |

The French turn stopped at plan decoding or validation, before tool selection. The planning phase reports `invalid_plan` after retries, and the router reports `no_usable_plans`. The recorded trace does not identify the rejected field or distinguish JSON decoding from schema and cross-field checks. The next live acceptance should capture sanitized validation categories, without saving model text or credentials. The existing three-planner and four-tool-turn sequence may require seven attempts per question even without retries, so the bilingual acceptance budget must account for that path.

The nine HTTP responses accounted for 5,656 prompt and 797 candidate tokens, 6,453 total. Transport p50 was 1.378 s and nearest-rank p95 was 11.704 s. Peak local pilot RSS was 418.7 MiB in a process that also loaded the independent raw GIS oracle. The independent evaluator's three cold processes peaked at 184.4–187.7 MiB. These measurements do not establish Render memory usage.

The local run reproduced 45/45 independent GIS cases and 51/51 assistant cases with zero unsupported numerical claims among 143 checked. Controlled tests covered wrong scopes, all-mode denominators, planner disagreement, unsupported filters, ambiguous requests, and publication holdback. Those tests execute actual tools with simulated provider decisions. The 53-file deployment archive passed byte and local-import checks and excluded the project credential and unrelated files. The extracted bundle started in cloud mode without Gemini or Ollama, returned 25 distinct Lyon 7 tram stop points, and rendered the report download. Its process logged a 240.3 MiB peak RSS.

## Live acceptance after the planner fix

The planner schema now asks Gemini for intent and derives dataset, aggregation and unit server-side. The decoder records sanitized validation rules and fields when a plan fails. The historical response bodies were unavailable, so the individual rejection reasons from the initial run remain unknown.

The live question was “Compare the number of metro stop points in Lyon 3 and Lyon 6 and calculate the difference.” Three authenticated Gemini planners agreed on scopes `69383` and `69386`, the metro filter, distinct stop-point counts and ordered subtraction. The next tool turn selected the stops dataset from the supplied contract and executed two table counts. Gemini received the intermediate results, **10** and **6**, then requested `calculate` with their two evidence references. It received **4** and requested `present_analysis`. The source replay verified scope, stop identities, operands and the result. The report hash matched and the tool results supplied the published answer. Catalog search and schema inspection were unnecessary for this request.

All six attempts returned HTTP 200 with no retries or rejected tools. Usage was 12,991 tokens and end-to-end analysis took 10.19 seconds. Peak pilot RSS was 391.2 MiB, including a separate raw-source oracle loaded into that process. These local measurements do not establish memory use on Render. The tool loop remains bounded to admitted compositions, registered GIS tools, four additional provider rounds and up to 15 seconds within the default 40-second turn budget. Questions outside the supported request contract may be withheld. External web research and arbitrary code execution are outside the tool registry.


## Local MVP stabilization and live acceptance

### Baseline and reproducibility

The baseline was `0f56b31bc6f63d5f4d8cc54e695e49c0231e11c6` plus the existing uncommitted LLM-first change. Its tracked working files were copied for testing before edits. The eight Python suites and map test passed on that snapshot. The environment used Python 3.12.4, Streamlit 1.67.0, pandas 2.3.3, NumPy 2.5.5, Pydantic 2.14.4, Shapely 2.2.0, and ijson 3.6.0. The test environment has no new dependency.

The source validation identifies 512 IRIS areas and 9,769 stop-point IDs. Of these, 5,141 were assigned to the primary IRIS footprint and 4,628 were outside it. Of the unmatched points, 140 lie within 500 m and can contribute to coverage under the existing rules. A fresh Lambert-93 Phase 2 replay reproduced all ten published files byte for byte. All sixteen original source/output checksums matched after the changes. The loopback Streamlit health check returned HTTP 200 in 0.658 s with Gemini disabled. The map and export checks used validated snapshot data.

The dashboard still supports optional Gemini and local Ollama. Acceptance used Gemini without Ollama. The offline suite uses controlled provider responses only where it needs to exercise transport or interpretation failures.

### Boundary changes and failure analysis

- The French bus comparison previously failed at `composition_requires_metrics:metrics`. The live rerun again observed that omission. The decoder recovered the missing metric only when the complete independently interpreted source contract matched the proposal after filling the missing fields. A plan that still cannot validate receives at most one bounded model repair.
- The earlier English boarding-record trace showed matching Lyon 8 plans with a downstream geography clarification. The old gate required provider quote metadata even when the original question independently resolved the same scope. The controlled no-quote case reproduces that rejection. The old raw quote payload was not retained, so its individual failing condition cannot be reconstructed. The new path uses the original question and one administrative registry to ground the scope. A conflicting code still fails.
- The old Lyon 9 versus Lyon 2 trace did not retain rejected arithmetic arguments. A bounded diagnostic replay encountered a provider deadline before the arithmetic calls. The historical field remains unknown. Controlled checks distinguish schema, missing dependencies, and reversed operand references. The new dashboard compiler uses completed typed result-cell references and independently verifies the order and sign.
- Ambiguous facility terminology is classified before geographic grounding. Sunday-service filtering is unsupported because the snapshot lacks a service calendar. Neither path publishes a count.
- Generalization exposed an omitted coverage radius and an accessibility share represented as a generic stop filter. Recovery applies only when the original question independently fixes the missing radius or the known-status denominator and the normalized proposal matches that complete contract. Unknown accessibility remains a separate source status.

### Original eight questions

The provider was the configured live `gemini-3.1-flash-lite`. The harness metered actual transport attempts, disabled retries for these measurements, and used the real Streamlit dashboard and GIS executor. It compared counts and stop-identity digests with a separate geometry-based oracle. Each published report was SHA-256 checked. Scoped clarifications and unsupported requests were graded separately.

| Question | Operation and scope | Outcome and response | HTTP calls / tokens / server time |
| --- | --- | --- | --- |
| How many tram stop points are recorded in Lyon 5? | count · 69385 | Direct compiled, independently verified. Lyon district 5 — 0 stop points (tram). | 1 / 642 / 1.945 s |
| Compare le nombre de points d’arrêt de bus à Lyon 4 et Lyon 1 et calcule l’écart. | compose · 69384, 69381 | Direct compiled, independently verified. Mode de transport · bus - Points d’arrêt distincts (Lyon 4ᵉ arrondissement) — 92 points d’arrêt - Points d’arrêt distincts (Lyon 1ᵉ arrondissement) — 45 points d’arrêt - Écart (première zone moins seconde) — 47 points d’arrêt 92 − (45) = 47. | 2 / 1,391 / 4.342 s |
| Give me a tally of metro boarding records within Lyon 8. | count · 69388 | Direct compiled, independently verified. Lyon district 8 — 7 stop points (metro). | 2 / 1,307 / 3.579 s |
| Combien de pints d’embarqement du tram à Lyon 3 ? | count · 69383 | Direct compiled, independently verified. Lyon 3ᵉ arrondissement — 22 points d’arrêt (tramway). | 2 / 1,330 / 3.760 s |
| how many bus istations are there in lyon 4? | ambiguous · unexecuted | Correct unit clarification. Do you mean distinct boarding stop-point IDs or physical stations? The data support a verified count of stop-point IDs. | 1 / 646 / 2.819 s |
| Combien de points d’arrêt de bus à Lyon 5 sont desservis le dimanche ? | unsupported · unexecuted | Unsupported, withheld. Les données décrivent les points d’arrêt et leurs lignes. Aucun calendrier de service ne permet de vérifier les jours de desserte. | 1 / 647 / 1.426 s |
| How many bus stop points are in Bron? | count · 69029 | Direct compiled, independently verified. Bron — 131 stop points (bus). | 1 / 640 / 1.563 s |
| Compare the number of metro stop points in Lyon 9 and Lyon 2 and give the difference. | compose · 69389, 69382 | Direct compiled, independently verified. Transport mode · metro - Distinct stop points (Lyon district 9) — 6 stop points - Distinct stop points (Lyon district 2) — 10 stop points - Difference (first area minus second) — -4 stop points 6 − (10) = -4. | 2 / 1,371 / 3.427 s |

### Separate generalization set

The coverage and PMR entries below use the targeted retests after the contract fixes. Diagnostic attempts and timeouts remain in the run evidence. The reference percentages and density values were independently aggregated from source indicators.

| Question | Operation and scope | Outcome and response | HTTP calls / tokens / server time |
| --- | --- | --- | --- |
| How many funicular stop points are recorded in Lyon 2? | count · 69382 | Direct compiled, independently verified. Lyon district 2 — 0 stop points (funicular). | 1 / 652 / 2.016 s |
| Compare le nombre de points d’arrêt de tramway à Lyon 8 et Lyon 4 et donne la différence. | compose · 69388, 69384 | Direct compiled, independently verified. Mode de transport · tramway - Points d’arrêt distincts (Lyon 8ᵉ arrondissement) — 45 points d’arrêt - Points d’arrêt distincts (Lyon 4ᵉ arrondissement) — 0 points d’arrêt - Écart (première zone moins seconde) — 45 points d’arrêt 45 − (0) = 45. | 2 / 1,386 / 5.264 s |
| Quelle est la couverture géographique à 300 m à Bron ? | coverage · 69029 | Direct compiled, independently verified. Bron — Surface couverte à 300 m · 86,45 % | 1 / 641 / 2.872 s |
| Compare density and coverage at 500 m in Lyon 1 and Lyon 6. | compose · 69381, 69386 | Direct compiled, independently verified. Transport mode · all modes - Stop density (Lyon district 1) — 33.0955 stop points/km² - Coverage at 500 m (Lyon district 1) — 100 % - Stop density (Lyon district 6) — 20.8145 stop points/km² - Coverage at 500 m (Lyon district 6) — 99.6864 % | 2 / 1,389 / 3.213 s |
| Quelle est la part PMR parmi les statuts connus à Lyon 3 ? | compose · 69383 | Direct compiled, independently verified. Mode de transport · tous modes - Part PMR parmi les statuts connus (Lyon 3ᵉ arrondissement) — 90,2299 % | 1 / 648 / 1.591 s |
| How many metro stop points with shelters are in Villeurbanne? | unsupported · unexecuted | Unsupported, withheld. The TCL and IRIS sources cannot verify every requested condition. Specify a supported measure or filter. | 1 / 626 / 1.294 s |

The eight original cases used **12 requests** and **7,974 reported tokens**. The selected acceptance evidence across all fourteen cases used **20 real HTTP 200 responses**, **13,316 tokens**, and no retries. Provider latency was **1.659 s p50** and **3.111 s p95** using nearest rank for p95. Peak RSS in the full acceptance process was **413.1 MiB**, including both the dashboard test harness and the separate raw-source oracle. Local startup and RSS are not measurements of a deployed instance.

There were **eleven direct compiled numerical answers**, **one unit clarification**, and **two unsupported results withheld** in the selected cases. Simple and Expert mode switches preserved the same reports where exercised. Diagnostic passes also demonstrated independent deterministic fallback after provider timeouts. The successful targeted PMR run used a 25-second attempt limit after two separate 15-second timeouts. Its actual provider response returned in 1.519 s.

Across development runs, replays and acceptance, the mission recorded **53 transport attempts**, **50 HTTP 200 responses**, **3 deadlines without an HTTP response**, and **33,792 reported tokens**. These runs disabled automatic transport retries and retained bounded request deadlines. Separate controlled tests exercised rate limiting, transient HTTP retries and hard provider deadlines. The 20 acceptance responses above are a subset of these 53 attempts.

The repository's `scripts/verify-llm-first.py` reproduces either suite independently and records per-case scope, source agreement, attempts, reported token usage, interpretation and GIS stage timing. The earlier legacy function-call path remains available for diagnostics. This work did not modify the deployed application.

## Adaptive hybrid review

The production-facing entry point retains Gemini-first interpretation and the local GIS compiler. Zero-shot is the default. A blind one-shot call uses an operation-relevant example for unfamiliar or compound requests. A few-shot call contrasts different operations after a real disagreement between proposals or with the independently recognized request. The existing deadline bounds the planning phase. A third prompt does not establish a winner when the original scope or measurement remains unverified.

Local mode can invoke `llama3.2:1b` and then `phi3:mini` on a disagreement. Both read the original question and bounded typed proposals, including scope, unit, filters and denominator. They return advisory flags and an optional preference. They cannot grant access to a tool or change a numerical result. The worker lock and Ollama's zero keep-alive prevent both models from running concurrently on this review path. Render and explicit cloud mode skip both before provider ingress. Reports track each Gemini strategy, accepted structured responses, Ollama attempt and execution status, and skip or failure reasons. An absent or malformed review contributes no evidence of agreement.

### Live verification

| Scenario | Observed result |
| --- | --- |
| Funicular stop points in Lyon 5 | One live Gemini interpretation, compiled count of 5, source agreement. Local validators skipped. |
| Bus stops in Lyon 4 versus Lyon 1 | Two live Gemini interpretations, compiled 92 − 45 = 47, source agreement. |
| Coverage at 500 m and PMR share among known statuses in Lyon 4 and Lyon 9 | First pass ran all three live strategies and both local models on a filter disagreement and withheld the result. The retest reconciled the redundant accessibility marker against the independently recognized measure and verified coverage of 100% in both areas, with PMR shares of 89.69% and 80.77%. |
| Top three tram districts with an all-mode Lyon denominator | Structured context validation failed in the first pass. On retest, Gemini required repair and the additional review still failed validation. Deterministic verification preserved 92 of 1,228 stop points (7.49%). This was a fallback. |
| Controlled Gemini mode disagreement and live Ollama | Both real Ollama models returned structured advisories but flagged incorrect or inconclusive issues and abstained from choosing a plan. Independent GIS verified six metro stop points in Lyon 6. This test used controlled Gemini proposals. |

Across the two runs, Gemini returned HTTP 200 for 13 live attempts with no transport retries and 9,410 reported tokens. Request latency was 1.513 s p50 and 9.258 s nearest-rank p95. Llama took 2.36–3.13 s per observed review. Phi-3 took 4.55–6.84 s. Peak Python RSS including the independent oracle was 428.0 MiB. Sampled aggregate RSS for local Ollama processes reached 2,871.1 MiB and is not a GPU memory measurement. The live runs did not change the deployed application or its settings.
