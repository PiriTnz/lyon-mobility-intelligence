# Lyon Mobility Intelligence engineering evaluation

**Release verdict.** Production commit `cee1a61b99ec70de64a7b6cf34ffb9dfa9eeee0f` passed the four-question authenticated Gemini pilot. The same revision failed four of 45 local GIS policy tests, including three cases that returned counts for a broader request than the user asked. The local patch passed all 45. Production is usable for the supported paths tested live. It is not ready for unrestricted natural-language correctness claims while those semantic fixes are absent from production.

- [Machine-readable results](EVALUATION_RESULTS.json) contain the expected and actual outputs for every case, the dataset schema and hashes, and the live and controlled measurements.
- [Test cases](TEST_CASES.json) contain the questions, semantic expectations, independent numbers and matched-ID digests where applicable.
- [Evaluation runner](scripts/evaluate-multi-agent.py) builds ground truth, exercises the actual app, and runs the optional browser tests.

## Dataset audit and ground truth

| Source | Rows | Schema and limits |
| --- | ---: | --- |
| TCL stop points | 9,769 | Unique `id`, `desserte` route tokens, point geometry, nullable `iris_code`, normalized PMR. Of 9,769 points, 5,141 joined to the primary IRIS footprint and 4,628 did not. |
| Bus route traces | 1,749 | `code_ligne`, `famille_transport`, line geometry. Multiple trace rows may share a route code. |
| Tram route traces | 18 | Same route classification fields. |
| Metro and funicular traces | 12 | Families `MET` and `FUN` differentiate the modes. Across all route layers, 799 unique normalized route codes and zero cross-family code conflicts were observed. |
| Primary and alternate IRIS boundaries | 512 each | `codeiris` identifies an IRIS. `insee` identifies the administrative scope. The independent join used the primary layer only. |
| Metro access points | 169 | Access-point `id` and grouped `id_station`. There were 157 distinct station identifiers in this layer. These records cannot substitute for systemwide stop-point counts. |
| Pedestrian planning features | 348 | Planning geographies and attributes. They do not provide a routed walking network. |
| Phase 2 IRIS indicators | 512 | Stop, land-area, 300 m and 500 m coverage, and PMR columns. Aggregate ratios use summed numerators and summed land area. |

The primary polygons span longitude **4.6917603–5.06204538** and latitude **45.55706959–45.93918271** in WGS84. They contain **66 INSEE administrative codes**, including all nine Lyon arrondissements. The city scope is the union of the nine arrondissement scopes. The independent point-in-polygon replay checked all 9,769 points and found **zero** discrepancies with stored IRIS membership and **zero** ambiguous polygon matches. A dataset-wide stop count includes points with no IRIS assignment. Geographic counts exclude them.

Exact route-token matching classified 4,900 points as bus-served, 243 as tram-served, 89 as metro-served and 5 as funicular-served across the whole source dataset. Those memberships can overlap. **4,532** points had no route token mapping to a unique known mode. The normalized stop-level PMR values were **4,561 yes**, **2,787 no**, and **2,421 unknown**. Absence of a matched mode or known PMR status is not evidence of no service or inaccessibility. The data support snapshot counts, geographic coverage, density, accessibility summaries, stop-to-route associations and bounded scenario analysis. They do not establish operating hours, travel times, passenger demand or population coverage.

### Independent method

The runner reads the GeoJSON and CSV directly. It builds a separate Shapely STRtree, evaluates boundary-inclusive membership, splits service codes, and uses Python sets to count unique IDs or route–stop edges. Lyon scope comes from case annotations and source INSEE membership. Neither agent responses nor app-generated plans produce expected values. For count and share cases the patched local suite compares the SHA-256 digest of the complete sorted matched-ID set. Density and coverage oracles independently aggregate Phase 2 CSV measures. They do not regenerate coverage buffers or survey stop positions. The controlled duplicate case injects an existing stop into one verifier in memory and checks that the app withholds a number.

## Local GIS correctness and fixes

The suite contains **45 questions** across French and English, all nine arrondissements, individual IRIS and city scopes, explicit geography versus session context, mode shares, graph degree, coverage, density, and withholding cases. For supported cases a pass requires matching numbers, units and semantic plan fields. For withholding cases a pass requires no numeric facts or validated plan.

| Failure on deployed code | Ground truth | Deployed-code baseline | Patched local result |
| --- | --- | --- | --- |
| Tram stops “in Lyon” | 106 stop points in city scope `69123` | Withheld a valid answer | 106, verified |
| Train stops in Lyon 7 | Withhold. Train is outside the supported mode taxonomy | 170 all-mode stop points | Withheld |
| Stops of unknown mode in Lyon 7 | Withhold under the current query contract | 170 stop points from the canonical fallback | Withheld |
| Weekday bus stops in Lyon 7 | Withhold. No day-of-week service filter exists in this data | 122 bus stop points from the canonical fallback | Withheld |
| Wrong district majority on a city request, controlled transport | 106 stop points from the city union | Withheld | 106, resolved by independent GIS |

The deterministic parser missed a bare city reference and treated an unrecognized train constraint as mode `all`. For unknown-mode and weekday questions, the independent parser declined the request but the older fallback dropped the qualifier and returned a number. The patch recognizes bare city wording in the independent and blind solvers and applies one unsupported-stop-constraint guard at all three interpretation entry points. The initial evaluator also omitted the numerator and denominator that the app legitimately returns with a share. The corrected oracle verifies both values in addition to the percentage. That was a test-harness correction, not an application defect.

The final comparison was **41/45** on an isolated archive of `cee1a61` and **45/45** on the patched worktree. The synthetic and controlled matrix improved from **12/13** to **13/13**. The same source hashes were used before and after. Application changes are in `assistant.py`, `independent_solver.py` and `third_solver.py`.

## Authenticated production sample

The browser used the deployment’s existing Gemini configuration. The scored run used one session and spaced starts by at least 13 seconds. All downloads passed SHA-256 integrity checks. The initial pilot submission was excluded because the evaluator could not import a local scoring dependency after downloading the response. The corrected scoring runs without importing the app. Four later submissions were scored. There were five evaluation submissions in total, with **12 successful attempts in the retained reports**. The first submission’s provider attempt telemetry was not retained. The full live suite was not run. At three calls per question it would require 135 initial requests, before retries, and production entitlement and cost ceilings were not independently verified. There was no throughput test against Render.

| Question | Independent and actual count | Agent A zero-shot | Agent B one-shot | Agent C few-shot | Server total | Browser through download |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tram, Lyon 7 | 25 | 4.657 s | 1.995 s | 0.976 s | 7.888 s | 10.852 s |
| Bus, Lyon 3 | 138 | 2.414 s | 1.688 s | 1.610 s | 5.893 s | 8.574 s |
| Metro, Lyon 6 | 6 | 1.519 s | 2.405 s | 6.682 s | 10.794 s | 13.572 s |
| Funicular, Lyon 5 | 5 | 6.745 s | 2.715 s | 1.036 s | 10.607 s | 13.558 s |

Each strategy was correct on **4/4** plans, with **4/4** correct unanimous consensuses, **0/4** disagreements and **0/4** independent corrections. All 12 recorded requests succeeded on the first attempt. The reports showed zero invalid JSON or schema failures, API errors, unsupported geographic interpretations or numerical claims in accepted plans. Raw provider payloads were unavailable, so this cannot measure hidden reasoning or raw hallucination rates. The schema deliberately excludes numerical answers. The sample contains straightforward supported questions, so live ambiguity and disagreement rates are unmeasured.

Median per-agent elapsed times were **3.535 s**, **2.200 s**, and **1.323 s** for A, B, and C. Median server time was **9.247 s**, with a range of **5.893–10.794 s**. Median browser time through the verified download was **12.205 s**, with a range of **8.574–13.572 s**. The independent verification segment ranged from **0.110–0.258 s** in these four turns. These observations are not a latency SLA.

## Disagreement, reliability, and resource use

All controlled provider cases ran the real GIS workflow locally. Transport responses were injected. A wrong bus majority, unanimous wrong district, and three-way disagreement were corrected to the independent answer of 25 for Lyon 7. The patched city disagreement case independently recovered 106. When the blind verifier was unavailable in a disputed case, the result was marked unresolved and the number withheld. Cloud-mode disputes explicitly skipped both Ollama reviewers. The evaluated cloud path made no Ollama calls.

Simulated provider deadline, HTTP 429, HTTP 503, malformed JSON, and an injected numerical field exercised deterministic fallback or rejection. Recovery returned verified consensus after failures. The application’s rolling session limiter admitted five calls, rejected the sixth, and admitted a request after the window expired under a controlled clock. The hard wall-clock deadline test also confirmed that a timed-out worker retains its capacity slot until it exits. These tests do not establish live Google quota limits or Ollama reviewer quality.

| Reliability test | Patched local result |
| --- | --- |
| Repeated deterministic turns | 12/12. Median analysis **10.4 ms**, total wall time **0.192 s**. |
| Simultaneous deterministic turns | 12/12, four worker threads, **0.224 s** total. |
| Real concurrent local browser sessions | 4/4 independent Chromium contexts against one cloud-mode Streamlit process. **6.47 s** wall time including page loading. Submit through download **3.02–3.03 s**. The server logged a peak of **317.8 MiB**. |
| Cold deterministic processes | 3/3. Python imports plus analysis **0.857–0.902 s**, **184.5–185.2 MiB** peak RSS. These are app-core processes, whereas the browser stress peak includes the Streamlit server. |
| Regression suite | Dashboard, consensus, analytical agent, bilingual assistant, independent verification, adjudication, assistant evaluation **51/51**, JavaScript map, dependency checks and synthetic optional ML all passed. |

Production health returned HTTP 200 during the live pilot. Production process RSS and runtime logs were unavailable. An initial parallel AppTest harness could collide in Streamlit’s test metadata, so concurrent-session evidence comes from browser contexts against one actual server. It is separate from the four-thread solver test.

## Prioritized recommendations

1. **High — clear the semantic release gate.** Review the three-file patch and require the city, unsupported mode, missing-mode, and service-day cases to pass before making correctness claims for the deployed system.
2. **High — expand live QA with an explicit budget.** Use a dedicated evaluation quota and stratify the sample across ambiguity, missing data, geographic precedence, modes, coverage, and disagreement. Keep raw-response and accepted-plan metrics separate.
3. **Medium — track the production resource ceiling.** Compare request-ID stage timings and peak RSS from Render with the local browser measurements. Test controlled retention with additional local sessions before increasing public traffic.
4. **Medium — treat consensus and correctness as separate fields.** Unanimous agreement on the wrong scope is possible. Downstream readers should require the independently verified resolution and validated parameters before using a number.

## Reproduce

Use Python 3.12 with `requirements.txt`. Browser checks additionally need Playwright and its Chromium browser. The default run does not contact a provider. The production option makes authenticated requests through the public application and requires explicit authorization and a request budget.

```sh
export TCL_MODE=cloud OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/evaluate-multi-agent.py --output /tmp/lyon-patched.json
BASELINE=$(mktemp -d)
git archive cee1a61 | tar -x -C "$BASELINE"
cp scripts/evaluate-multi-agent.py "$BASELINE/scripts/"
python "$BASELINE/scripts/evaluate-multi-agent.py" --archive-revision "$(git rev-parse cee1a61)" --output /tmp/lyon-baseline.json
python scripts/evaluate-multi-agent.py --local-browser --output /tmp/lyon-browser.json
# Authorized production pilot only. Start with three questions.
python scripts/evaluate-multi-agent.py --production --limit 3 --output /tmp/lyon-live.json
python scripts/evaluate-multi-agent.py --merge /tmp/lyon-baseline.json /tmp/lyon-patched.json /tmp/lyon-live.json /tmp/lyon-browser.json
```

The evaluator uses a browser session and separate test processes. No credential values were read or stored. No validated datasets, commits, pushes, or deployments were made during this evaluation.
