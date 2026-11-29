# Analytical agent and model explorer

The dashboard starts with zero-shot Gemini interpretation, adds blind one-shot review for unfamiliar or compound requests, and escalates disputed interpretations to few-shot review. All three prompts interpret the original question. On disagreements, local mode can run sequential advisory reviews by `llama3.2:1b` and `phi3:mini`. Cloud mode skips both. The report identifies participation and skip or failure reasons. The compiler uses server-validated operations and verifies ordered result-cell arithmetic against independent source data. With `TCL_ENABLE_AGENTIC_ANALYSIS=1`, reports distinguish compiled interpretations from deterministic fallback. See the [dashboard workflow](README.md#architecture-and-supported-analytics) and the [acceptance audit](ANALYTICAL_ARCHITECTURE_AUDIT.md).

## Catalog and execution

`data_catalog.py` inventories 21 stable and optional project datasets. Inspect entries through `inspect_dataset` or run `python -c 'from data_catalog import DATA, inspect; import json; print(json.dumps({name: inspect(name) for name in DATA}, indent=2))'` from the repository. The catalog reports formats, inferred types, feature and row counts, CRS, identifiers, geographic level through its description, registered relationships, update dates, mode coverage and limitations. The priority table is recalculated from the supplied IRIS indicators and active dashboard weights. Optional local validation files are flagged when missing. Source attribution and licensing are in [DATA_SOURCES.md](DATA_SOURCES.md).

| Tool | Execution and scope |
| --- | --- |
| `inspect_dataset`, `read_document_measure` | Enumerated schemas and bounded paths to finite JSON scalars |
| `resolve_geography` | IRIS names and codes, municipality footprints, Lyon city and its INSEE arrondissements. Ambiguous names require clarification |
| `analyze_table` | Typed AND filters, approved many-to-one left joins, grouping, count/distinct count, missing values, descriptive statistics, ranking, matched transport mode, ratios, weighted means and density |
| `analyze_spatial` | Boundary-inclusive point membership and stop join, distance, nearest stop, area, projected buffer, union-and-clip coverage and explicit added-point scenarios |
| `calculate` | Sum, difference, ratio, percentage and percentage change using previously executed measure IDs and compatible units |
| `formulate_model` | SymPy equations for established density, coverage, weighted mean and maximum coverage families |
| `analyze_graph` | Verified associations, components, degree centrality, node comparison, bounded traversal and local communities |
| `optimize_coverage` | SciPy MILP over explicitly identified candidate stop points, site budget, radius and finite study polygon |

GeoJSON coordinates are longitude/latitude. Spatial calculations use the same Lambert-93 conversion employed by the validated Phase 2 pipeline. The coverage denominator is polygon land area. Buffers are planar and clipped. Nearby points outside a polygon may contribute to coverage. Bus, tram, metro and funicular classifications use exact service codes with a unique mode in the supplied route data. Unmatched services remain unclassified. The data do not describe complete passenger routing, observed journeys, travel times, population coverage or operational feasibility.

The NetworkX graph uses recorded stop–route associations, along with optional verified IRIS memberships, administrative groupings and route-mode edges. The default view excludes the membership and mode nodes so they cannot create artificial shortcuts in service association components. Degree measures recorded associations only. Stops without a verified route remain isolated nodes. The Explorer shows a capped interactive neighbourhood and includes all graph counts in its metric cards.

## Mathematical models and scenarios

The LLM chooses an established model family and supplies typed parameters. SymPy constructs LaTeX from server-owned expressions. Local code checks positive divides, unit compatibility, valid geometry, candidate IDs, radius and finite budgets. The system does not accept arbitrary equations or user-generated code. The catalog contains no independently validated operational planning model.

Maximum coverage maximizes the number of uniformly weighted grid centres covered by the selected candidate sites alone. Binary variables represent chosen sites and covered samples. The MILP enforces the site budget and sample/candidate incidence. The executor verifies integrality and feasibility, recomputes the objective, and independently enumerates candidate subsets for up to eight sites. It also recomputes the resulting area with projected buffers. The exact polygon area for the chosen set can differ from the grid percentage. The solver optimizes the grid objective only. In the Explorer, a budget above one also displays the one-site comparison using the same candidates and radius. A separate spatial tool evaluates an explicit hypothetical additional point against the existing coverage baseline.

## Limits, provenance and provider verification

- Dataset access is allowlisted and read-only. No tool accepts filesystem paths, SQL, code, URLs or external network requests. Input files are capped at 25 MiB and tables at 12,000 rows. Grouping is capped at 800 groups, with at most 20 returned groups and five measures per group. Dataset labels are retained locally and never forwarded as model instructions.
- There are at most eight local calls and six provider rounds per turn, with at most three calls in a round. Each provider exchange defaults to a five-second connection/TLS timeout and a 15-second attempt deadline, with bounded response bytes and 1,500 output tokens. A turn defaults to a 40-second cooperative deadline and at most two transient retries across the entire turn. Backoff uses jitter and honors Retry-After within the remaining budget. Platform DNS resolution and native geometry calls are not preempted. Configure these limits with `GEMINI_CONNECT_TIMEOUT`, `GEMINI_RESPONSE_TIMEOUT`, `GEMINI_TOTAL_TIMEOUT` and `GEMINI_MAX_RETRIES`. The local probe can measure DNS, TCP and TLS without credentials with `python scripts/verify-gemini.py --network-only`. A full probe records timings for minimal generation, a one-tool request and the analytical schema. Optimization limits include 12 candidates, 3,000 grid samples and a three-second HiGHS time limit. The graph admits at most 14,000 nodes and 95,000 edges. Community detection is local and limited to 180 nodes.
- The dashboard path narrows the standalone client's allowance to four additional provider rounds with no retries in that phase, up to 15 seconds within the shared turn deadline. Admitted measures must match the independently compiled contract. Arithmetic must use returned cell IDs with the original operand order. The execution ledger records actual tool actions and whether their results were used. A rejected or incomplete tool result may lead to an independently verified deterministic computation.
- The application rate limits admitted Gemini turns to five per ten minutes per session and 100 per day per process with 12 seconds between starts. An HTTP 429 applies a one-minute cooldown. These limits reset when the process restarts. Google’s own quotas also apply. Token counts are retained in the answer evidence when the provider supplies them.
- The model sees the current question, bounded previous user turns with resolved IRIS references, and bounded tool results. Tool errors sent back to the provider use generic messages. Dataset-derived free text is withheld. The server confirms only references to executed evidence. No model call is made during deterministic fallback.
- Set `GEMINI_API_KEY` in the environment. `GEMINI_MODEL` defaults to `gemini-3.1-flash-lite`. The client uses the signed Gemini model content verbatim when returning function responses. Run `python tests/check_analytical_agent.py --live --skip-ml` with a valid credential to perform an authenticated end-to-end test. Automated mocks verify orchestration and real local calculations, and do not establish provider availability.

## Offline learning

`offline_models.py` offers ridge, random forest and histogram gradient boosting regression and held-out K-means diagnostics. Training is intentionally outside Streamlit. Numeric features, target provenance and independence groups are explicit. The pipeline separates groups across train, validation and test, fits preprocessing within the training folds, tunes on grouped cross-validation, selects the model using validation MAE, and compares held-out MAE against a training-only median baseline. It reports R² and test permutation importance, which measures predictive dependence under feature shuffling. Artifacts are versioned and hashed. The prediction API only accepts a locally trusted, matching, baseline-beating artifact. Never load an uploaded joblib file.

No Lyon ML model was trained. The current project is a cross-sectional inventory with deterministic derived indicators and incompletely observed mode/accessibility fields. No independent forecast or policy outcome was identified for scientific evaluation. Synthetic fixtures validate the software pipeline and report no Lyon model performance. Neural networks and GNNs are deferred until a defensible target and sufficient independent observations exist.

## Local verification

```sh
python tests/check_analytical_agent.py
python tests/check_bilingual_assistant.py
python tests/evaluate_assistant.py
python tests/check_dashboard.py
node tests/check_map.mjs
```

Install `requirements-ml.txt` to run the offline learning checks. Pass `--skip-ml` for the default runtime dependencies. The dashboard’s **Graph & Model Explorer** is available in both modes. Open the chat evidence or Explorer scenario trace to inspect operation inputs, datasets, assumptions, equations and outputs.

## Demonstrated results from the Lyon files

| Question | Executed calculation and trace |
| --- | --- |
| What fraction of recorded boarding points in Lyon 2 have a matched tram service? | `resolve_geography` selected `69382`; `analyze_table` filtered stops to tram and counted **10**; `analyze_spatial` joined **132** points to the dissolved footprint; `calculate` divided the two results and multiplied by 100, giving **7.58%**. |
| Which Lyon 2 IRIS have the highest density? Compare their 300 m covered share. | `analyze_table` ranked assigned points divided by km². Verdun-Suchet has **101.57** and Grande Poste **78.73** stops/km². A subsequent grouped read scoped to those evidence IDs found **100.00%** at 300 m in both. |
| How do T1 and T2 compare by recorded association degree? | `analyze_graph` counted neighbours in the route–stop view. **54** for T1 and **66** for T2. |
| How would a candidate-only coverage problem be formulated and solved for Verdun-Suchet? | `formulate_model` constructs the binary maximum-coverage objective and constraints. `optimize_coverage` uses recorded IDs 10520, 2933, 33767, 33779, 34753 with a 300 m radius. One site covers **18/31** samples and **57.98%** of polygon area. Two sites cover **26/31** samples and **82.41%** of polygon area. At budget two the selected IDs were **33767** and **34753**. |

The conversational orchestration demonstrations use mocked Gemini responses and execute the actual registry against the project files. The solver, graph, joins, arithmetic and geometry are real. The provider is verified separately only when credentials are available.

## Independent verification and real provider preflight

The chat runs the second solver on the original user question, selected IRIS areas and prior turn references before seeing the current primary answer. It opens the pinned source files directly. For the verification subset, it independently resolves scope and filters and uses SQLite and Python record scans, a direct Shapely boundary scan for spatial stop joins, raw route membership sets for graph degrees, and exhaustive bitset enumeration for candidate optimization. The optimization comparison checks the reported site's feasibility and recomputes its objective and polygon coverage, allowing alternate optimal site selections. The spatial implementations share the established Lambert-93 projection and Shapely geometry primitives. They are independent execution paths, not independent source datasets.

Verification covers scoped or explicit dataset-wide assigned stop-point counts, single-mode shares, aggregate stop density, validated 300/500 m coverage, route degree and explicitly constrained maximum coverage. It also checks supported follow-ups and recognizes some ambiguous or unsupported requests. A result outside this subset remains visibly unverified. More complex filters, arbitrary spatial tasks, ranking and other graph metrics do not inherit verification.

The comparison checks recognized geographic scope, selected filters, calculation definitions, units, source SHA-256 values, discrete values exactly and floating-point values with absolute tolerance `1e-8` and relative tolerance `1e-10`. Each source version is pinned for the process. Restart after changing a source file. The evidence panel shows the independent plan, observations, assumptions, numeric results and comparison attempts.

On disagreement, the first corrective retry uses alternate source calculations such as direct Python summation, SQLite graph counts or set-union enumeration. If the independent calculations agree, the second retry rebuilds the validated analytical tool plan from the original question. Corrected answers are labeled deterministic. Dataset-version disagreements and unresolved numerical conflicts withhold the disputed values from the chat answer. The proof retains the original computations.

### Secure local Gemini configuration

Create a key in Google AI Studio, then input it without echo in the shell that starts Streamlit or the verifier:

```sh
printf 'Gemini API key: '
read -rs GEMINI_API_KEY
printf '\n'
export GEMINI_API_KEY
python scripts/verify-gemini.py --consensus
```

The consensus probe makes a minimal authenticated request and exercises the three-agent Lyon 7 workflow. Running the script without `--consensus` exercises the separate analytical tool-call client on eight questions with independent verification. The script exits nonzero if a check fails. Use `unset GEMINI_API_KEY` afterward. Keep keys out of source files, command arguments, screenshots, paste logs, and version control.

Run `python tests/check_independent_verification.py` to replay 13 new questions and inspect JSON-line traces. These use real source computations and explicitly identify the mocked Gemini transport. Included failure cases change scope, filters, units, a source snapshot, discrete counts or solver constraints, and force independent strategies to disagree.

### Third-solver adjudication

A valid primary/second-solver match returns immediately. On dispute, the adjudicator lazily loads a third solver and supplies only an immutable question, selected or previously referenced IRIS identifiers, and pinned source hashes. It receives no current answer, prior computation or dispute message. Source reads and native geometry calls share the main process and remain subject to the existing cooperative limits; this is a data-flow separation rather than process isolation.

Solver 3 uses direct source reads with NumPy mask intersections for stops, extended-precision reductions for published coverage and density, Boolean route-stop incidence for graph degree, and branch-and-bound for bounded maximum coverage. The optimization path shares geometry and projection primitives, not the primary MILP or the second solver's exhaustive enumeration. Covered area from published indicators shares that input across all three paths. Agreement cannot rule out inaccurate route codes, boundary errors or other shared source problems.

Record identity hashes compare the full selected populations. Up to 150 public stop IDs are retained per record group for investigation. The adjudicator refuses correction if blind interpretations or available identities disagree, or if a dataset version changes. It spends at most two corrective attempts and never treats agreement on a number as proof by itself. Unsupported domains and third-solver timeouts are shown separately from verified answers.

The Lyon 2 tram question reproduces 10 points in all three local solvers. The old comparator rejected both a distinct-ID count and a direct recorded-INSEE equality filter. The fix accepts the ID count after enforcing unique stop IDs and accepts an alternate geographic equality only when the full mode-filtered stop identity set agrees with the independent scope. The two unfiltered populations differ (132 primary-IRIS-assigned points versus 127 recorded-INSEE points), so the equality is not assumed. The original authenticated tool arguments and source hashes are required to establish which rejection actually occurred during that run.

Run `python tests/check_adjudication.py` for 16 additional questions, blind-input and lazy-loading checks, alternative-count regressions and seven controlled failures. It emits JSON Lines with local result values, solver timings, retry counts, and public record evidence. The authenticated probe includes the comparison alongside the actual tool calls and reports the aggregate result after all eight questions.
