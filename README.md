# Lyon Mobility Intelligence

Choose **🇫🇷 FR** or **🇬🇧 EN** in the sidebar. French is the default. The interface and assistant use the selected language, and the assistant accepts either language in either mode. The source reports and exports retain their original text, numeric values and field names.

Stage 1 audits a local ZIP and exports normalized GeoJSON and data quality reports.

```sh
python -m pip install -r requirements.txt
python Tcl.py /path/to/Lyon_Mobility_Intelligence_JSON_Datasets.zip --output processed-rerun
```

Choose a new output directory for each run. The script reads JSON members directly from the archive and accepts GeoJSON feature collections, arrays of records, and responses with a `values` array and GeoJSON `geometry` or `geom` fields.

`DATA_QUALITY.md` summarizes the run. `data_quality.json` contains member hashes, duplicate provenance, schemas, rejected row numbers, PMR values, and spatial assignment counts. The script preserves distinct versions of a layer so they can be inspected before choosing a source. Audit PMR field names and codes against the source documentation before using the normalized field for an indicator.

The supplied archive contains source GeoJSON in EPSG:4171 and companion attribute exports. The processed GeoJSON uses the EPSG:1671 approximation for WGS84 display. Use a metric CRS for distance and area calculations. The primary IRIS boundaries are in `iris.geojson`, and `stops.geojson` includes `iris_code` and `iris_assignment` for the spatial join.

## Explore the dashboard

### Lightweight local mode

Run from the project directory with Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
TCL_PYTHON=.venv/bin/python ./scripts/run-local.sh
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). Press **Ctrl+C** in the launch terminal to stop Streamlit. **Vue simple** opens with the priority map and deterministic French explanations. **Mode expert** includes GIS layers, quality reports, IRIS comparisons, and byte-for-byte exports. The map uses a bundled component without external tiles. Select a file under **Exports** to load it on demand.

Local Gemini reads `GEMINI_API_KEY` and optional `GEMINI_MODEL` in this order per setting: process environment, project `.streamlit/secrets.toml`, project `.env.local`, project `.env`, and the standard user Streamlit secrets file. TOML accepts root keys or a `[gemini]` table. A blank environment key explicitly disables Gemini. The credential files are ignored by Git and excluded from the deployment archive. The app reads them directly to preserve environment precedence. Run `python scripts/verify-gemini.py --consensus` for the minimal authenticated request and Lyon 7 consensus check.

Set `TCL_ENABLE_AGENTIC_ANALYSIS=1` before starting Streamlit to test the bounded analytical tool loop locally. The flag defaults to off. An authenticated planning response or a verified local calculation alone does not establish that the tool loop worked. The report field `tool_execution.used_for_answer` identifies a released result backed by the loop. See the [architecture and release evaluation](ANALYTICAL_ARCHITECTURE_AUDIT.md) for the release gate and measured results.

Local disagreement review uses an existing loopback Ollama service and runs `llama3.2:1b` followed by `phi3:mini`. Set `TCL_ENABLE_OLLAMA_REVIEW=0` to skip it. Render uses the service environment, marks local reviewers as skipped on disputes, and keeps deterministic GIS verification active.

The header’s **Sources & Data Licenses** control opens the source credits in a scrollable overlay. It follows the active language in both dashboard modes and uses the links, providers, and dates from `DATA_SOURCES.md`.

### Public HTTPS mode on Render

1. Generate a deployment archive with `python3 scripts/package-cloud.py lyon-mobility-cloud.zip`. The bundle includes the app, validated exports, and [dataset attributions](DATA_SOURCES.md). The dashboard shows those credits in the header’s source panel.
2. Extract the archive into a new repository and connect that repository to Render. Create a **Blueprint** from the included `render.yaml`. Render installs the Python dependencies, runs Streamlit on the assigned port, checks `/_stcore/health`, and provides the public HTTPS URL in the service dashboard.
3. For deterministic answers, leave `GEMINI_API_KEY` unset. To enable Gemini, add `GEMINI_API_KEY` in the Render service's **Environment** settings using a key from a Google AI Studio project on the Free tier. Keep billing disabled on that Google project. The default is `gemini-3.1-flash-lite`. If Google returns HTTP 404 for that model, check your project’s available models in Google AI Studio. The optional `GEMINI_MODEL` override accepts `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, or `gemini-2.5-flash-lite` where the project still has access. Local Streamlit uses the same two environment variables.
4. Open the HTTPS URL and check **Simple mode**, **Expert mode**, a GIS overlay, a validated download, and the assistant. In **🤖 Assistant IA**, at the top of either dashboard mode, select an IRIS and ask « Quelle est la couverture à 500 m ? », then « Et à 300 m ? ». Select two IRIS and ask « Compare les IRIS ». The chat automatically starts with the IRIS selected on the map. The response displays its backend and citations.

The assistant requests three isolated Gemini plans using zero-shot, one-shot and few-shot prompts. It compares normalized scopes, modes, filters, datasets, aggregations, units and operations. The independent source solver validates the original question. On conflicts, blind source verification can resolve the dispute, and optional localhost Ollama reviewers can flag interpretation issues without changing numerical results. If source verification cannot resolve an in-scope dispute, the answer is withheld. The assistant reuses the deterministic path for supported queries when Gemini is absent. Expert Mode shows the method and evidence. Both modes offer a JSON report with timings and a canonical SHA-256 hash. See [the consensus implementation](consensus.py).

The Render Blueprint enables the tool loop with `TCL_ENABLE_AGENTIC_ANALYSIS=1`. For a service managed directly in the Render dashboard, set the same flag in the service environment. Check the deployed commit and use a composed request's downloaded report to confirm that `tool_execution.used_for_answer` is true and that independent verification passed. A local live Gemini acceptance test counted **10** distinct metro stop points in Lyon 3 and **6** in Lyon 6, then used the returned evidence references to calculate and verify a difference of **4**. See the [live trace summary](ANALYTICAL_ARCHITECTURE_AUDIT.md#live-acceptance-after-the-planner-fix).

### Gemini production check

In Render’s service **Environment** settings, keep `TCL_MODE=cloud` and set `GEMINI_API_KEY` from a Google project on the Free tier. Deploy the latest commit and check the commit in the Render deploy event. In the public assistant, turn on Gemini, ask “Combien y a-t-il de points d’arrêt de tramway dans le 7ᵉ arrondissement de Lyon ?”, and confirm **Consensus Gemini · calcul GIS vérifié**, mode tram, scope 69387 and **25 stop points**. Download the JSON to see all three plan outcomes. A deterministic result confirms the GIS calculation only. Render logs record categories and HTTP status codes without the key, provider payloads or question text.

- Missing key leaves Gemini disabled and shows the server configuration message.
- Authentication rejection indicates an invalid key or missing project access.
- HTTP 404 indicates the selected model is unavailable to the project. Check AI Studio model access before setting `GEMINI_MODEL`.
- HTTP 429 applies a one-minute provider cooldown. The interface also reports local request limits.
- Timeout, network and invalid-response errors retain the deterministic evidence.

Map layers are loaded on demand and cached once per process with a bounded cache. Display coordinates are rounded and network linework and coverage overlays are simplified. The score, map metrics, and export files use the validated source data.

[Render web services](https://render.com/docs/web-services) · [Render Blueprint configuration](https://render.com/docs/blueprint-spec) · [Render secrets](https://render.com/docs/configure-environment-variables)

## Architecture and supported analytics

- `dashboard.py` and `simple_dashboard.py` render the Expert and Simple dashboards and share the chat. `translations.py` supplies both UI languages, including map controls and legends.
- `assistant.py` resolves questions and selected IRIS codes into read-only queries. `decision.py` computes the priority score and its sensitivity. `map_data.py` caches compact map display layers.
- `processed/` contains the audited source layers. `phase2/` contains the validated spatial outputs and methodology. The app reads these directories without rewriting them.
- The assistant supports bus stop-point counts for named IRIS areas, Lyon's nine municipal arrondissements, and the city of Lyon. It can also find IRIS areas with an exact count or rank them by counts. Examples include “How many bus stops are in Lyon’s 2nd arrondissement?” and “Quels IRIS ont exactement cinq arrêts de bus ?”. Explicit geographic references take precedence over the selected IRIS context.
- Other analytics include geographic coverage at 300 m and 500 m, assigned stop counts and density, recorded accessibility, priority rankings and multi-IRIS comparisons. For example, ask “Which area has the highest stop density?” or select two reference areas and ask “Compare these two IRIS areas.”
- Approved compositions include two-area comparisons, differences and ratios, multiple indicator measures, spatial stop counts, and ranked district shares with a verified same-mode or explicitly all-mode denominator. The tool loop supports admitted compositions and can discover local metadata, select approved GIS operations, and reference earlier results in a subsequent calculation. The ranking path uses verified local computation. The request contract constrains every executable step. Arbitrary code execution and external web research are outside the available tools.
- “Lowest public transport accessibility” uses geographic coverage within 500 m as a proxy. Ask about PMR or wheelchair accessibility for recorded stop accessibility. The priority score flags IRIS areas for investigation. The data cannot establish passenger or population coverage, frequency, travel time, or walking accessibility.

### What a confirmed bus stop count means

The unit is a TCL **stop point** identified by its unique ID. A point can represent a platform or directional boarding point. Each ID counts once if at least one exact route code in `desserte` matches `code_ligne` in the bus layer, excluding codes shared with tram, metro or funicular. The snapshot has 786 bus route codes with no overlap with those other modes. The separate station layer contains metro entrances and exits. It is excluded from bus counts. Unclassified services may include additional bus stops, and the data lack a reliable grouping key for physical bus locations. Counts describe this snapshot. They do not validate service active on a given day.

The project has no standalone arrondissement boundary layer. INSEE identifies municipal arrondissement 2 as `69382` and the city of Lyon as `69123`. The assistant groups the validated primary IRIS assignments by their official INSEE codes. The independent Lambert-93 test dissolves the IRIS polygons for each of Lyon’s nine municipal arrondissements, checks that their interiors do not overlap, and reconciles membership for all source stop points. Lyon 2 comprises 15 IRIS areas with **132 assigned TCL stop points**, of which **105 have a confirmed bus route** and seven have no matched mode. The test also reconciles the city total of **1,006 confirmed bus stop points** across the nine arrondissements. The Métropole de Lyon is a separate administrative area. Dataset-wide IRIS statistics use the validated 512-IRIS study footprint. [INSEE’s IRIS membership documentation](https://www.insee.fr/fr/information/7708995) · [INSEE’s official Lyon 2 code](https://www.insee.fr/fr/metadonnees/geographie/arrondissement-municipal/69382-lyon-2e-arrondissement)

The exact-five query finds **43 statistical IRIS areas** with that confirmed count. Missing mode layers, absent bus-route matches across the source, or conflicting reuse of a stop-point ID produce a data-unavailable answer.

The Lambert-93 audit reproduced all Phase 2 files from the preserved inputs. Assigned counts reconcile to 5,141 of 9,769 unique stop-point IDs across 512 IRIS areas. The spatial run found no changed or ambiguous primary assignments. Unassigned points within 500 m can contribute to geographic coverage. Coverage divides the union of buffered stop areas clipped to an IRIS by its land area. Density divides assigned stop points by the projected area in km². Accessibility percentages count only stops with a known status as the denominator. See the [validated methodology](phase2/METHODOLOGY.md) and [data sources](DATA_SOURCES.md).


## Reproduce Phase 2

From the original data-processing workspace, run both phases against the archive with new output directories:

```sh
python Tcl.py "/path/to/Lyon_Mobility_Intelligence_JSON_Datasets.zip" --output processed-rerun
python spatial.py --source processed-rerun --output phase2-rerun
```

Phase 2 validates the original join against Lambert-93, compares the two IRIS boundary layers, and exports the unmatched points and their breakdown by source commune. It then exports one indicator row per IRIS, an indicator GeoJSON, and separate covered and uncovered layers for each distance. See `phase2/METHODOLOGY.md` for the geographic interpretation and data limitations.

## Check the dashboard without a listening socket

```sh
python tests/check_dashboard.py
python tests/check_consensus.py
python tests/check_bilingual_assistant.py
python tests/check_composable_analysis.py
python tests/check_independent_verification.py
python tests/check_adjudication.py
python tests/check_analytical_agent.py --skip-ml --streamlit
python tests/evaluate_assistant.py
python scripts/evaluate-multi-agent.py --output /tmp/lyon-evaluation.json
node tests/check_map.mjs
```

The Streamlit checks exercise every view, compare the dashboard data with the validated indicators, and verify the download payloads. The Node check exercises the GIS component's rendering and event logic with the actual layers. To check the live browser layout, start Streamlit and open localhost from your Mac.

## Indice exploratoire

Le modèle mathématique, les règles PMR et les scénarios figurent dans [DECISION_METHOD.md](DECISION_METHOD.md). Essayez « Couverture à 500 m et densité de 690030000 ? » dans l’assistant pour voir les deux mesures et leurs sources.


### Consensus report and limits

The report stores the submitted question, validated plan fields and factual evidence. It excludes provider reasoning traces, raw responses and server credentials. The digest is SHA-256 of UTF-8 JSON sorted by keys, with compact separators, excluding the sha256 field itself. Gemini receives the question, bounded context and bounded tool outputs. The three-planner phase and optional tool loop share a turn deadline. The loop adds at most four provider rounds with no transient retries and at most 15 seconds. Ollama reviews are sequential, limited to 128 output tokens each, and available only in local mode. Model agreement does not authorize a query or any numeric result. Independent verification covers a defined subset of operations, and the solvers share the validated source snapshot.
