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

Docker and Ollama are optional. The standard launcher uses the deterministic assistant and does not start either service. To use an already running Ollama instance deliberately, launch with `TCL_ENABLE_OLLAMA=1 TCL_PYTHON=.venv/bin/python ./scripts/run-local.sh`, then select the Ollama checkbox when asking a question. Stop an Ollama model independently with `ollama stop llama3.2:3b`.

The header’s **Sources & Data Licenses** control opens the source credits in a scrollable overlay. It follows the active language in both dashboard modes and uses the links, providers, and dates from `DATA_SOURCES.md`.

### Public HTTPS mode on Render

1. Generate a deployment archive with `python3 scripts/package-cloud.py lyon-mobility-cloud.zip`. The bundle includes the app, validated exports, and [dataset attributions](DATA_SOURCES.md). The dashboard shows those credits in the header’s source panel.
2. Extract the archive into a new repository and connect that repository to Render. Create a **Blueprint** from the included `render.yaml`. Render installs the Python dependencies, runs Streamlit on the assigned port, checks `/_stcore/health`, and provides the public HTTPS URL in the service dashboard.
3. For deterministic answers, leave `GEMINI_API_KEY` unset. To enable Gemini, add `GEMINI_API_KEY` in the Render service's **Environment** settings using a key from a Google AI Studio project on the Free tier. Keep billing disabled on that Google project. The default is `gemini-3.1-flash-lite`. If Google returns HTTP 404 for that model, check your project’s available models in Google AI Studio. The optional `GEMINI_MODEL` override accepts `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, or `gemini-2.5-flash-lite` where the project still has access. Local Streamlit uses the same two environment variables.
4. Open the HTTPS URL and check **Simple mode**, **Expert mode**, a GIS overlay, a validated download, and the assistant. In **🤖 Assistant IA**, at the top of either dashboard mode, select an IRIS and ask « Quelle est la couverture à 500 m ? », then « Et à 300 m ? ». Select two IRIS and ask « Compare les IRIS ». The chat automatically starts with the IRIS selected on the map. The response displays its backend and citations.

The AI Assistant uses Gemini structured function calls to choose from a read-only registry, run local analyses, inspect evidence, and compose a grounded explanation. Its optional tools include dataset inspection, validated tabular and spatial operations, mathematical formulations, graph analysis and constrained coverage optimization. Gemini receives the current question, limited conversation context and bounded analytical outputs. Credentials are read from the server environment. Without Gemini, the established deterministic assistant remains available and carries a deterministic mode label. See [Analytical Agent](ANALYTICAL_AGENT.md) for the catalog, limits and verification commands.

### Gemini production check

In Render’s service **Environment** settings, keep `TCL_MODE=cloud` and set `GEMINI_API_KEY` from a Google project on the Free tier. Deploy the latest commit and check the commit in the Render deploy event. In the public assistant, turn on Gemini, ask “What is the overall coverage at 500 m?”, and confirm **Gemini + analytical tools**, the executed-tool trace, and the expected numerical result. A deterministic result confirms the GIS calculation only. Render logs record categories and HTTP status codes without the key, provider payloads or question text.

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
python tests/check_bilingual_assistant.py
node tests/check_map.mjs
```

The Streamlit checks exercise every view, compare the dashboard data with the validated indicators, and verify the download payloads. The Node check exercises the GIS component's rendering and event logic with the actual layers. To check the live browser layout, start Streamlit and open localhost from your Mac.

## Indice exploratoire

Le modèle mathématique, les règles PMR et les scénarios figurent dans [DECISION_METHOD.md](DECISION_METHOD.md). Essayez « Couverture à 500 m et densité de 690030000 ? » dans l’assistant pour voir les deux mesures et leurs sources.
