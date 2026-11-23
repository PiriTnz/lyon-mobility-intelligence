# Lyon Mobility Intelligence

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

### Public HTTPS mode on Render

1. Generate a deployment archive with `python3 scripts/package-cloud.py lyon-mobility-cloud.zip`. The bundle includes the app, validated exports, and [dataset attributions](DATA_SOURCES.md). The dashboard shows those credits alongside the downloadable files.
2. Extract the archive into a new repository and connect that repository to Render. Create a **Blueprint** from the included `render.yaml`. Render installs the Python dependencies, runs Streamlit on the assigned port, checks `/_stcore/health`, and provides the public HTTPS URL in the service dashboard.
3. For deterministic answers, leave `GEMINI_API_KEY` unset. To enable Gemini, add `GEMINI_API_KEY` in the Render service's **Environment** settings using a key from a Google AI Studio project on the Free tier. Keep billing disabled on that Google project. The app uses only `gemini-2.5-flash-lite`.
4. Open the HTTPS URL and check **Vue simple**, **Mode expert**, a GIS overlay, a validated download, and the assistant. In **🤖 Assistant IA**, at the top of either dashboard mode, select an IRIS and ask « Quelle est la couverture à 500 m ? », then « Et à 300 m ? ». Select two IRIS and ask « Compare les IRIS ». The chat automatically starts with the IRIS selected on the map. The response displays its backend and citations.

Gemini chooses which verified fact to present first. The app renders the French explanation and every numeric value from validated GIS facts. Google receives metric labels and evidence IDs. Question text, numerical values, and chat history stay on the Streamlit server.

The app makes at most one Gemini request per answer, with an eight-second network timeout, 128 output tokens, five calls per ten minutes per session, and 100 calls per rolling day per server process, spaced at least 12 seconds apart across all sessions. An API 429 pauses Gemini for one minute. These in-memory limits reset when the Render process restarts. Google project quotas still apply. Unavailable, rate-limited, or invalid model responses use deterministic output.

Map layers are loaded on demand and cached once per process with a bounded cache. Display coordinates are rounded and network linework and coverage overlays are simplified. The score, map metrics, and export files use the validated source data.

[Render web services](https://render.com/docs/web-services) · [Render Blueprint configuration](https://render.com/docs/blueprint-spec) · [Render secrets](https://render.com/docs/configure-environment-variables)

## Reproduce Phase 2

Run both phases against the archive with new output directories:

```sh
python Tcl.py "/path/to/Lyon_Mobility_Intelligence_JSON_Datasets.zip" --output processed-rerun
python spatial.py --source processed-rerun --output phase2-rerun
```

Phase 2 validates the original join against Lambert-93, compares the two IRIS boundary layers, and exports the unmatched points and their breakdown by source commune. It then exports one indicator row per IRIS, an indicator GeoJSON, and separate covered and uncovered layers for each distance. See `phase2/METHODOLOGY.md` for the geographic interpretation and data limitations.

## Check the dashboard without a listening socket

```sh
python tests/check_dashboard.py
node tests/check_map.mjs
```

The Streamlit checks exercise every view, compare the dashboard data with the validated indicators, and verify the download payloads. The Node check exercises the GIS component's rendering and event logic with the actual layers. To check the live browser layout, start Streamlit and open localhost from your Mac.

## Indice exploratoire

Le modèle mathématique, les règles PMR et les scénarios figurent dans [DECISION_METHOD.md](DECISION_METHOD.md). Essayez « Couverture à 500 m et densité de 690030000 ? » dans l’assistant pour voir les deux mesures et leurs sources.
