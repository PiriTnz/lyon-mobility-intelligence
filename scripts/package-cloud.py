"""Write an allowlisted deployment ZIP without copying private workspace files."""
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "dashboard.py", "simple_dashboard.py", "assistant.py", "decision.py", "map_data.py", "translations.py",
    "DECISION_METHOD.md", "DATA_SOURCES.md", "README.md", "requirements.txt", "render.yaml", ".gitignore", ".streamlit/config.toml",
    "map_component/index.html", "source_panel.py", "dashboard.css",
    "data_catalog.py", "analytical_tools.py", "gemini_agent.py", "consensus.py", "query_composition.py", "chat_diagnostics.py", "provider_io.py", "graph_explorer.py",
    "mathematical_models.py", "transport_graph.py", "independent_solver.py", "verification.py", "third_solver.py", "adjudicator.py", "spatial.py", "ANALYTICAL_AGENT.md",
    "ANALYTICAL_ARCHITECTURE_AUDIT.md",
    "phase2/METHODOLOGY.md", "phase2/validation.json", "phase2/iris_indicators.csv",
    "phase2/iris_indicators.geojson", "phase2/covered_300m.geojson", "phase2/covered_500m.geojson",
    "phase2/uncovered_300m.geojson", "phase2/uncovered_500m.geojson",
    "phase2/unmatched_by_commune.csv", "phase2/unmatched_stops.geojson",
    "processed/DATA_QUALITY.md", "processed/data_quality.json", "processed/stops.geojson",
    "processed/stations.geojson", "processed/iris.geojson", "processed/iris_ge.geojson",
    "processed/bus.geojson", "processed/tram.geojson", "processed/metro_funicular.geojson",
    "processed/pedestrian_planning.geojson",
)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/package-cloud.py OUTPUT.zip")
    for name in FILES:
        path = ROOT / name
        if not path.is_file() or path.resolve() != path:
            raise SystemExit(f"Expected a regular project file at {name}")
    with ZipFile(sys.argv[1], mode="x", compression=ZIP_DEFLATED) as bundle:
        for name in FILES:
            bundle.write(ROOT / name, arcname=name)
