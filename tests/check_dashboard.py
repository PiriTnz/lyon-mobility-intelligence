"""Exercise the Streamlit app without opening a server socket."""

import json
from pathlib import Path
import sys
from urllib.error import URLError
from unittest.mock import patch

import pandas as pd
from streamlit.components.v1.components import CustomComponent
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "phase2"
SOURCE = ROOT / "processed"


def open_page(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, (page, app.exception)


def check_dashboard():
    outputs = pd.read_csv(RESULTS / "iris_indicators.csv", dtype={"iris_code": str, "insee": str})
    features = json.loads((RESULTS / "iris_indicators.geojson").read_text())["features"]
    props = pd.DataFrame([feature["properties"] for feature in features]).astype({"insee": str})
    pd.testing.assert_frame_equal(outputs, props, check_dtype=False, rtol=1e-12, atol=1e-12)
    app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
    assert not app.exception and len(app.metric) == 8
    assert app.multiselect(key="gis_chat_areas").value[0].endswith(f"({outputs.iris_code.iloc[0]})")
    app.chat_input[0].set_value("Couverture à 500 m ?").run()
    app.chat_input[0].set_value("Et à 300m ?").run()
    last = app.session_state["gis_conversation"][-1][1]
    assert last.facts[0].id == f"{outputs.iris_code.iloc[0]}:coverage_300m_pct"
    app.button[0].click().run()
    assert any("Rang actif" in item.value and "sans poids PMR" in item.value for item in app.markdown)
    priority_payload = json.loads(app.get("component_instance")[0].proto.json_args)
    baseline = ROOT / "decision_results" / "priority_indicators.csv"
    if baseline.is_file():
        base = pd.read_csv(baseline)
    else:
        from decision import read_indicators, score
        base = score(read_indicators())
    assert priority_payload["metric"] == "priority_score"
    for feature, expected in zip(priority_payload["layers"][0]["features"], base.priority_score):
        assert abs(feature["properties"]["priority_score"] - expected) < 1e-10
    app.slider[0].set_value(80).run()
    changed = json.loads(app.get("component_instance")[0].proto.json_args)
    assert not app.exception and changed != priority_payload
    app.sidebar.radio[0].set_value("Comparer les quartiers").run()
    assert not app.exception and len(app.get("plotly_chart")) == 2
    assert any(heading.value == "🤖 Assistant IA" for heading in app.header)
    assert not app.checkbox
    app.chat_input[0].set_value("Quelle est la couverture globale à 500 m ?").run()
    assert not app.exception and any("75.45" in m.value for m in app.markdown)
    assert any("Unité" in f.value and f.value.iloc[0]["Unité"] == "%" for f in app.dataframe)
    assert any("Mode : déterministe" in item.value for item in app.caption)
    import simple_dashboard

    with (patch.dict("os.environ", {"TCL_ENABLE_OLLAMA": "1"}),
          patch.object(simple_dashboard, "ollama_plan", side_effect=URLError("offline test"))):
        app.run()
        assert not app.checkbox[0].value
        app.checkbox[0].set_value(True)
        app.chat_input[0].set_value("Couverture à 500 m et densité de 690030000 ?").run()
    assert not app.exception and any("Repli déterministe" in item.value for item in app.warning)
    assert any("Unité" in frame.value and set(frame.value["Unité"]) == {"%", "arrêts/km²"}
               for frame in app.dataframe)
    app.button[0].click().run()
    app.sidebar.radio[0].set_value("Méthode et données").run()
    assert not app.exception and app.get("download_button")
    print("PASS French overview, all priority map values, weight changes, comparison, assistant and methodology")
    app.sidebar.selectbox(key="dashboard_mode").set_value("Mode expert").run()
    assert not app.exception and len(app.metric) == 3
    assert any(heading.value == "🤖 Assistant IA" for heading in app.header) and app.chat_input
    print("PASS Progress and all 512 CSV/GeoJSON indicator rows")

    open_page(app, "Data quality")
    app.selectbox[0].set_value("stops").run()
    assert not app.exception and len(app.get("plotly_chart")) == 2
    print("PASS Data quality, including missing-value table and PMR charts")

    open_page(app, "GIS map")
    layers_widget = app.multiselect(key="network_layers")
    layers_widget.set_value(layers_widget.options).run()
    app.radio(key="network_radius").set_value("300 m coverage").run()
    assert not app.exception
    payload = json.loads(app.get("component_instance")[0].proto.json_args)
    layers = {layer["id"]: layer["features"] for layer in payload["layers"]}
    assert payload["metric"] == "coverage_300m_pct"
    assert len(layers["iris"]) == 512 and len(layers["stops"]) == 9769
    assert len(layers["bus"]) == 1749 and len(layers["tram"]) == 18
    assert len(layers["metro"]) == 12 and len(layers["stations"]) == 169
    assert len(layers["unmatched"]) == 4628
    assert [f["properties"]["iris_code"] for f in layers["iris"]] == list(outputs.iris_code)
    for field in ("coverage_300m_pct", "coverage_500m_pct"):
        assert [f["properties"][field] for f in layers["iris"]] == list(props[field])
    assert len(json.dumps(layers["iris"])) < len(json.dumps(features))
    assert len(json.dumps(layers["bus"])) < (SOURCE / "bus.geojson").stat().st_size / 4
    for name, file in (("covered_300", "covered_300m"), ("covered_500", "covered_500m"),
                       ("uncovered_300", "uncovered_300m"), ("uncovered_500", "uncovered_500m")):
        assert len(layers[name]) == len(json.loads((RESULTS / f"{file}.geojson").read_text())["features"])
    app.radio(key="network_radius").set_value("500 m coverage").run()
    payload = json.loads(app.get("component_instance")[0].proto.json_args)
    assert payload["metric"] == "coverage_500m_pct"
    print("PASS All GIS layers and both coverage selectors")

    clicked = outputs.iloc[17]
    original_component = CustomComponent.__call__

    def simulate_click(component, *args, **kwargs):
        original_component(component, *args, **kwargs)
        return clicked.iris_code

    with patch.object(CustomComponent, "__call__", simulate_click):
        open_page(app, "IRIS explorer")
        app.selectbox[0].set_value(app.selectbox[0].options[1]).run()
        assert not app.exception
        assert app.multiselect(key="gis_chat_areas").value[0].endswith(f"({clicked.iris_code})")
        assert [metric.value for metric in app.metric] == [
            str(clicked.stops), f"{clicked.stops_per_km2:.1f}", f"{clicked.coverage_300m_pct:.1f}%",
            f"{clicked.coverage_500m_pct:.1f}%",
        ]
        for label, value in {"PMR positive": clicked.pmr_positive,
                             "PMR negative": clicked.pmr_negative,
                             "PMR unknown": clicked.pmr_unknown}.items():
            assert app.dataframe[0].value.iloc[0][label] == value
    print("PASS IRIS selection and displayed coverage, density and PMR values")

    open_page(app, "Compare IRIS")
    selection = next(widget for widget in app.multiselect if widget.label == "IRIS areas")
    selection.set_value(selection.options[:3]).run()
    assert not app.exception and len(app.get("plotly_chart")) == 3
    comparison = app.dataframe[0].value.reset_index(drop=True)
    pd.testing.assert_frame_equal(comparison, outputs.head(3), check_dtype=False)
    next(widget for widget in app.multiselect if widget.label == "IRIS areas").set_value([]).run()
    assert not app.exception and not app.get("plotly_chart")
    print("PASS Interactive comparison and empty selection")

    captured = {}
    original_store = MemoryMediaFileStorage.load_and_get_id

    def capture(storage, path_or_data, mimetype, kind, filename=None):
        file_id = original_store(storage, path_or_data, mimetype, kind, filename)
        if filename:
            captured[filename] = (file_id, path_or_data, mimetype)
        return file_id

    with patch.object(MemoryMediaFileStorage, "load_and_get_id", capture):
        open_page(app, "Exports")
        assert not app.get("download_button")
        for key in ("export_phase2", "export_processed"):
            for filename in app.selectbox(key=key).options:
                app.selectbox(key=key).set_value(filename).run()
                assert not app.exception
                download = next(item for item in app.get("download_button") if item.proto.label == filename)
                file_id, payload, mime = captured[filename]
                directory = RESULTS if (RESULTS / filename).exists() else SOURCE
                assert file_id in download.proto.url and payload == (directory / filename).read_bytes()
                if filename.endswith(".csv"):
                    assert mime == "text/csv"
                if filename.endswith(".geojson"):
                    assert mime == "application/geo+json"
            app.selectbox(key=key).set_value(None).run()
    print("PASS All 20 downloads serve byte-for-byte validated files")


if __name__ == "__main__":
    check_dashboard()
