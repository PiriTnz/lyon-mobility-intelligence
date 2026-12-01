"""Exercise the Streamlit app without opening a server socket."""

from io import BytesIO
import json
from pathlib import Path
import re
import sys
from urllib.error import HTTPError, URLError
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
    app.sidebar.radio(key="expert_page_en").set_value(page).run()
    assert not app.exception, (page, app.exception)


def check_dashboard():
    outputs = pd.read_csv(RESULTS / "iris_indicators.csv", dtype={"iris_code": str, "insee": str})
    features = json.loads((RESULTS / "iris_indicators.geojson").read_text())["features"]
    props = pd.DataFrame([feature["properties"] for feature in features]).astype({"insee": str})
    pd.testing.assert_frame_equal(outputs, props, check_dtype=False, rtol=1e-12, atol=1e-12)
    app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
    assert not app.exception and len(app.metric) == 8
    assert all("licence" not in section.label.lower() for section in app.sidebar.expander)
    source_panel = next(item.value for item in app.markdown if 'id="lmi-sources"' in item.value)
    report = (ROOT / "DATA_SOURCES.md").read_text()
    assert re.findall(r'href="(https://[^"]+)"', source_panel) == re.findall(r"\]\((https://[^)]+)\)", report)
    assert app.multiselect(key="gis_chat_areas_fr").value[0].endswith(f"({outputs.iris_code.iloc[0]})")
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
    app.sidebar.radio(key="simple_page_fr").set_value("Comparer les quartiers").run()
    assert not app.exception and len(app.get("plotly_chart")) == 2
    assert any(heading.value == "🤖 Assistant IA" for heading in app.header)
    assert not app.checkbox
    report_payloads = []
    store_media = MemoryMediaFileStorage.load_and_get_id

    def capture_report(storage, payload, mimetype, kind, filename=None):
        if filename == "lyon-gis-analysis.json":
            assert mimetype == "application/json"
            report_payloads.append(json.loads(payload))
        return store_media(storage, payload, mimetype, kind, filename)

    with patch.object(MemoryMediaFileStorage, "load_and_get_id", capture_report):
        app.chat_input[0].set_value("Quelle est la couverture globale à 500 m ?").run()
    assert not app.exception and any("75.45" in m.value for m in app.markdown)
    assert any("Unité" in f.value and f.value.iloc[0]["Unité"] == "%" for f in app.dataframe)
    assert any("Mode : déterministe" in item.value for item in app.caption)
    from consensus import report_hash
    report = dict(app.session_state["gis_conversation"][-1][5])
    assert report_payloads == [json.loads(json.dumps(report))]
    digest = report.pop("sha256")
    assert report_hash(report) == digest
    assert any(button.proto.label == "Télécharger le rapport JSON" for button in app.get("download_button"))
    app.run()
    app.button[0].click().run()
    app.sidebar.radio(key="simple_page_fr").set_value("Méthode et données").run()
    assert not app.exception and app.get("download_button")
    print("PASS French overview, all priority map values, weight changes, comparison, assistant and methodology")
    app.sidebar.radio(key="dashboard_locale").set_value("🇬🇧 English").run()
    assert not app.exception and any(heading.value == "🤖 AI Assistant" for heading in app.header)
    reference_areas = app.multiselect(key="gis_chat_areas_en").value
    assert len(reference_areas) == 2
    app.chat_input[0].set_value("Compare these two IRIS areas.").run()
    facts = app.session_state["gis_conversation_en"][-1][1].facts
    assert [fact.value for fact in facts if fact.metric == "stops"] == [19, 25]
    assert app.slider[0].value == 80
    assert any("Open Licence 2.0" in item.value for item in app.markdown)
    app.sidebar.selectbox(key="dashboard_mode_en").set_value("Expert mode").run()
    assert not app.exception and len(app.metric) == 3
    assert any(heading.value == "🤖 AI Assistant" for heading in app.header) and app.chat_input
    from consensus import report_hash
    report = dict(app.session_state["gis_conversation_en"][-1][5])
    digest = report.pop("sha256")
    assert report_hash(report) == digest
    assert any(button.proto.label == "Download JSON analysis report" for button in app.get("download_button"))
    assert any(expander.label == "Analysis method and verification" for expander in app.expander)
    next(button for button in app.button if button.label == "New conversation").click().run()

    print("PASS Progress and all 512 CSV/GeoJSON indicator rows")

    open_page(app, "Data quality")
    app.selectbox[0].set_value("stops").run()
    assert not app.exception and len(app.get("plotly_chart")) == 2
    print("PASS Data quality, including missing-value table and PMR charts")

    open_page(app, "GIS map")
    layers_widget = app.multiselect(key="network_layers_en")
    layers_widget.set_value(layers_widget.options).run()
    app.radio(key="network_radius_en").set_value("300 m coverage").run()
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
    app.radio(key="network_radius_en").set_value("500 m coverage").run()
    payload = json.loads(app.get("component_instance")[0].proto.json_args)
    assert payload["metric"] == "coverage_500m_pct"
    print("PASS All GIS layers and both coverage selectors")

    clicked = outputs.iloc[17]
    original_component = CustomComponent.__call__
    click_event = None

    def simulate_click(component, *args, **kwargs):
        original_component(component, *args, **kwargs)
        return click_event

    with patch.object(CustomComponent, "__call__", simulate_click):
        open_page(app, "IRIS explorer")
        component_id = app.get("component_instance")[0].proto.id
        app.selectbox[0].set_value(app.selectbox[0].options[1]).run()
        assert app.get("component_instance")[0].proto.id == component_id
        click_event = {"code": clicked.iris_code, "id": "test-click-1"}
        app.run()
        assert not app.exception
        assert app.multiselect(key="gis_chat_areas_en").value[0].endswith(f"({clicked.iris_code})")
        assert [metric.value for metric in app.metric] == [
            str(clicked.stops), f"{clicked.stops_per_km2:.1f}", f"{clicked.coverage_300m_pct:.1f}%",
            f"{clicked.coverage_500m_pct:.1f}%",
        ]
        for label, value in {"PMR positive": clicked.pmr_positive,
                             "PMR negative": clicked.pmr_negative,
                             "PMR unknown": clicked.pmr_unknown}.items():
            frame = next(item.value for item in app.dataframe if label in item.value.columns)
            assert frame.iloc[0][label] == value
    print("PASS IRIS selection and displayed coverage, density and PMR values")

    open_page(app, "Compare IRIS")
    selection = next(widget for widget in app.multiselect if widget.label == "IRIS areas")
    selection.set_value(selection.options[:3]).run()
    assert not app.exception and len(app.get("plotly_chart")) == 3
    comparison = next(item.value for item in app.dataframe
                      if list(item.value.columns) == list(outputs.columns)).reset_index(drop=True)
    pd.testing.assert_frame_equal(comparison, outputs.head(3), check_dtype=False)
    app.button(key="expert_compare_iris_all").click().run()
    selection = next(widget for widget in app.multiselect if widget.label == "IRIS areas")
    assert selection.value == selection.options
    payload = json.loads(app.get("component_instance")[0].proto.json_args)
    assert set(payload["highlight"]) == set(outputs.iris_code)
    app.button(key="expert_compare_iris_clear").click().run()
    assert not app.multiselect(key="expert_compare_iris_en").value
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
    open_page(app, "GIS map")
    app.sidebar.radio(key="dashboard_locale").set_value("🇫🇷 Français").run()
    assert not app.exception and app.sidebar.selectbox(key="dashboard_mode_fr").value == "Mode expert"
    assert app.sidebar.radio(key="expert_page_fr").value == "Carte SIG"
    assert any(heading.value == "🤖 Assistant IA" for heading in app.header)
    assert app.multiselect(key="network_layers_fr").label == "Couches visibles"
    assert len(app.multiselect(key="network_layers_fr").value) == len(layers)
    print("PASS language persists across modes and switching preserves the current expert page")


def check_french_mode_and_gemini_outage():
    from analytical_tools import stop_modes
    from data_catalog import tabular
    from verification import clean_solve

    question = "Combien y a-t-il de points d’arrêt de tramway dans le 7ᵉ arrondissement de Lyon ?"
    for wording, mode in (
        ("tramway", "tram"), ("tramways", "tram"), ("tram", "tram"), ("trams", "tram"),
        ("métro", "metro"), ("métros", "metro"), ("metro", "metro"),
        ("bus", "bus"), ("autobus", "bus"),
    ):
        result = clean_solve(question.replace("tramway", wording), [], [])
        assert result.status == "ok" and result.plan.areas == ("69387",) and result.plan.mode == mode
    assert clean_solve(question.replace("tramway", "tram et bus"), [], []).status == "unsupported"
    indicators = tabular("indicators")
    iris_codes = indicators.loc[indicators.insee == "69387", "iris_code"]
    in_district = tabular("stops").iris_code.isin(iris_codes)
    expected = sum(in_scope and "tram" in modes for in_scope, modes in zip(in_district, stop_modes()))
    assert 0 < expected < in_district.sum()

    def turn(mode):
        from consensus import AnalysisPlan
        plan = AnalysisPlan(operation="count", scope=["69387"], mode=mode, dataset="stops",
                            aggregation="distinct_count", unit="stop points")
        part = {"text": plan.model_dump_json()}
        return BytesIO(json.dumps({"candidates": [{"content": {"parts": [part]}}]}).encode())

    def ask(responses):
        with (patch.dict("os.environ", {"TCL_MODE": "cloud", "GEMINI_API_KEY": "test-fixture",
                                        "GEMINI_MAX_RETRIES": "2", "GEMINI_TOTAL_TIMEOUT": "40"}),
              patch("simple_dashboard.gemini_budget") as quota,
              patch("gemini_agent.build_opener") as opener,
              patch("gemini_agent.sleep") as wait,
              patch("gemini_agent.uniform", return_value=.5)):
            from assistant import GeminiBudget
            quota.return_value = GeminiBudget()
            request = opener.return_value.open
            request.side_effect = responses
            app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
            app.chat_input[0].set_value(question).run()
            assert not app.exception, app.exception
            answer = app.session_state["gis_conversation"][-1][1]
            evidence = answer.analysis_evidence[0]
            assert evidence["tool"] == "analyze_table"
            assert evidence["arguments"]["scope"] == ["69387"] and evidence["arguments"]["mode"] == "tram"
            assert [fact.value for fact in answer.facts] == [expected]
            assert any(f"{expected} points d’arrêt" in item.value for item in app.markdown)
            assert answer.verification["status"] == "verified"
            context = json.loads(json.loads(request.call_args_list[0].args[0].data)["contents"][0]["parts"][0]["text"])
            assert context["question"] == question
            return app, answer, request.call_count, [call.args[0] for call in wait.call_args_list]

    def unavailable():
        return HTTPError("https://example.invalid", 503, "test-fixture", {}, BytesIO())

    for proposed in ("tram", "all"):
        app, answer, attempts, waits = ask([unavailable(), turn(proposed), turn(proposed), turn(proposed)])
        assert attempts == (2 if proposed == "tram" else 4) and waits == [.5]
        assert not answer.fallback_reason
        report = app.session_state["gis_conversation"][-1][5]
        assert report["consensus_status"] == ("single_interpretation" if proposed == "tram" else "consensus")
        assert report["disagreements"] == ([] if proposed == "tram" else ["mode"])
    app, answer, attempts, waits = ask([unavailable() for _ in range(3)])
    assert attempts == 3 and waits == [.5, 1.]
    assert answer.backend == "déterministe" and answer.verification["status"] == "verified"
    assert any("HTTP 503 · UNAVAILABLE" in item.value and "Les outils locaux ont pris le relais." in item.value
               and "Réessayez" in item.value and "test-fixture" not in item.value for item in app.warning)
    print(f"PASS French mode aliases, Lyon 7 filtered display ({expected}), wrong-mode correction, and bounded 503 fallback")


if __name__ == "__main__":
    check_dashboard()
    check_french_mode_and_gemini_outage()
