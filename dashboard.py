from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from map_data import map_extent, map_layer
from simple_dashboard import assistant_panel, indicator_store, simple_view

ROOT = Path(__file__).parent
SOURCE = ROOT / "processed"
RESULTS = ROOT / "phase2"
st.set_page_config(page_title="Lyon Mobility Intelligence", layout="wide")
st.title("Lyon Mobility Intelligence")
with st.sidebar.expander("Sources et licence des données"):
    st.markdown((ROOT / "DATA_SOURCES.md").read_text(encoding="utf-8"))
mode = st.sidebar.selectbox("Mode", ["Vue simple", "Mode expert"], key="dashboard_mode")
assistant_slot = st.container()
map_codes = None


def show_assistant(store, active_codes):
    if active_codes is not None:
        st.session_state["dashboard_map_codes"] = active_codes
    with assistant_slot:
        assistant_panel(store, st.session_state.get("dashboard_map_codes", []))
        st.divider()


if mode == "Vue simple":
    store, map_codes = simple_view()
    show_assistant(store, map_codes)
    st.stop()
st.caption("TCL stop points · Métropole de Lyon IRIS · Geographic accessibility")

@st.cache_data(max_entries=2)
def read_json(path, modified):
    return json.loads(path.read_text())

def load(path):
    return read_json(path, path.stat().st_mtime_ns)

@st.cache_data(max_entries=8)
def missing_profile(path, modified):
    properties = pd.DataFrame([f["properties"] for f in json.loads(path.read_text())["features"]])
    missing = properties.isna() | properties.apply(lambda col: col.map(lambda value: isinstance(value, str) and not value.strip()))
    missing_table = missing.sum().rename("Missing").rename_axis("Field").reset_index()
    missing_table["Missing %"] = 100 * missing_table["Missing"] / len(properties)
    return missing_table.sort_values("Missing", ascending=False)


quality = load(SOURCE / "data_quality.json")
page = st.sidebar.radio("View", ["Progress", "Data quality", "GIS map", "IRIS explorer", "Compare IRIS", "Exports"])
if page == "Progress":
    st.subheader("Processing progress")
    st.success(f"Phase 1 complete · {len(quality['archive_members'])} archive members audited · "
               f"{len(quality['layers'])} spatial layers validated")
    if (RESULTS / "validation.json").exists():
        validation = load(RESULTS / "validation.json")
        st.success(f"Phase 2 complete · {validation['iris_count']} IRIS indicators validated")
        cards = st.columns(3)
        cards[0].metric("Assigned stops", f"{validation['assigned']:,}")
        cards[1].metric("Outside primary IRIS", f"{validation['unmatched']:,}")
        cards[2].metric("Outside stops within 500 m", f"{validation['unmatched_within_500m']:,}")
        for warning in validation["warnings"]:
            st.warning(warning)
        st.markdown((RESULTS / "METHODOLOGY.md").read_text())
    else:
        st.info("Phase 2 is running. Reopen this view when the spatial validation is complete.")

if page == "Data quality":
    st.subheader("Source data quality")
    members = pd.DataFrame(quality["archive_members"])
    layer_data = pd.DataFrame([
        {"Layer": key, "Input rows": item["input_rows"], "Valid geometries": item["clean_rows"],
         "Exact duplicate rows": item["exact_duplicate_rows"], "Rejected geometries": len(item["rejected_rows"])}
        for key, item in quality["layers"].items()
    ])
    cards = st.columns(4)
    cards[0].metric("Archive files", len(members))
    cards[1].metric("Duplicate files", members.status.str.endswith("duplicate").sum())
    cards[2].metric("Rejected geometries", int(layer_data["Rejected geometries"].sum()))
    cards[3].metric("Exact duplicate rows", int(layer_data["Exact duplicate rows"].sum()))
    st.dataframe(layer_data, use_container_width=True, hide_index=True)
    st.dataframe(members[["member", "status", "layer", "duplicate_of"]].fillna("—"),
                 use_container_width=True, hide_index=True)
    pmr = pd.DataFrame(quality["stop_pmr_by_iris_assignment"]).T.fillna(0)
    st.plotly_chart(px.bar(pmr, y=["yes", "no", "unknown"], title="PMR by Phase 1 IRIS assignment",
                           labels={"index":"IRIS assignment","value":"Stops","variable":"PMR"},
                           color_discrete_sequence=["#288677","#ce674d","#8392a5"]), use_container_width=True)
    inspected = st.selectbox("Layer to profile for missing values", list(quality["layers"]), index=3)
    stem = SOURCE / f"{inspected}.geojson"
    st.dataframe(missing_profile(stem, stem.stat().st_mtime_ns), use_container_width=True, hide_index=True)
    if (RESULTS / "validation.json").exists():
        st.subheader("Why stops did not match an IRIS")
        for finding in load(RESULTS / "validation.json")["findings"]:
            st.markdown(f"- {finding}")
        unmatched = pd.read_csv(RESULTS / "unmatched_by_commune.csv", dtype={"insee":str})
        st.plotly_chart(px.bar(unmatched.head(12).iloc[::-1], x="unmatched_stops", y="commune",
                               labels={"unmatched_stops":"Unmatched stops","commune":"TCL source commune"}),
                        use_container_width=True)
        st.dataframe(unmatched, use_container_width=True, hide_index=True)

if page in {"GIS map", "IRIS explorer", "Compare IRIS", "Exports"}:
    if not (RESULTS / "validation.json").exists():
        st.info("This view opens when Phase 2 spatial validation is complete.")
        st.stop()
    table = pd.read_csv(RESULTS / "iris_indicators.csv", dtype={"iris_code":str,"insee":str})
    by_code = table.set_index("iris_code")
    names = {code: f"{row.iris_name} · {row.commune} ({code})" for code,row in by_code.iterrows()}
    st.caption("300 m and 500 m indicate straight-line distances. Low coverage flags areas for investigation.")

LAYER_OPTIONS = {
    "IRIS boundaries": ("iris", "iris_indicators", "#568dc6", .52, 1),
    "300 m covered": ("covered_300", "covered_300m", "#0a9a88", .55, 1),
    "500 m covered": ("covered_500", "covered_500m", "#35b99f", .52, 1),
    "300 m uncovered": ("uncovered_300", "uncovered_300m", "#c96048", .55, 1),
    "500 m uncovered": ("uncovered_500", "uncovered_500m", "#df8665", .55, 1),
    "Bus routes": ("bus", "bus", "#4273a0", 1, 1),
    "Tram routes": ("tram", "tram", "#aa5448", 1, 2),
    "Metro and funicular routes": ("metro", "metro_funicular", "#4e459d", 1, 2.1),
    "TCL stops": ("stops", "stops", "#154966", .75, 1),
    "Metro entrances and exits": ("stations", "stations", "#6e35a5", .95, 1),
    "Stops outside primary IRIS": ("unmatched", "unmatched_stops", "#c46a24", .82, 1),
}

def draw_map(key, defaults, focus=(), highlight=(), selection=""):
    with st.expander("Map layers", expanded=key == "network"):
        enabled = st.multiselect("Visible layers", list(LAYER_OPTIONS), default=defaults, key=key+"_layers")
        radius = st.radio("IRIS color scale", ["500 m coverage", "300 m coverage"],
                          horizontal=True, key=key+"_radius").split()[0]
    layers = []
    for label, (role, file, color, opacity, width) in LAYER_OPTIONS.items():
        if label not in enabled:
            continue
        directory = RESULTS if (RESULTS / f"{file}.geojson").exists() else SOURCE
        path = directory / f"{file}.geojson"
        features, _ = map_layer(path, path.stat().st_mtime_ns, role)
        layers.append(dict(id=role, label=label, color=color, opacity=opacity, width=width, features=features))
    path = RESULTS/"iris_indicators.geojson"
    _, extents = map_layer(path, path.stat().st_mtime_ns, "iris")
    bounds = map_extent((extents[code] for code in focus) if focus else extents.values())
    gis = components.declare_component("lyon_gis", path=str(ROOT/"map_component"))
    return gis(layers=layers, bounds=bounds, metric=f"coverage_{radius}m_pct",
               highlight=list(highlight), key=key + "_" + "_".join(focus) + "_" + selection, default=None)

def iris_details(code):
    row = by_code.loc[code]
    st.subheader(names[code])
    cards=st.columns(4)
    cards[0].metric("Assigned stops", int(row.stops))
    cards[1].metric("Stops per km²", f"{row.stops_per_km2:.1f}")
    cards[2].metric("300 m coverage", f"{row.coverage_300m_pct:.1f}%")
    cards[3].metric("500 m coverage", f"{row.coverage_500m_pct:.1f}%")
    if pd.isna(row.pmr_positive_known_pct):
        st.write("Positive PMR share unavailable because this IRIS has no stops with known PMR.")
    else:
        st.write(f"Positive PMR among known statuses · {row.pmr_positive_known_pct:.1f}%")
    st.dataframe(pd.DataFrame([{"PMR positive":row.pmr_positive,"PMR negative":row.pmr_negative,
                                "PMR unknown":row.pmr_unknown,"IRIS area (km²)":row.area_km2,
                                "500 m added by outside stops (pp)":row.coverage_500m_added_by_external_stops_pp}]),
                 hide_index=True,use_container_width=True)

if page == "GIS map":
    st.subheader("Interactive network and geographic coverage")
    st.write("Click an IRIS to open its indicators below. Zoom in and click a stop to see its attributes.")
    selected = draw_map("network", ["IRIS boundaries","Tram routes","Metro and funicular routes"])
    if selected in names:
        map_codes = [selected]
        iris_details(selected)

if page == "IRIS explorer":
    st.subheader("IRIS explorer")
    commune = st.selectbox("Commune", ["All communes"]+sorted(table.commune.unique()))
    options = table if commune == "All communes" else table[table.commune == commune]
    choices = {names[code]: code for code in options.iris_code}
    chosen = choices[st.selectbox("Find an IRIS", list(choices))]
    selected = draw_map("explorer", ["IRIS boundaries","500 m uncovered"],
                        focus=(chosen,) if commune != "All communes" else (), highlight=(chosen,), selection=chosen)
    active = selected if selected in names else chosen
    map_codes = [active]
    iris_details(active)
    st.subheader("Lowest geographic coverage")
    st.dataframe(options.nsmallest(12,"coverage_500m_pct")[["iris_name","commune","stops","coverage_500m_pct"]],
                 hide_index=True,use_container_width=True)

if page == "Compare IRIS":
    st.subheader("Compare IRIS areas")
    choices = {label: code for code, label in names.items()}
    selections = st.multiselect("IRIS areas", list(choices), default=list(choices)[:2], max_selections=8)
    picked = [choices[label] for label in selections]
    map_codes = picked
    if picked:
        comparison = table[table.iris_code.isin(picked)].copy()
        comparison["IRIS"] = comparison.iris_code.map(names)
        for title, metrics, unit in [
            ("Geographic coverage", ["coverage_300m_pct","coverage_500m_pct"], "Area covered (%)"),
            ("Stop density", ["stops_per_km2"], "Stops per km²"),
            ("PMR statuses", ["pmr_positive","pmr_negative","pmr_unknown"], "Assigned stops"),
        ]:
            labels={"coverage_300m_pct":"300 m","coverage_500m_pct":"500 m","stops_per_km2":"Stops / km²",
                    "pmr_positive":"Positive","pmr_negative":"Negative","pmr_unknown":"Unknown"}
            chart_data=comparison.rename(columns=labels)
            st.plotly_chart(px.bar(chart_data, x="IRIS", y=[labels[m] for m in metrics], barmode="group",
                                   title=title, labels={"value":unit,"variable":"Indicator"},
                                   color_discrete_sequence=["#288677","#597fb0","#8392a5"]),
                            use_container_width=True)
        draw_map("compare", ["IRIS boundaries"], focus=tuple(picked), highlight=tuple(picked))
        st.dataframe(comparison.drop(columns="IRIS"), use_container_width=True, hide_index=True)
    else:
        st.info("Select one or more IRIS areas to compare.")

if page == "Exports":
    st.subheader("Download validated data")
    for title, folder, filenames in [
        ("Indicators and spatial analysis", RESULTS, ["iris_indicators.csv","iris_indicators.geojson",
         "covered_300m.geojson","covered_500m.geojson","uncovered_300m.geojson","uncovered_500m.geojson",
         "unmatched_by_commune.csv","unmatched_stops.geojson","METHODOLOGY.md","validation.json"]),
        ("Source layers and quality reports", SOURCE, ["stops.geojson","stations.geojson","iris.geojson",
         "iris_ge.geojson","bus.geojson","tram.geojson","metro_funicular.geojson",
         "pedestrian_planning.geojson","DATA_QUALITY.md","data_quality.json"]),
    ]:
        filename = st.selectbox(title, filenames, index=None, placeholder="Choose a validated file", key=f"export_{folder.name}")
        if filename:
            extension = Path(filename).suffix
            mime = {".csv": "text/csv", ".geojson": "application/geo+json",
                    ".md": "text/markdown", ".json": "application/json"}[extension]
            st.download_button(filename, (folder / filename).read_bytes(), file_name=filename,
                               mime=mime, key=str(folder / filename))

if (RESULTS / "iris_indicators.csv").is_file():
    show_assistant(indicator_store(), map_codes)
