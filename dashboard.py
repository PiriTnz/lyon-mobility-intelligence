from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from map_data import map_extent, map_layer, map_selection
from simple_dashboard import assistant_panel, indicator_store, simple_view
from source_panel import show_sources
from graph_explorer import graph_explorer
from translations import choose, language, map_strings, remember, tr

ROOT = Path(__file__).parent
SOURCE = ROOT / "processed"
RESULTS = ROOT / "phase2"
st.set_page_config(page_title="Lyon Mobility Intelligence", layout="wide")
locale = st.sidebar.radio("Langue / Language", ["🇫🇷 Français", "🇬🇧 English"],
                          horizontal=True, key="dashboard_locale")
st.session_state["dashboard_language"] = "en" if locale == "🇬🇧 English" else "fr"
title, source_control = st.columns([3, 1])
with title:
    st.title("Lyon Mobility Intelligence")
with source_control:
    show_sources()
mode = choose(st.sidebar.selectbox, "Mode", {"Vue simple": "simple_mode", "Mode expert": "expert_mode"}, "dashboard_mode")
assistant_slot = st.container()
map_codes = None


def show_assistant(store, active_codes, *, expert=False):
    if active_codes is not None:
        st.session_state["dashboard_map_codes"] = active_codes
    with assistant_slot:
        assistant_panel(store, st.session_state.get("dashboard_map_codes", []), expert=expert)
        st.divider()


if mode == "Vue simple":
    store, map_codes = simple_view()
    show_assistant(store, map_codes)
    st.stop()
st.caption(tr('tcl_stop_points_metropole_de_lyon_iris'))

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
expert_pages = {
    "Progress": "progress", "Data quality": "data_quality", "GIS map": "gis_map",
    "IRIS explorer": "iris_explorer", "Compare IRIS": "compare_iris", "Exports": "exports", "Graph & Model Explorer": "analysis_explorer",
}
page = choose(st.sidebar.radio, tr('view'), expert_pages, "expert_page")
if page == "Graph & Model Explorer":
    graph_explorer(indicator_store())
if page == "Progress":
    st.subheader(tr('processing_progress'))
    st.success(tr('phase_1_complete_members_archive_members_audited').format(
                      members=len(quality["archive_members"]), layers=len(quality["layers"])))
    if (RESULTS / "validation.json").exists():
        validation = load(RESULTS / "validation.json")
        st.success(tr('phase_2_complete_count_iris_indicators_validated').format(count=validation["iris_count"]))
        cards = st.columns(3)
        cards[0].metric(tr('assigned_stops'), f"{validation['assigned']:,}")
        cards[1].metric(tr('outside_primary_iris'), f"{validation['unmatched']:,}")
        cards[2].metric(tr('outside_stops_within_500_m'), f"{validation['unmatched_within_500m']:,}")
        st.warning(tr('count_stops_outside_the_primary_iris_footprint').format(count=validation["unmatched"]))
        st.warning(tr('accessibility_shares_use_stops_with_a_known'))
        st.warning(tr('low_geographic_coverage_flags_areas_for_investigation'))
        if language() == "fr":
            st.write(tr("coverage_method_summary"))
        with st.expander(tr('full_methodology_report_english')):
            st.markdown((RESULTS / "METHODOLOGY.md").read_text())
    else:
        st.info(tr('phase_2_is_running_reopen_this_view'))

if page == "Data quality":
    st.subheader(tr('source_data_quality'))
    members = pd.DataFrame(quality["archive_members"])
    layer_data = pd.DataFrame([
        {tr('layer'): key, tr('input_rows'): item["input_rows"], tr('valid_geometries'): item["clean_rows"],
         tr('exact_duplicate_rows'): item["exact_duplicate_rows"], tr('rejected_geometries'): len(item["rejected_rows"])}
        for key, item in quality["layers"].items()
    ])
    cards = st.columns(4)
    cards[0].metric(tr('archive_files'), len(members))
    cards[1].metric(tr('duplicate_files'), members.status.str.endswith("duplicate").sum())
    cards[2].metric(tr('rejected_geometries'), int(layer_data[tr('rejected_geometries')].sum()))
    cards[3].metric(tr('exact_duplicate_rows'), int(layer_data[tr('exact_duplicate_rows')].sum()))
    st.dataframe(layer_data, use_container_width=True, hide_index=True)
    st.dataframe(members[["member", "status", "layer", "duplicate_of"]].fillna("—"),
                 use_container_width=True, hide_index=True)
    pmr_labels = [tr('accessible'), tr('inaccessible'), tr('unknown')]
    pmr = pd.DataFrame(quality["stop_pmr_by_iris_assignment"]).T.fillna(0).rename(
        columns=dict(zip(("yes", "no", "unknown"), pmr_labels)))
    st.plotly_chart(px.bar(pmr, y=pmr_labels, title=tr('pmr_by_phase_1_iris_assignment'),
                           labels={"index":tr('iris_assignment'),"value":tr('stops'),"variable":tr('accessibility')},
                           color_discrete_sequence=["#288677","#ce674d","#8392a5"]), use_container_width=True)
    inspected = st.selectbox(tr('layer_to_profile_for_missing_values'), list(quality["layers"]), index=3)
    stem = SOURCE / f"{inspected}.geojson"
    st.dataframe(missing_profile(stem, stem.stat().st_mtime_ns).rename(columns={
        "Field": tr('field'), "Missing": tr('missing'),
        "Missing %": tr('missing_2')}), use_container_width=True, hide_index=True)
    if (RESULTS / "validation.json").exists():
        st.subheader(tr('why_stops_did_not_match_an_iris'))
        audit = load(RESULTS / "validation.json")
        if language() == "en":
            for finding in audit["findings"]:
                st.markdown(f"- {finding}")
        else:
            st.markdown(tr('all_unmatched_stops_are_outside_the_primary'))
            st.markdown(tr('the_lambert_93_check_changed_changes_assignments').format(changes=audit["phase1_assignment_changes"]))
            reasons = audit["unmatched_reasons"]
            st.markdown(tr("audit_geometry"))
            st.markdown(tr("audit_membership").format(
                differences=audit["geographic_vs_projected_changed"], boundary=audit["boundary_only_matches"]))
            st.markdown(tr("audit_alternate").format(
                count=reasons["inside_alternate_iris"], near=audit["unmatched_within_1m"]))
            st.markdown(tr("audit_communes").format(
                absent=reasons["commune_code_absent_from_iris"], outside=reasons["represented_commune_outside_both"],
                unknown=reasons["missing_commune_code"]))
            st.markdown(tr('count_unmatched_stops_within_500_m_were').format(count=audit["unmatched_within_500m"]))
        unmatched = pd.read_csv(RESULTS / "unmatched_by_commune.csv", dtype={"insee":str})
        st.plotly_chart(px.bar(unmatched.head(12).iloc[::-1], x="unmatched_stops", y="commune",
                               labels={"unmatched_stops":tr('unmatched_stops'),"commune":tr('tcl_source_commune')}),
                        use_container_width=True)
        st.dataframe(unmatched, use_container_width=True, hide_index=True)

if page in {"GIS map", "IRIS explorer", "Compare IRIS", "Exports"}:
    if not (RESULTS / "validation.json").exists():
        st.info(tr('this_view_opens_when_phase_2_spatial'))
        st.stop()
    table = pd.read_csv(RESULTS / "iris_indicators.csv", dtype={"iris_code":str,"insee":str})
    by_code = table.set_index("iris_code")
    names = {code: f"{row.iris_name} · {row.commune} ({code})" for code,row in by_code.iterrows()}
    st.caption(tr('300_m_and_500_m_indicate_straight'))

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

LAYER_NAMES = {'IRIS boundaries': 'layer_iris_boundaries', '300 m covered': 'layer_300_m_covered', '500 m covered': 'layer_500_m_covered', '300 m uncovered': 'layer_300_m_uncovered', '500 m uncovered': 'layer_500_m_uncovered', 'Bus routes': 'layer_bus_routes', 'Tram routes': 'layer_tram_routes', 'Metro and funicular routes': 'layer_metro_and_funicular_routes', 'TCL stops': 'layer_tcl_stops', 'Metro entrances and exits': 'layer_metro_entrances_and_exits', 'Stops outside primary IRIS': 'layer_stops_outside_primary_iris'}

def draw_map(key, defaults, focus=(), highlight=()):
    with st.expander(tr('map_layers'), expanded=key == "network"):
        enabled = remember(st.multiselect, tr('visible_layers'), key+"_layers", list(defaults),
                           options=list(LAYER_NAMES),
                           labels={label: tr(message) for label, message in LAYER_NAMES.items()})
        radius = choose(st.radio, tr('iris_color_scale'),
                        {"500": "map_coverage_500", "300": "map_coverage_300"}, key+"_radius")
    layers = []
    for label, (role, file, color, opacity, width) in LAYER_OPTIONS.items():
        if label not in enabled:
            continue
        directory = RESULTS if (RESULTS / f"{file}.geojson").exists() else SOURCE
        path = directory / f"{file}.geojson"
        features, _ = map_layer(path, path.stat().st_mtime_ns, role)
        layers.append(dict(id=role, label=tr(LAYER_NAMES[label]), color=color, opacity=opacity, width=width, features=features))
    path = RESULTS/"iris_indicators.geojson"
    _, extents = map_layer(path, path.stat().st_mtime_ns, "iris")
    bounds = map_extent((extents[code] for code in focus) if focus else extents.values())
    gis = components.declare_component("lyon_gis", path=str(ROOT/"map_component"))
    return gis(layers=layers, bounds=bounds, metric=f"coverage_{radius}m_pct",
               highlight=list(highlight), language=language(), strings=map_strings(), key=key + "_map", default=None)

def iris_details(code):
    row = by_code.loc[code]
    st.subheader(names[code])
    cards=st.columns(4)
    cards[0].metric(tr('assigned_stops'), int(row.stops))
    cards[1].metric(tr('stops_per_km2'), f"{row.stops_per_km2:.1f}")
    cards[2].metric(tr('300_m_coverage'), f"{row.coverage_300m_pct:.1f}%")
    cards[3].metric(tr('500_m_coverage'), f"{row.coverage_500m_pct:.1f}%")
    if pd.isna(row.pmr_positive_known_pct):
        st.write(tr('positive_pmr_share_unavailable_because_this_iris'))
    else:
        st.write(tr('accessible_among_known_statuses_value_1f').format(value=row.pmr_positive_known_pct))
    st.dataframe(pd.DataFrame([{tr('pmr_positive'):row.pmr_positive,tr('pmr_negative'):row.pmr_negative,
                                tr('pmr_unknown'):row.pmr_unknown,tr('iris_area_km2'):row.area_km2,
                                tr('500_m_added_by_outside_stops_pp'):row.coverage_500m_added_by_external_stops_pp}]),
                 hide_index=True,use_container_width=True)

if page == "GIS map":
    st.subheader(tr('interactive_network_and_geographic_coverage'))
    st.write(tr('click_an_iris_to_open_its_indicators'))
    clicked = draw_map("network", ["IRIS boundaries","Tram routes","Metro and funicular routes"])
    selected = map_selection("network_map", None, clicked, names)
    if selected in names:
        map_codes = [selected]
        iris_details(selected)

if page == "IRIS explorer":
    st.subheader(tr('iris_explorer'))
    all_communes = tr('all_municipalities')
    commune = st.selectbox(tr('municipality'), [all_communes]+sorted(table.commune.unique()))
    options = table if commune == all_communes else table[table.commune == commune]
    choices = {names[code]: code for code in options.iris_code}
    chosen = choices[st.selectbox(tr('find_an_iris'), list(choices))]
    clicked = draw_map("explorer", ["IRIS boundaries","500 m uncovered"],
                       focus=(chosen,) if commune != all_communes else (), highlight=(chosen,))
    active = map_selection("explorer_map", chosen, clicked, names)
    map_codes = [active]
    iris_details(active)
    st.subheader(tr('lowest_geographic_coverage'))
    st.dataframe(options.nsmallest(12,"coverage_500m_pct")[["iris_name","commune","stops","coverage_500m_pct"]],
                 hide_index=True,use_container_width=True)

if page == "Compare IRIS":
    st.subheader(tr('compare_iris_areas'))
    choices = {label: code for code, label in names.items()}
    selections = st.multiselect(tr('iris_areas'), list(choices), default=list(choices)[:2], max_selections=8)
    picked = [choices[label] for label in selections]
    map_codes = picked
    if picked:
        comparison = table[table.iris_code.isin(picked)].copy()
        comparison["IRIS"] = comparison.iris_code.map(names)
        for title, metrics, unit in [
            (tr('geographic_coverage'), ["coverage_300m_pct","coverage_500m_pct"], tr('area_covered')),
            (tr('stop_density'), ["stops_per_km2"], tr('stops_per_km2')),
            (tr('pmr_statuses'), ["pmr_positive","pmr_negative","pmr_unknown"], tr('assigned_stops')),
        ]:
            labels={"coverage_300m_pct":"300 m","coverage_500m_pct":"500 m","stops_per_km2":tr('stops_km2'),
                    "pmr_positive":tr('positive'),"pmr_negative":tr('negative'),"pmr_unknown":tr('unknown')}
            chart_data=comparison.rename(columns=labels)
            st.plotly_chart(px.bar(chart_data, x="IRIS", y=[labels[m] for m in metrics], barmode="group",
                                   title=title, labels={"value":unit,"variable":tr('indicator')},
                                   color_discrete_sequence=["#288677","#597fb0","#8392a5"]),
                            use_container_width=True)
        draw_map("compare", ["IRIS boundaries"], focus=tuple(picked), highlight=tuple(picked))
        st.dataframe(comparison.drop(columns="IRIS"), use_container_width=True, hide_index=True)
    else:
        st.info(tr('select_one_or_more_iris_areas_to'))

if page == "Exports":
    st.subheader(tr('download_validated_data'))
    for title, folder, filenames in [
        (tr('indicators_and_spatial_analysis'), RESULTS, ["iris_indicators.csv","iris_indicators.geojson",
         "covered_300m.geojson","covered_500m.geojson","uncovered_300m.geojson","uncovered_500m.geojson",
         "unmatched_by_commune.csv","unmatched_stops.geojson","METHODOLOGY.md","validation.json"]),
        (tr('source_layers_and_quality_reports'), SOURCE, ["stops.geojson","stations.geojson","iris.geojson",
         "iris_ge.geojson","bus.geojson","tram.geojson","metro_funicular.geojson",
         "pedestrian_planning.geojson","DATA_QUALITY.md","data_quality.json"]),
    ]:
        filename = st.selectbox(title, filenames, index=None, placeholder=tr('choose_a_validated_file'), key=f"export_{folder.name}")
        if filename:
            extension = Path(filename).suffix
            mime = {".csv": "text/csv", ".geojson": "application/geo+json",
                    ".md": "text/markdown", ".json": "application/json"}[extension]
            st.download_button(filename, (folder / filename).read_bytes(), file_name=filename,
                               mime=mime, key=str(folder / filename))

if (RESULTS / "iris_indicators.csv").is_file():
    show_assistant(indicator_store(), map_codes, expert=True)
