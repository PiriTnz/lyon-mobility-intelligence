"""Streamlit explorer for recorded memberships and bounded coverage scenarios."""
import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytical_tools import Executor
from data_catalog import geometry_table, tabular
from mathematical_models import formulation
from translations import tr
from transport_graph import view

GRAPH_LIMIT = 60
TABLE_EQUATIONS = {
    "count": r"N=\sum_i 1", "count_distinct": r"N=|\{x_i\}|",
    "missing": r"N_{\mathrm{missing}}=\sum_i\mathbf{1}[x_i\ \mathrm{missing}]",
    "sum": r"S=\sum_i x_i", "mean": r"\bar{x}=\frac{1}{n}\sum_i x_i",
    "min": r"\min_i x_i", "max": r"\max_i x_i", "median": r"Q_{0.5}(x)",
    "std": r"s=\sqrt{\frac{\sum_i(x_i-\bar{x})^2}{n-1}}",
    "ratio": r"\frac{\sum_i x_i}{\sum_i y_i}",
    "percent": r"100\frac{\sum_i x_i}{\sum_i y_i}",
    "density": r"\frac{\sum_i N_i}{\sum_i A_i}",
    "weighted_mean": r"\frac{\sum_i w_i x_i}{\sum_i w_i}",
}
ARITHMETIC_EQUATIONS = {
    "sum": "a+b", "difference": "a-b", "ratio": r"\frac{a}{b}",
    "percent": r"100\frac{a}{b}", "percent_change": r"100\frac{a-b}{b}",
}


def show_trace(evidence):
    for entry in evidence:
        st.markdown(f"**{tr('analysis_tool')}** · `{entry['tool']}`")
        st.text(", ".join(entry["files"]))
        arguments = entry["arguments"]
        definition = arguments.get("formulation")
        if definition:
            if definition["model"] == "max_coverage":
                st.caption(tr("analysis_exploratory"))
            for equation in definition["equations"]:
                st.latex(equation)
            st.json({key: val for key, val in definition.items() if key != "equations"}, expanded=False)
        elif entry["tool"] == "analyze_spatial":
            op = arguments["operation"]
            if op in {"coverage", "scenario"}:
                st.latex(formulation("coverage")["equations"][0])
            elif op in {"distance", "nearest", "buffer_area"}:
                st.latex(r"d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}" if op != "buffer_area" else r"A=\pi r^2")
        elif entry["tool"] == "analyze_table":
            for operation in dict.fromkeys(measure["op"] for measure in arguments["measures"]):
                st.latex(TABLE_EQUATIONS[operation])
        elif entry["tool"] == "calculate":
            st.latex(ARITHMETIC_EQUATIONS[arguments["operation"]])
        elif entry["tool"] == "analyze_graph":
            if arguments["operation"] in {"degree", "compare"}:
                st.latex(r"d(v)=|N(v)|,\qquad c_D(v)=\frac{d(v)}{|V|-1}")
            elif arguments["operation"] in {"overview", "components"}:
                st.latex(r"G=(V,E),\qquad V=\bigcup_i C_i")
        st.caption(entry["limitation"])
        st.json({"arguments": {key: val for key, val in arguments.items() if key != "formulation"},
                 "results": entry["rows"]}, expanded=False)


def draw_graph(graph, root):
    nodes = [root, *sorted(graph.neighbors(root))[:GRAPH_LIMIT-1]]
    subgraph = graph.subgraph(nodes)
    positions = nx.circular_layout(subgraph)
    positions[root] = (0, 0)
    xs, ys = [], []
    for left, right in subgraph.edges:
        xs.extend((positions[left][0], positions[right][0], None))
        ys.extend((positions[left][1], positions[right][1], None))
    fig = go.Figure([
        go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#9eabb7", width=1), hoverinfo="skip"),
        go.Scatter(x=[positions[node][0] for node in nodes], y=[positions[node][1] for node in nodes],
                   mode="markers", text=nodes, hovertemplate="%{text}<extra></extra>",
                   marker=dict(color=["#df8665" if node == root else "#087d74" for node in nodes], size=10)),
    ])
    fig.update_layout(showlegend=False, height=400, xaxis_visible=False, yaxis_visible=False,
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)


def map_candidates(area, ids, chosen):
    lookup = {str(feature["properties"]["id"]): feature["geometry"]["coordinates"]
              for feature in geometry_table("stops")}
    fig = go.Figure()
    for selected, title in ((True, tr("analysis_selected_sites")), (False, tr("analysis_candidate_sites"))):
        points = [(key, lookup[key]) for key in ids if (key in chosen) == selected]
        if points:
            fig.add_scattermapbox(lon=[xy[0] for _, xy in points], lat=[xy[1] for _, xy in points],
                                 text=[key for key, _ in points], mode="markers", name=title,
                                 marker=dict(size=13, color="#087d74" if selected else "#9eabb7"))
    coordinates = [lookup[key] for key in ids]
    boundary = next(feature for feature in geometry_table("iris") if str(feature["properties"]["codeiris"]) == area)
    fig.update_layout(mapbox=dict(style="white-bg", layers=[dict(
        source={"type": "FeatureCollection", "features": [boundary]}, type="fill", color="#b9dbdb", opacity=.4,
        below="traces")], center=dict(lon=sum(xy[0] for xy in coordinates)/len(ids),
                                                               lat=sum(xy[1] for xy in coordinates)/len(ids)), zoom=13),
                      height=380, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, use_container_width=True)


def graph_explorer(store):
    st.subheader(tr("analysis_explorer"))
    graph_tab, models_tab = st.tabs([tr("analysis_graph"), tr("analysis_models")])
    with graph_tab:
        st.caption(tr("analysis_graph_limit"))
        graph = view()
        overview = Executor(store).run("analyze_graph", {"operation": "overview"})
        for column, metric, key in zip(st.columns(3), overview["rows"][0]["metrics"],
                                       ("analysis_nodes", "analysis_edges", "analysis_components")):
            column.metric(tr(key), metric["value"])
        routes = sorted(node for node in graph if node.startswith("route:") and graph.degree[node])
        route = st.selectbox(tr("analysis_route"), routes, key="graph_route")
        draw_graph(graph, route)
        st.caption(tr("analysis_graph_degree").format(degree=graph.degree[route], limit=GRAPH_LIMIT-1))
    with models_tab:
        st.caption(tr("analysis_exploratory"))
        definition = formulation("max_coverage")
        for equation in definition["equations"]:
            st.latex(equation)
        areas = {store.label(code): code for code in store.frame.index}
        code = areas[st.selectbox(tr("reference_areas"), list(areas), key="model_area")]
        stops = tabular("stops")
        ids = stops.loc[stops.iris_code.eq(code).fillna(False), "id"].tolist()
        if not ids:
            st.info(tr("analysis_no_candidates"))
            return
        eligible = st.multiselect(tr("analysis_candidate_sites"), ids, max_selections=12)
        budget = st.number_input(tr("analysis_budget"), min_value=1, max_value=max(1, len(eligible)), step=1)
        radius = st.number_input(tr("analysis_radius"), min_value=50, max_value=1000, value=300, step=50)
        if st.button(tr("analysis_optimize"), disabled=not eligible):
            execution = Executor(store)
            try:
                execution.run("optimize_coverage", {"area": code, "candidate_stop_ids": eligible,
                                                     "radius_m": float(radius), "budget": budget})
            except (ValueError, TimeoutError):
                st.warning(tr("analysis_solver_unavailable"))
                return
            from dataclasses import asdict
            trace = asdict(execution.evidence[-1])
            traces = [trace]
            chosen = trace["arguments"]["formulation"]["selected_sites"]
            cells = trace["rows"][0]["metrics"]
            series = {f"{tr('analysis_budget')} · {budget}": [cells[2]["value"], cells[3]["value"]]}
            if budget > 1:
                try:
                    comparison = execution.run("optimize_coverage", {"area": code, "candidate_stop_ids": eligible,
                                                                       "radius_m": float(radius), "budget": 1})
                except (ValueError, TimeoutError):
                    st.caption(tr("analysis_solver_unavailable"))
                else:
                    series[f"{tr('analysis_budget')} · 1"] = [
                        cell["value"] for cell in comparison["rows"][0]["metrics"][2:4]]
                    traces.append(asdict(execution.evidence[-1]))
            st.bar_chart(pd.DataFrame(series, index=[tr("analysis_grid_coverage"), tr("analysis_polygon_coverage")]))
            map_candidates(code, eligible, chosen)
            with st.expander(tr("view_evidence_and_sources")):
                show_trace(traces)
