"""French default dashboard for decision support and evidence exploration."""
import json
import os
import re
from collections import deque
from pathlib import Path
from uuid import uuid4

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit.components.v1 import declare_component

from assistant import FactStore, GeminiBudget, display_fact, follow_up, identify
from chat_diagnostics import event, request_context, stage
from decision import Weights, diagnose, rank_uncertainty
from gemini_agent import gemini_settings, prior_context
from graph_explorer import graph_explorer, show_trace
from consensus import redact_question, run_analysis
from map_data import map_extent, map_layer, map_selection
from translations import choose, language, map_strings, remember, tr

ROOT = Path(__file__).parent
RESULTS = ROOT / "phase2"


@st.cache_resource(max_entries=2)
def facts(weights_json, version):
    return FactStore(Weights.model_validate_json(weights_json))


def priority_map(rows, selected, *, key):
    path = RESULTS / "iris_indicators.geojson"
    features, extents = map_layer(path, path.stat().st_mtime_ns, "iris")
    bounds = map_extent(extents.values())
    scores = rows.set_index("iris_code")["priority_score"]
    features = [
        {**feature, "properties": {**feature["properties"],
                                   "priority_score": float(scores.loc[feature["properties"]["iris_code"]])}}
        for feature in features
    ]
    map_ui = declare_component("lyon_gis", path=str(ROOT/"map_component"))
    return map_ui(layers=[dict(id="iris", label=tr('iris_areas'), color="#b57b53",
                              opacity=.9, width=1, features=features)],
                  bounds=bounds, metric="priority_score", highlight=selected, language=language(), strings=map_strings(),
                  key=key, default=None)


def details(store, code):
    row = store.frame.loc[code]
    st.subheader(store.label(code))
    cols = st.columns(4)
    cols[0].metric(tr('priority_score'), f"{row.priority_score:.1f} / 100")
    cols[1].metric(tr('300_m_coverage'), f"{row.coverage_300m_pct:.1f} %")
    cols[2].metric(tr('500_m_coverage'), f"{row.coverage_500m_pct:.1f} %")
    cols[3].metric(tr('stop_density_2'), f"{row.stops_per_km2:.1f} {tr('stops_km2_2')}")
    st.write(tr('stops_assigned_stops_yes_accessible_no_inaccessible').format(stops=int(row.stops), yes=int(row.pmr_positive), no=int(row.pmr_negative), unknown=int(row.pmr_unknown)))
    if row.stops == 0:
        st.warning(tr('no_stops_are_assigned_to_this_iris'))
    elif row.pmr_unknown:
        st.warning(tr('missing_1f_of_accessibility_statuses_are_unknown').format(missing=100-row.pmr_completeness_pct, low=row.priority_low, high=row.priority_high))
    st.caption(tr('completeness_shows_how_many_stops_have_a'))
    ranks = rank_uncertainty(store.frame, code, store.weights)
    st.write(tr('current_rank_active_range_with_unknown_statuses').format(**ranks))
    st.caption(tr('the_rank_range_shows_extreme_scenarios_for'))
    contribution = pd.DataFrame({tr('factor'): [tr('coverage'), tr('stop_density_2'), tr('accessibility_2')], tr('points'): row[["coverage_contribution", "density_contribution", "pmr_contribution"]].to_numpy(dtype=float)})
    st.plotly_chart(px.bar(contribution, x=tr('points'), y=tr('factor'), orientation="h", title=tr('what_contributes_to_the_score'),
                           color_discrete_sequence=["#087d74"]), use_container_width=True)


@st.cache_resource
def gemini_budget():
    return GeminiBudget()


def assistant_provider(cloud, api_key, model):
    if not api_key:
        if cloud:
            st.caption(tr('deterministic_mode_gemini_is_not_configured_on'))
        return None
    if not remember(st.checkbox, tr('use_gemini'), "use_gemini", True):
        st.caption(tr("gemini_off"))
        return None
    st.caption(tr("gemini_ready"))
    return {"key": api_key, "model": model,
            "session_requests": st.session_state.setdefault("gemini_requests", deque()),
            "budget": gemini_budget()}


def show_answer(result, fingerprint):
    st.markdown(result.explanation)
    st.caption(tr('mode_backend').format(backend=result.backend))
    if result.fallback_reason:
        st.warning(f"{tr('deterministic_fallback')} {result.fallback_reason}")
    if result.verification:
        st.caption(tr("verification_" + result.verification["status"]))
    if result.facts or result.analysis_evidence or result.verification:
        with st.expander(tr('view_evidence_and_sources')):
            evidence = [{tr('ref'): i, tr('fact'): fact.label, "IRIS": fact.area,
                         tr('value'): str(fact.value) if fact.value is not None else "",
                         tr('unit'): fact.unit, tr('source'): fact.source, tr('missing_data'): fact.missing}
                        for i, fact in enumerate((display_fact(item, language()) for item in result.facts), 1)]
            if evidence:
                st.dataframe(evidence, use_container_width=True, hide_index=True)
            show_trace(result.analysis_evidence)
            if result.verification:
                proof = result.verification
                statuses = [f"1 · {proof.get('primary_status', '')}", f"2 · {proof['independent']['status']}"]
                if proof.get("third"):
                    statuses.append(f"3 · {proof['third']['status']}")
                st.caption(tr("verification_solver") + " · " + " | ".join(statuses))
                st.json(proof, expanded=False)
            if result.agent_usage:
                st.json(result.agent_usage, expanded=False)
            st.code(f"{tr('evidence_fingerprint')} · {fingerprint}", language=None)


def capture_question():
    question = st.session_state.get("gis_chat_question")
    if question and question.strip():
        request_id = uuid4().hex
        with request_context(request_id), stage("widget_submit"):
            st.session_state.setdefault("gis_pending_questions", deque()).append((request_id, question))


def resolve_turn(question, store, areas, history, locale, cloud, provider):
    with stage("session_context"):
        previous = history[-1][2] if history and history[-1][4] == areas else None
        codes = previous.codes if previous and not areas else areas
        references = prior_context(history)
        if not any(char.isdigit() for char in question) and re.search(
            r"\b(?:first two|deux premiers|deux premières)\b", question, re.IGNORECASE
        ) and len(references) >= 2:
            codes = references[:2]
        question_for_data = follow_up(question, previous)
        report_scope = (history[-1][5].get("validated_parameters") or {}).get("scope") if history and len(history[-1]) == 6 else None
    options = {"cloud": cloud, "local_reviews": os.getenv("TCL_ENABLE_OLLAMA_REVIEW", "1") == "1",
               "agentic": os.getenv("TCL_ENABLE_AGENTIC_ANALYSIS", "0") == "1",
               "fallback_question": question_for_data, "fallback_selected": codes}
    with stage("assistant"):
        try:
            with stage("consensus"):
                result, report = run_analysis(question, store, areas, report_scope or references, locale,
                                              provider=provider, **options)
        except Exception as exc:
            if provider is None:
                raise
            event("assistant", "fallback", category=type(exc).__name__, fallback=True)
            result, report = run_analysis(question, store, areas, report_scope or references, locale, **options)
    intent, _ = identify(question_for_data, codes, store, locale)
    return question, result, intent or previous, store.fingerprint, areas.copy(), report


def assistant_panel(store, map_codes, *, expert=False):
    """Render the shared chat after the current map selection is known."""
    st.header(tr('ai_assistant'))
    st.caption(tr('ask_about_transit_stops_their_proximity_or'))
    st.caption(tr("assistant_examples"))
    labels = {store.label(code): code for code in store.frame.index}
    context = [store.label(code) for code in map_codes if code in store.frame.index]
    # Preserve manual choices until the actual map selection changes.
    if st.session_state.get("gis_map_context") != context:
        st.session_state["gis_map_context"] = context
        st.session_state["gis_chat_areas"] = context.copy()
        st.session_state[f"gis_chat_areas_{language()}"] = context.copy()
    selected = remember(st.multiselect, tr('reference_areas'), "gis_chat_areas", context,
                        options=list(labels), max_selections=8, placeholder=tr('select_areas_to_compare'))
    areas = [labels[label] for label in selected]
    cloud = os.getenv("TCL_MODE") == "cloud" or bool(os.getenv("RENDER"))
    api_key, model = gemini_settings()
    provider = assistant_provider(cloud, api_key, model)
    history_key = "gis_conversation" if language() == "fr" else "gis_conversation_en"
    history = st.session_state.setdefault(history_key, deque(maxlen=6))
    if history and st.button(tr('new_conversation')):
        history.clear()
    messages = st.container(height=300) if history else st.container()
    # A column places the input inline on older Streamlit releases.
    input_column, = st.columns(1)
    input_column.chat_input(tr('e_g_what_share_of_this_area'), max_chars=600,
                            key="gis_chat_question", on_submit=capture_question)
    pending = st.session_state.setdefault("gis_pending_questions", deque())
    request_id = None
    locale = language()
    while pending:
        request_id, question = pending[0]
        with request_context(request_id), messages, st.spinner(tr('checking_the_data')):
            try:
                turn = resolve_turn(redact_question(question, api_key), store, areas, history, locale, cloud, provider)
            except Exception as exc:
                event("assistant", "failed", category=type(exc).__name__)
                pending.popleft()
                st.error(tr("chat_analysis_failed"))
            else:
                with stage("session_commit"):
                    history.append(turn)
                    pending.popleft()
    with request_context(request_id), stage("chat_render"), messages:
        for turn in history:
            prompt, result, _, fingerprint, _ = turn[:5]
            with st.chat_message("user"):
                st.text(prompt)
            with st.chat_message("assistant"):
                show_answer(result, fingerprint)
                if expert and len(turn) == 6:
                    with st.expander(tr("analysis_method")):
                        st.markdown(turn[5]["expert_explanation"])
                        st.json({key: turn[5].get(key) for key in (
                            "validated_parameters", "disagreements", "model_participation", "hybrid_review",
                            "independent_verification", "data_sources"
                        )}, expanded=False)
    if history and len(history[-1]) == 6:
        with request_context(request_id), stage("download_render"):
            st.download_button(tr("download_analysis"), json.dumps(history[-1][5], ensure_ascii=False, indent=2),
                               file_name="lyon-gis-analysis.json", mime="application/json", key="analysis_report",
                               on_click="ignore")


def indicator_store(weights=None):
    path = RESULTS / "iris_indicators.csv"
    return facts((weights or Weights()).model_dump_json(), path.stat().st_mtime_ns)


def simple_view():
    st.caption(tr('explore_the_tcl_transit_network_across_greater'))
    pages = {"overview": "overview", "compare": "compare_areas", "method": "method_and_data", "models": "analysis_explorer"}
    page = choose(st.sidebar.radio, tr('explore'), pages, "simple_page")
    map_codes = None
    with st.sidebar.expander(tr('score_weights')):
        c = remember(st.slider, tr('coverage'), "simple_weight_coverage", 60, min_value=1, max_value=100)
        d = remember(st.slider, tr('stop_density'), "simple_weight_density", 20, min_value=0, max_value=100)
        p = remember(st.slider, tr('accessibility_status'), "simple_weight_pmr", 20, min_value=0, max_value=100)
        n = remember(st.slider, tr('share_of_300_m_coverage'), "simple_weight_near", 50, min_value=0, max_value=100)
        st.caption(tr('the_weights_are_normalized_to_100_before'))
    weights = Weights(coverage=c, density=d, pmr=p, near_share=n / 100)
    store = indicator_store(weights)
    rows = store.frame.reset_index()
    labels = {store.label(code): code for code in rows.iris_code}
    st.info(tr('a_high_score_flags_an_area_for'))

    if page == "overview":
        cols = st.columns(4)
        cols[0].metric(tr('iris_areas'), len(rows))
        cols[1].metric(tr('stops_assigned_to_iris_areas'), int(rows.stops.sum()))
        for card, radius in zip(cols[2:], (300, 500)):
            share = 100 * rows[f"covered_{radius}m_km2"].sum() / rows.area_km2.sum()
            card.metric(tr('radius_m_coverage').format(radius=radius), f"{share:.1f} %")
        st.subheader(tr('priority_map'))
        selected = labels[remember(st.selectbox, tr('select_an_iris_area'), "simple_iris", next(iter(labels)),
                                   options=list(labels))]
        clicked = priority_map(rows, [selected], key="priority_overview_map")
        active = map_selection("priority_overview_map", selected, clicked, store.frame.index)
        map_codes = [active]
        details(store, active)

    if page == "compare":
        selected = remember(st.multiselect, tr('choose_up_to_eight_iris_areas'), "simple_compare",
                            list(labels)[:2], options=list(labels), max_selections=8)
        map_codes = [labels[label] for label in selected]
        if selected:
            subset = rows.set_index("iris_code").loc[[labels[label] for label in selected]].copy()
            subset[tr('area')] = selected
            renamed = subset.rename(columns={"coverage_300m_pct": "300 m", "coverage_500m_pct": "500 m",
                                              "pmr_positive": tr('accessible_2'), "pmr_negative": tr('inaccessible_2'), "pmr_unknown": tr('unknown')})
            st.plotly_chart(px.bar(renamed, x=tr('area'), y=["300 m", "500 m"], barmode="group",
                                   labels={"value": tr('area_covered')}, title=tr('geographic_coverage')),
                            use_container_width=True)
            st.plotly_chart(px.bar(renamed, x=tr('area'), y=[tr('accessible_2'), tr('inaccessible_2'), tr('unknown')],
                                   labels={"value": tr('number_of_stops')}, title=tr('accessibility_status')), use_container_width=True)
            priority_map(rows, map_codes, key="priority_comparison_map")
            display = subset[[tr('area'), "stops", "stops_per_km2", "priority_score",
                              "priority_low", "priority_high", "pmr_completeness_pct"]]
            st.dataframe(display.set_axis([tr('area'), tr('stops'), tr('stops_km2_3'), "Score",
                                           tr('lower_bound'), tr('upper_bound'), tr('known_accessibility')], axis=1),
                         hide_index=True, use_container_width=True)

    if page == "method":
        st.write(tr("decision_method_summary"))
        with st.expander(tr("decision_report")):
            st.markdown((ROOT / "DECISION_METHOD.md").read_text())
        diagnostics = diagnose(rows)
        sensitivity = pd.DataFrame(diagnostics["scenarios"]).T.drop(columns=["weights", "largest_changes"])
        st.subheader(tr('sensitivity_to_changes_in_the_baseline_weights'))
        with st.expander(tr('correlations_between_indicators')):
            st.dataframe(pd.DataFrame(diagnostics["correlations"]).round(3), use_container_width=True)
        st.dataframe(sensitivity, use_container_width=True)
        st.subheader(tr('largest_rank_changes_without_accessibility_weighting'))
        changes = pd.DataFrame(diagnostics["scenarios"]["without_pmr"]["largest_changes"])
        st.dataframe(changes.rename(columns={
            "iris_code": tr('iris_code'), "iris_name": tr('area'), "priority_rank": tr('baseline_rank'),
            "scenario_rank": tr('rank_without_accessibility'), "shift": tr('rank_change'),
            "pmr_unknown": tr('unknown_accessibility'), "stops": tr('stops'), "pmr_contribution": tr('accessibility_points'),
        }), hide_index=True, use_container_width=True)
        st.download_button(tr('download_scores_with_current_weights'), rows.to_csv(index=False),
                           "indices_iris.csv", "text/csv")

    if page == "models":
        graph_explorer(store)

    return store, map_codes
