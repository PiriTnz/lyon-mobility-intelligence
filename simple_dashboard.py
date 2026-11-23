"""French default dashboard for decision support and evidence exploration."""
import os
from pathlib import Path
from streamlit.errors import StreamlitAPIException

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit.components.v1 import declare_component

from assistant import FactStore, MODEL, answer, cloud_plan, ollama_plan
from decision import Weights, diagnose, rank_uncertainty
from map_data import map_extent, map_layer

ROOT = Path(__file__).parent
RESULTS = ROOT / "phase2"
BANDS = {"coverage_contribution": "Couverture", "density_contribution": "Densité",
         "pmr_contribution": "PMR"}


@st.cache_resource(max_entries=2)
def facts(weights_json, version):
    return FactStore(Weights.model_validate_json(weights_json))


def priority_map(rows, selected):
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
    return map_ui(layers=[dict(id="iris", label="Zones IRIS", color="#b57b53",
                              opacity=.9, width=1, features=features)],
                  bounds=bounds, metric="priority_score", highlight=selected, language="fr",
                  key="fr_priority_map_" + "_".join(selected), default=None)


def details(store, code):
    row = store.frame.loc[code]
    st.subheader(store.label(code))
    cols = st.columns(4)
    cols[0].metric("Indice de priorité", f"{row.priority_score:.1f} / 100")
    cols[1].metric("Couverture à 300 m", f"{row.coverage_300m_pct:.1f} %")
    cols[2].metric("Couverture à 500 m", f"{row.coverage_500m_pct:.1f} %")
    cols[3].metric("Densité", f"{row.stops_per_km2:.1f} arrêts/km²")
    st.write(f"**{int(row.stops)}** arrêts affectés · **{int(row.pmr_positive)}** PMR positifs · "
             f"**{int(row.pmr_negative)}** négatifs · **{int(row.pmr_unknown)}** inconnus")
    if row.stops == 0:
        st.warning("Aucun arrêt affecté à cet IRIS. Le PMR est sans objet ici. Des arrêts voisins peuvent contribuer à la couverture.")
    elif row.pmr_unknown:
        st.warning(f"{100-row.pmr_completeness_pct:.1f} % des statuts PMR sont inconnus. "
                   f"Fourchette liée au PMR : {row.priority_low:.1f} à {row.priority_high:.1f} points.")
    st.caption("La complétude renseigne la disponibilité du statut PMR. La fourchette ne couvre pas les autres incertitudes.")
    ranks = rank_uncertainty(store.frame, code, store.weights)
    st.write(f"**Rang actif : {ranks['active']}** · selon les statuts PMR inconnus : "
             f"**{ranks['best']} à {ranks['worst']}** · sans poids PMR : **{ranks['without_pmr']}**")
    st.caption("La plage de rangs fait varier les statuts inconnus dans tous les IRIS. "
               "Elle décrit des scénarios extrêmes, sans probabilité associée.")
    contribution = pd.DataFrame({"Facteur": list(BANDS.values()), "Points": row[list(BANDS)].to_numpy(dtype=float)})
    st.plotly_chart(px.bar(contribution, x="Points", y="Facteur", orientation="h", title="Comment se forme l’indice ?",
                           color_discrete_sequence=["#087d74"]), use_container_width=True)


def assistant_planner(cloud):
    if cloud:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            try:
                api_key = st.secrets.get("OPENAI_API_KEY", "").strip()
            except (FileNotFoundError, StreamlitAPIException):
                pass
        if api_key:
            model = os.getenv("TCL_OPENAI_MODEL", "gpt-4o-mini")

            def plan(_question, options, facts, correction):
                return cloud_plan(options, facts, correction, api_key, model)

            if st.checkbox("Utiliser le modèle cloud"):
                return plan, "OpenAI"
    elif os.getenv("TCL_ENABLE_OLLAMA") == "1" and st.checkbox(f"Utiliser Ollama · {MODEL}"):
        return ollama_plan, "Ollama"
    return None, "déterministe"


def simple_view():
    st.caption("Aide à l’exploration du réseau TCL dans les quartiers de la Métropole de Lyon")
    cloud = os.getenv("TCL_MODE") == "cloud"
    assistant_page = "Assistant" if cloud else "Assistant local"
    page = st.sidebar.radio("Explorer", ["Vue d’ensemble", "Comparer les quartiers", assistant_page, "Méthode et données"])
    with st.sidebar.expander("Poids de l’indice"):
        c = st.slider("Couverture", 1, 100, 60)
        d = st.slider("Densité d’arrêts", 0, 100, 20)
        p = st.slider("Statuts PMR", 0, 100, 20)
        n = st.slider("Part du rayon de 300 m dans la couverture", 0, 100, 50)
        st.caption("Les poids sont ramenés à 100 % avant calcul.")
    weights = Weights(coverage=c, density=d, pmr=p, near_share=n / 100)
    path = RESULTS / "iris_indicators.csv"
    store = facts(weights.model_dump_json(), path.stat().st_mtime_ns)
    rows = store.frame.reset_index()
    labels = {store.label(code): code for code in rows.iris_code}
    st.info("Un indice élevé signale un secteur à examiner. Les rayons représentent une distance à vol d’oiseau.")

    if page == "Vue d’ensemble":
        cols = st.columns(4)
        cols[0].metric("Zones IRIS", len(rows))
        cols[1].metric("Arrêts affectés aux IRIS", int(rows.stops.sum()))
        for card, radius in zip(cols[2:], (300, 500)):
            share = 100 * rows[f"covered_{radius}m_km2"].sum() / rows.area_km2.sum()
            card.metric(f"Surface couverte à {radius} m", f"{share:.1f} %")
        st.subheader("Carte des priorités d’examen")
        selected = labels[st.selectbox("Sélectionner un IRIS", list(labels))]
        clicked = priority_map(rows, [selected])
        details(store, clicked if clicked in store.frame.index else selected)

    if page == "Comparer les quartiers":
        selected = st.multiselect("Choisir jusqu’à huit IRIS", list(labels), list(labels)[:2], max_selections=8)
        if selected:
            subset = rows.set_index("iris_code").loc[[labels[label] for label in selected]].copy()
            subset["Quartier"] = selected
            renamed = subset.rename(columns={"coverage_300m_pct": "300 m", "coverage_500m_pct": "500 m",
                                              "pmr_positive": "Positif", "pmr_negative": "Négatif", "pmr_unknown": "Inconnu"})
            st.plotly_chart(px.bar(renamed, x="Quartier", y=["300 m", "500 m"], barmode="group",
                                   labels={"value": "Surface couverte (%)"}, title="Couverture géographique"),
                            use_container_width=True)
            st.plotly_chart(px.bar(renamed, x="Quartier", y=["Positif", "Négatif", "Inconnu"],
                                   labels={"value": "Nombre d’arrêts"}, title="Statuts PMR"), use_container_width=True)
            priority_map(rows, [labels[label] for label in selected])
            display = subset[["Quartier", "stops", "stops_per_km2", "priority_score",
                              "priority_low", "priority_high", "pmr_completeness_pct"]]
            st.dataframe(display.set_axis(["Quartier", "Arrêts", "Arrêts/km²", "Score",
                                           "Borne basse", "Borne haute", "PMR renseigné (%)"], axis=1),
                         hide_index=True, use_container_width=True)

    if page == assistant_page:
        st.subheader("Interroger les données")
        selected = st.multiselect("IRIS de référence (facultatif)", list(labels), max_selections=8)
        planner, planner_name = assistant_planner(cloud)
        question = st.text_input("Question", max_chars=600,
                                 placeholder="Exemple : Quelle est la couverture globale à 500 m ?")
        if st.button("Interroger", disabled=not question.strip()):
            with st.spinner("Vérification des données…"):
                result = answer(question, store, [labels[label] for label in selected],
                                planner=planner, planner_name=planner_name)
                st.markdown(result.explanation)
                st.caption(f"Mode : {result.backend}")
                if result.fallback_reason:
                    st.warning(f"Repli déterministe. {result.fallback_reason}")
                if result.facts:
                    with st.expander("Voir les preuves et les sources", expanded=True):
                        evidence = [{"Réf.": i, "Fait": f.label, "IRIS": f.area, "Valeur": str(f.value) if f.value is not None else "",
                                     "Unité": f.unit, "Source": f.source, "Donnée manquante": f.missing}
                                    for i, f in enumerate(result.facts, 1)]
                        st.dataframe(evidence, use_container_width=True, hide_index=True)
                        st.code(f"SHA-256 des indicateurs : {store.fingerprint}", language=None)
        st.caption("Questions prises en charge : couverture, densité, comparaison d’IRIS, PMR et indice exploratoire.")

    if page == "Méthode et données":
        st.markdown((ROOT / "DECISION_METHOD.md").read_text())
        diagnostics = diagnose(rows)
        sensitivity = pd.DataFrame(diagnostics["scenarios"]).T.drop(columns=["weights", "largest_changes"])
        st.subheader("Sensibilité par rapport aux poids de référence")
        with st.expander("Corrélations entre indicateurs"):
            st.dataframe(pd.DataFrame(diagnostics["correlations"]).round(3), use_container_width=True)
        st.dataframe(sensitivity, use_container_width=True)
        st.subheader("Plus grands déplacements sans poids PMR")
        changes = pd.DataFrame(diagnostics["scenarios"]["without_pmr"]["largest_changes"])
        st.dataframe(changes.rename(columns={
            "iris_code": "Code IRIS", "iris_name": "Quartier", "priority_rank": "Rang de référence",
            "scenario_rank": "Rang sans PMR", "shift": "Variation du rang",
            "pmr_unknown": "PMR inconnus", "stops": "Arrêts", "pmr_contribution": "Points PMR",
        }), hide_index=True, use_container_width=True)
        st.download_button("Télécharger les indices avec les poids actifs", rows.to_csv(index=False),
                           "indices_iris.csv", "text/csv")
