"""Bounded, shared cache for display geometry. Validated inputs are read-only."""
import json

import streamlit as st
from shapely.geometry import mapping, shape
from translations import language, remember, tr

IRIS_FIELDS = ("iris_code", "iris_name", "commune", "coverage_300m_pct", "coverage_500m_pct")
STOP_FIELDS = ("nom", "commune", "pmr_status_normalized", "desserte")


def compare_iris_picker(key, areas):
    """Keep the picker, comparison and map driven by one selection."""
    options = list(areas)
    widget_key = f"{key}_{language()}"

    def set_selection(values):
        st.session_state[widget_key] = values

    select_all, clear_all = st.columns(2)
    select_all.button(tr("select_all"), key=f"{key}_all", on_click=set_selection, args=(options,))
    clear_all.button(tr("clear_all"), key=f"{key}_clear", on_click=set_selection, args=([],))
    return remember(st.multiselect, tr("iris_areas"), key, options[:2], options=options)


def map_selection(key, chosen, event, valid_codes):
    """Apply new clicks or picker changes, ignoring the component's last replayed click."""
    state_key = f"{key}_selection"
    previous_choice, previous_event, active = st.session_state.get(state_key, (None, None, chosen))
    event_id = event.get("id") if isinstance(event, dict) else None
    clicked = event.get("code") if isinstance(event, dict) else None
    if chosen != previous_choice:
        active = chosen
    elif event_id is not None and event_id != previous_event and isinstance(clicked, str) and clicked in valid_codes:
        active = clicked
    if active not in valid_codes:
        active = chosen
    st.session_state[state_key] = (chosen, event_id, active)
    return active


def rounded_coordinates(value):
    if isinstance(value, (tuple, list)):
        return tuple(rounded_coordinates(item) for item in value)
    return round(value, 6)


@st.cache_resource(max_entries=11)
def map_layer(path, modified, role):
    """Callers treat the returned features and precomputed bounds as read-only."""
    fields = IRIS_FIELDS if role == "iris" else STOP_FIELDS if role in {"stops", "unmatched", "stations"} else ()
    features = json.loads(path.read_text())["features"]
    bounds = {}
    for feature in features:
        properties = feature["properties"]
        feature["properties"] = {name: properties[name] for name in fields if name in properties}
        geometry = feature["geometry"]
        if role == "iris":
            bounds[properties["iris_code"]] = shape(geometry).bounds
        elif geometry["type"] != "Point":
            geometry = mapping(shape(geometry).simplify(.00012, preserve_topology=True))
        feature["geometry"] = {"type": geometry["type"], "coordinates": rounded_coordinates(geometry["coordinates"])}
    return features, bounds


def map_extent(boxes):
    boxes = list(boxes)
    return [min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes)]
