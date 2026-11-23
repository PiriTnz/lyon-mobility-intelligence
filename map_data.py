"""Bounded, shared cache for display geometry. Validated inputs are read-only."""
import json

import streamlit as st
from shapely.geometry import mapping, shape

IRIS_FIELDS = ("iris_code", "iris_name", "commune", "coverage_300m_pct", "coverage_500m_pct")
STOP_FIELDS = ("nom", "commune", "pmr_status_normalized", "desserte")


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
