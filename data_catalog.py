"""Inventory and read-only access to the versioned project datasets."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import ijson
import pandas as pd

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 25 * 1024 * 1024
MAX_ROWS = 12_000
IDS = ("iris_code", "codeiris", "insee", "id", "id_station", "stop_id", "code_ligne")


@dataclass(frozen=True)
class Dataset:
    path: str
    description: str
    limitations: str
    provenance: str
    date: str = "Project snapshot"
    modes: str = "Not applicable"


def source(name, description, limitations, date, modes="Not applicable"):
    return Dataset(f"processed/{name}.geojson", description, limitations, "DATA_SOURCES.md", date, modes)


def derived(name, description, limitations):
    return Dataset(f"phase2/{name}", description, limitations, "phase2/METHODOLOGY.md")


DATA = {
    "indicators": derived("iris_indicators.csv", "Validated statistics per primary IRIS", "Coverage is straight-line land area; PMR positive percentage uses known statuses."),
    "indicator_shapes": derived("iris_indicators.geojson", "Spatial view of validated indicators", "Same indicators as CSV; display geometries."),
    "stops": source("stops", "TCL boarding points with primary IRIS assignment", "ID identifies a stop point, not a physical station; some services and IRIS assignments are missing.", "2026-11-23", "Bus, tram, metro, funicular, unclassified"),
    "bus": source("bus", "Bus route traces", "Multiple traces per route; a trace is not a stop or a timetable.", "2026-11-23", "Bus"),
    "tram": source("tram", "Tram route traces", "Multiple traces per route.", "2026-11-23", "Tram"),
    "rail": source("metro_funicular", "Metro and funicular route traces", "Multiple traces per route.", "2026-11-23", "Metro, funicular"),
    "stations": source("stations", "Metro access/exit points", "An access point is not a physical station; group by id_station for represented stations.", "2024-06-24", "Metro"),
    "iris": source("iris", "Primary IRIS and INSEE administrative membership", "Statistical areas; Lyon arrondissement footprints are unions by verified INSEE codes.", "See official source listing"),
    "iris_alternate": source("iris_ge", "Alternate large-scale IRIS polygons", "Alternate geometry is unsuitable for substitution in validated primary indicators.", "See official source listing"),
    "pedestrian": source("pedestrian_planning", "PLU-H pedestrian planning records", "Planning features do not form a routable pedestrian network.", "2024-10-17"),
    "covered_300": derived("covered_300m.geojson", "Per-IRIS covered geometry at 300 m", "Dissolved straight-line buffers clipped to each IRIS."),
    "covered_500": derived("covered_500m.geojson", "Per-IRIS covered geometry at 500 m", "Dissolved straight-line buffers clipped to each IRIS."),
    "uncovered_300": derived("uncovered_300m.geojson", "Per-IRIS uncovered geometry at 300 m", "Multiple polygon pieces may belong to one IRIS."),
    "uncovered_500": derived("uncovered_500m.geojson", "Per-IRIS uncovered geometry at 500 m", "Multiple polygon pieces may belong to one IRIS."),
    "unmatched_stops": derived("unmatched_stops.geojson", "TCL points outside primary join", "Unassigned to the primary IRIS layer."),
    "unmatched_summary": derived("unmatched_by_commune.csv", "Unmatched-stop counts by recorded municipality", "Includes missing municipality; reported names do not establish polygon membership."),
    "validation": derived("validation.json", "Phase 2 validation report", "Nested document; not a row table."),
    "quality": Dataset("processed/data_quality.json", "Phase 1 data quality report", "Nested document; not a row table.", "processed/DATA_QUALITY.md"),
    "priority": Dataset("decision_results/priority_indicators.csv", "Priority score per IRIS at active weights (computed in memory)", "Scenario scores depend on coverage, density and PMR weights; not a service forecast.", "DECISION_METHOD.md"),
    "sensitivity": Dataset("decision_results/sensitivity.json", "Optional local score sensitivity report", "Generated audit output; metadata only.", "DECISION_METHOD.md"),
    "evaluation": Dataset("decision_results/evaluation.json", "Optional local evaluation report", "Generated test output; metadata only.", "DECISION_METHOD.md"),
}
RELATIONS = {
    "stops": {"indicators": ["iris_code", "iris_code"]},
    "stations": {"indicators": ["iris_code", "iris_code"]},
    "indicator_shapes": {"indicators": ["iris_code", "iris_code"]},
    "iris": {"indicators": ["codeiris", "iris_code"]},
    "priority": {"indicators": ["iris_code", "iris_code"]},
}


def raw(dataset):
    path = ROOT / DATA[dataset].path
    file_version(DATA[dataset].path)
    with path.open("rb") as stream:
        content = stream.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise ValueError("Dataset exceeds the input resource limit")
    return json.loads(content)


@lru_cache(maxsize=6)
def geometry_table(dataset):
    features = raw(dataset)["features"]
    if len(features) > MAX_ROWS:
        raise ValueError("Dataset exceeds the row limit")
    return tuple(features)


def geojson_properties(path):
    """Yield feature attributes without allocating unused coordinate arrays."""
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Dataset exceeds the input resource limit")
    try:
        with path.open("rb") as stream:
            for index, properties in enumerate(ijson.items(stream, "features.item.properties", use_float=True)):
                if index >= MAX_ROWS or not isinstance(properties, dict):
                    raise ValueError("Invalid GeoJSON properties or row limit exceeded")
                yield properties
    except ijson.JSONError:
        raise ValueError("Invalid GeoJSON property source") from None


@lru_cache(maxsize=12)
def tabular(dataset):
    path = DATA[dataset].path
    if path.endswith(".geojson"):
        file_version(path)
        frame = pd.DataFrame.from_records(geojson_properties(ROOT / path))
    elif path.endswith(".csv"):
        file_version(path)
        file = ROOT / path
        if file.stat().st_size > MAX_BYTES:
            raise ValueError("Dataset exceeds the input resource limit")
        frame = pd.read_csv(file, nrows=MAX_ROWS + 1)
    else:
        raise ValueError("This JSON dataset is a metadata document; use inspect_dataset")
    if len(frame) > MAX_ROWS:
        raise ValueError("Dataset exceeds the row limit")
    for column in frame.columns.intersection(IDS):
        if pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column].astype("Int64").astype("string")
        else:
            frame[column] = frame[column].astype("string")
    return frame


@lru_cache(maxsize=24)
def inspect(dataset):
    info = DATA[dataset]
    fmt = info.path.rsplit(".", 1)[1]
    path = ROOT / info.path
    result = dict(description=info.description, file=info.path, format=fmt, availability=path.exists() or dataset == "priority",
                  provenance=info.provenance, update=info.date, modes=info.modes, limitations=info.limitations,
                  relationships=RELATIONS.get(dataset, {}),
                  crs="EPSG:4326 (longitude, latitude); EPSG:2154 for calculations" if fmt == "geojson" else None)
    if dataset == "stops":
        result["mode_lookup"] = {"source_column": "desserte", "route_column": "code_ligne",
                                 "dataset_ids": ["bus", "tram", "rail"]}
    if dataset == "priority":
        from decision import read_indicators, score
        frame = score(read_indicators())
        result.update(fields={key: str(dtype) for key, dtype in frame.dtypes.items()},
                      identifiers=["iris_code", "insee"], rows=len(frame))
        return result
    if not path.exists():
        return result
    if fmt == "json":
        document = raw(dataset)
        result["fields"] = {key: type(value).__name__ for key, value in document.items()}
    else:
        frame = tabular(dataset)
        result["fields"] = {key: str(dtype) for key, dtype in frame.dtypes.items()}
        result["identifiers"] = [key for key in IDS if key in frame]
        result["rows"] = len(frame)
        if fmt == "geojson":
            result["geometry_types"] = sorted({f["geometry"]["type"] for f in geometry_table(dataset)})
    return result


@lru_cache(maxsize=48)
def _pinned_version(relative):
    import hashlib
    path = ROOT / relative
    stat = path.stat()
    if stat.st_size > MAX_BYTES:
        raise ValueError("Versioned file exceeds resource limit")
    with path.open("rb") as stream:
        return (stat.st_mtime_ns, stat.st_size), hashlib.file_digest(stream, "sha256").hexdigest()


def file_version(relative):
    if relative not in {dataset.path for dataset in DATA.values()}:
        raise ValueError("Unregistered dataset version path")
    identity, digest = _pinned_version(relative)
    stat = (ROOT / relative).stat()
    if (stat.st_mtime_ns, stat.st_size) != identity:
        raise ValueError("Dataset changed; restart to pin a new analytical snapshot")
    return digest



def stop_identity_digest(ids):
    import hashlib
    return hashlib.sha256(json.dumps(sorted(map(str, ids)), separators=(",", ":")).encode()).hexdigest()
