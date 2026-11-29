"""Validated read-only analytics. Only the registry below is callable by the model."""
from dataclasses import dataclass, field
from functools import lru_cache
import math
import operator
from pathlib import Path
import re
from time import monotonic
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import Field
from shapely import Point, STRtree, buffer, transform, union_all
from shapely.geometry import shape

from assistant import LYON_ARRONDISSEMENTS, StrictModel, normalize
from data_catalog import DATA, RELATIONS, file_version, geometry_table, inspect, raw, stop_identity_digest, tabular
from spatial import forward, inverse
from mathematical_models import FormulationArgs, OptimizationArgs, formulation, optimize
from transport_graph import GraphArgs, analyze_graph

Name = Annotated[str, Field(min_length=1, max_length=64)]
Code = Annotated[str, Field(pattern=r"^\d{5}(?:\d{4})?$")]
Scalar = str | int | float | bool
Mode = Literal["all", "bus", "tram", "metro", "funicular", "unclassified"]
MAX_CALLS = 8
MAX_RESULTS = 20


class DatasetArgs(StrictModel):
    dataset: Name


class DocumentArgs(DatasetArgs):
    path: list[Name] = Field(min_length=1, max_length=5)


class Filter(StrictModel):
    column: Name
    op: Literal["eq", "ne", "lt", "le", "gt", "ge", "missing", "present"]
    value: Scalar | None = None


class Measure(StrictModel):
    op: Literal["count", "count_distinct", "missing", "sum", "mean", "min", "max", "median", "std", "ratio", "percent", "weighted_mean", "density"]
    column: Name | None = None
    other: Name | None = None


class TableArgs(DatasetArgs):
    """Combine a fixed join, ANDed filters, grouping and one or more measures."""
    join: Name | None = None
    scope: list[Code] = Field(default_factory=list, max_length=12)
    mode: Mode = "all"
    filters: list[Filter] = Field(default_factory=list, max_length=8)
    group_by: list[Name] = Field(default_factory=list, max_length=2)
    measures: list[Measure] = Field(min_length=1, max_length=5)
    sort_measure: int = Field(default=0, ge=0, le=4)
    descending: bool = True
    limit: int = Field(default=8, ge=1, le=MAX_RESULTS)


class ToolContractRejection(ValueError):
    def __init__(self, rule, fields=()):
        super().__init__(rule)
        self.rule = rule
        self.fields = fields


class LocationArgs(StrictModel):
    name: Annotated[str, Field(min_length=1, max_length=100)]


class CatalogSearchArgs(StrictModel):
    query: Annotated[str, Field(min_length=1, max_length=100)]


class MethodologyArgs(StrictModel):
    document: Literal["sources", "methodology", "quality", "decision"]


class Coordinate(StrictModel):
    x: float
    y: float
    crs: Literal["EPSG:4326", "EPSG:2154"] = "EPSG:4326"


class SpatialArgs(StrictModel):
    operation: Literal["locate", "join", "distance", "nearest", "area", "buffer_area", "coverage", "scenario", "transform"]
    area: Code | None = None
    point: Coordinate | None = None
    other: Coordinate | None = None
    radius_m: float | None = Field(default=None, gt=0, le=2000)
    mode: Mode = "all"
    target_crs: Literal["EPSG:4326", "EPSG:2154"] | None = None


class MathArgs(StrictModel):
    operation: Literal["difference", "sum", "ratio", "percent", "percent_change"]
    left: Annotated[str, Field(pattern=r"^e[1-8]r\d{1,2}m[0-4]$")]
    right: Annotated[str, Field(pattern=r"^e[1-8]r\d{1,2}m[0-4]$")]


OPS = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le,
       "gt": operator.gt, "ge": operator.ge}
REGISTRY = {
    "search_catalog": (CatalogSearchArgs, "Find relevant local dataset descriptions; returns metadata, not numerical evidence."),
    "read_methodology": (MethodologyArgs, "Read an approved local methodology or source note; not numerical evidence."),
    "inspect_dataset": (DatasetArgs, "Inspect an enumerated dataset's columns, types, provenance and relationships."),
    "read_document_measure": (DocumentArgs, "Read a finite numeric leaf in a known JSON validation or quality report."),
    "resolve_geography": (LocationArgs, "Resolve an exact IRIS or municipality name, INSEE code, or Lyon arrondissement. If ambiguous, ask the user."),
    "analyze_table": (TableArgs, "Aggregate records with optional geographic scope, transport mode (stops only), exact filters, fixed join, groups and ranking. Joins prefix right columns with dataset ID and __. Ratio/percent use sums; density is sum(column)/sum(other) where other is area_km2."),
    "analyze_spatial": (SpatialArgs, "Lambert-93 tools: locate(point); join(area) counts actual stop point memberships; distance(point,other); nearest(point); area(area); buffer_area(point,radius_m); coverage(area,radius_m); scenario(area,radius_m,point adds hypothetical stop); transform(point,target_crs). Use explicit parameters. Scenario point must come from user."),
    "formulate_model": (FormulationArgs, "Build a symbolic formulation from a validated model family. Returns variables, equations, units, assumptions and solver."),
    "analyze_graph": (GraphArgs, "Analyze verified stop and route associations. Routes use route:<code>, stops use stop:<id>. Optional membership adds IRIS, admin and mode."),
    "optimize_coverage": (OptimizationArgs, "Maximize sampled geographical coverage from explicitly approved stop-point candidates. Requires user-supplied candidate IDs, site budget and radius."),
    "calculate": (MathArgs, "Combine numeric evidence identifiers returned by prior tools, never literal invented numbers."),
}


def declarations():
    return [{"name": name, "description": description, "parametersJsonSchema": model.model_json_schema()}
            for name, (model, description) in REGISTRY.items()]


def json_scalar(value):
    if pd.isna(value) or (isinstance(value, (float, np.floating)) and not math.isfinite(value)):
        return None
    return value.item() if isinstance(value, np.generic) else value


@lru_cache(maxsize=1)
def stop_modes():
    """Classify route codes only when the code maps to a single known mode."""
    families = {"BUS": "bus", "TRA": "tram", "MET": "metro", "FUN": "funicular"}
    lookup = {}
    for dataset in ("bus", "tram", "rail"):
        for code, family in tabular(dataset)[["code_ligne", "famille_transport"]].itertuples(index=False):
            if pd.notna(code) and family in families:
                lookup.setdefault(code.strip().upper(), set()).add(families[family])
    if set().union(*lookup.values()) != set(families.values()):
        raise ValueError("Mode evidence is incomplete")
    return tuple(frozenset(next(iter(lookup[code])) for code in
                           {part.partition(":")[0].strip().upper() for part in str(value).split(",")}
                           if code in lookup and len(lookup[code]) == 1)
                 for value in tabular("stops").desserte)


@lru_cache(maxsize=2)
def projected(dataset):
    arr = np.array([shape(f["geometry"]) for f in geometry_table(dataset)], dtype=object)
    result = transform(arr, forward)
    if not all(g.is_valid and not g.is_empty for g in result):
        raise ValueError("Source contains invalid projected geometries")
    return result, STRtree(result)


def point_xy(spec):
    if spec.crs == "EPSG:4326":
        if not (4 <= spec.x <= 6 and 45 <= spec.y <= 47):
            raise ValueError("Point outside supported regional extent (longitude, latitude)")
        return forward(np.array([[spec.x, spec.y]]))[0]
    if not (750_000 <= spec.x <= 950_000 and 6_400_000 <= spec.y <= 6_650_000):
        raise ValueError("Point outside supported regional extent (Lambert-93 metres)")
    return np.array([spec.x, spec.y])


def measure(frame, spec):
    if spec.op == "count":
        if spec.column or spec.other:
            raise ValueError("Row count takes no columns")
        return len(frame), "rows"
    if spec.column not in frame:
        raise ValueError("Unknown measure column")
    column = frame[spec.column]
    if spec.op == "missing":
        return int(column.isna().sum()), "rows"
    if spec.op == "count_distinct":
        return int(column.nunique()), "distinct values"
    if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        raise ValueError("Measure requires a numeric column")
    unit = unit_for(spec.column)
    if spec.op == "mean" and spec.column == "stops":
        unit = "stop points/IRIS"
    if spec.op in {"ratio", "percent", "density", "weighted_mean"}:
        if spec.other not in frame or not pd.api.types.is_numeric_dtype(frame[spec.other]):
            raise ValueError("Calculation requires a second numeric column")
        other = frame[spec.other]
        valid = column.notna() & other.notna()
        denominator = other[valid].sum()
        if spec.op == "weighted_mean":
            if (other[valid] < 0).any():
                raise ValueError("Weights must be nonnegative")
            numerator, result_unit = (column[valid] * other[valid]).sum(), unit
        else:
            if spec.op == "density" and unit_for(spec.other) != "km²":
                raise ValueError("Density requires an area in square kilometres")
            if spec.op in {"ratio", "percent"} and (unit != unit_for(spec.other)
                                                     or (unit == "value" and spec.column != spec.other)):
                raise ValueError("Ratio and percentage require compatible units")
            numerator = column[valid].sum()
            result_unit = {"percent": "%", "ratio": "ratio", "density": f"{unit}/km²"}[spec.op]
        return json_scalar(numerator / denominator * (100 if spec.op == "percent" else 1)) if denominator else None, result_unit
    return json_scalar(column.sum(min_count=1) if spec.op == "sum" else getattr(column, spec.op)()), unit


def unit_for(column):
    if column.endswith("_pct"):
        return "%"
    if column.endswith("_pp"):
        return "percentage points"
    if column.endswith("_km2"):
        return "stops/km²" if column.endswith("stops_per_km2") else "km²"
    if re.search(r"(?:^|__)(?:stops|pmr_(?:positive|negative|unknown|known)|unmatched_stops)$", column):
        return "stop points"
    return "value"


@dataclass
class Evidence:
    tool: str
    arguments: dict
    files: list[str]
    limitation: str
    rows: list[dict]
    versions: dict = field(default_factory=dict)
    runtime_s: float = 0.0


class Executor:
    def __init__(self, store, seconds=20):
        self.store = store
        self.deadline = monotonic() + seconds
        self.calls = 0
        self.evidence = []
        self.cells = {}

    def run(self, name, args):
        started = monotonic()
        if self.calls >= MAX_CALLS or monotonic() >= self.deadline:
            raise TimeoutError("Analytical budget exhausted")
        self.calls += 1
        if name not in REGISTRY:
            raise ValueError("Unknown analytical tool")
        spec = REGISTRY[name][0].model_validate(args)
        output = getattr(self, name)(spec)
        if monotonic() >= self.deadline:
            raise TimeoutError("Analytical budget exhausted")
        if isinstance(output, Evidence):
            tracked = list(output.files)
            if output.arguments.get("scope") or output.arguments.get("area") or output.arguments.get("stop_geography_filter"):
                tracked.append(DATA["indicators"].path)
                if self.store.fingerprint != file_version(DATA["indicators"].path):
                    raise ValueError("IRIS context and analytical snapshot versions differ")
            for path in tracked:
                base = path.split(" + ", 1)[0]
                if base in {dataset.path for dataset in DATA.values()}:
                    output.versions[base] = file_version(base)
            output.runtime_s = round(monotonic() - started, 6)
            prefix = f"e{len(self.evidence) + 1}"
            for i, row in enumerate(output.rows, 1):
                for j, cell in enumerate(row["metrics"]):
                    cell["ref"] = f"{prefix}r{i}m{j}"
                    self.cells[cell["ref"]] = cell
            self.evidence.append(output)
            result = {"result_id": prefix, "rows": [{"group": self.provider_group(row["group"]), "metrics": row["metrics"]}
                                                  for row in output.rows], "limitations": output.limitation}
            if "formulation" in output.arguments:
                result["formulation"] = output.arguments["formulation"]
            return result
        return output

    @staticmethod
    def provider_group(group):
        # Provider sees verified code-like identifiers and numeric values only.
        return [value if value is None or isinstance(value, (int, float, bool)) or
                (isinstance(value, str) and re.fullmatch(r"(?:\d{1,14}|(?:stop|route|iris|admin|mode):[A-Za-z0-9_:-]{1,42})", value))
                else "[label retained locally]"
                for value in group]

    def inspect_dataset(self, spec):
        if spec.dataset not in DATA:
            raise ValueError("Unknown dataset")
        result = inspect(spec.dataset).copy()
        result["joins"] = RELATIONS.get(spec.dataset, {})
        if spec.dataset == "priority":
            result["fields"] = {"iris_code": "string", **self.store.frame.dtypes.astype(str).to_dict()}
        return result

    def search_catalog(self, spec):
        terms = set(normalize(spec.query).split())
        matches = []
        for name, entry in DATA.items():
            keywords = set(normalize(" ".join((name, entry.description, entry.limitations, entry.modes))).split())
            score = len(terms & keywords)
            if score:
                matches.append((score, name, entry.description))
        return {"datasets": [{"id": name, "description": description}
                             for _, name, description in sorted(matches, key=lambda item: (-item[0], item[1]))[:8]]}

    def read_methodology(self, spec):
        paths = {"sources": "DATA_SOURCES.md", "methodology": "phase2/METHODOLOGY.md",
                 "quality": "processed/DATA_QUALITY.md", "decision": "DECISION_METHOD.md"}
        relative = paths[spec.document]
        with (Path(__file__).resolve().parent / relative).open(encoding="utf-8") as stream:
            excerpt = stream.read(3001)
        return {"source": relative, "excerpt": excerpt[:3000], "truncated": len(excerpt) > 3000}

    def read_document_measure(self, spec):
        if spec.dataset not in {"validation", "quality", "sensitivity", "evaluation"}:
            raise ValueError("Not a supported JSON report")
        value = raw(spec.dataset)
        for key in spec.path:
            if not isinstance(value, dict) or key not in value:
                raise ValueError("No such document field")
            value = value[key]
        if type(value) not in {int, float} or not math.isfinite(value):
            raise ValueError("Document field must be a finite number")
        unit = "stop points" if spec.dataset == "validation" and spec.path[-1] in {
            "total_stops", "assigned", "ambiguous", "unmatched", "alternate_matched",
            "unmatched_within_1m", "unmatched_within_300m", "unmatched_within_500m",
        } else "source field units"
        return Evidence("read_document_measure", spec.model_dump(), [DATA[spec.dataset].path],
                        DATA[spec.dataset].limitations,
                        [{"group": [], "metrics": [dict(value=value, unit=unit, calculation="reported_measure",
                                                        column=".".join(spec.path))]}])

    def resolve_geography(self, spec):
        q = normalize(spec.name)
        if q in {"lyon", "city of lyon", "commune de lyon", "ville de lyon", "69123"}:
            return {"codes": ["69123"], "level": "city"}
        from assistant import stop_geography
        code, message = stop_geography(q, "en")
        if code:
            self.area_codes(code)
            return {"codes": [code], "level": "arrondissement"}
        if message:
            return {"codes": [], "reason": "unsupported"}
        if spec.name in self.store.frame.index:
            return {"codes": [spec.name], "level": "IRIS"}
        insee = self.store.frame.insee.astype(str)
        municipalities = insee[self.store.frame.commune.map(normalize) == q].unique().tolist()
        if len(municipalities) == 1:
            return {"codes": municipalities, "level": "municipality IRIS footprint"}
        codes = self.store.names.get(q, [])
        return {"codes": codes[:12], "level": "IRIS", "ambiguous": len(codes) > 1}

    def area_codes(self, code):
        if code in self.store.frame.index:
            return [code]
        if code in (*LYON_ARRONDISSEMENTS, "69123"):
            return self.store.geography_codes(code)
        frame = self.store.frame
        codes = frame.index[frame.insee.astype(str).eq(code)].tolist()
        if not codes or any(not iris.startswith(code) for iris in codes):
            raise ValueError("Unknown or inconsistent geographic identifier")
        return codes

    def frame(self, name):
        if name not in DATA:
            raise ValueError("Unknown dataset")
        if name == "priority":
            return self.store.frame.reset_index()
        return tabular(name)

    def analyze_table(self, spec):
        frame = self.frame(spec.dataset)
        if spec.dataset == "indicators" and any(m.other == "pmr_known" for m in spec.measures):
            frame = frame.assign(pmr_known=frame.pmr_positive + frame.pmr_negative)
        files = [DATA[spec.dataset].path if spec.dataset != "priority" else
                 "phase2/iris_indicators.csv + decision.py (active weights)"]
        if spec.dataset == "stops" and (frame.id.isna().any() or not frame.id.is_unique):
            raise ValueError("Stop identifiers are missing or duplicated")
        if spec.mode != "all":
            if spec.dataset != "stops":
                raise ValueError("Mode can only filter the stops dataset")
            frame = frame.loc[[not modes if spec.mode == "unclassified" else spec.mode in modes
                               for modes in stop_modes()]]
            files.extend(DATA[name].path for name in ("bus", "tram", "rail"))
        if spec.scope:
            allowed = {code for scope in spec.scope for code in self.area_codes(scope)}
            key = next((key for key in ("iris_code", "codeiris") if key in frame), None)
            if key is None:
                raise ValueError("Dataset lacks primary IRIS identifiers; a spatial query may be required")
            frame = frame.loc[frame[key].astype("string").isin(allowed)]
        if spec.join:
            keys = RELATIONS.get(spec.dataset, {}).get(spec.join)
            if not keys:
                raise ValueError("Dataset join is not registered")
            left, right = keys
            target = self.frame(spec.join).dropna(subset=[right]).add_prefix(f"{spec.join}__")
            frame = frame.merge(target, left_on=left, right_on=f"{spec.join}__{right}", how="left", validate="many_to_one")
            files.append(DATA[spec.join].path)
        for condition in spec.filters:
            if condition.column not in frame:
                raise ValueError("Unknown filter column")
            column = frame[condition.column]
            if condition.op in {"missing", "present"}:
                if condition.value is not None:
                    raise ValueError("Missing/present filters take no value")
                mask = column.isna() if condition.op == "missing" else column.notna()
            else:
                value = condition.value
                if isinstance(value, str) and len(value) > 100:
                    raise ValueError("Filter value exceeds limit")
                if not isinstance(value, str) and (pd.api.types.is_string_dtype(column) or column.dtype == object):
                    raise ValueError("Text columns require string filter values")
                if (pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
                        and type(value) not in (int, float)):
                    raise ValueError("Numeric filters require numeric values")
                if value is None:
                    raise ValueError("Missing values require the missing/present operators")
                mask = OPS[condition.op](column, value).fillna(False) & column.notna()
            frame = frame.loc[mask]
        if len(set(spec.group_by)) != len(spec.group_by) or not set(spec.group_by).issubset(frame.columns):
            raise ValueError("Invalid grouping columns")
        if spec.sort_measure >= len(spec.measures):
            raise ValueError("Sort measure index is out of range")
        if spec.group_by and frame[spec.group_by].drop_duplicates().shape[0] > 800:
            raise ValueError("Too many groups; filter or use lower-cardinality grouping columns")
        groups = frame.groupby(spec.group_by, dropna=False, sort=True) if spec.group_by else [((), frame)]
        rows = []
        for keys, part in groups:
            keys = keys if isinstance(keys, tuple) else (keys,)
            cells = [dict(value=value, unit=("stop points" if spec.dataset == "stops" and (m.op == "count" or (m.op == "count_distinct" and m.column == "id")) else unit), calculation=m.op, column=m.column)
                     for m in spec.measures for value, unit in [measure(part, m)]]
            for spec_measure, cell in zip(spec.measures, cells):
                if spec_measure.op in {"ratio", "percent", "density"}:
                    paired = part[[spec_measure.column, spec_measure.other]].dropna()
                    cell["operands"] = [json_scalar(series.sum()) for _, series in paired.items()]
            row = {"group": [json_scalar(key) for key in keys], "metrics": cells}
            if spec.dataset == "stops" and spec.group_by == ["indicators__insee"]:
                row["stop_ids_sha256"] = stop_identity_digest(part.id)
            rows.append(row)
        def key(row):
            value = row["metrics"][spec.sort_measure]["value"]
            return (value is None, (-(value or 0) if spec.descending else (value or 0)))
        rows.sort(key=key)
        arguments = spec.model_dump()
        if spec.dataset == "stops" and not spec.join and not spec.group_by:
            if any(condition.column in {"insee", "iris_code"} for condition in spec.filters):
                arguments["stop_geography_filter"] = True
            if any(m.op == "count" or (m.op == "count_distinct" and m.column == "id") for m in spec.measures):
                arguments["stop_ids_sha256"] = stop_identity_digest(frame.id)
                arguments["stop_record_ids"] = sorted(frame.id.tolist())[:150]
        if spec.dataset == "priority":
            arguments["active_weights"] = self.store.weights.model_dump()
        return Evidence("analyze_table", arguments, files,
                        DATA[spec.dataset].limitations + (f" Showing {spec.limit} of {len(rows)} groups." if len(rows) > spec.limit else ""),
                        rows[:spec.limit])

    def analyze_spatial(self, spec):
        op = spec.operation
        args = spec.model_dump()
        if op in {"locate", "distance", "nearest", "buffer_area", "scenario", "transform"} and spec.point is None:
            raise ValueError("An explicit point and CRS are required")
        point = Point(point_xy(spec.point)) if spec.point else None
        files = []
        group = [spec.area] if spec.area else []
        limit = "Planar Lambert-93; straight-line distances; no walking network."
        if op in {"area", "join", "coverage", "scenario"}:
            if not spec.area:
                raise ValueError("A resolved geographic identifier is required")
            keys = set(self.area_codes(spec.area))
            geometries, _ = projected("iris")
            codes = tabular("iris").codeiris
            region = union_all(geometries[codes.isin(keys).to_numpy(dtype=bool)])
            if region.is_empty or region.area <= 0:
                raise ValueError("No surface for the requested geography")
            files.append(DATA["iris"].path)
        if op in {"buffer_area", "coverage", "scenario"} and spec.radius_m is None:
            raise ValueError("Specify the buffer radius in metres")
        def metric(value, unit, calculation=op):
            return dict(value=float(value), unit=unit, calculation=calculation)
        if op == "area":
            metrics = [metric(region.area / 1e6, "km²")]
        elif op == "distance":
            if not spec.other:
                raise ValueError("Two explicit coordinates are required")
            metrics = [metric(point.distance(Point(point_xy(spec.other))), "m")]
        elif op == "transform":
            if not spec.target_crs:
                raise ValueError("Specify the target CRS")
            values = np.array([[point.x, point.y]])
            x, y = (inverse(values) if spec.target_crs == "EPSG:4326" else values)[0]
            unit = "degrees" if spec.target_crs == "EPSG:4326" else "m"
            metrics = [metric(x, unit, "x"), metric(y, unit, "y")]
        elif op == "buffer_area":
            metrics = [metric(point.buffer(spec.radius_m, quad_segs=32).area / 1e6, "km²")]
        elif op == "locate":
            _, tree = projected("iris")
            files.append(DATA["iris"].path)
            codes = sorted(tabular("iris").codeiris.iloc[tree.query(point, predicate="covered_by")].tolist())
            rows = [{"group": [code], "metrics": []} for code in codes]
            return Evidence("analyze_spatial", args, files, limit, rows)
        else:
            stops, tree = projected("stops")
            files.append(DATA["stops"].path)
            modes = stop_modes() if spec.mode != "all" else None
            if modes is not None:
                files.extend(DATA[name].path for name in ("bus", "tram", "rail"))
            def matching(indices):
                return [int(i) for i in indices if modes is None or
                        (not modes[i] if spec.mode == "unclassified" else spec.mode in modes[i])]
            if op == "nearest":
                eligible = matching(range(len(stops)))
                if not eligible:
                    raise ValueError("No stop points match this mode")
                distances = [point.distance(stops[i]) for i in eligible]
                closest = min(range(len(eligible)), key=distances.__getitem__)
                group = [str(tabular("stops").id.iloc[eligible[closest]])]
                metrics = [metric(distances[closest], "m")]
            elif op == "join":
                indices = matching(tree.query(region, predicate="covers"))
                ids = tabular("stops").id.iloc[indices]
                args["stop_ids_sha256"] = stop_identity_digest(ids)
                args["stop_record_ids"] = sorted(ids.tolist())[:150]
                metrics = [metric(len(indices), "stop points")]
            else:
                indices = matching(tree.query(region, predicate="dwithin", distance=spec.radius_m))
                if len(indices) > 1800:
                    raise ValueError("Too many buffer candidates; choose a smaller geography or radius")
                discs = union_all(buffer(stops[indices], spec.radius_m, quad_segs=32))
                covered = region.intersection(discs)
                baseline = min(100., 100 * covered.area / region.area)
                metrics = [metric(baseline, "%", "baseline_coverage")]
                if op == "scenario":
                    after = min(100., 100 * region.intersection(discs.union(point.buffer(spec.radius_m, quad_segs=32))).area / region.area)
                    metrics += [metric(after, "%", "scenario_coverage"),
                                metric(after - baseline, "percentage points", "coverage_change")]
        return Evidence("analyze_spatial", args, files, limit, [{"group": group, "metrics": metrics}])

    def formulate_model(self, spec):
        definition = formulation(spec.model)
        return Evidence("formulate_model", {"formulation": definition}, definition["datasets"],
                        definition["classification"], [{"group": [], "metrics": []}])

    def analyze_graph(self, spec):
        return analyze_graph(self, spec)

    def optimize_coverage(self, spec):
        return optimize(self, spec)

    def calculate(self, spec):
        if spec.left not in self.cells or spec.right not in self.cells:
            raise ValueError("References must point to executed measure results")
        left, right = self.cells[spec.left], self.cells[spec.right]
        a, b = left["value"], right["value"]
        if a is None or b is None or left["unit"] != right["unit"]:
            raise ValueError("Arithmetic requires available values with the same units")
        if left["unit"] == "value" and left.get("column") != right.get("column"):
            raise ValueError("Unknown dimensions are not interchangeable")
        op = spec.operation
        unit = left["unit"]
        if op == "difference":
            result = a - b
            unit = "percentage points" if unit == "%" else unit
        elif op == "sum":
            if unit == "%":
                raise ValueError("Additive totals cannot sum percentages")
            result = a + b
        elif b == 0:
            result = None
        else:
            result = {"ratio": a / b, "percent": 100 * a / b, "percent_change": 100 * (a - b) / b}[op]
        if op in {"percent", "percent_change", "ratio"}:
            unit = "ratio" if op == "ratio" else "%"
        if result is not None and not math.isfinite(result):
            raise ValueError("Result is out of range")
        files = list(dict.fromkeys(path for e in self.evidence for path in e.files))
        return Evidence("calculate", spec.model_dump(), files, "Arithmetic on referenced results; a zero denominator yields no value.",
                        [{"group": [], "metrics": [dict(value=result, unit=unit, calculation=op)]}])
