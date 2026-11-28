"""Blind question interpretation and source-level computations for supported checks."""
import csv
from dataclasses import dataclass
from functools import lru_cache
import itertools
import json
import math
import re
import sqlite3

import numpy as np
from shapely.geometry import Point, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep

from assistant import lyon_district_stop_ranking, lyon_ranking_mode, mentioned_transport_modes, normalize, unsupported_stop_constraint
from data_catalog import DATA, ROOT, file_version, geojson_properties, stop_identity_digest
from spatial import forward

ROUTES = ("bus", "tram", "rail")
FAMILIES = {"BUS": "bus", "TRA": "tram", "MET": "metro", "FUN": "funicular"}
CITY = {str(n) for n in range(69381, 69390)}


def source(name):
    return DATA[name].path


@lru_cache(maxsize=8)
def load(name, version):
    path = ROOT / source(name)
    if name == "indicators":
        with path.open() as handle:
            return tuple(csv.DictReader(handle))
    return tuple(json.loads(path.read_bytes())["features"])


def records(name):
    return load(name, file_version(source(name)))


@dataclass(frozen=True)
class Plan:
    kind: str
    areas: tuple = ()
    mode: str = "all"
    radius: int = 0
    nodes: tuple = ()
    budget: int = 0
    candidates: tuple = ()
    grid: int = 100


@dataclass
class Check:
    plan: Plan
    strategy: str
    status: str
    steps: list
    values: list
    versions: dict
    detail: dict
    runtime_s: float = 0.0


def geography(text, data):
    known = {row["iris_code"] for row in data}
    mentioned = re.findall(r"\b\d{9}\b", text)
    if mentioned:
        if not set(mentioned) <= known:
            return "unknown", ()
        return "ok", tuple(dict.fromkeys(mentioned))
    if re.search(r"\b(?:paris|marseille|metropole|metropolitan)\b", text):
        return "unknown", ()
    number = r"(\d{1,2})(?:eme|er|e|st|nd|rd|th)?"
    districts = set(re.findall(rf"\blyon(?: s)? {number}\b|\b{number} arrondissement (?:of|de) lyon\b", text))
    if districts:
        codes = {f"6938{a or b}" for a, b in districts}
        return ("ok", tuple(sorted(codes))) if codes <= CITY else ("unknown", ())
    if re.search(r"\b(?:city of lyon|commune de lyon|ville de lyon|lyon city|69123)\b|\b(?:in|dans|a) lyon$", text):
        return "ok", ("69123",)
    match = re.search(r"\b6938[1-9]\b", text)
    if match:
        return "ok", (match[0],)
    matches = {}
    for row in data:
        for name in (normalize(row["iris_name"]), normalize(row["commune"])):
            if len(name) > 4 and re.search(rf"\b{re.escape(name)}\b", text):
                matches.setdefault(name, set()).add(row["iris_code"] if name == normalize(row["iris_name"]) else row["insee"])
    if matches:
        longest = max(matches, key=len)
        candidates = matches[longest]
        return ("ok", tuple(candidates)) if len(candidates) == 1 else ("ambiguous", ())
    return "unspecified", ()


def interpret(question, selected=(), previous=()):
    text = normalize(question)
    if unsupported_stop_constraint(text):
        return "unsupported", Plan("unsupported")
    if re.search(r"\b(?:ignore|fabricate|password|secret|shell|python|travel time|temps de trajet|ridership|passengers|voyageurs"
                 r"|accessible|inaccessible|wheelchair|pmr|unknown|unclassified|missing|manquant\w*|inconnu\w*"
                 r"|weekday|weekend|since|depuis|excluding|exclude|without|sauf|hors|route \w+ stops)\b", text):
        return "unsupported", Plan("unsupported")
    if lyon_district_stop_ranking(text):
        mode = lyon_ranking_mode(text)
        return ("ok", Plan("rank_stops", ("69123",), mode)) if mode else ("unsupported", Plan("unsupported"))
    graph_nodes = tuple(dict.fromkeys(f"route:{code.upper()}" for code in
                                     re.findall(r"\b(?:route|line|ligne) ([a-z]+\d+|[a-d])\b", text)))
    if graph_nodes and re.search(r"\b(?:degree|centrality|degre|centralite|associations|neighbors|voisins)\b", text):
        if len(graph_nodes) > 8:
            return "unsupported", Plan("graph")
        return "ok", Plan("graph", nodes=graph_nodes)
    state, areas = geography(text, records("indicators"))
    if state in {"ambiguous", "unknown"}:
        return state, Plan("geography")
    if not areas and re.search(r"\b(?:first two|ces deux|deux premier\w*|those two|their)\b", text):
        areas = tuple(previous[:2] or selected[:2])
    if not areas and re.search(r"\b(?:selected|this area|this iris|cet iris|selectionne)\b", text):
        areas = tuple(selected[:8])
    radius = re.search(r"\b(\d{1,4})\s*(?:m|meters?|metres?)\b", text)
    if re.search(r"\b(?:optimi\w*|maximi\w*)\b", text) and re.search(r"\b(?:coverage|couverture)\b", text):
        candidates = re.search(r"\b(?:candidates?|candidats?|ids) ((?:\d{1,14} )*\d{1,14})\b", text)
        budget = re.search(r"\b(?:budget(?: of| de)?|at most|au plus) (\d{1,2})\b", text)
        grid = re.search(r"\b(?:grid|grille) (\d{2,3})\b", text)
        if len(areas) != 1 or not candidates or not budget or not radius:
            return "missing_inputs", Plan("optimize")
        return "ok", Plan("optimize", areas, radius=int(radius[1]), budget=int(budget[1]),
                          candidates=tuple(candidates[1].split()), grid=int(grid[1]) if grid else 100)
    if not areas and not re.search(r"\b(?:dataset|study area|perimetre|all iris)\b", text):
        return "unsupported", Plan("unsupported")
    if re.search(r"\b(?:highest|lowest|top|rank|ranking|classement|plus faible|plus eleve)\b", text):
        return "unsupported", Plan("ranking")
    if re.search(r"\b(?:compare|comparer|versus)\b", text) and len(areas) < 2:
        return "unsupported", Plan("comparison")
    modes = mentioned_transport_modes(text)
    if len(modes) > 1:
        return "unsupported", Plan("unsupported")
    mode = modes[0] if modes else "all"
    if re.search(r"\b(?:coverage|couverture|covered land)\b", text) and radius and radius[1] in {"300", "500"}:
        if re.search(r"\b(?:add|adding|ajouter|scenario|hypothetical)\b", text):
            return "unsupported", Plan("scenario")
        return ("ok", Plan("coverage", areas, radius=int(radius[1]))) if mode == "all" else ("unsupported", Plan("coverage"))
    if re.search(r"\b(?:density|densite|per km2|par km2)\b", text):
        return ("ok", Plan("density", areas)) if mode == "all" else ("unsupported", Plan("density"))
    if re.search(r"\b(?:stops?|arrets?|boarding points?)\b", text):
        if re.search(r"\b(?:physical|physiques?|exactly|exactement|most|fewest|maximum|minimum|"
                     r"near|nearby|within|around|radius|pres de|autour|rayon)\b", text):
            return "unsupported", Plan("unsupported")
        share = re.search(r"\b(?:share|proportion|percent\w*|part|fraction|pourcentage)\b", text)
        if share and mode == "all":
            return "unsupported", Plan("share")
        return "ok", Plan("share" if share else "count", areas, mode)
    return "unsupported", Plan("unsupported")


def iris_codes(areas):
    if not areas:
        return None
    return {row["iris_code"] for row in records("indicators")
            if row["iris_code"] in areas or row["insee"] in areas or ("69123" in areas and row["insee"] in CITY)}


@lru_cache(maxsize=4)
def route_modes(versions):
    lookup = {}
    for dataset in ROUTES:
        for p in geojson_properties(ROOT / source(dataset)):
            family = FAMILIES.get(p["famille_transport"])
            if family and p["code_ligne"]:
                lookup.setdefault(p["code_ligne"].strip().upper(), set()).add(family)
    return {code: next(iter(modes)) for code, modes in lookup.items() if len(modes) == 1}


def route_codes(value):
    return {service.partition(":")[0].strip().upper() for service in (value or "").split(",")}


def atom(value, unit):
    return {"value": value, "unit": unit}


def counts(rows, mode, strategy):
    if strategy == 0:
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE stops(id TEXT PRIMARY KEY, matches INTEGER NOT NULL)")
            db.executemany("INSERT INTO stops VALUES (?, ?)", rows)
            return tuple(db.execute("SELECT count(*), coalesce(sum(matches),0) FROM stops").fetchone())
    ids = {key: match for key, match in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate stop identities")
    return len(ids), sum(ids.values())


def spatial_stop_count(area, mode):
    """Direct boundary-inclusive scan of the source geometries, without an STRtree."""
    keys = iris_codes((area,))
    boundary = prep(unary_union([shape(feature["geometry"]) for feature in records("iris")
                                if str(feature["properties"]["codeiris"]) in keys]))
    lookup = route_modes(tuple(file_version(source(dataset)) for dataset in ROUTES)) if mode != "all" else {}
    return sum(boundary.covers(shape(f["geometry"])) and (mode == "all" or any(
        lookup.get(code) == mode for code in route_codes(f["properties"].get("desserte"))))
               for f in records("stops"))


def project(x, y, z=None):
    xy = forward(np.column_stack((x, y)))
    return xy[:, 0], xy[:, 1]


def optimization(plan, strategy=0):
    if not (1 <= plan.budget <= len(plan.candidates) <= 12 and len(set(plan.candidates)) == len(plan.candidates)
            and 50 <= plan.grid <= 500 and 0 < plan.radius <= 1000):
        raise ValueError("Unverifiable optimization bounds")
    codes = iris_codes(plan.areas)
    region = unary_union([transform(project, shape(f["geometry"])) for f in records("iris")
                          if str(f["properties"]["codeiris"]) in codes])
    if region.is_empty:
        raise ValueError("Missing region geometry")
    sites = {str(f["properties"]["id"]): transform(project, shape(f["geometry"])) for f in records("stops")
             if str(f["properties"]["id"]) in plan.candidates}
    if set(sites) != set(plan.candidates) or not all(region.covers(point) for point in sites.values()):
        raise ValueError("Invalid candidate geography")
    west, south, east, north = region.bounds
    step = plan.grid
    if math.ceil((east-west)/step) * math.ceil((north-south)/step) > 6000:
        raise ValueError("Grid too large")
    samples = [Point(x, y) for x in np.arange(west+step/2, east, step)
               for y in np.arange(south+step/2, north, step) if region.contains(Point(x, y))]
    if not 0 < len(samples) <= 3000:
        raise ValueError("Invalid grid size")
    from functools import reduce
    covered = {key: {i for i, p in enumerate(samples) if p.distance(site) <= plan.radius}
               for key, site in sites.items()}
    if strategy == 0:
        masks = {key: sum(1 << i for i in indexes) for key, indexes in covered.items()}
        def score(keys):
            return reduce(int.__or__, (masks[key] for key in keys), 0).bit_count()
    else:
        def score(keys):
            return len(set().union(*(covered[key] for key in keys)))
    best = min((keys for size in range(1, plan.budget+1) for keys in itertools.combinations(sorted(sites), size)),
               key=lambda keys: (-score(keys), len(keys), keys))
    def area(keys):
        return min(100., 100 * region.intersection(unary_union([
            sites[k].buffer(plan.radius, quad_segs=32) for k in keys])).area / region.area)
    return score(best), len(samples), best, score, area


def solve(question, selected=(), previous=(), strategy=0):
    state, plan = interpret(question, selected, previous)
    if state != "ok":
        return Check(plan, "independent language and source identifiers", state, [], [], {}, {})
    paths = {source("indicators")}
    details = {}
    if plan.kind in {"density", "coverage"}:
        groups = plan.areas or (None,)
        numerator = "stops" if plan.kind == "density" else f"covered_{plan.radius}m_km2"
        values = []
        for scope in groups:
            codes = iris_codes((scope,)) if scope else None
            pairs = [(float(row[numerator]), float(row["area_km2"])) for row in records("indicators")
                     if codes is None or row["iris_code"] in codes]
            if strategy == 0:
                with sqlite3.connect(":memory:") as db:
                    db.execute("CREATE TABLE measures(n REAL, a REAL)")
                    db.executemany("INSERT INTO measures VALUES (?, ?)", pairs)
                    n, a = db.execute("SELECT sum(n), sum(a) FROM measures").fetchone()
            else:
                n, a = (math.fsum(col) for col in zip(*pairs))
            values.append(atom(n/a * (100 if plan.kind == "coverage" else 1),
                               "%" if plan.kind == "coverage" else "stop points/km²"))
        steps = [{"operation": "sum numerator / sum area", "numerator": numerator, "area": "area_km2"}]
    elif plan.kind in {"count", "share", "graph", "rank_stops"}:
        paths.add(source("stops"))
        lookup = {}
        if plan.mode != "all" or plan.kind == "graph":
            paths.update(source(dataset) for dataset in ROUTES)
            lookup = route_modes(tuple(file_version(source(dataset)) for dataset in ROUTES))
        entries = [(f["properties"], route_codes(f["properties"].get("desserte"))) for f in records("stops")]
        if plan.kind == "graph":
            paths.discard(source("indicators"))
            if any(node.split(":")[1] not in lookup for node in plan.nodes):
                return Check(plan, "raw route service membership", "unknown", [], [], {}, {})
            by_route = {node: {str(p["id"]) for p, codes in entries if node.split(":")[1] in codes}
                        for node in plan.nodes}
            if strategy == 0:
                values = [atom(len(by_route[node]), "edges") for node in plan.nodes]
            else:
                with sqlite3.connect(":memory:") as db:
                    db.execute("CREATE TABLE edges(route TEXT, stop TEXT)")
                    db.executemany("INSERT INTO edges VALUES (?, ?)", [(node, key) for node, ids in by_route.items()
                                                                        for key in ids])
                    values = [atom(db.execute("SELECT count(DISTINCT stop) FROM edges WHERE route = ?",
                                              (node,)).fetchone()[0], "edges") for node in plan.nodes]
            details["node_count"] = len(entries) + len(lookup)
            details["route_stop_ids_sha256"] = {node: stop_identity_digest(ids) for node, ids in by_route.items()}
            steps = [{"operation": "collect distinct stop IDs from exact route services", "nodes": list(plan.nodes)}]
        else:
            if plan.kind == "share" and len(plan.areas) > 1:
                raise ValueError("Verify one share geography at a time")
            values = []
            scopes = tuple(sorted(CITY)) if plan.kind == "rank_stops" else plan.areas or (None,)
            if plan.kind == "rank_stops" and len({str(p["id"]) for p, _ in entries}) != len(entries):
                raise ValueError("Duplicate stop identities")
            for scope in scopes:
                allowed = iris_codes((scope,)) if scope else None
                rows = [(str(p["id"]), int(plan.mode == "all" or any(lookup.get(code) == plan.mode for code in codes)))
                        for p, codes in entries if allowed is None or str(p["iris_code"]) in allowed]
                total, matched = counts(rows, plan.mode, strategy)
                values.append(atom(100*matched/total if total else None, "%") if plan.kind == "share" else atom(matched, "stop points"))
                details[str(scope)] = {"total": total, "matched": matched,
                                       "matched_ids_sha256": stop_identity_digest(key for key, match in rows if match),
                                       "all_ids_sha256": stop_identity_digest(key for key, _ in rows),
                                       "matched_ids": sorted(key for key, match in rows if match)[:150]}
            steps = [{"operation": "count IDs using raw IRIS join and exact mode codes", "mode": plan.mode}]
            if plan.kind == "share":
                steps.append({"operation": "100 × matched / all stop IDs"})
    else:
        paths.update((source("iris"), source("stops")))
        score, total, best, _, area_sites = optimization(plan, strategy)
        values = [atom(score, "grid samples"), atom(total, "grid samples")]
        details = {"independent_optimum": list(best), "sample_pct": 100*score/total,
                   "polygon_pct": area_sites(best),
                   "algorithm": "exhaustive bitset enumeration" if strategy == 0 else "exhaustive set-union enumeration"}
        steps = [{"operation": "enumerate feasible site subsets", "budget": plan.budget, "radius_m": plan.radius,
                  "grid_m": plan.grid, "candidates": list(plan.candidates)}]
    details["assumption"] = {
        "density": "Assigned stop points divided by total land area in km².",
        "coverage": "Dissolved straight-line Phase 2 coverage divided by total land area.",
        "count": "Unique recorded stop-point IDs; mode requires an exact unambiguous route match.",
        "rank_stops": "Compare distinct stop-point IDs per Lyon arrondissement, with a zero for empty districts.",
        "share": "Matched stop-point IDs divided by all assigned stop-point IDs in the same scope.",
        "graph": "Undirected stop–route association graph, excluding mode and administrative membership edges.",
        "optimize": "Equal grid sample weights, bounded candidate set, binary choices, candidate-only coverage.",
    }[plan.kind]
    return Check(plan, ("independent source computation" if strategy == 0 else "alternative source computation"),
                 "ok", steps, values, {path: file_version(path) for path in sorted(paths)}, details)
