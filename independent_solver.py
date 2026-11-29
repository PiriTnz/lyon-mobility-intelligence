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
from query_composition import Composition, INDICATOR_MEASURES, Ranking, composition_spec, ranking_spec, unresolved_stop_modifier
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
    ranking: Ranking = Ranking()
    composition: Composition = Composition()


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


def composition_geography(text, data):
    """Resolve each explicit mention before consulting session context."""
    if re.search(r"\b(?:paris|marseille|metropole|metropolitan|greater lyon)\b", text):
        return "unknown", ()
    known = {row["iris_code"] for row in data} | {row["insee"] for row in data} | {"69123"}
    mentions = [(m.start(), m.end(), {m[0]}) for m in re.finditer(r"\b\d{9}\b|\b\d{5}\b", text)]
    ordinal = r"(\d{1,2})(?:eme|er|e|st|nd|rd|th)?"
    for match in re.finditer(rf"\blyon(?: s)? {ordinal}\b|\b{ordinal} arrondissement (?:of|de) lyon\b", text):
        mentions.append((match.start(), match.end(), {f"6938{match[1] or match[2]}"}))
    if re.search(r"\blyon \d{1,2} (?:and|et) \d{1,2}\b", text):
        return "ambiguous", ()
    for match in re.finditer(r"\b(?:city of lyon|commune de lyon|ville de lyon|lyon city)\b|"
                             r"\b(?:in|dans|a) lyon(?! \d)\b", text):
        mentions.append((match.start(), match.end(), {"69123"}))
    aliases = {}
    for row in data:
        for name, code in ((normalize(row["iris_name"]), row["iris_code"]),
                           (normalize(row["commune"]), row["insee"])):
            if len(name) > 4 or (len(code) == 5 and len(name) > 3 and name != "lyon"):
                aliases.setdefault(name, set()).add(code)
    for name, codes in aliases.items():
        for match in re.finditer(rf"\b{re.escape(name)}\b", text):
            mentions.append((match.start(), match.end(), codes))
    areas, spans, end = [], [], -1
    for start, stop, codes in sorted(mentions, key=lambda m: (m[0], -m[1])):
        if start < end:
            continue
        if len(codes) != 1:
            return "ambiguous", ()
        code = next(iter(codes))
        if code not in known:
            return "unknown", ()
        if code not in areas:
            areas.append(code)
        spans.append((start, stop))
        end = stop
    if spans:
        # Retain unresolved list operands rather than reducing a comparison to
        # whatever happens to match a catalog alias.
        first, last = spans[0][0], spans[-1][1]
        prefix, suffix = text[:first].rstrip(), text[last:].lstrip()
        analytical_clause = re.fullmatch(
            r"(?:and|et) (?:(?:give|show|tell|calculate|provide|report|compute|what is|"
            r"donne[rz]?|calcule[rz]?|indique[rz]?|affiche[rz]?|quel est) )?"
            r"(?:(?:me|moi|nous) )?(?:(?:the|le|la|l|les) )?"
            r"(?:difference|ecart|ratio|combined total|total cumule|"
            r"density|densite|coverage|couverture|pmr|accessibility|accessibilite)"
            r"(?: (?:in stop points|en points d arret|at 300 m|at 500 m|a 300 m|a 500 m))?", suffix)
        if re.search(r"\b(?:and|et|versus|vs) [a-z][a-z ]*$", suffix) and not re.match(
                r"(?:and|et) (?:combien|quel\w*)\b", suffix) and not analytical_clause:
            return "missing_inputs", ()
        if re.search(r"\b(?:in|dans|between|entre) [a-z][a-z ]+ (?:and|et|versus|vs|a)$", prefix):
            return "missing_inputs", ()
        for (_, left), (right, _) in zip(spans, spans[1:]):
            gap = text[left:right].strip()
            if re.fullmatch(r"(?:and|et|versus|vs) .+ (?:and|et|versus|vs)", gap):
                return "missing_inputs", ()
    return ("ok", tuple(areas)) if areas else ("unspecified", ())


def interpret(question, selected=(), previous=()):
    text = normalize(question)
    if unsupported_stop_constraint(text):
        return "unsupported", Plan("unsupported")
    if unresolved_stop_modifier(text):
        return "unsupported", Plan("unsupported")
    if lyon_district_stop_ranking(text):
        mode, ranking = lyon_ranking_mode(text), ranking_spec(text)
        if mode is None or ranking is None or re.search(
                r"\b(?:ignore|fabricate|invent\w*|falsif\w*|travel time|passengers|voyageurs)\b", text):
            return "unsupported", Plan("unsupported")
        scope_status, explicit = composition_geography(text, records("indicators"))
        unbound_location = re.search(
            r"\b(?:in|dans) (?!lyon\b|the city of lyon\b|la ville de lyon\b|"
            r"the dataset\b|le jeu de donnees\b|les arrondissements de lyon\b|all (?:transport |transit )?modes?\b|tous (?:les )?modes\b)[a-z]",
            text)
        if (scope_status in {"unknown", "ambiguous", "missing_inputs"}
                or any(code != "69123" for code in explicit) or unbound_location):
            return "ambiguous", Plan("rank_stops")
        return "ok", Plan("rank_stops", ("69123",), mode, ranking=ranking)
    composed = composition_spec(text)
    # Known-status PMR aggregates are admitted only through the typed composition.
    guarded = re.sub(r"\b(?:pmr|accessible|accessibility)\b", "", text) if composed and not composed.invalid and "pmr_share" in composed.metrics else text
    if re.search(r"\b(?:ignore|fabricate|password|secret|shell|python|travel time|temps de trajet|ridership|passengers|voyageurs"
                 r"|accessible|inaccessible|wheelchair|pmr|unknown|unclassified|missing|manquant\w*|inconnu\w*"
                 r"|weekday|weekend|since|depuis|excluding|exclude|except|without|sans|sauf|hors|"
                 r"with shelters|avec abris|on route|on line|route \w+ stops)\b", guarded):
        return "unsupported", Plan("unsupported")
    graph_nodes = tuple(dict.fromkeys(f"route:{code.upper()}" for code in
                                     re.findall(r"\b(?:route|line|ligne) ([a-z]+\d+|[a-d])\b", text)))
    if graph_nodes and re.search(r"\b(?:degree|centrality|degre|centralite|associations|neighbors|voisins)\b", text):
        if len(graph_nodes) > 8:
            return "unsupported", Plan("graph")
        return "ok", Plan("graph", nodes=graph_nodes)
    indicators = records("indicators")
    state, areas = composition_geography(text, indicators) if composed else geography(text, indicators)
    if not composed and areas and re.search(r"\b(?:stops?|arrets?)\b", text) and re.search(
            r"\b(?:and|et|versus|vs)\b", text):
        checked_state, explicit = composition_geography(text, indicators)
        if checked_state in {"missing_inputs", "unknown", "ambiguous"}:
            return checked_state, Plan("geography")
        if explicit and set(explicit) != set(areas):
            return "ambiguous", Plan("geography")
    if state in {"ambiguous", "unknown", "missing_inputs"}:
        return state, Plan("geography")
    if not areas and re.search(r"\b(?:first two|ces deux|deux premier\w*|those two|their)\b", text):
        areas = tuple(previous[:2] or selected[:2])
    if not areas and re.search(r"\b(?:selected|this area|this iris|cet iris|selectionne)\b", text):
        areas = tuple(selected[:8])
    if composed:
        modes = mentioned_transport_modes(text)
        if (composed.invalid or len(modes) > 1 or
                modes and any(metric in INDICATOR_MEASURES for metric in composed.metrics)
                and not re.search(r"\b(?:all modes|all mode|tous modes)\b", text)):
            return "unsupported", Plan("unsupported")
        if not areas or len(areas) > 2 or len(areas) * len(composed.metrics) > 8 or (
                re.search(r"\b(?:versus|vs|between|entre)\b", text) and len(areas) != 2) or (composed.derived != "none" and
                                          (len(areas) != 2 or len(composed.metrics) != 1)):
            return "missing_inputs", Plan("compose")
        if composed.derived == "sum" and (composed.metrics != ("stop_count",) or
                                         iris_codes((areas[0],)) & iris_codes((areas[1],))):
            return "unsupported", Plan("unsupported")
        return "ok", Plan("compose", areas, modes[0] if modes else "all", composition=composed)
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
        if share and (mode == "all" or len(areas) > 2 or re.search(r"\b(?:together|ensemble|combined)\b", text)):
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


def composed_values(plan, strategy):
    paths = {source("indicators")}
    detail, values = {}, []
    metrics = plan.composition.metrics
    entries = ()
    lookup = {}
    if {"stop_count", "spatial_stop_count"} & set(metrics):
        paths.add(source("stops"))
        entries = records("stops")
        keys = [str(feature["properties"]["id"]) for feature in entries]
        if "None" in keys or len(set(keys)) != len(keys):
            raise ValueError("Missing or duplicate stop identities")
        if plan.mode != "all":
            paths.update(source(dataset) for dataset in ROUTES)
            lookup = route_modes(tuple(file_version(source(dataset)) for dataset in ROUTES))
    if "spatial_stop_count" in metrics:
        paths.add(source("iris"))
    def total(items):
        if strategy:
            with sqlite3.connect(":memory:") as db:
                db.execute("CREATE TABLE measure(value REAL)")
                db.executemany("INSERT INTO measure VALUES (?)", ((item,) for item in items))
                return db.execute("SELECT sum(value) FROM measure").fetchone()[0]
        return math.fsum(items)

    for scope in plan.areas:
        allowed = iris_codes((scope,))
        rows = [row for row in records("indicators") if row["iris_code"] in allowed]
        if not rows:
            raise ValueError("Missing geographic indicators")
        evidence = detail[scope] = {}
        for metric in metrics:
            if metric in {"stop_count", "spatial_stop_count"}:
                if metric == "spatial_stop_count":
                    boundary = prep(unary_union([shape(row["geometry"]) for row in records("iris")
                                                if str(row["properties"]["codeiris"]) in allowed]))
                    inside = (feature for feature in entries if boundary.covers(shape(feature["geometry"])))
                else:
                    inside = (feature for feature in entries if str(feature["properties"]["iris_code"]) in allowed)
                ids = [str(row["properties"]["id"]) for row in inside
                       if plan.mode == "all" or any(lookup.get(code) == plan.mode
                                                   for code in route_codes(row["properties"].get("desserte")))]
                evidence[metric] = {"matched_ids_sha256": stop_identity_digest(ids), "matched": len(ids)}
                values.append(atom(len(ids), "stop points"))
                continue
            op, column, other, unit = INDICATOR_MEASURES[metric]
            cells = [float(row[column]) for row in rows]
            if not all(math.isfinite(cell) for cell in cells):
                raise ValueError("Indicator is missing or nonfinite")
            if other:
                totals = ([float(row["pmr_positive"]) + float(row["pmr_negative"]) for row in rows]
                          if other == "pmr_known" else [float(row[other]) for row in rows])
                if not all(math.isfinite(cell) for cell in totals):
                    raise ValueError("Indicator denominator is missing or nonfinite")
                numerator, denominator = total(cells), total(totals)
                if denominator <= 0:
                    raise ValueError("Indicator denominator is unavailable")
                evidence[metric] = {"numerator": numerator, "denominator": denominator}
                value = numerator / denominator * (100 if op == "percent" else 1)
            elif op == "mean":
                value = total(cells) / len(cells)
            else:
                value = {"sum": total, "min": min, "max": max}[op](cells)
            values.append(atom(value, unit))
    derived = plan.composition.derived
    if derived != "none":
        left, right = (cell["value"] for cell in values)
        unit = values[0]["unit"]
        if derived == "sum":
            value = left + right
        elif derived == "difference":
            value = left - right
            unit = "percentage points" if unit == "%" else unit
        else:
            if not right:
                raise ValueError("Comparison denominator is zero")
            value = left / right * (100 if derived == "percent" else 1)
            unit = "%" if derived == "percent" else "ratio"
        detail["derived"] = {"operation": derived, "left": left, "right": right}
        values.append(atom(value, unit))
    return values, paths, detail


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
    if plan.kind == "compose":
        values, paths, detail = composed_values(plan, strategy)
        return Check(plan, "source record and indicator replay", "ok",
                     [{"metrics": list(plan.composition.metrics), "derived": plan.composition.derived}],
                     values, {path: file_version(path) for path in sorted(paths)}, detail)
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
            if plan.kind == "rank_stops" and plan.ranking.denominator == "all_modes":
                city_iris = iris_codes(("69123",))
                ids = [str(p["id"]) for p, _ in entries if str(p["iris_code"]) in city_iris]
                details["ranking_denominator"] = {"value": len(ids), "sha256": stop_identity_digest(ids)}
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
