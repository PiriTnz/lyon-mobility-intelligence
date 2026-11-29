"""Blind source reconstruction with a separate parser and column-array reductions."""
import csv
from dataclasses import asdict, dataclass
import json
import math
import re
from time import monotonic
import unicodedata

import numpy as np

from assistant import lyon_district_stop_ranking, lyon_ranking_mode, mentioned_transport_modes, unsupported_stop_constraint
from data_catalog import DATA, ROOT, file_version, geojson_properties, stop_identity_digest
from query_composition import composition_spec, ranking_spec

NAMES = ("indicators", "stops", "bus", "tram", "rail", "iris")
MODE_NAMES = {"BUS": "bus", "TRA": "tram", "MET": "metro", "FUN": "funicular"}


@dataclass(frozen=True)
class BlindInput:
    question: str
    selected: tuple
    previous: tuple
    versions: tuple


def freeze(question, selected, previous):
    return BlindInput(question[:600], tuple(selected)[:8], tuple(previous)[:8],
                      tuple((DATA[name].path, file_version(DATA[name].path)) for name in NAMES))


def text_key(text):
    plain = unicodedata.normalize("NFKD", text.lower())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(ch for ch in plain if not unicodedata.combining(ch))))


def evidence(request, status, started, **items):
    return {"solver": "solver_3", "status": status, "question": request.question,
            "runtime_s": round(monotonic()-started, 6), "tolerance": {"absolute": 1e-8, "relative": 1e-10},
            "limitations": ["Shared source errors can affect every solver.",
                            "Recorded boarding-point IDs are not physical station IDs."], **items}


def solve_blind(request, seconds=8):
    started = monotonic()
    def checkpoint():
        if monotonic()-started >= seconds:
            raise TimeoutError
    def finish(status, **items):
        return evidence(request, status, started, **items)

    def read(name, *, properties_only=False):
        checkpoint()
        relative = DATA[name].path
        expected = dict(request.versions)[relative]
        if file_version(relative) != expected:
            raise ValueError("source_version")
        if name == "indicators":
            with (ROOT / relative).open() as stream:
                result = list(csv.DictReader(stream))
        elif properties_only:
            result = list(geojson_properties(ROOT / relative))
        else:
            result = json.loads((ROOT / relative).read_bytes())["features"]
        if len(result) > 12_000 or file_version(relative) != expected:
            raise ValueError("source_version_or_size")
        used[relative] = expected
        return result

    used = {}
    q = text_key(request.question)
    rank_stops = lyon_district_stop_ranking(q)
    if not rank_stops and composition_spec(q):
        from independent_solver import solve

        try:
            check = solve(request.question, request.selected, request.previous, strategy=1)
            if check.status != "ok" or check.plan.kind != "compose":
                return finish("unsupported")
            if any(dict(request.versions).get(path) != digest for path, digest in check.versions.items()):
                return finish("unavailable")
            checkpoint()
            return finish("ok", intent="compose", areas=list(check.plan.areas), mode=check.plan.mode,
                          nodes=[], radius=0, datasets=check.versions, values=check.values,
                          composition=asdict(check.plan.composition), operands=check.detail,
                          method="Alternate source replay with SQLite indicator sums")
        except (ValueError, OSError, KeyError, ArithmeticError):
            return finish("unavailable")
    if unsupported_stop_constraint(q):
        return finish("unsupported", reason="Unsupported mode or service filter")
    if not rank_stops and re.search(r"\b(?:add|ajout\w*|travel time|temps de trajet|physical|wheelchair|accessible|pmr|near|within|highest|lowest|exactly|average|exclude|sauf|paris|marseille|lyon 1[0-9])\b", q):
        return finish("unsupported", reason="No distinct third method for this formulation or filter")
    try:
        indicators = read("indicators")
        ids = {row["iris_code"] for row in indicators}
        districts = {row["insee"] for row in indicators} | {"69123"}
        areas = tuple(dict.fromkeys(re.findall(r"\b\d{9}\b", q)))
        arrondissement = re.findall(r"\blyon(?: s)? ([1-9])(?:st|nd|rd|th|er|e|eme)?\b|\b([1-9])(?:st|nd|rd|th|er|e|eme)? arrondissement (?:of|de) lyon\b", q)
        if not areas and arrondissement:
            areas = tuple(dict.fromkeys("6938" + (a or b) for a, b in arrondissement))
        if not areas and re.search(r"\b(?:city of lyon|commune de lyon|ville de lyon|lyon city|69123)\b|\b(?:in|dans|a) lyon$", q):
            areas = ("69123",)
        if not areas and re.search(r"\b(?:first two|deux premier\w*|those two|their)\b", q):
            areas = (request.previous or request.selected)[:2]
        if not areas and re.search(r"\b(?:this iris|selected area|cet iris|selectionne)\b", q):
            areas = request.selected
        if not areas:
            names = {}
            for item in indicators:
                label = text_key(item["iris_name"])
                if len(label) > 4 and re.search(rf"\b{re.escape(label)}\b", q):
                    names.setdefault(label, set()).add(item["iris_code"])
            if names:
                best = names[max(names, key=len)]
                if len(best) != 1:
                    return finish("ambiguous", datasets=used)
                areas = tuple(best)
        if not set(areas) <= ids | districts:
            return finish("unknown", datasets=used)
        mode_words = mentioned_transport_modes(q)
        if len(mode_words) > 1:
            return finish("unsupported", datasets=used)
        mode = mode_words[0] if mode_words else "all"
        if rank_stops:
            mode = lyon_ranking_mode(q)
            ranking = ranking_spec(q)
            if mode is None or ranking is None:
                return finish("unsupported", datasets=used)
            areas = ("69123",)
        routes = tuple(dict.fromkeys("route:" + value.upper() for value in re.findall(r"\b(?:route|line|ligne) ([a-z]+\d+|[a-d])\b", q)))
        graph = bool(routes and re.search(r"\b(?:degree|degre|associations|neighbors|voisins|centrality)\b", q))
        if not areas and not graph and not re.search(r"\b(?:dataset|study area|perimetre|all iris)\b", q):
            return finish("unsupported", datasets=used)
        if re.search(r"\b(?:compare|comparer|versus)\b", q) and not graph and len(areas) < 2:
            return finish("unsupported", datasets=used)
        radius = re.search(r"\b(\d{1,4})\s*(?:m|meters?|metres?)\b", q)
        coverage = radius and re.search(r"\b(?:coverage|couverture|covered land)\b", q)
        density = re.search(r"\b(?:density|densite|per km2|par km2)\b", q)
        city_districts = {str(code) for code in range(69381, 69390)}
        scopes = tuple(sorted(city_districts)) if rank_stops else areas or (None,)
        groups = [set(row["iris_code"] for row in indicators if scope in (row["iris_code"], row["insee"])
                      or scope == "69123" and row["insee"] in city_districts)
                  if scope else ids for scope in scopes]
        values, identities = [], {}
        if coverage and re.search(r"\b(?:optim\w*|maximi\w*)\b", q):
            candidates = re.search(r"\b(?:candidates?|candidats?|ids) ((?:\d{1,14} )*\d{1,14})\b", q)
            budget = re.search(r"\b(?:budget(?: of| de)?|at most|au plus) (\d{1,2})\b", q)
            grid = re.search(r"\b(?:grid|grille) (\d{2,3})\b", q)
            if not candidates or not budget or len(areas) != 1:
                return finish("unsupported", datasets=used)
            candidates = tuple(candidates[1].split())
            grid = int(grid[1]) if grid else 100
            budget = int(budget[1])
            score, total, chosen = optimize_source(read("iris"), read("stops"), groups[0], candidates,
                                                   budget, int(radius[1]), grid, checkpoint)
            return finish("ok", intent="optimize", areas=list(areas), mode="all", nodes=[],
                          radius=int(radius[1]), datasets=used, method="Branch-and-bound with optimistic suffix coverage",
                          budget=budget, grid=grid, candidates=list(candidates), records={"chosen": list(chosen)},
                          assumptions="Candidate-only coverage of equally weighted grid centres.",
                          values=[{"value": score, "unit": "grid samples"}, {"value": total, "unit": "grid samples"}])
        if coverage and radius[1] not in {"300", "500"}:
            return finish("unsupported", datasets=used)
        if (coverage or density) and mode == "all" and not graph:
            kind = "coverage" if coverage else "density"
            numerator = f"covered_{radius[1]}m_km2" if coverage else "stops"
            for group in groups:
                selected = np.asarray([(float(row[numerator]), float(row["area_km2"])) for row in indicators
                                       if row["iris_code"] in group], dtype=np.longdouble)
                a, b = np.sum(selected, axis=0)
                values.append({"value": float(a/b * (100 if coverage else 1)),
                               "unit": "%" if coverage else "stop points/km²"})
            method = "NumPy extended precision column reduction"
        elif graph or re.search(r"\b(?:stop\w*|arret\w*|boarding point\w*)\b", q):
            lookup = {}
            if mode != "all" or graph:
                for name in ("bus", "tram", "rail"):
                    for p in read(name, properties_only=True):
                        if p.get("code_ligne") and p.get("famille_transport") in MODE_NAMES:
                            lookup.setdefault(p["code_ligne"].strip().upper(), set()).add(MODE_NAMES[p["famille_transport"]])
            stops = [f["properties"] for f in read("stops")]
            if any(p.get("id") is None for p in stops) or len({str(p["id"]) for p in stops}) != len(stops):
                return finish("duplicate_or_missing_ids", datasets=used)
            services = [set(re.findall(r"(?:^|,)\s*([^:,]+)", (p.get("desserte") or "").upper()))
                        for p in stops]
            services = [{code.strip() for code in row} for row in services]
            stop_ids = np.asarray([str(p["id"]) for p in stops])
            if graph:
                if len(routes) > 8 or any(len(lookup.get(route[6:], ())) != 1 for route in routes):
                    return finish("unsupported", datasets=used)
                incidence = np.asarray([[route[6:] in row for route in routes] for row in services], dtype=bool)
                kind, method = "graph", "Boolean route-stop incidence column sums"
                values = [{"value": int(count), "unit": "edges"} for count in incidence.sum(axis=0)]
                for i, route in enumerate(routes):
                    selected = stop_ids[incidence[:, i]]
                    identities[route] = {"sha256": stop_identity_digest(selected), "ids": sorted(selected.tolist())[:150]}
                areas = ()
            else:
                share = not rank_stops and bool(re.search(r"\b(?:share|proportion|percent\w*|part|fraction|pourcentage)\b", q))
                if share and (mode == "all" or len(groups) > 2):
                    return finish("unsupported", datasets=used)
                kind, method = ("share" if share else "count"), "NumPy boolean index intersection and population count"
                if rank_stops:
                    kind = "rank_stops"
                matched = np.asarray([mode == "all" or any(lookup.get(code) == {mode} for code in row)
                                      for row in services], dtype=bool)
                iris = np.asarray([str(p.get("iris_code")) for p in stops])
                for area, group in zip(scopes, groups):
                    inside = np.isin(iris, list(group)) if area else np.ones(len(stops), bool)
                    selected = stop_ids[inside & matched]
                    total, count = int(np.count_nonzero(inside)), len(selected)
                    values.append({"value": 100*count/total if share and total else None if share else count,
                                   "unit": "%" if share else "stop points"})
                    identities[str(area)] = {"sha256": stop_identity_digest(selected),
                                             "all_sha256": stop_identity_digest(stop_ids[inside]),
                                             "ids": sorted(selected.tolist())[:150], "total": total, "matched": count}
                if rank_stops and ranking.denominator == "all_modes":
                    scoped = stop_ids[np.isin(iris, list(set().union(*groups)))]
                    identities["ranking_denominator"] = {"value": len(scoped), "sha256": stop_identity_digest(scoped)}
        else:
            return finish("unsupported", datasets=used)
        checkpoint()
        return finish("ok", intent=kind, areas=list(areas), mode=mode, nodes=list(routes), radius=int(radius[1]) if coverage else 0,
                      datasets=used, values=values, records=identities, method=method,
                      **({"ranking": asdict(ranking)} if rank_stops else {}),
                      assumptions="Primary IRIS assignment and unique route-mode lookup; mode matches include multimodal points."
                                  if kind in {"count", "share", "rank_stops"} else "Use the source indicator area or recorded route memberships.")
    except TimeoutError:
        return finish("timeout", datasets=used)
    except (OSError, ValueError, KeyError, ArithmeticError):
        return finish("unavailable", datasets=used)

def optimize_source(iris, stops, group, candidates, budget, radius, grid, checkpoint):
    from shapely import contains_xy, transform, union_all
    from shapely.geometry import shape
    from spatial import forward

    if not (1 <= budget <= len(candidates) <= 12 and len(set(candidates)) == len(candidates)
            and 0 < radius <= 1000 and 50 <= grid <= 500):
        raise ValueError("optimization budget")
    region = union_all([transform(shape(f["geometry"]), forward) for f in iris
                        if str(f["properties"]["codeiris"]) in group])
    xmin, ymin, xmax, ymax = region.bounds
    if math.ceil((xmax-xmin)/grid)*math.ceil((ymax-ymin)/grid) > 6000:
        raise ValueError("grid budget")
    sites = {str(f["properties"]["id"]): transform(shape(f["geometry"]), forward) for f in stops
             if str(f["properties"]["id"]) in candidates}
    if set(sites) != set(candidates) or not all(region.covers(point) for point in sites.values()):
        raise ValueError("candidate geography")
    x, y = np.meshgrid(np.arange(xmin+grid/2, xmax, grid), np.arange(ymin+grid/2, ymax, grid))
    inside = contains_xy(region, x, y)
    x, y = x[inside], y[inside]
    if not 0 < len(x) <= 3000:
        raise ValueError("grid budget")
    masks = [(key, (x-point.x)**2 + (y-point.y)**2 <= radius**2) for key, point in sites.items()]
    masks.sort(key=lambda item: (-np.count_nonzero(item[1]), item[0]))
    empty = np.zeros(len(x), dtype=bool)
    suffix = [empty] * (len(masks)+1)
    for i in range(len(masks)-1, -1, -1):
        suffix[i] = suffix[i+1] | masks[i][1]
    best, chosen = -1, ()
    def search(index, covered, selected):
        nonlocal best, chosen
        checkpoint()
        score = int(np.count_nonzero(covered))
        if score > best:
            best, chosen = score, selected
        if index == len(masks) or len(selected) == budget or np.count_nonzero(covered | suffix[index]) <= best:
            return
        key, mask = masks[index]
        search(index+1, covered | mask, (*selected, key))
        search(index+1, covered, selected)
    search(0, empty, ())
    return best, len(x), chosen
