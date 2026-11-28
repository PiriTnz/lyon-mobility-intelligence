"""Compare a blind source analysis with executed primary evidence, fail closed on disagreement."""
from dataclasses import asdict
import math
import sqlite3
from time import monotonic

from analytical_tools import Executor
from assistant import Answer, localized
from data_catalog import DATA, file_version, stop_identity_digest
from independent_solver import CITY, optimization, solve, spatial_stop_count

MAX_RETRIES = 2
ABS_TOL = 1e-8
REL_TOL = 1e-10


def same(a, b, unit):
    if a is None or b is None:
        return a is None and b is None
    if type(a) not in (float, int) or type(b) not in (float, int):
        return False
    if unit in {"stop points", "edges", "grid samples", "sites"}:
        return a == b and int(a) == a
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def table_args(kind, area, mode="all", radius=0):
    if kind == "count":
        return {"dataset": "stops", "scope": [area] if area else [], "mode": mode,
                "measures": [{"op": "count"}]}
    measure = {"op": "density" if kind == "density" else "percent",
               "column": "stops" if kind == "density" else f"covered_{radius}m_km2", "other": "area_km2"}
    return {"dataset": "indicators", "scope": [area] if area else [], "measures": [measure]}


def optimize_args(plan):
    return {"area": plan.areas[0], "candidate_stop_ids": list(plan.candidates),
            "budget": plan.budget, "radius_m": plan.radius, "grid_m": plan.grid}


def district_ranking_args(mode):
    return {"dataset": "stops", "scope": ["69123"], "mode": mode, "join": "indicators",
            "group_by": ["indicators__insee"], "measures": [{"op": "count_distinct", "column": "id"}],
            "descending": True, "sort_measure": 0, "limit": len(CITY), "filters": []}


def graph_args(plan):
    return {"operation": "compare" if len(plan.nodes)>1 else "degree", "nodes": list(plan.nodes)}


def matching_table(entry, expected):
    if entry["tool"] != "analyze_table":
        return False
    a = entry["arguments"]
    if a.get("join") or a.get("group_by") or a.get("filters"):
        return False
    return all(([{k: v for k, v in measure.items() if v is not None} for measure in a[key]]
                if key == "measures" else a.get(key, "all" if key == "mode" else None)) == value
               for key, value in expected.items())


def first_cell(entry):
    return entry["rows"][0]["metrics"][0]


def selected_cells(answer, independent):
    plan = independent.plan
    entries = answer.analysis_evidence
    shown = {fact.id: fact for fact in answer.facts}
    verifiable = {}
    principal = []
    def use(cell, principal_result=True):
        verifiable[cell["ref"]] = cell
        if principal_result:
            principal.append(cell)

    def count_entry(scope, mode):
        args = table_args("count", scope, mode)
        for entry in entries:
            a = entry["arguments"]
            if matching_table(entry, args):
                identity = independent.detail.get(str(scope), {})
                expected = identity.get("matched_ids_sha256" if mode == plan.mode else "all_ids_sha256")
                if expected and a.get("stop_ids_sha256") != expected:
                    raise ValueError("stop record identities differ")
                return entry
            # A count of distinct non-null stop IDs is a stop-point count. An explicit
            # geographic equality can be equivalent only if it selected the same IDs.
            measures = [{k: v for k, v in measure.items() if v is not None}
                        for measure in a.get("measures", [])]
            if (entry["tool"] == "analyze_table" and a.get("dataset") == "stops" and a.get("mode") == mode
                    and not a.get("join") and not a.get("group_by")
                    and measures in ([{"op": "count"}], [{"op": "count_distinct", "column": "id"}])):
                filters = a.get("filters") or []
                canonical_scope = a.get("scope") == args["scope"] and not filters
                geographic_alias = (scope and not a.get("scope") and len(filters) == 1
                                    and filters[0].get("column") == ("insee" if len(scope) == 5 else "iris_code")
                                    and filters[0].get("op") == "eq" and filters[0].get("value") == scope)
                if canonical_scope:
                    identity = independent.detail.get(str(scope), {})
                    expected = identity.get("matched_ids_sha256" if mode == plan.mode else "all_ids_sha256")
                    if expected and a.get("stop_ids_sha256") != expected:
                        raise ValueError("stop record identities differ")
                    return entry
                if geographic_alias:
                    if mode == plan.mode:
                        expected_ids = independent.detail.get(str(scope), {}).get("matched_ids_sha256")
                    else:
                        expected_ids = independent.detail.get(str(scope), {}).get("all_ids_sha256")
                    if expected_ids and a.get("stop_ids_sha256") == expected_ids:
                        return entry
                    raise ValueError("geographic filter selected different stop identities from the independent scope")
            if (scope and entry["tool"] == "analyze_spatial" and a.get("operation") == "join"
                    and a.get("area") == scope and a.get("mode") == mode):
                cell = first_cell(entry)
                if not same(cell["value"], spatial_stop_count(scope, mode), "stop points"):
                    raise ValueError("projected spatial join disagrees with direct geographic membership")
                identity = independent.detail.get(str(scope), {})
                expected = identity.get("matched_ids_sha256" if mode == plan.mode else "all_ids_sha256")
                if expected and a.get("stop_ids_sha256") != expected:
                    raise ValueError("spatial join selected different stop identities")
                return entry
        return None

    if plan.kind == "rank_stops":
        target = district_ranking_args(plan.mode)
        if len(entries) != 1 or entries[0]["tool"] != "analyze_table":
            raise ValueError("Missing Lyon district ranking evidence")
        entry = entries[0]
        args = entry["arguments"]
        observed = {key: args[key] for key in target}
        observed["measures"] = [{key: value for key, value in spec.items() if value is not None}
                                for spec in args["measures"]]
        if observed != target:
            raise ValueError("District ranking scope, filter or calculation differs")
        groups = {row["group"][0]: row for row in entry["rows"] if len(row["group"]) == 1}
        if len(groups) != len(entry["rows"]) or not groups.keys() <= CITY:
            raise ValueError("Invalid Lyon district grouping")
        empty_digest = stop_identity_digest(())
        for code in sorted(CITY):
            row = groups.get(code)
            digest = row["stop_ids_sha256"] if row else empty_digest
            if digest != independent.detail[code]["matched_ids_sha256"]:
                raise ValueError("District stop record identities differ")
            if row:
                use(row["metrics"][0])
            else:
                principal.append({"value": 0, "unit": "stop points", "ref": None})
    elif plan.kind in {"count", "coverage", "density"}:
        for scope in plan.areas or (None,):
            expected = table_args(plan.kind, scope, plan.mode, plan.radius)
            entry = (count_entry(scope, plan.mode) if plan.kind == "count" else
                     next((e for e in entries if matching_table(e, expected)), None))
            if entry is None and scope and plan.kind == "coverage":
                entry = next((e for e in entries if e["tool"] == "analyze_spatial"
                              and e["arguments"].get("operation") == "coverage"
                              and e["arguments"].get("area") == scope
                              and e["arguments"].get("radius_m") == plan.radius
                              and e["arguments"].get("mode") == "all"
                              and e["arguments"].get("point") is None), None)
            if entry is None:
                raise ValueError("geographic scope, filters, dataset or calculation differs")
            use(first_cell(entry))
    elif plan.kind == "share":
        scope = (plan.areas or (None,))[0]
        numerator = count_entry(scope, plan.mode)
        denominator = count_entry(scope, "all")
        if numerator is None or denominator is None:
            raise ValueError("share requires scoped assigned-stop numerator and denominator")
        n, d = first_cell(numerator), first_cell(denominator)
        details = independent.detail[str(scope)]
        if not same(n["value"], details["matched"], "stop points") or not same(d["value"], details["total"], "stop points"):
            raise ValueError("share input counts differ")
        use(n, False)
        use(d, False)
        entry = next((e for e in entries if e["tool"] == "calculate" and
                      e["arguments"] == {"operation": "percent", "left": n["ref"], "right": d["ref"]}), None)
        if entry is None:
            raise ValueError("percentage formula or operands differ")
        use(first_cell(entry))
    elif plan.kind == "graph":
        entry = next((e for e in entries if e["tool"] == "analyze_graph" and
                      not e["arguments"]["membership"] and e["arguments"]["operation"] in {"degree", "compare"}
                      and e["arguments"]["nodes"] == list(plan.nodes)), None)
        if entry is None or [row["group"][0] for row in entry["rows"]] != list(plan.nodes):
            raise ValueError("graph view or node scope differs")
        for row in entry["rows"]:
            use(row["metrics"][0])
            degree, centrality = row["metrics"]
            value = degree["value"] / max(1, independent.detail["node_count"] - 1)
            if centrality["unit"] != "ratio" or not same(centrality["value"], value, "ratio"):
                raise ValueError("graph centrality denominator or unit differs")
            use(centrality, False)
    elif plan.kind == "optimize":
        expected = optimize_args(plan)
        entry = next((e for e in entries if e["tool"] == "optimize_coverage" and all(
            e["arguments"].get(k) == v if k != "candidate_stop_ids" else
            sorted(e["arguments"].get(k, [])) == sorted(v) for k, v in expected.items())), None)
        if entry is None:
            raise ValueError("optimization constraints or candidate set differs")
        proof = entry["arguments"]["formulation"]
        if proof.get("model") != "max_coverage" or proof.get("status") != "optimal" or proof.get("feasible") is not True:
            raise ValueError("optimization assumptions, feasibility or solver status differs")
        sites = proof.get("selected_sites", [])
        if len(sites) > plan.budget or len(sites) != len(set(sites)) or not set(sites) <= set(plan.candidates):
            raise ValueError("infeasible selected sites")
        score, n, best, score_sites, area_sites = optimization(plan)
        objective = score_sites(sites)
        if objective != score:
            raise ValueError("selected sites do not attain the independent optimum")
        metrics = entry["rows"][0]["metrics"]
        for cell, value, unit in zip(metrics[2:], [100*objective/n, area_sites(sites), len(sites)], ["%", "%", "sites"]):
            if cell["unit"] != unit or not same(cell["value"], value, unit):
                raise ValueError("selected-site objective, polygon area or unit differs")
            use(cell, False)
        for cell in metrics[:2]:
            use(cell)
    if not shown or not set(shown) <= set(verifiable):
        raise ValueError("answer contains evidence outside the independent result")
    if not all(cell["ref"] is None or cell["ref"] in shown for cell in principal):
        # For optimization, presenting only percent/polygon is acceptable after objective checks.
        if plan.kind != "optimize":
            raise ValueError("answer omits requested evidence")
    for token, fact in shown.items():
        cell = verifiable[token]
        if fact.unit != cell["unit"] or not same(fact.value, cell["value"], cell["unit"]):
            raise ValueError("presented number or unit differs from execution")
    return principal


def compare(answer, independent):
    if independent.status != "ok":
        return [] if answer.status == "clarification_or_unsupported" and not answer.facts else [
            f"independent interpretation: {independent.status}"]
    versions = {}
    for entry in answer.analysis_evidence:
        names = {item.path for item in DATA.values()}
        required = {path.split(" + ", 1)[0] for path in entry.get("files", [])} & names
        if (entry["arguments"].get("area") or entry["arguments"].get("scope")
                or entry["arguments"].get("stop_geography_filter")):
            required.add(DATA["indicators"].path)
        if required - entry.get("versions", {}).keys():
            return ["missing dataset versions for executed evidence"]
        for path, digest in entry.get("versions", {}).items():
            try:
                if file_version(path) != digest:
                    return [f"dataset version differs from pinned sources: {path}"]
            except (ValueError, OSError):
                return ["unavailable dataset version"]
            if path in versions and versions[path] != digest:
                return [f"dataset version changed: {path}"]
            versions[path] = digest
    missing_sources = []
    for path, digest in independent.versions.items():
        if path == "phase2/iris_indicators.csv" and not independent.plan.areas and independent.plan.kind in {"count", "share"}:
            continue
        if path not in versions:
            missing_sources.append(path)
        elif versions[path] != digest:
            return [f"dataset version differs from independent sources: {path}"]
    try:
        cells = selected_cells(answer, independent)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        return [str(exc)]
    if missing_sources:
        return [f"required source missing from dataset selection: {path}" for path in missing_sources]
    if len(cells) != len(independent.values):
        return ["requested result dimensions differ"]
    issues = []
    for index, (primary, second) in enumerate(zip(cells, independent.values), 1):
        if primary["unit"] != second["unit"]:
            issues.append(f"row {index}: unit {primary['unit']} != {second['unit']}")
        elif not same(primary["value"], second["value"], second["unit"]):
            issues.append(f"row {index}: {primary['value']} != {second['value']} {second['unit']}")
    return issues


def recompute(store, plan, language):
    from gemini_agent import Presentation, render
    executor = Executor(store)
    if plan.kind == "rank_stops":
        executor.run("analyze_table", district_ranking_args(plan.mode))
        refs = ["e1"]
    elif plan.kind in {"count", "density", "coverage"}:
        for area in plan.areas or (None,):
            executor.run("analyze_table", table_args(plan.kind, area, plan.mode, plan.radius))
        refs = [f"e{i}" for i in range(1, len(executor.evidence)+1)]
    elif plan.kind == "share":
        area = (plan.areas or (None,))[0]
        executor.run("analyze_table", table_args("count", area, plan.mode))
        executor.run("analyze_table", table_args("count", area))
        executor.run("calculate", {"operation":"percent", "left":"e1r1m0", "right":"e2r1m0"})
        refs = ["e3", "e1", "e2"]
    elif plan.kind == "graph":
        output = executor.run("analyze_graph", graph_args(plan))
        refs = [row["metrics"][0]["ref"] for row in output["rows"]]
    else:
        executor.run("optimize_coverage", optimize_args(plan))
        refs = ["e1"]
    result = render(executor, Presentation(refs=refs), language, {})
    return result.model_copy(update={"backend": localized(language, "Recalcul déterministe", "Deterministic recomputation")})


def clean_solve(question, selected, previous, strategy=0):
    started = monotonic()
    try:
        result = solve(question, selected, previous, strategy)
        result.runtime_s = round(monotonic()-started, 6)
        return result
    except (ValueError, ArithmeticError, OSError, KeyError, sqlite3.Error) as exc:
        from independent_solver import Check, Plan
        return Check(Plan("unavailable"), "independent source solver", "unavailable", [], [], {},
                     {"reason": type(exc).__name__})


def verify_answer(question, store, selected, previous, independent, answer, language):
    detail = {"status": "outside_scope", "question": question, "independent": asdict(independent),
              "primary_status": answer.status, "attempts": []}
    if independent.status in {"unsupported", "unavailable"}:
        if answer.facts:
            from third_solver import freeze, solve_blind
            try:
                detail["third"] = solve_blind(freeze(question, selected, previous))
            except (OSError, ValueError):
                detail["third"] = {"status": "unavailable"}
        detail["status"] = "unsupported" if not answer.facts else "insufficient"
        return answer.model_copy(update={"verification": detail})
    issues = compare(answer, independent)
    detail["attempts"].append({"strategy": independent.strategy, "issues": issues})
    if not issues:
        detail["status"] = "verified" if independent.status == "ok" else "clarification_consistent"
        return answer.model_copy(update={"verification": detail})

    from adjudicator import adjudicate
    return adjudicate(question, store, selected, previous, independent, answer, language, detail,
                      compare=compare, same=same, retry_source=clean_solve, recompute=recompute,
                      max_retries=MAX_RETRIES)
