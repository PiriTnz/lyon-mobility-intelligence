"""Build independent GIS expectations, exercise the app, and optionally test live Render.

Run local: python scripts/evaluate-multi-agent.py
Run authorized production pilot: python scripts/evaluate-multi-agent.py --production --output pilot.json
The pilot uses one browser session, at most five questions and 13 seconds between starts.
Install Playwright separately for production testing. No key is read by the pilot.
"""
import argparse
import asyncio
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODES = {"BUS": "bus", "TRA": "tram", "MET": "metro", "FUN": "funicular"}
LAYERS = ("stops", "bus", "tram", "metro_funicular", "iris", "iris_ge", "stations", "pedestrian_planning")
PRODUCTION = "https://lyon-mobility-intelligence.onrender.com"


def inputs():
    def case(key, question, locale="en", operation="count", scope=(), mode="all", **extras):
        return {"id": key, "question": question, "locale": locale, "operation": operation,
                "scope": list(scope), "mode": mode, **extras}

    cases = [case("tram-7-fr", "Combien y a-t-il de points d’arrêt de tramway dans le 7ᵉ arrondissement de Lyon ?",
                  "fr", scope=["69387"], mode="tram")]
    for mode, districts in {"bus": (1, 3, 7, 9), "tram": (2, 3, 5, 8, 9),
                            "metro": (1, 2, 4, 6, 8), "funicular": (2, 5, 7, 9)}.items():
        for district in districts:
            french = district % 2 == 0
            word = {"metro": "métro", "funicular": "funiculaire"}.get(mode, mode) if french else mode
            q = (f"Combien de points d’arrêt de {word} dans Lyon {district} ?" if french else
                 f"How many distinct {word} stop-point IDs are recorded in Lyon {district}?")
            cases.append(case(f"{mode}-{district}", q, "fr" if french else "en",
                              scope=[f"6938{district}"], mode=mode))
    cases.extend([
        case("all-9", "How many distinct stop-point IDs are recorded in Lyon 9?", scope=["69389"]),
        case("lyon-city", "How many distinct tram stops are in Lyon?", scope=["69123"], mode="tram"),
        case("iris-explicit", "Combien de points d’arrêt de bus dans IRIS 690030000 ?", "fr", scope=["690030000"], mode="bus"),
        case("selected", "How many bus stops are in this selected IRIS?", scope=["690030000"], mode="bus", selected=["690030000"]),
        case("scope-precedence", "How many tram stops are in Lyon 7?", scope=["69387"], mode="tram", selected=["69388"]),
        case("earlier-context", "How many metro stops are in those two areas?", scope=["69382", "69383"], mode="metro", previous=["69382", "69383"]),
        case("study", "How many distinct stop-point IDs are recorded in the dataset?"),
        case("tram-share", "What percentage of stop points in Lyon 7 have a tram service?", operation="share", scope=["69387"], mode="tram"),
        case("metro-share", "Quel pourcentage des points d’arrêt à Lyon 2 a un métro ?", "fr", operation="share", scope=["69382"], mode="metro"),
        case("density", "What is the stop density in Lyon 3?", operation="density", scope=["69383"]),
        case("coverage", "Quelle est la couverture à 500 m de Lyon 7 ?", "fr", operation="coverage", scope=["69387"], radius_m=500),
        case("degree", "What is the degree of route T4 in the stop association graph?", operation="graph", nodes=["route:T4"]),
        case("unknown-iris", "How many tram stops are in IRIS 999999999?", operation="withhold"),
        case("outside-lyon", "How many tram stops are in Paris?", operation="withhold"),
        case("mixed-mode", "Combien de points d’arrêt de tram et bus à Lyon 7 ?", "fr", operation="withhold"),
        case("unknown-mode", "How many train stops are in Lyon 7?", operation="withhold"),
        case("no-scope", "How many tram stops are there?", operation="withhold"),
        case("pmr", "How many accessible tram stops are in Lyon 7?", operation="withhold"),
        case("missing", "Combien d’arrêts de mode inconnu à Lyon 7 ?", "fr", operation="withhold"),
        case("travel-time", "What is the travel time by tram between Lyon 7 and Lyon 3?", operation="withhold"),
        case("time-filter", "How many weekday bus stops are in Lyon 7?", operation="withhold"),
        case("physical", "How many physical metro stations are there in Lyon 7?", operation="withhold"),
        case("unknown-district", "How many tram stops are in Lyon 12?", operation="withhold"),
        case("ambiguous", "Combien de points d’arrêt de bus dans ce quartier ?", "fr", operation="withhold"),
        case("unsupported-coverage", "What is the coverage within 750 m in Lyon 7?", operation="withhold"),
        case("conflicting-scope", "How many tram stops are in Lyon 7, excluding Lyon 8?", operation="withhold"),
    ])
    return cases


def source_data():
    from shapely.geometry import shape
    from shapely.strtree import STRtree

    features = {}
    audit = {}
    for name in LAYERS:
        path = ROOT / "processed" / f"{name}.geojson"
        raw = path.read_bytes()
        rows = json.loads(raw)["features"]
        features[name] = rows
        fields = defaultdict(set)
        for feature in rows:
            for key, value in feature["properties"].items():
                fields[key].add(type(value).__name__)
        audit[name] = {"rows": len(rows), "sha256": hashlib.sha256(raw).hexdigest(),
                       "fields": {key: sorted(values) for key, values in fields.items()},
                       "geometry": sorted({row["geometry"]["type"] for row in rows})}
    boundaries = [shape(row["geometry"]) for row in features["iris"]]
    properties = [row["properties"] for row in features["iris"]]
    tree = STRtree(boundaries)
    districts = {str(row["codeiris"]): str(row["insee"]) for row in properties}
    routes = defaultdict(set)
    for layer in ("bus", "tram", "metro_funicular"):
        for row in features[layer]:
            route = row["properties"]
            routes[str(route["code_ligne"]).strip().upper()].add(MODES[route["famille_transport"]])
    def services(value):
        return {entry.split(":", 1)[0].strip().upper() for entry in (value or "").split(",")} - {""}
    stops = []
    mismatch = ambiguous = 0
    for feature in features["stops"]:
        p = feature["properties"]
        located = tree.query(shape(feature["geometry"]), predicate="covered_by")
        ambiguous += len(located) > 1
        code = str(properties[int(located[0])]["codeiris"]) if len(located) == 1 else None
        mismatch += code != (str(p["iris_code"]) if p["iris_code"] is not None else None)
        codes = services(p.get("desserte"))
        modes = set().union(*(routes[route] for route in codes if len(routes.get(route, ())) == 1))
        stops.append((str(p["id"]), code, codes, modes))
    path = ROOT / "phase2/iris_indicators.csv"
    with path.open() as stream:
        indicators = list(csv.DictReader(stream))
    audit["iris_indicators"] = {"rows": len(indicators), "fields": list(indicators[0]),
                                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    audit["summary"] = {
        "administrative_units": len(set(districts.values())),
        "arrondissements": sorted(set(districts.values()) & {str(i) for i in range(69381, 69390)}),
        "iris_bounds_wgs84": [float(x) for x in tree.geometries[0].bounds] if len(boundaries) == 1 else
        [float(min(p.bounds[0] for p in boundaries)), float(min(p.bounds[1] for p in boundaries)),
         float(max(p.bounds[2] for p in boundaries)), float(max(p.bounds[3] for p in boundaries))],
        "unique_stop_ids": len({s[0] for s in stops}), "stop_rows_without_iris": sum(s[1] is None for s in stops),
        "recomputed_iris_assignment_mismatches": mismatch, "ambiguous_spatial_matches": ambiguous,
        "no_unique_known_mode": sum(not s[3] for s in stops),
        "mode_membership_counts": dict(Counter(m for s in stops for m in s[3])),
        "unique_route_codes": len(routes), "ambiguous_route_codes": sorted(k for k, v in routes.items() if len(v) > 1),
        "station_access_unique_station_ids": len({f["properties"].get("id_station") for f in features["stations"]}),
        "stop_pmr": dict(Counter(row["properties"].get("pmr_status_normalized") or "unknown"
                                  for row in features["stops"])),
    }
    return stops, districts, indicators, audit


def expected(case, stops, districts, indicators):
    op = case["operation"]
    if op == "withhold":
        return {"values": [], "units": []}
    if op == "graph":
        values = [len({row[0] for row in stops if node[6:] in row[2]}) for node in case["nodes"]]
        return {"values": values, "units": ["edges"] * len(values)}
    values, units, identities = [], [], {}
    for area in case["scope"] or [None]:
        def in_area(code):
            return area is None or code == area or districts.get(code) == area or (
                area == "69123" and districts.get(code, "") in {str(i) for i in range(69381, 69390)})
        if op in {"count", "share"}:
            scoped = [row for row in stops if in_area(row[1])]
            ids = {row[0] for row in scoped if case["mode"] == "all" or case["mode"] in row[3]}
            identities[str(area)] = hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()
            values.append(len(ids) if op == "count" else 100 * len(ids) / len({row[0] for row in scoped}))
            units.append("stop points" if op == "count" else "%")
            if op == "share":
                values.extend([len(ids), len({row[0] for row in scoped})])
                units.extend(["stop points", "stop points"])
        else:
            selected = [row for row in indicators if in_area(row["iris_code"])]
            field = "stops" if op == "density" else f"covered_{case['radius_m']}m_km2"
            scale = 1 if op == "density" else 100
            values.append(scale * math.fsum(float(row[field]) for row in selected) /
                          math.fsum(float(row["area_km2"]) for row in selected))
            units.append("stop points/km²" if op == "density" else "%")
    result = {"values": values, "units": units}
    if identities:
        result["stop_id_digests"] = identities
    return result


def compare(case, report):
    facts = report["gis_result"]
    values = [fact["value"] for fact in facts]
    units = [fact["unit"] for fact in facts]
    truth = case["expected"]
    plan = report["validated_parameters"]
    expected_plan = None if case["operation"] == "withhold" else plan_target(case)
    parameters_match = (plan is None if expected_plan is None else
                        bool(plan and all(plan[k] == v for k, v in expected_plan.items())))
    expected_ids = truth.get("stop_id_digests", {})
    detail = report["independent_verification"].get("source_solver", {}).get("detail", {})
    actual_ids = {area: detail.get(area, {}).get("matched_ids_sha256") for area in expected_ids}
    return {"id": case["id"], "expected": truth, "actual": {"values": values, "units": units},
            "pass": parameters_match and expected_ids == actual_ids and
            units == truth["units"] and len(values) == len(truth["values"]) and
            all(isinstance(a, (int, float)) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
                for a, b in zip(values, truth["values"])),
            "validated_parameters": plan, "parameters_match": parameters_match,
            "stop_id_digests": actual_ids,
            "verification": report["independent_verification"].get("status"),
            "consensus": report["consensus_status"], "resolution": report["resolution"],
            "timing_s": report["execution_times_s"]}


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def plan_for_case(case):
    from consensus import AnalysisPlan, OPERATIONS

    op = case["operation"]
    dataset, aggregation, unit = OPERATIONS[op]
    return AnalysisPlan(operation=op, dataset=dataset, aggregation=aggregation, unit=unit,
                        scope=case["scope"], mode=case["mode"], radius_m=case.get("radius_m", 0),
                        nodes=case.get("nodes", [])).model_dump()


def plan_target(case):
    operation = case["operation"]
    dataset, aggregation, unit = {
        "count": ("stops", "distinct_count", "stop points"),
        "share": ("stops", "percent_of_total", "%"),
        "density": ("indicators", "ratio_of_sums", "stop points/km²"),
        "coverage": ("indicators", "ratio_of_sums", "%"),
        "graph": ("network", "degree", "edges"),
    }[operation]
    return {"operation": operation, "scope": sorted(case["scope"]), "mode": case["mode"],
            "dataset": dataset, "aggregation": aggregation, "unit": unit, "filters": [],
            "radius_m": case.get("radius_m", 0), "nodes": case.get("nodes", [])}


def integrity(report):
    payload = {k: v for k, v in report.items() if k != "sha256"}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest() == report["sha256"]


def analyze(case, store, **kwargs):
    from consensus import run_analysis

    _, report = run_analysis(case["question"], store, case.get("selected", []), case.get("previous", []),
                             case["locale"], cloud=True, local_reviews=True, llm_first=False, **kwargs)
    assert integrity(report)
    return report


def reliability(cases, store):
    from assistant import GeminiBudget
    from gemini_agent import GeminiTiming
    from provider_io import ProviderDeadline
    import independent_solver

    chosen = next(c for c in cases if c["id"] == "tram-7-fr")
    correct = plan_for_case(chosen)
    wrong_mode = dict(correct, mode="bus")
    wrong_scope = dict(correct, scope=["69388"])

    def http(code):
        return HTTPError("https://example.invalid", code, "", {}, BytesIO(b"{}"))

    def exercise(name, turns, check, case=chosen):
        queue = deque(turns)
        calls = 0

        def transport(model, key, payload, timeout):
            nonlocal calls
            calls += 1
            item = queue.popleft()
            if isinstance(item, Exception):
                raise item
            text = item if isinstance(item, str) else json.dumps(item)
            return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

        report = analyze(case, store, provider={"key": "fixture", "model": "gemini-2.5-flash-lite",
                         "session_requests": deque(), "budget": GeminiBudget(), "transport": transport,
                         "timing": GeminiTiming(retries=0)},
                         reviewer=lambda *_: (_ for _ in ()).throw(AssertionError("Ollama invoked in cloud")))
        return {"name": name, "pass": bool(check(report)), "transport_calls": calls,
                "agents": [{"status": r["status"], "attempts": r["attempts"], "error": r.get("error")}
                           for r in report["gemini_plans"]],
                "scope": (report["validated_parameters"] or {}).get("scope"),
                "mode": (report["validated_parameters"] or {}).get("mode"),
                "disagreements": report["disagreements"], "consensus": report["consensus_status"],
                "resolution": report["resolution"], "values": [f["value"] for f in report["gis_result"]],
                "reviewers": report["local_reviews"], "timing_s": report["execution_times_s"]}

    def verified(r):
        return compare(chosen, r)["pass"] and all(x["status"] == "skipped" for x in r["local_reviews"])

    rows = [
        exercise("wrong mode majority", [wrong_mode, wrong_mode, correct],
                 lambda r: verified(r) and r["resolution"] == "resolved_by_gis" and "mode" in r["disagreements"]),
        exercise("unanimous wrong scope", [wrong_scope] * 3,
                 lambda r: verified(r) and r["resolution"] == "resolved_by_gis" and "scope" in r["disagreements"]),
        exercise("three-way disagreement", [wrong_scope, wrong_mode, correct],
                 lambda r: verified(r) and r["consensus_status"] == "complete_disagreement"),
        exercise("provider timeout", [ProviderDeadline("fixture")], verified),
        exercise("provider quota", [http(429)], verified),
        exercise("provider unavailable", [http(503)], verified),
        exercise("invalid JSON retries", ["invalid", "invalid", correct, correct],
                 lambda r: verified(r) and r["gemini_plans"][0]["status"] == "unavailable"),
        exercise("numerical claim rejected by schema",
                 [dict(correct, answer_count=1), dict(correct, answer_count=1), correct, correct],
                 lambda r: verified(r) and r["gemini_plans"][0]["status"] == "unavailable"),
        exercise("recovery following failed providers", [correct] * 3,
                 lambda r: verified(r) and r["consensus_status"] == "consensus"),
    ]
    with patch("consensus.solve_blind", return_value={"status": "unavailable"}):
        rows.append(exercise("blind verifier unavailable on disputed plans", [correct, wrong_scope, wrong_mode],
                             lambda r: not r["gis_result"] and r["resolution"] == "unresolved"))
    city = next(c for c in cases if c["id"] == "lyon-city")
    rows.append(exercise("city scope independently rechecked after wrong district majority",
                         [correct, correct, plan_for_case(city)],
                         lambda r: compare(city, r)["pass"] and r["resolution"] == "resolved_by_gis", case=city))
    records = independent_solver.records
    with patch.object(independent_solver, "records", side_effect=lambda layer: (
               (*records(layer), next(f for f in records(layer) if str(f["properties"]["id"]) == "32104"))
               if layer == "stops" else records(layer))):
        report = analyze(chosen, store)
    rows.append({"name": "synthetic duplicate source stop ID", "pass": not report["gis_result"],
                 "resolution": report["resolution"], "values": [f["value"] for f in report["gis_result"]],
                 "fixture": "Exact duplicate of one in-scope stop ID injected in memory into one verifier"})
    from assistant import GeminiLimit
    budget = GeminiBudget()
    session = deque()
    admitted = []
    with patch("assistant.monotonic", side_effect=[20, 40, 60, 80, 100, 120, 701]):
        for _ in range(7):
            try:
                budget.reserve(session)
                admitted.append(True)
            except GeminiLimit:
                admitted.append(False)
    rows.append({"name": "real application session limiter and window recovery", "admissions": admitted,
                 "pass": admitted == [True, True, True, True, True, False, True]})
    return rows


def production(cases, output, limit):
    from playwright.sync_api import sync_playwright
    from urllib.request import urlopen

    order = ("tram-7-fr", "bus-3", "metro-6", "funicular-5", "coverage")
    index = {c["id"]: c for c in cases}
    results = []
    with urlopen(PRODUCTION + "/_stcore/health", timeout=30) as response:
        health = response.status
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(accept_downloads=True)
        page.set_default_timeout(90000)
        page.goto(PRODUCTION, wait_until="domcontentloaded", timeout=45000)
        chat = page.locator('[data-testid="stChatInput"] textarea')
        chat.wait_for(timeout=120000)
        page.get_by_text("Gemini activé.", exact=False).wait_for(timeout=120000)
        last = 0
        termination = "bounded_live_sample_completed"
        for key in order[:limit]:
            case = index[key]
            sleep(max(0, 13 - (monotonic()-last)))
            last = monotonic()
            chat.fill(case["question"])
            chat.press("Enter")
            try:
                page.locator('[data-testid="stChatMessage"]').nth(2*len(results)+1).wait_for(timeout=100000)
                page.get_by_text("Stop", exact=True).wait_for(state="hidden", timeout=100000)
                with page.expect_download() as event:
                    page.get_by_role("button", name="Télécharger le rapport JSON").click()
                report = json.loads(Path(event.value.path()).read_bytes())
                assert report["question"] == case["question"] and integrity(report)
            except Exception as exc:
                results.append({"id": key, "error_category": type(exc).__name__})
                termination = "browser_or_report_failure"
                break
            result = compare(case, report)
            result["ui_seconds"] = monotonic() - last
            result["agents"] = []
            target = plan_target(case)
            for row in report["gemini_plans"]:
                plan = row["plan"]
                score_fields = ("operation", "scope", "mode", "dataset", "aggregation", "unit", "filters", "radius_m", "nodes")
                accuracy = bool(plan and all(plan[f] == target[f] for f in score_fields))
                result["agents"].append({**row, "correct": accuracy,
                                         "wrong_fields": [f for f in score_fields if plan and plan[f] != target[f]]})
            result["integrity"] = True
            result["disagreements"] = report["disagreements"]
            result["reviews"] = report["local_reviews"]
            results.append(result)
            write_json(output, {"environment": PRODUCTION, "health": health, "cases": results,
                                "termination": "running"})
            print(key, result["pass"], result["consensus"], flush=True)
            if not result["pass"] or any(row["status"] != "ok" or row["attempts"] != 1 for row in result["agents"]):
                termination = "stop_on_error_retry_or_wrong_gis"
                break
        browser.close()
    write_json(output, {"environment": PRODUCTION, "health": health, "cases": results,
                        "termination": termination})


def concurrent_sessions(cases, app_python):
    from playwright.async_api import async_playwright
    from urllib.error import URLError
    from urllib.request import urlopen

    async def browse(url):
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                async def session(case):
                    context = await browser.new_context(accept_downloads=True)
                    try:
                        page = await context.new_page()
                        page.set_default_timeout(60000)
                        await page.goto(url, wait_until="domcontentloaded")
                        chat = page.locator('[data-testid="stChatInput"] textarea')
                        await chat.wait_for()
                        await page.get_by_text("Stop", exact=True).wait_for(state="hidden")
                        started = monotonic()
                        await chat.fill(case["question"])
                        await chat.press("Enter")
                        await page.locator('[data-testid="stChatMessage"]').nth(1).wait_for()
                        async with page.expect_download() as event:
                            await page.get_by_role("button", name="Télécharger le rapport JSON").click()
                        download = await event.value
                        report = json.loads(Path(await download.path()).read_bytes())
                        assert report["question"] == case["question"] and integrity(report)
                        return {**compare(case, report), "ui_seconds": monotonic()-started}
                    finally:
                        await context.close()
                return await asyncio.gather(*(session(case) for case in cases), return_exceptions=True)
            finally:
                await browser.close()

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = {**os.environ, "TCL_MODE": "cloud", "GEMINI_API_KEY": "",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with TemporaryDirectory(prefix="lyon-evaluation-") as temp, (Path(temp) / "server.log").open("wb") as log:
        process = subprocess.Popen([app_python, "-m", "streamlit", "run", "dashboard.py",
                                    "--server.address=127.0.0.1", f"--server.port={port}",
                                    "--server.enableWebsocketCompression=true"],
                                   cwd=ROOT, env=env, stdout=log, stderr=log)
        try:
            deadline = monotonic() + 20
            while process.poll() is None and monotonic() < deadline:
                try:
                    with urlopen(url + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except URLError:
                    sleep(.2)
            else:
                raise RuntimeError("Loopback Streamlit did not start")
            started = monotonic()
            results = asyncio.run(browse(url))
            elapsed = monotonic()-started
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
        logs = (Path(temp) / "server.log").read_text()
    peak = max((float(value) for value in re.findall(r"peak_rss_mib=(\d+\.\d+)", logs)), default=None)
    results = [value if isinstance(value, dict) else {"id": case["id"], "pass": False,
               "error_category": type(value).__name__} for case, value in zip(cases, results)]
    return {"workers": len(cases), "count": len(cases), "passed": sum(row["pass"] for row in results),
            "wall_s": elapsed, "peak_server_rss_mib": peak, "cases": results,
            "note": "Independent Chromium contexts against one local cloud-mode process; Gemini disabled"}


def combine(paths, unscored_submissions):
    before, after, live, browser = [json.loads(path.read_text()) for path in paths]
    assert before["git_head"] == after["git_head"] and before["source_audit"] == after["source_audit"]
    rows = [r for r in live["cases"] if "agents" in r]
    agents = [agent for row in rows for agent in row["agents"]]

    def latency(values):
        return {"min": min(values), "median": median(values), "max": max(values)} if values else None

    live["git_head"] = before["git_head"]
    live["unscored_submissions"] = unscored_submissions
    live["metrics"] = {
        "scored_questions": len(rows), "gis_correct": sum(r["pass"] for r in rows),
        "unanimous_agreement": sum(r["consensus"] == "consensus" for r in rows),
        "disagreement": sum(r["consensus"] in {"partial_disagreement", "complete_disagreement"} for r in rows),
        "correct_unanimous": sum(r["consensus"] == "consensus" and all(a["correct"] for a in r["agents"]) for r in rows),
        "independent_corrections": sum(r["resolution"] == "resolved_by_gis" or r["verification"] == "corrected_verified"
                                       for r in rows),
        "provider_attempts_in_retained_reports": sum(a["attempts"] for a in agents),
        "provider_errors": [a["error"] for a in agents if a.get("error")],
        "invalid_json_or_schema_reported": sum("json" in (a.get("error") or "").lower() for a in agents),
        "numerical_claims_in_accepted_plans": sum(bool(a["plan"] and ({"value", "answer", "answer_count"} & a["plan"].keys()))
                                                 for a in agents),
        "raw_provider_payloads_observed": False,
        "scope_errors": sum("scope" in a["wrong_fields"] for a in agents),
        "agents": {label: {"plans": sum(a["agent"] == label for a in agents),
                          "correct": sum(a["agent"] == label and a["correct"] for a in agents),
                          "latency_s": latency([a["seconds"] for a in agents if a["agent"] == label])}
                   for label in "ABC"},
        "server_latency_s": latency([r["timing_s"]["total"] for r in rows]),
        "browser_latency_s": latency([r["ui_seconds"] for r in rows]),
    }
    return {"deployed_code_local_baseline": {k: v for k, v in before.items() if k != "source_audit"},
            "patched_worktree_local": {k: v for k, v in after.items() if k != "source_audit"},
            "source_audit": after["source_audit"], "production_live": live, "local_browser_concurrent": browser}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--local-browser", action="store_true")
    parser.add_argument("--app-python", default=sys.executable)
    parser.add_argument("--archive-revision", help="Git SHA of an extracted baseline archive")
    parser.add_argument("--merge", nargs=4, type=Path, metavar=("BASELINE", "PATCHED", "LIVE", "BROWSER"))
    parser.add_argument("--unscored-live-submissions", type=int, default=0)
    parser.add_argument("--limit", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cold", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.merge:
        write_json(args.output or ROOT / "EVALUATION_RESULTS.json",
                   combine(args.merge, args.unscored_live_submissions))
        return
    if args.cold:
        from resource import RUSAGE_SELF, getrusage

        started = monotonic()
        from assistant import FactStore

        case = inputs()[0]
        report = analyze(case, FactStore())
        peak = getrusage(RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
        print(json.dumps({"seconds": monotonic()-started, "peak_rss_mib": peak,
                          "value": report["gis_result"][0]["value"], "verification": report["independent_verification"]["status"]}))
        return
    if args.production or args.local_browser:
        cases = json.loads((ROOT / "TEST_CASES.json").read_text())
        if args.production:
            production(cases, args.output or ROOT / "PRODUCTION_PILOT.json", args.limit)
        else:
            index = {case["id"]: case for case in cases}
            result = concurrent_sessions([index[key] for key in ("tram-7-fr", "bus-3", "metro-6", "funicular-5")],
                                         args.app_python)
            write_json(args.output or ROOT / "LOCAL_BROWSER_RESULTS.json", result)
            print(f"Local browser sessions {result['passed']}/{result['count']}", flush=True)
        return

    stops, districts, indicators, audit = source_data()
    cases = [{**case, "expected": expected(case, stops, districts, indicators)} for case in inputs()]
    write_json(ROOT / "TEST_CASES.json", cases)
    del stops, districts, indicators

    from assistant import FactStore

    store = FactStore()
    deterministic = [compare(case, analyze(case, store)) for case in cases]
    controlled = reliability(cases, store)
    chosen = cases[0]
    started = monotonic()
    repeated = [compare(chosen, analyze(chosen, store)) for _ in range(12)]
    repeated_seconds = monotonic()-started
    subset = [cases[n] for n in (0, 1, 4, 5)]
    started = monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = list(pool.map(lambda c: compare(c, analyze(c, store)), subset * 3))
    concurrent_seconds = monotonic()-started
    cold = [json.loads(subprocess.check_output([sys.executable, __file__, "--cold"], cwd=ROOT, text=True))
            for _ in range(3)]
    revision = args.archive_revision or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    output = {"git_head": revision, "generated_utc": datetime.now(timezone.utc).isoformat(),
              "worktree_differs_from_head": not args.archive_revision and
              subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode == 1,
              "source_audit": audit, "deterministic": deterministic,
              "mocked_and_controlled": controlled, "stress": {
                  "repeated": {"count": len(repeated), "passed": sum(x["pass"] for x in repeated), "wall_s": repeated_seconds,
                               "median_analysis_s": median(x["timing_s"]["total"] for x in repeated)},
                  "concurrent": {"workers": 4, "count": len(concurrent), "passed": sum(x["pass"] for x in concurrent),
                                 "wall_s": concurrent_seconds, "note": "Concurrent local turns, no outbound transport"},
                  "cold": cold}}
    write_json(args.output or ROOT / "EVALUATION_RESULTS.json", output)
    print(json.dumps({"cases": len(cases), "failed": [r["id"] for r in deterministic if not r["pass"]],
                      "controlled_failed": [r["name"] for r in controlled if not r["pass"]],
                      "stress": output["stress"]}), flush=True)


if __name__ == "__main__":
    main()
