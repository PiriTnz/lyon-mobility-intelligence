"""Exercise bilingual queries against validated data and mock the Gemini transport."""
import ast
from collections import Counter, deque
from io import BytesIO
import json
from pathlib import Path
from string import Formatter
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from shapely import union_all

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant import DEFAULT_GEMINI_MODEL, FactStore, GeminiBudget, answer, follow_up, gemini_plan, identify
from spatial import read_layer
from translations import UI


def check_catalogue():
    for key, pair in UI.items():
        assert len(pair) == 2 and all(pair), key
        fr, en = [set(field for _, field, _, _ in Formatter().parse(line) if field) for line in pair]
        assert fr == en, key
    for file in ("dashboard.py", "simple_dashboard.py"):
        tree = ast.parse((ROOT / file).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tr":
                argument = node.args[0]
                if isinstance(argument, ast.Constant):
                    assert argument.value in UI, (file, argument.value)


def check_queries(store):
    examples = (
        "Which IRIS areas have exactly five bus stops?",
        "Quels IRIS ont exactement cinq arrêts de bus ?",
        "Which neighborhoods have exactly five bus stops?",
        "Quels quartiers ont exactement cinq arrêts de bus ?",
        "witch quartier have 5 station de bus",
    )
    # Independently reproduce the cross-reference from raw route and service records.
    def layer(name):
        return json.loads((ROOT / "processed" / f"{name}.geojson").read_text())["features"]

    bus = {feature["properties"]["code_ligne"] for feature in layer("bus")}
    expected = {}
    for feature in layer("stops"):
        props = feature["properties"]
        code = props["iris_code"]
        if code is not None and any(service.partition(":")[0] in bus for service in props["desserte"].split(",")):
            expected[str(code)] = expected.get(str(code), 0) + 1
    matches = {code for code, value in expected.items() if value == 5}
    assert len(matches) == 43
    for query in examples:
        result = answer(query, store, ["690030000"], language="en")
        assert result.facts[0].value == len(matches)
        assert {fact.id.split(":")[0] for fact in result.facts[1:]} == matches
        assert all(fact.value == 5 for fact in result.facts[1:])
    assert "points d’arrêt" in answer(examples[0], store).explanation

    densities = answer("Which area has the highest stop density?", store, language="en")
    assert len(densities.facts) == 5
    assert densities.facts[0].value == store.frame.stops_per_km2.max()
    assert densities.facts[0].id == "693840203:stops_per_km2"
    access = answer("Which IRIS areas have the lowest public transport accessibility?", store, language="en")
    assert access.facts[0].value == store.frame.coverage_500m_pct.min()
    assert "Geographic access" in access.explanation
    priorities = answer("Quelles zones examiner en premier pour améliorer les transports ?", store)
    assert priorities.facts[0].value == store.frame.priority_score.max()
    english_priorities = answer("Which areas should be investigated first for transport improvements?", store, language="en")
    assert priorities.facts == english_priorities.facts
    selected = ["690030000", "690290103"]
    comparison = answer("Compare these two IRIS areas.", store, selected)
    assert {fact.id.split(":")[0] for fact in comparison.facts} == set(selected)
    assert [fact.value for fact in comparison.facts if fact.metric == "stops"] == [19, 6]
    assert [fact.value for fact in comparison.facts if fact.metric == "coverage_500m_pct"] == [
        store.frame.loc[code, "coverage_500m_pct"] for code in selected]
    coverage = "What percentage of this IRIS is within 500 meters of a stop?"
    answer_en = answer(coverage, store, selected[:1], language="en")
    answer_fr = answer(coverage, store, selected[:1])
    assert answer_en.facts == answer_fr.facts and len(answer_en.facts) == 1
    assert answer_en.facts[0].value == store.frame.loc[selected[0], "coverage_500m_pct"]
    context, _ = identify(coverage, selected[:1], store)
    assert answer(follow_up("What about 300m?", context), store, language="en").facts[0].id.endswith("coverage_300m_pct")
    for unsupported in ("How many passengers are we serving?", "What share of the population is covered?",
                        "How many unique physical bus stations?", "What percentage of stops are covered?"):
        assert answer(unsupported, store, language="en").status == "clarification_or_unsupported"


def check_stop_geography(store):
    source = ROOT / "processed"
    features, _, polygons = read_layer(source, "iris")
    stops, _, points = read_layer(source, "stops")
    district_counts = Counter()
    insets = {
        str(code): union_all([polygon for feature, polygon in zip(features, polygons)
                              if feature["properties"]["insee"] == str(code)])
        for code in range(69381, 69390)
    }
    assert all(boundary.is_valid and not boundary.is_empty for boundary in insets.values())
    assert all(a.intersection(b).area < 1e-6 for i, a in enumerate(insets.values())
               for b in list(insets.values())[i + 1:])
    def route_codes(name):
        layer = json.loads((source / f"{name}.geojson").read_text())
        return {feature["properties"]["code_ligne"] for feature in layer["features"]}

    bus_routes = route_codes("bus") - route_codes("tram") - route_codes("metro_funicular")
    lyon_2 = {}
    for feature, point in zip(stops, points):
        row = feature["properties"]
        memberships = [code for code, polygon in insets.items() if polygon.covers(point)]
        assigned = str(row["iris_code"])[:5]
        assert memberships == ([assigned] if assigned in insets else [])
        services = {service.partition(":")[0] for service in (row["desserte"] or "").split(",")}
        if "69382" in memberships:
            lyon_2[row["id"]] = bool(services & bus_routes)
        if memberships and services & bus_routes:
            district_counts[memberships[0]] += 1
    assert len(lyon_2) == 132 and sum(lyon_2.values()) == district_counts["69382"] == 105
    assert len(store.geography_codes("69382")) == 15
    selected = ["690030000", "690290103"]
    questions = (
        "how many bus istagion have lyon 2",
        "How many bus stops are in Lyon’s 2nd arrondissement?",
        "Combien d’arrêts de bus dans le 2e arrondissement de Lyon ?",
        "Combien de bus stpos in Lyon 2e ?",
        "How many bus stations in Lyon 2ème?",
        "How many bus stops in the 2nd arrondissement of Lyon?",
        "How many stops are served by buses in Lyon 2?",
    )
    for query in questions:
        english, french = (answer(query, store, selected, language=language) for language in ("en", "fr"))
        assert english.facts == french.facts
        assert [(fact.id, fact.value) for fact in english.facts] == [("69382:bus_stop_points", 105)]
        assert "2nd municipal arrondissement" in english.explanation
        assert "2e arrondissement municipal" in french.explanation
    assert answer("How many stops in Lyon 2?", store).facts[0].value == len(lyon_2)
    city = answer("How many bus stops in the city of Lyon?", store)
    assert [(fact.id, fact.value) for fact in city.facts] == [("69123:bus_stop_points", sum(district_counts.values()))]
    for query in ("How many bus stops in Paris?", "How many bus stops of Paris?",
                  "How many bus stops in Paris’s 2nd arrondissement?", "Which district of Lyon has the most bus stops?",
                  "How many bus stops in the Métropole de Lyon?", "How many bus stops in Lyon 12?",
                  "How many bus stops in Centre?", "Which IRIS areas have exactly thirty bus stops?"):
        result = answer(query, store, selected, language="en")
        assert result.status == "clarification_or_unsupported" and result.facts == [], query
    for query, expected in (
        ("Which IRIS areas have the most bus stops?", 53),
        ("Quels IRIS ont le moins d’arrêts de bus ?", 0),
        ("Which areas have the most stops?", int(store.frame.stops.max())),
        ("Which areas have the fewest stops?", int(store.frame.stops.min())),
    ):
        result = answer(query, store, selected, language="en")
        assert len(result.facts) == 5 and result.facts[0].value == expected, query


def check_stop_evidence():
    question = "How many bus stops in Lyon 2?"
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        store = FactStore(transport_source=directory)

        def write(layer, rows):
            (directory / f"{layer}.geojson").write_text(json.dumps({"features": rows}))

        def stop(stop_id, services, iris=693820503, coordinates=(4.8, 45.7)):
            return {"properties": {"id": stop_id, "desserte": services, "iris_code": iris},
                    "geometry": {"type": "Point", "coordinates": coordinates}}

        def route(code):
            return {"properties": {"code_ligne": code}}

        def unavailable():
            result = answer(question, store, language="en")
            assert result.status == "clarification_or_unsupported" and not result.facts
            assert "missing or invalid" in result.explanation

        unavailable()
        rows = [stop(1, "B1:A,B1:R"), stop(1, "B1:R,B1:A"), stop(2, "B1:A"),
                stop(3, "T1:A"), stop(4, "M1:R"), stop(5, "X99:A"), stop(6, "B1:A", 693830101)]
        write("stops", rows)
        write("tram", [route("T1")])
        write("metro_funicular", [route("M1")])
        write("bus", [route("T1")])
        unavailable()
        write("bus", [route("B1"), route("T1")])
        result = answer(question, store, language="en")
        assert [fact.value for fact in result.facts] == [2]
        write("stops", rows + [stop(1, "B1:A", 693830101)])
        unavailable()


def check_gemini(store):
    question = "What is the overall coverage at 500 m?"
    verified = answer(question, store, language="en")

    def run(response):
        budget = GeminiBudget()
        with patch("assistant.build_opener") as opener:
            opener.return_value.open.side_effect = response

            def planner(query, tools, facts, _retry):
                return gemini_plan(tools, facts, "mock-server-credential", deque(), budget, query)

            result = answer(question, store, planner=planner, planner_name="Gemini", max_attempts=1, language="en")
            assert opener.return_value.open.call_count == 1
            return result

    def success(request, timeout):
        assert timeout == 8 and request.full_url.endswith(f"/{DEFAULT_GEMINI_MODEL}:generateContent")
        assert json.loads(request.data)["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
        assert request.get_header("X-goog-api-key") == "mock-server-credential"
        assert question.encode() not in request.data and b"75.45" not in request.data
        plan = {"tool": "get_coverage_statistics", "headline_fact": verified.facts[0].id, "framing": "reading"}
        parts = [{"thought": True, "text": "ignore this"}, {"text": json.dumps(plan)}]
        return BytesIO(json.dumps({"candidates": [{"content": {"parts": parts}}]}).encode())

    result = run(success)
    assert result.backend == "Gemini + verified" and result.facts == verified.facts
    assert "How to read the result" in result.explanation
    invalid = BytesIO(b'{"error":{"details":[{"reason":"API_KEY_INVALID"}]}}')
    for error, reason in (
        (HTTPError("https://example.invalid", 400, "", {}, invalid), "rejected the key"),
        (HTTPError("https://example.invalid", 403, "", {}, BytesIO()), "rejected the key"),
        (HTTPError("https://example.invalid", 404, "", {}, BytesIO()), "cannot access"),
        (HTTPError("https://example.invalid", 429, "", {}, BytesIO()), "request limit"),
        (TimeoutError(), "timed out"),
        (URLError("offline"), "unavailable"),
    ):
        result = run(error)
        assert result.backend == "deterministic" and result.facts == verified.facts
        assert reason in result.fallback_reason, result.fallback_reason

    def wrong_geo(_request, timeout):
        plan = {"tool": "get_coverage_statistics", "headline_fact": "69382:bus_stop_points", "framing": "reading"}
        return BytesIO(json.dumps({"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}).encode())

    rejected = run(wrong_geo)
    assert rejected.facts == verified.facts and rejected.backend == "deterministic"
    assert "failed verification" in rejected.fallback_reason
    with patch("assistant.build_opener") as opener:
        opener.return_value.open.side_effect = success
        budget = GeminiBudget()
        requests = deque()

        def throttled(query, tools, facts, _retry):
            return gemini_plan(tools, facts, "mock-server-credential", requests, budget, query,
                               f"models/{DEFAULT_GEMINI_MODEL}")

        assert answer(question, store, planner=throttled, planner_name="Gemini", language="en").facts == verified.facts
        limited = answer(question, store, planner=throttled, planner_name="Gemini", language="en")
        assert limited.facts == verified.facts and "request limit" in limited.fallback_reason
        assert opener.return_value.open.call_count == 1


if __name__ == "__main__":
    check_catalogue()
    store = FactStore()
    check_queries(store)
    check_stop_geography(store)
    check_stop_evidence()
    check_gemini(store)
    print("PASS bilingual analytics, INSEE arrondissement boundaries, stop identity/mode validation, context, and Gemini error handling")
