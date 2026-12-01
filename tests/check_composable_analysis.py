"""Shared dashboard and adversarial tests with an independent geometry and CSV oracle."""
from collections import deque
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
import sys
from time import monotonic
from unittest.mock import patch
from urllib.error import HTTPError
from io import BytesIO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant import DEFAULT_GEMINI_MODEL, FactStore, GeminiBudget, normalize
from consensus import PlanReview, decode_plan, plan_for, report_hash, run_analysis
from gemini_agent import AgentFailure, GeminiTiming, call_agent
from independent_solver import geography, interpret, records
from provider_io import ProviderDeadline
from verification import clean_solve, compare, composed_tool_policy, recompute

QUESTIONS = (
    "Quel arrondissement de Lyon possède le plus grand nombre de points d’arrêt de tramway, et combien en compte-t-il ?",
    "Quels sont les trois arrondissements de Lyon qui comptent le plus de points d’arrêt de tramway, et quel pourcentage du total représentent-ils ensemble ?",
    "Quel arrondissement de Lyon possède le moins de points d’arrêt de tramway ?",
)
REFERENCES = ["690030000", "690290101"]


def oracle():
    source = runpy.run_path(str(ROOT / "scripts/evaluate-multi-agent.py"))
    return source["source_data"]()[:3]


def ids_in(stops, districts, scope, mode="all"):
    return {stop for stop, iris, _, modes in stops if (iris == scope or districts.get(iris) == scope)
            and (mode == "all" or mode in modes)}


def evaluate(question, store, locale="en", provider=None, **options):
    options.setdefault("llm_first", False)
    answer, report = run_analysis(question, store, REFERENCES, ["69386"], locale, cloud=True, provider=provider,
                                  **options)
    assert report["sha256"] == report_hash({k: v for k, v in report.items() if k != "sha256"})
    return answer, report


def verify_values(question, store, expected, locale="en", provider=None):
    answer, report = evaluate(question, store, locale, provider=provider)
    assert report["execution"]["numeric_authority"] == "independent_gis", (question, report["execution"])
    assert len(answer.facts) == len(expected), (question, answer.facts)
    assert all(math.isclose(fact.value, value, rel_tol=1e-9) for fact, value in zip(answer.facts, expected))
    source = report["independent_verification"]["source_solver"]
    assert source["versions"] and all(len(digest) == 64 for digest in source["versions"].values())
    return answer, report


def fixture(plans, calls):
    outputs = deque(plans)

    def transport(model, key, payload, timeout):
        request = json.loads(payload["contents"][0]["parts"][0]["text"])
        calls.append(request)
        assert "never supply a numerical result" in payload["systemInstruction"]["parts"][0]["text"].lower()
        obj = outputs.popleft()
        if isinstance(obj, Exception):
            raise obj
        text = json.dumps(obj)
        middle = len(text) // 2
        return {"candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [
            {"thought": True, "text": "excluded thinking text"},
            {"text": text[:middle]}, {"text": text[middle:]},
        ]}}]}

    return {"key": "fixture-only", "model": DEFAULT_GEMINI_MODEL, "session_requests": deque(),
            "budget": GeminiBudget(), "transport": transport, "timing": GeminiTiming(retries=0)}


def check_ranking(store, stops, districts):
    sets = {f"6938{d}": ids_in(stops, districts, f"6938{d}", "tram") for d in range(1, 10)}
    all_ids = set().union(*sets.values())
    assert len(all_ids) == sum(map(len, sets.values())) == 106
    descending = sorted(sets, key=lambda scope: (-len(sets[scope]), scope))
    bottom = min(map(len, sets.values()))
    for i, question in enumerate(QUESTIONS):
        answer, report = evaluate(question, store, "fr")
        ranking = report["district_ranking"]
        assert len(ranking) == 9 and report["validated_parameters"]["scope"] == ["69123"]
        assert all(len(sets[row["scope"]]) == row["value"] for row in ranking)
        for scope, ids in sets.items():
            digest = sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()
            assert report["independent_verification"]["source_solver"]["detail"][scope]["matched_ids_sha256"] == digest
        selection = report["district_selection"]
        if i == 0:
            assert selection[0]["scope"] == descending[0] and "45 points" in answer.explanation
        elif i == 1:
            assert [row["scope"] for row in selection] == descending[:3]
            assert [row["value"] for row in selection] == [45, 25, 22]
            assert report["ranking_share"] == {"numerator": 92, "denominator": 106, "value": 100*92/106, "unit": "%"}
            assert "86,79 %" in answer.explanation
        else:
            assert {row["scope"] for row in selection} == {scope for scope in sets if len(sets[scope]) == bottom}
            assert len(selection) == 4 and all(row["rank"] == 1 and row["value"] == 0 for row in selection)

    _, unseen = evaluate("Which are the bottom 2 Lyon districts by number of tram stops?", store)
    assert len(unseen["district_selection"]) == 4
    _, grouped = evaluate("Group tram stops by arrondissement of Lyon.", store)
    assert len(grouped["district_selection"]) == 9
    _, unseen = evaluate("Which are the top 2 Lyon districts by number of bus stops?", store)
    bus = {scope: len(ids_in(stops, districts, scope, "bus")) for scope in sets}
    cutoff = sorted(bus.values(), reverse=True)[1]
    assert {row["scope"] for row in unseen["district_selection"]} == {scope for scope, count in bus.items() if count >= cutoff}
    print("PASS exact French regressions plus English TOP, BOTTOM and GROUP BY, scope and all nine ID digests")


def check_compositions(store, stops, districts, indicators):
    def area(code):
        return [r for r in indicators if r["insee"] == code]

    def amount(code, column):
        return math.fsum(float(r[column]) for r in area(code))

    def coverage(code, radius):
        return 100 * amount(code, f"covered_{radius}m_km2") / amount(code, "area_km2")

    tram = [len(ids_in(stops, districts, scope, "tram")) for scope in ("69388", "69387")]
    comparison = "Compare the number of tram stops in Lyon 8 and Lyon 7 and give the difference."
    _, report = verify_values(comparison, store, [*tram, tram[0]-tram[1]])
    assert report["validated_parameters"]["scope"] == ["69388", "69387"]
    reverse = "Compare the number of tram stops in Lyon 7 and Lyon 8 and give the difference."
    verify_values(reverse, store, [*reversed(tram), tram[1]-tram[0]])
    verify_values("What is the combined total of tram stop counts in Lyon 7 and Lyon 8?", store,
                  [*reversed(tram), sum(tram)])
    metro = [len(ids_in(stops, districts, scope, "metro")) for scope in ("69386", "69388")]
    verify_values("What is the ratio of metro stop counts in Lyon 6 and Lyon 8?", store,
                  [*metro, metro[0]/metro[1]])
    verify_values("What is the ratio as a percentage of tram stop counts in Lyon 7 and Lyon 8?", store,
                  [*reversed(tram), 100*tram[1]/tram[0]])
    shares = [value for scope, n in zip(("69387", "69388"), reversed(tram))
              for d in [len(ids_in(stops, districts, scope))] for value in (100*n/d, n, d)]
    verify_values("Compare the percentage of stop points with tram service in Lyon 7 and Lyon 8.", store, shares)
    _, report = verify_values("Count bus stops in Lyon 7 using a spatial join.", store,
                              [len(ids_in(stops, districts, "69387", "bus"))])
    assert "processed/iris.geojson" in report["independent_verification"]["source_solver"]["versions"]
    verify_values("Show stop density and coverage at 500 m in Lyon 7.", store,
                  [amount("69387", "stops")/amount("69387", "area_km2"), coverage("69387", 500)])
    verify_values("Quelle est la couverture à 300 m et à 500 m de Lyon 7 ?", store,
                  [coverage("69387", 300), coverage("69387", 500)], "fr")
    outputs = []
    for scope in ("69387", "69388"):
        n, inaccessible = (amount(scope, name) for name in ("pmr_positive", "pmr_negative"))
        outputs.extend([coverage(scope, 500), 100*n/(n+inaccessible)])
    verify_values("Compare coverage at 500 m and PMR share among known statuses in Lyon 7 and Lyon 8.", store, outputs)
    per_iris = [float(row["stops"]) for row in area("69383")]
    verify_values("What are the sum, minimum, maximum and average of stop counts per IRIS in Lyon 3?", store,
                  [sum(per_iris), min(per_iris), max(per_iris), sum(per_iris)/len(per_iris)])
    print("PASS eleven unseen compositions, spatial membership, ordered comparison, coverage, PMR and aggregates")


def check_safety(store, indicators):
    for question, state in (
        ("Which are the top 25 Lyon districts for tram stops?", "unsupported"),
        ("Which are the top and bottom Lyon districts for tram stops?", "unsupported"),
        ("Which Lyon district has the most tram stops in Bron?", "ambiguous"),
        ("Compare coverage at 300 m and 750 m in Lyon 7.", "unsupported"),
        ("Compare coverage and density in Lyon 7 versus Paris.", "unknown"),
        ("Compare coverage at 500 m and density in Lyon 7 versus Toulouse.", "missing_inputs"),
        ("Compare coverage and density in Lyon 7 and 8.", "ambiguous"),
        ("How many tram stops and routes are in Lyon 7?", "unsupported"),
        ("How many bus stops with shelters are in Lyon 7?", "unsupported"),
        ("What is the combined total of tram stop counts in Lyon 7 and the city of Lyon?", "unsupported"),
        ("What is the ratio of tram stop counts in Lyon 7 and Lyon 1?", "verification_failed"),
    ):
        answer, report = evaluate(question, store)
        assert not answer.facts and report["execution"]["query_status"] == state, (question, report["execution"])
    q = "Show stop density and coverage at 500 m in Lyon 7."
    checked = clean_solve(q, REFERENCES, ())
    computed = recompute(store, checked.plan, "en")
    assert not compare(computed, checked)
    operands = computed.analysis_evidence[1]["rows"][0]["metrics"][0]["operands"]
    operands[:] = [value * 2 for value in operands]
    assert compare(computed, checked) == ["Composition numerator or denominator differs"]
    with patch("independent_solver.records", side_effect=lambda name: (
            [{**row, "area_km2": "nan"} if row["insee"] == "69387" else row for row in indicators]
            if name == "indicators" else ())):
        answer, report = evaluate(q, store)
        assert not answer.facts and report["execution"]["query_status"] == "verification_failed"
    import independent_solver
    records = independent_solver.records
    with patch.object(independent_solver, "records", side_effect=lambda name: (
            (*records(name), records(name)[0]) if name == "stops" else records(name))):
        answer, report = evaluate("Count bus stops in Lyon 7 using a spatial join.", store)
        assert not answer.facts and report["execution"]["query_status"] == "verification_failed"

    for question in (QUESTIONS[1], "Compare the number of tram stops in Lyon 8 and Lyon 7 and give the difference."):
        plan = plan_for(interpret(question, REFERENCES)[1]).model_dump()
        wrong = dict(plan, mode="bus")
        calls = []
        answer, report = evaluate(question, store, provider=fixture([wrong]*3, calls))
        assert len(calls) == 3 and report["resolution"] == "resolved_by_gis"
        assert report["consensus_status"] == "consensus" and report["disagreements"] == ["mode"]
        assert report["execution"]["provider_status"] == "completed" and answer.facts
        assert report["execution"]["plan_alignment"] == "rejected"
        assert all(row["status"] == "skipped" for row in report["local_reviews"])
        assert "fixture-only" not in json.dumps(report)
        if question == QUESTIONS[1]:
            assert report["ranking_share"]["numerator"] == 92 and all(not item["selected"] for item in calls)
        with patch("consensus.solve_blind", return_value={"status": "unavailable"}):
            answer, report = evaluate(question, store, provider=fixture([plan, wrong, wrong], []))
            assert not answer.facts and report["execution"]["query_status"] == "verification_failed"
    for error in (ProviderDeadline("fixture"), HTTPError("https://example.invalid", 503, "", {}, BytesIO())):
        answer, report = evaluate(QUESTIONS[1], store, provider=fixture([error], []))
        assert answer.facts and report["execution"]["provider_status"] == "failed" and report["provider_fallback"]
    try:
        decode_plan({"candidates": [{"content": {"parts": [{"text": json.dumps(dict(plan, answer=92))}]}}]})
    except ValueError:
        pass
    else:
        raise AssertionError("Provider numerical payload bypassed the plan schema")
    print("PASS unsupported and unresolved paths, missing sources, duplicate IDs, unanimous wrong plans, provider failures")


def check_semantic_holdback(store, stops, districts):
    for question in (
        "Compare coverage at 500 m and density in Lyon 7 and Toulouse.",
        "Compare coverage at 500 m and density in Toulouse and Lyon 7.",
        "Compare coverage at 500 m and density in Lyon 7 and Toulouse and Lyon 8.",
        "Count tram stops in Lyon 7 and Toulouse.",
        "Which Lyon district has the most tram stops in Toulouse?",
        "How many bus stops with benches are in Lyon 7?",
        "Combien d’arrêts de bus avec des bancs dans Lyon 7 ?",
        "How many bench-equipped bus stops are in Lyon 7?",
        "How many tram stops are not served by tram in Lyon 7?",
        "How many bus-only stops are in Lyon 7?",
    ):
        calls = []
        answer, report = evaluate(question, store, provider=fixture([], calls))
        assert not answer.facts and not calls
        assert report["execution"]["numeric_authority"] == "withheld"
    city = {f"6938{i}" for i in range(1, 10)}
    denominator = len({key for key, iris, _, _ in stops if districts.get(iris) in city})
    counts = sorted((len(ids_in(stops, districts, scope, "tram")) for scope in city), reverse=True)
    numerator = sum(counts[:3])
    for wording in ("all transport modes", "all-mode stop points", "all modes"):
        question = ("Which are the top 3 Lyon districts for tram stops and what percentage of the total "
                    f"across {wording} do they represent together?")
        plan = plan_for(interpret(question)[1]).model_dump()
        wrong = dict(plan, rank_denominator="same_mode")
        _, report = evaluate(question, store, provider=fixture([wrong]*3, []))
        assert report["execution"]["plan_alignment"] == "rejected" and report["resolution"] == "resolved_by_gis"
        assert report["ranking_share"] == {"numerator": numerator, "denominator": denominator,
                                          "value": 100*numerator/denominator, "unit": "%", "basis": "all_modes"}
        assert report["validated_parameters"]["rank_denominator"] == "all_modes"
        independent = clean_solve(question, [], [])
        executed = recompute(store, independent.plan, "en")
        executed.analysis_evidence[1]["arguments"]["mode"] = "tram"
        assert compare(executed, independent) == ["All-mode ranking denominator differs"]
    print("PASS semantic release blockers, exact all-mode replay and unanimously wrong denominator")


def check_analytical_scope(store, stops, districts):
    for locale, question in (
        ("fr", "Compare le nombre de points d’arrêt de tramway à Lyon 8 et Lyon 3 et donne l’écart."),
        ("fr", "Compare le nombre de points d’arrêt de tramway à Lyon 8 et Lyon 3 et indique-moi l’écart."),
        ("en", "Compare the number of tram stops in Lyon 8 and Lyon 3 and report the difference."),
        ("en", "Compare the number of tram stops in Lyon 8 and Lyon 3 and compute the difference in stop points."),
    ):
        scopes = ["69388", "69383"]
        counts = [len(ids_in(stops, districts, scope, "tram")) for scope in scopes]
        _, report = verify_values(question, store, [*counts, counts[0] - counts[1]], locale)
        assert report["request_contract"]["scope"] == scopes
    for question in (
        "Compare le nombre de points d’arrêt de tramway à Lyon 8 et Lyon 3 et Toulouse et donne l’écart.",
        "Compare the number of tram stops in Lyon 8 and Lyon 3 and Toulouse and report the difference.",
    ):
        answer, report = evaluate(question, store, agentic=True)
        assert not answer.facts and report["tool_execution"]["status"] == "request_not_resolved"
    print("PASS bilingual analytical clauses preserve scope and unresolved geographic operands are withheld")


def check_dynamic_tools(store, stops, districts):
    question = "Compare the number of tram stops in Lyon 8 and Lyon 7 and give the difference."
    canonical = plan_for(interpret(question)[1])
    plan = canonical.model_dump(exclude_defaults=True, exclude={"dataset", "aggregation", "unit"})
    assert decode_plan({"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}) == canonical
    def table(scope):
        return {"dataset": "stops", "mode": "tram", "scope": [scope], "measures": [{"op": "count"}]}
    scopes = ["69388", "69387"]
    counts = [len(ids_in(stops, districts, scope, "tram")) for scope in scopes]
    expected = [*counts, counts[0] - counts[1]]
    observed_ids = []
    def transport(model, key, payload, timeout):
        contents = payload["contents"]
        turn = len(contents) // 2
        if turn == 0:
            context = json.loads(contents[0]["parts"][0]["text"])
            assert context["question"] == question
            actions = [("search_catalog", {"query": "tram stop points"}),
                       ("read_methodology", {"document": "sources"}), ("analyze_table", table("69381"))]
        else:
            results = [part["functionResponse"]["response"] for part in contents[-1]["parts"]]
            if turn == 1:
                dataset = next(entry["id"] for entry in results[0]["datasets"] if entry["id"] == "stops")
                assert results[1]["source"] == "DATA_SOURCES.md" and "error" in results[2]
                actions = [("analyze_table", {**table(scope), "dataset": dataset}) for scope in reversed(scopes)]
            elif turn == 2:
                cells = [item["rows"][0]["metrics"][0] for item in results]
                assert [cell["value"] for cell in cells] == counts[::-1]
                observed_ids.extend(item["result_id"] for item in results)
                right, left = [cell["ref"] for cell in cells]
                actions = [("calculate", {"operation": "difference", "left": a, "right": b})
                           for a, b in [(right, left), (left, right)]]
            else:
                assert turn == 3 and "error" in results[0]
                assert results[1]["rows"][0]["metrics"][0]["value"] == expected[-1]
                actions = [("present_analysis", {"refs": [*observed_ids, results[1]["result_id"]]})]
        return {"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": name, "args": args}} for name, args in actions]}}]}
    wrong = {**plan, "scope": ["69381", "69387"]}
    planner_calls = []
    answer, report = evaluate(question, store, provider=fixture([wrong, wrong, plan], planner_calls),
                              agentic=True, agent_transport=transport)
    assert len(planner_calls) == 3 and report["consensus_status"] == "partial_disagreement"
    assert all(row["status"] == "ok" and row["plan"]["dataset"] == "mixed" for row in report["gemini_plans"])
    assert [fact.value for fact in answer.facts] == expected
    assert report["tool_execution"]["status"] == "verified"
    assert report["tool_execution"]["used_for_answer"]
    assert report["tool_execution"]["provider_attempts"] == 4 and report["tool_execution"]["rejected_tools"] == 2
    arithmetic_rejection = next(a["rejection"] for a in report["tool_execution"]["actions"]
                                if a["tool"] == "calculate" and a["outcome"] == "rejected")
    assert arithmetic_rejection["stage"] == "contract_validation"
    assert arithmetic_rejection["rule"] == "arithmetic_contract_mismatch"
    assert arithmetic_rejection["fields"] == ["left", "right"]
    assert arithmetic_rejection["dependency_status"] == {"left": "ready", "right": "ready"}
    assert [(a["tool"], a["outcome"]) for a in report["tool_execution"]["actions"]] == [
        ("search_catalog", "executed"), ("read_methodology", "executed"), ("analyze_table", "rejected"),
        ("analyze_table", "executed"), ("analyze_table", "executed"), ("calculate", "rejected"),
        ("calculate", "executed"), ("present_analysis", "rendered"),
    ]
    assert report["request_contract"]["plan"]["scope"] == scopes
    assert report["independent_verification"]["independent_disagreement"] == []
    for plans, status in (([plan, {}, {}, wrong], "incomplete"), ([wrong]*3, "consensus")):
        observed_ids.clear()
        answer, report = evaluate(question, store, provider=fixture(plans, []),
                                  agentic=True, agent_transport=transport)
        assert report["consensus_status"] == status and report["tool_execution"]["used_for_answer"]
        assert [fact.value for fact in answer.facts] == expected
    observed_ids.clear()
    planner_calls = []
    answer, report = evaluate(question, store, provider=fixture([plan, plan], planner_calls),
                              llm_first=True, agentic=True, agent_transport=transport)
    assert len(planner_calls) == 2 and report["request_contract"]["review_requested"]
    assert [fact.value for fact in answer.facts] == expected and report["tool_execution"]["used_for_answer"]
    assert report["tool_execution"]["execution_kind"] == "compiled" and report["tool_execution"]["provider_attempts"] == 0
    observed_ids.clear()
    with patch("consensus.compare_blind", return_value=["simulated independent disagreement"]):
        answer, report = evaluate(question, store, provider=fixture([wrong, wrong, plan], []),
                                  agentic=True, agent_transport=transport)
    assert not answer.facts and report["tool_execution"]["status"] == "verification_withheld"
    assert not report["tool_execution"]["used_for_answer"]
    def incomplete(*_):
        return {"candidates": [{"content": {"parts": [{"functionCall": {"name": "present_analysis",
                                                                        "args": {"refs": ["e1"]}}}]}}]}
    answer, report = evaluate(question, store, provider=fixture([plan]*3, []),
                              agentic=True, agent_transport=incomplete)
    assert report["tool_execution"]["status"] == "discarded" and [fact.value for fact in answer.facts] == expected
    assert not report["tool_execution"]["used_for_answer"]
    def unexpected(*_):
        raise AssertionError("Tool loop must not contact an unavailable provider")
    answer, report = evaluate(question, store, provider=fixture([plan, HTTPError("", 429, "", {}, None)], []),
                              agentic=True, agent_transport=unexpected)
    assert report["tool_execution"]["status"] == "provider_unavailable"
    assert [fact.value for fact in answer.facts] == expected
    print("PASS dynamic discovery, reversed execution order, semantic tool denial, retry, and independent release gate")


def check_table_rejection_diagnostics(store):
    secret = "sensitive_fixture"
    question = "Compare the number of metro stops in Lyon 3 and Lyon 6 and give the difference."
    _, plan = interpret(question)
    policy, _, contract = composed_tool_policy(plan)
    valid = contract["allowed_measure_calls"][0]["arguments"]
    inputs = deque([
        {**valid, "scope": [secret]},
        {**valid, "measures": [{"op": "count_distinct", "column": "id"}]},
        {**valid, "dataset": secret},
        {**valid, "dataset": "unknown_fixture"},
    ])

    def authorize(name, args, executor):
        if args["dataset"] == secret:
            raise ValueError(secret)
        if args["dataset"] != "unknown_fixture":
            policy(name, args, executor)

    responses = []

    def transport(model, key, payload, timeout):
        responses.extend(part["functionResponse"] for part in payload["contents"][-1]["parts"]
                         if "functionResponse" in part)
        return {"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "analyze_table", "args": inputs.popleft()}}
        ]}}]}

    trace = {"actions": [], "provider_attempts": 0, "rejected_tools": 0}
    with patch("gemini_agent.event") as diagnostic:
        try:
            call_agent(question, store, [], [], "en", secret, DEFAULT_GEMINI_MODEL, deque(), GeminiBudget(),
                       transport=transport, timing=GeminiTiming(retries=0), authorize=authorize, contract=contract,
                       rounds=4, attempt_trace=trace)
        except AgentFailure as exc:
            assert str(exc) == "round_limit"
        else:
            raise AssertionError("Rejected calls unexpectedly produced an answer")
    assert trace["provider_attempts"] == trace["rejected_tools"] == 4
    assert all(action["tool"] == "analyze_table" and action["outcome"] == "rejected" for action in trace["actions"])
    rejected = [action["rejection"] for action in trace["actions"]]
    assert [(item["stage"], item["rule"], item["field"]) for item in rejected] == [
        ("schema_validation", "schema_string_pattern_mismatch", "scope"),
        ("contract_validation", "arguments_outside_contract", "unknown"),
        ("authorization", "authorization_denied", "unknown"),
        ("executor", "unknown_dataset", "dataset"),
    ]
    assert rejected[1]["fields"] == ["measures.column", "measures.op"]
    assert [item["attempt"] for item in rejected] == [1, 2, 3, 4]
    assert all(item["model"] == DEFAULT_GEMINI_MODEL for item in rejected)
    assert diagnostic.call_count == 4
    assert all(value not in str((trace, diagnostic.call_args_list, responses)) for value in (
        secret, "unknown_fixture", question, "69383",
    ))
    print("PASS four distinguishable table rejection stages and privacy-safe logs, reports and errors")


def check_dashboard():
    from streamlit.testing.v1 import AppTest
    with patch.dict(os.environ, {"TCL_MODE": "cloud", "GEMINI_API_KEY": ""}):
        app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
        areas = app.multiselect(key="gis_chat_areas_fr")
        areas.set_value([next(o for o in areas.options if o.endswith(f"({key})")) for key in REFERENCES]).run()
        app.chat_input[0].set_value(QUESTIONS[1]).run()
        before = app.session_state["gis_conversation"][-1][5]
        assert before["ranking_share"]["value"] == 100*92/106
        assert any("86,79 %" in entry.value for entry in app.markdown)
        app.sidebar.selectbox(key="dashboard_mode_fr").set_value("Mode expert").run()
        after = app.session_state["gis_conversation"][-1][5]
        assert not app.exception and before["sha256"] == after["sha256"] and app.get("download_button")
        assert any("| 1 | 69388 | 45 |" in entry.value for entry in app.markdown)
    print("PASS Simple and Expert share a single verified turn and downloadable report")


def check_llm_first(store, stops, districts):
    q = "Give me a tally of bus boarding records in Lyon 6."
    expected = len(ids_in(stops, districts, "69386", "bus"))
    assert interpret(q)[0] == "unsupported"
    plan = {"operation": "count", "scope": ["69386"], "mode": "bus", "places": ["Lyon 6"],
            "measure_text": "boarding records", "unit_basis": "stop_points"}
    calls = []

    def unexpected_tool_request(*_):
        raise AssertionError("A compiled request must not send GIS tool calls to Gemini")

    def interpret_after_provider(*args, **kwargs):
        assert calls and calls[0]["question"] == q
        return interpret(*args, **kwargs)

    with patch("consensus.interpret", side_effect=interpret_after_provider):
        answer, report = evaluate(q, store, provider=fixture([plan, plan], calls), llm_first=True,
                                  agentic=True, agent_transport=unexpected_tool_request)
    assert len(calls) == 2 and report["tool_execution"]["provider_attempts"] == 0
    assert report["tool_execution"]["execution_kind"] == "compiled"
    assert [fact.value for fact in answer.facts] == [expected]
    assert report["tool_execution"]["used_for_answer"] and report["independent_verification"]["status"] == "verified"
    assert report["request_contract"]["interpretation_path"] == "grounded_provider_review"
    assert report["validated_parameters"]["scope"] == ["69386"]
    assert all("interpretation" not in row for row in report["gemini_plans"])

    # Test the normal dashboard entry point with the same unfamiliar request.
    from streamlit.testing.v1 import AppTest
    with (patch.dict(os.environ, {"TCL_MODE": "cloud", "GEMINI_API_KEY": "", "TCL_ENABLE_AGENTIC_ANALYSIS": "1"}),
          patch("simple_dashboard.assistant_provider", return_value=fixture([plan, plan], []))):
        app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=60).run()
        app.sidebar.radio(key="dashboard_locale").set_value("🇬🇧 English").run()
        app.chat_input[0].set_value(q).run()
        first = app.session_state["gis_conversation_en"][-1][5]
        assert first["tool_execution"]["used_for_answer"]
        app.sidebar.selectbox(key="dashboard_mode_en").set_value("Expert mode").run()
        assert not app.exception and app.get("download_button")
        assert first == app.session_state["gis_conversation_en"][-1][5]
        assert first["sha256"] == report_hash({k: v for k, v in first.items() if k != "sha256"})

    from independent_solver import solve_plan

    def mismatched_source(contract):
        source = solve_plan(contract)
        source.values[0]["value"] += 1
        return source

    with patch("consensus.solve_plan", side_effect=mismatched_source):
        unsafe, rejected = evaluate(q, store, provider=fixture([plan, plan], []), llm_first=True)
    assert not unsafe.facts and rejected["execution"]["numeric_authority"] == "withheld"

    for locale, question, candidate, truth in (
        ("en", "Tally the tram stpos within Lyon 7.",
         {**plan, "mode": "tram", "scope": ["69387"], "places": ["Lyon 7"], "measure_text": "stpos"},
         len(ids_in(stops, districts, "69387", "tram"))),
        ("fr", "À Lyon 6, quel est le total des points d’embarquement bus ?",
         {**plan, "measure_text": "points d’embarquement"}, expected),
    ):
        answer, report = evaluate(question, store, locale, provider=fixture([candidate, candidate], []), llm_first=True)
        assert [fact.value for fact in answer.facts] == [truth], report["request_contract"]
        assert report["execution"]["numeric_authority"] == "independent_gis"

    for proposal, clarification in (
        ({"operation": "unsupported", "scope": [], "mode": "bus", "clarification": "unit"}, "unit"),
        ({**plan, "unit_basis": "unspecified", "measure_text": "bus istation"}, "unit"),
    ):
        original = "how many bus istation have in region lyon 6?"
        sent = []
        answer, report = evaluate(original, store, provider=fixture([proposal, proposal], sent), llm_first=True)
        assert sent and not answer.facts and report["request_contract"]["clarification"] == clarification
        assert "physical stations" in answer.explanation

    for question, plans in (
        (q, [{**plan, "scope": ["69385"]}]*2),
        (q, [plan, {**plan, "scope": ["69385"]}, plan]),
        (q, [{**plan, "places": ["Lyon 5"]}]*2),
        (q, [{**plan, "mode": "all"}]*2),
        ("Tally bus boarding records during the weekend in Lyon 6.", [plan]*2),
        ("Tally wheelchair-accessible bus boarding records in Lyon 6.", [plan]*2),
    ):
        answer, report = evaluate(question, store, provider=fixture(plans, []), llm_first=True)
        assert not answer.facts and report["execution"]["numeric_authority"] == "withheld", question
    sent = []
    answer, report = evaluate("Count physical bus stations in Lyon 6.", store,
                              provider=fixture([{**plan, "unit_basis": "physical_facilities"}], sent),
                              llm_first=True)
    assert len(sent) == 1 and not answer.facts and "separate dataset" in answer.explanation

    q = "How many bus stop points are in Lyon 6?"
    sent = []
    answer, report = evaluate(q, store, provider=fixture([plan], sent), llm_first=True)
    assert len(sent) == 1 and not report["request_contract"]["review_requested"]
    assert [fact.value for fact in answer.facts] == [expected]
    sent = []
    answer, report = evaluate(q, store, provider=fixture([ProviderDeadline("fixture")], sent), llm_first=True)
    assert len(sent) == 1 and [fact.value for fact in answer.facts] == [expected]
    assert report["execution"]["numeric_authority"] == "independent_gis"
    print("PASS provider-first routing, adaptive review, grounded tools, multilingual intent and safe holdback")


def check_mvp_contract(store, stops, districts):
    question = "How many bus stations are in Lyon 2?"
    plan = {"operation": "count", "scope": ["69382"], "mode": "bus", "dataset": "stops"}
    for provider in (fixture([{**plan, "unit_basis": "stop_points"}], []), None):
        result, report = evaluate(question, store, provider=provider, llm_first=True, agentic=True)
        assert not result.facts and report["validated_parameters"] is None
        assert report["request_contract"]["clarification_category"] == "metric_ambiguity"
        assert "physical stations" in result.explanation and "bus stop points" in result.explanation
        assert "Lyon district 2" in result.explanation
        if provider:
            assert report["gemini_plans"][0]["status"] == "ok"

    question = "How many bus stop points are in Lyon 2?"
    result, report = evaluate(question, store, provider=fixture([plan], []), llm_first=True, agentic=True)
    expected = len(ids_in(stops, districts, "69382", "bus"))
    assert [fact.value for fact in result.facts] == [expected]
    assert report["validated_parameters"]["scope"] == ["69382"]
    assert report["execution"]["numeric_authority"] == "independent_gis"
    assert report["independent_verification"]["status"] == "verified"

    data = records("indicators")
    for alias in ("lyon 8", "lyon 8e", "lyon 8eme", "lyon 8th arrondissement", "8th arrondissement of lyon",
                  "lyon arrondissement 8", "69388"):
        assert geography(alias, data) == ("ok", ("69388",)), alias
    assert geography("lyon 69008", data) == ("postal_scope", ())
    assert geography("postal code 69388", data) == ("postal_scope", ())
    assert geography("lyon 69029", data) == ("postal_scope", ())
    assert geography("bron", data) == ("ok", ("69029",))
    assert geography("690290101", data) == ("ok", ("690290101",))
    assert geography("699999999", data) == ("unknown", ())
    aliases = {}
    for row in data:
        name = normalize(row["iris_name"])
        if len(name) > 4:
            aliases.setdefault(name, set()).add(row["iris_code"])
    assert any(geography(name, data)[0] == "ambiguous" for name, ids in aliases.items() if len(ids) > 1)

    question = "Compare the number of tram stop points in Lyon 8 and Lyon 4 and give the difference."
    scopes = ["69388", "69384"]
    left, right = (len(ids_in(stops, districts, scope, "tram")) for scope in scopes)
    partial_plan = {"operation": "compose", "scope": scopes, "mode": "tram"}
    calls = []
    result, report = evaluate(question, store, provider=fixture([partial_plan]*2, calls), llm_first=True, agentic=True)
    assert len(calls) == 2 and [f.value for f in result.facts] == [left, right, left-right]
    assert all(row["normalization"] == "composition_metrics_from_source_contract" for row in report["gemini_plans"])
    assert report["tool_execution"]["execution_kind"] == "compiled"
    assert report["tool_execution"]["provider_attempts"] == 0 and report["tool_execution"]["used_for_answer"]
    assert "Lyon district 8" in result.explanation and f"{left} − ({right})" in result.explanation

    question = "Quelle est la couverture à 500 m à Villeurbanne ?"
    plan = {"operation": "coverage", "scope": ["69266"], "mode": "all"}
    sent = []
    result, report = evaluate(question, store, "fr", provider=fixture([plan], sent), llm_first=True, agentic=True)
    commune = [row for row in data if row["insee"] == "69266"]
    reference = 100 * sum(float(row["covered_500m_km2"]) for row in commune) / sum(float(row["area_km2"]) for row in commune)
    assert len(sent) == 1 and report["tool_execution"]["used_for_answer"]
    assert report["gemini_plans"][0]["normalization"] == "coverage_radius_from_source_contract"
    assert math.isclose(result.facts[0].value, reference)

    question = "Quelle est la part PMR parmi les statuts connus à Lyon 8 ?"
    plan = {"operation": "compose", "scope": ["69388"], "mode": "all", "metrics": ["pmr_share"]}
    sent = []
    result, report = evaluate(question, store, "fr", provider=fixture([plan], sent), llm_first=True, agentic=True)
    assert len(sent) == 1 and result.facts and report["tool_execution"]["used_for_answer"]
    assert report["independent_verification"]["status"] == "verified"
    alternate = {**plan, "operation": "share", "metrics": [], "filters": ["accessibility"]}
    result, report = evaluate(question, store, "fr", provider=fixture([alternate], []), llm_first=True, agentic=True)
    assert result.facts and report["tool_execution"]["used_for_answer"]
    assert report["gemini_plans"][0]["normalization"] == "known_accessibility_denominator_from_source_contract"
    result, report = evaluate("Quelle est la part PMR parmi tous les arrêts à Lyon 8 ?", store, "fr",
                              provider=fixture([alternate], []), llm_first=True, agentic=True)
    assert not result.facts and report["execution"]["numeric_authority"] == "withheld"

    question = "How many tram stop points are recorded in Lyon 4?"
    plan = {"operation": "count", "scope": ["69384"], "mode": "tram"}
    sent = []
    result, report = evaluate(question, store, provider=fixture([{}, plan], sent), llm_first=True, agentic=True)
    assert len(sent) == 2 and "repair" in sent[1]
    assert report["gemini_plans"][0]["repair_attempted"] and [f.value for f in result.facts] == [right]
    sent = []
    result, report = evaluate(question, store, provider=fixture([{}, {}], sent), llm_first=True, agentic=True)
    assert len(sent) == 2 and [f.value for f in result.facts] == [right]
    assert report["tool_execution"]["execution_kind"] == "deterministic_fallback"

    question = "Give me a tally of bus boarding records in Lyon 6."
    proposal = {"operation": "count", "scope": ["69386"], "mode": "bus", "measure_text": "boarding records",
                "unit_basis": "stop_points"}
    result, report = evaluate(question, store, provider=fixture([proposal]*2, []), llm_first=True, agentic=True)
    assert report["tool_execution"]["used_for_answer"]
    assert [f.value for f in result.facts] == [len(ids_in(stops, districts, "69386", "bus"))]
    question = "How many bus istations are there in Lyon 6?"
    result, report = evaluate(question, store, provider=fixture([proposal], []), llm_first=True, agentic=True)
    assert not result.facts and report["request_contract"]["clarification_category"] == "metric_ambiguity"
    assert "physical stations" in result.explanation
    print("PASS canonical geography, postal distinction, compiled operand order, schema recovery and one repair")


def check_semantic_resolution(store):
    cases = (
        ("en", "How many bus stop points are in Bron?", "unit"),
        ("fr", "Combien de points d’arrêt de tramway dans Lyon 7 ?", "scope"),
        ("en", "How many metro stop points are in 69382?", "scope"),
        ("en", "How many bus stop points are in IRIS 690290103?", "scope"),
        ("en", "What is the stop density in Lyon 8?", "measure"),
        ("fr", "Quelle couverture à 500 m dans Lyon 3 ?", "measure"),
        ("en", "Compare coverage at 500 m and PMR share among known statuses in Lyon 3 and Lyon 6.", "measure"),
        ("en", "Compare the number of bus stop points in Lyon 7 and Lyon 9 and give the difference.", "mode"),
        ("fr", QUESTIONS[0], "scope"),
    )
    for locale, question, issue in cases:
        independent = clean_solve(question, REFERENCES, ())
        assert independent.status == "ok", question
        plan = plan_for(independent.plan).model_dump()
        proposal = {**plan, "clarification": issue}
        answer, report = evaluate(question, store, locale, provider=fixture([proposal] * 3, []),
                                  llm_first=True, agentic=True)
        assert answer.facts and not compare(answer, independent), question
        assert report["independent_verification"]["status"] == "verified"
        assert report["request_contract"]["clarification"] is None
    proposal = {**plan, "clarification": "filter"}
    answer, report = evaluate(question, store, locale, provider=fixture([proposal], []),
                              llm_first=True, agentic=True)
    assert not answer.facts and report["request_contract"]["clarification_category"] == "unsupported_filter"

    question = "Compare coverage at 500 m and PMR share among known statuses in Lyon 3 and Lyon 6."
    independent = clean_solve(question, REFERENCES, ())
    plan = plan_for(independent.plan).model_dump()
    uncertain = {"operation": "unsupported", "scope": plan["scope"], "mode": "all", "clarification": "measure"}
    answer, report = evaluate(question, store, provider=fixture([plan, uncertain, plan], []),
                              llm_first=True, agentic=True)
    assert answer.facts and not compare(answer, independent)
    assert report["hybrid_review"]["disagreement_detected"]
    assert report["tool_execution"]["execution_kind"] == "deterministic_fallback"


def check_adaptive_hybrid(store, stops, districts):
    question = "How many metro stop points are recorded in Lyon 6?"
    expected = len(ids_in(stops, districts, "69386", "metro"))
    good = {"operation": "count", "scope": ["69386"], "mode": "metro"}
    wrong = {**good, "mode": "all"}
    reviewer_calls = []

    def reviewer(model, original, rows):
        assert original == question and [row["agent"] for row in rows] == list("ABC")
        reviewer_calls.append(model)
        if model == "llama3.2:1b":
            raise ProviderDeadline("fixture")
        # An advisory preference for the wrong plan cannot change the verified count.
        return PlanReview(verdict="consistent", preferred_agent="A")

    provider_calls = []
    answer, report = run_analysis(question, store, (), (), "en", agentic=True, local_reviews=True, reviewer=reviewer,
                                  provider=fixture([wrong, good, good], provider_calls))
    assert [len(request["examples"]) for request in provider_calls] == [0, 1, 3]
    examples = provider_calls[2]["examples"]
    assert len({example["plan"]["operation"] for example in examples}) >= 2
    assert reviewer_calls == ["llama3.2:1b", "phi3:mini"]
    assert report["consensus_status"] == "partial_disagreement"
    assert report["hybrid_review"] == {"disagreement_detected": True, "advisory_only": True, "local_reviews_parsed": 1}
    assert [row["status"] for row in report["model_participation"]["local"]] == ["unavailable", "ok"]
    assert report["local_reviews"][0]["reason"] == "deadline"
    assert [fact.value for fact in answer.facts] == [expected]
    assert report["independent_verification"]["independent_disagreement"] == []
    assert report["sha256"] == report_hash({k: v for k, v in report.items() if k != "sha256"})

    def unavailable(*_):
        raise ProviderDeadline("fixture")

    answer, report = run_analysis(question, store, (), (), "en", agentic=True, local_reviews=True,
                                  reviewer=unavailable, provider=fixture([wrong, good, good], []))
    assert report["hybrid_review"]["disagreement_detected"] and not report["hybrid_review"]["local_reviews_parsed"]
    assert all(row["status"] == "unavailable" for row in report["local_reviews"])
    assert report["consensus_status"] == "partial_disagreement"
    assert [fact.value for fact in answer.facts] == [expected]

    def unexpected(*_):
        raise AssertionError("Local models must be skipped on Render")

    with patch.dict(os.environ, {"RENDER": "true"}):
        answer, report = run_analysis(question, store, (), (), "en", agentic=True, local_reviews=True,
                                      reviewer=unexpected, provider=fixture([wrong, good, good], []))
    assert all(row["status"] == "skipped" and row["reason"] == "cloud_mode" for row in report["local_reviews"])
    assert [fact.value for fact in answer.facts] == [expected]
    answer, report = run_analysis(question, store, (), (), "en", local_reviews=True, reviewer=unexpected,
                                  provider=fixture([good], []))
    assert all(row["reason"] == "no_disagreement" for row in report["local_reviews"])
    assert [row["status"] for row in report["model_participation"]["gemini"]] == ["ok", "skipped", "skipped"]
    assert report["consensus_status"] == "single_interpretation"
    question = "Compare coverage at 500 m and PMR share among known statuses in Lyon 4 and Lyon 9."
    plan = plan_for(interpret(question)[1]).model_dump()
    redundant = {**plan, "filters": ["accessibility"]}
    result, report = evaluate(question, store, provider=fixture([plan, redundant], []), llm_first=True, agentic=True)
    assert len(result.facts) == 4 and report["consensus_status"] == "consensus"
    assert report["gemini_plans"][1]["normalization"] == "accessibility_already_part_of_verified_measure"
    blocked = {**plan, "filters": ["accessibility", "time_window"]}
    result, report = evaluate(question, store, provider=fixture([blocked], []), llm_first=True, agentic=True)
    assert not result.facts and report["execution"]["numeric_authority"] == "withheld"
    print("PASS adaptive three-strategy disagreement, advisory local review, missing reviewer and Render guard")


if __name__ == "__main__":
    started = monotonic()
    stops, districts, indicators = oracle()
    store = FactStore()
    check_ranking(store, stops, districts)
    check_compositions(store, stops, districts, indicators)
    check_safety(store, indicators)
    check_semantic_holdback(store, stops, districts)
    check_analytical_scope(store, stops, districts)
    check_dynamic_tools(store, stops, districts)
    check_table_rejection_diagnostics(store)
    check_llm_first(store, stops, districts)
    check_mvp_contract(store, stops, districts)
    check_semantic_resolution(store)
    check_adaptive_hybrid(store, stops, districts)
    check_dashboard()
    print(f"Composable GIS suite completed in {monotonic()-started:.3f} seconds")
