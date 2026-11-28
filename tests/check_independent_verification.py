"""Blind verification acceptance on real source files; mock transport only where noted."""
from collections import deque
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant import Answer, DEFAULT_GEMINI_MODEL, FactStore, GeminiBudget
from gemini_agent import call_agent
from verification import clean_solve, compare, recompute, same, verify_answer

CASES = (
    ("How many tram stops are recorded in Lyon 7?", (), (25,)),
    ("Count metro stop points in Lyon 1.", (), (5,)),
    ("Combien de points d’arrêt de bus dans Lyon 9 ?", (), (196,)),
    ("What is the aggregate stop density in Lyon 3?", (), (27.394562278970092,)),
    ("What percentage of boarding points in Lyon 8 have a tram service?", (), (27.607361963190183,)),
    ("What is the 300 m coverage in Lyon 6?", (), (90.51944582687766,)),
    ("Compare the 300 m coverage of the first two.", ("693820503", "693820501"), (100.0, 99.81873255202743)),
    ("Compare the degree of route T4 and route T6.", (), (66, 50)),
    ("Maximize coverage in IRIS 693820503 using candidates 10520, 2933, 33767 with budget 1 and 400 m radius.",
     (), (27, 31)),
    ("Count bus stops in Centre.", (), "ambiguous"),
    ("What is the travel time from Lyon 4 to Lyon 8?", (), "unsupported"),
    ("Count stops in Lyon 12.", (), "unknown"),
    ("How many accessible bus stops are recorded in Lyon 8?", (), "unsupported"),
)


def show(question, result):
    proof = result.verification
    print(json.dumps({"question": question, "status": proof["status"], "independent": proof["independent"],
                      "primary_tool_calls": result.analysis_evidence, "attempts": proof["attempts"]}, ensure_ascii=False))


def check_cases(store):
    for question, context, expected in CASES:
        independent = clean_solve(question, [], context)
        if isinstance(expected, str):
            assert independent.status == expected, (question, independent)
            primary = Answer(status="clarification_or_unsupported", explanation="Clarify", facts=[], backend="test")
            result = verify_answer(question, store, [], context, independent, primary, "en")
            assert result.verification["status"] == ("unsupported" if expected == "unsupported" else "clarification_consistent")
        else:
            assert independent.status == "ok", (question, independent)
            assert len(expected) == len(independent.values)
            assert all(same(v, item["value"], item["unit"]) for v, item in zip(expected, independent.values))
            primary = recompute(store, independent.plan, "en")
            result = verify_answer(question, store, [], context, independent, primary, "en")
            assert result.verification["status"] == "verified", (question, result.verification)
        show(question, result)


def check_failures(store):
    q = CASES[0][0]
    blind = clean_solve(q, [], [])
    baseline = recompute(store, blind.plan, "en")
    changed = baseline.model_copy(deep=True)
    changed.analysis_evidence[0]["rows"][0]["metrics"][0]["value"] += 1
    changed.facts[0].value += 1
    result = verify_answer(q, store, [], [], blind, changed, "en")
    assert result.verification["status"] == "corrected_verified"
    assert [f.value for f in result.facts] == [25]
    assert len(result.verification["attempts"]) == 3 and result.verification["attempts"][0]["issues"]
    show("Injected off-by-one", result)

    wrong_filter = baseline.model_copy(deep=True)
    wrong_filter.analysis_evidence[0]["arguments"]["filters"] = [{"column":"pmr", "op":"eq", "value":True}]
    assert "filters" in compare(wrong_filter, blind)[0]
    wrong_scope = baseline.model_copy(deep=True)
    wrong_scope.analysis_evidence[0]["arguments"]["scope"] = ["69382"]
    assert "scope" in compare(wrong_scope, blind)[0]
    wrong_units = baseline.model_copy(deep=True)
    wrong_units.facts[0].unit = "km²"
    assert "unit" in compare(wrong_units, blind)[0]

    stale = baseline.model_copy(deep=True)
    stale.analysis_evidence[0]["versions"]["processed/stops.geojson"] = "stale"
    result = verify_answer(q, store, [], [], blind, stale, "en")
    assert result.verification["status"] == "disputed" and not result.facts
    assert len(result.verification["attempts"]) == 1
    show("Injected snapshot mismatch", result)

    diverged = replace(blind, values=[{"value": 999, "unit": "stop points"}])
    with patch("verification.clean_solve", return_value=diverged) as tried:
        result = verify_answer(q, store, [], [], blind, changed, "en")
        assert result.verification["status"] == "disputed" and not result.facts
        assert tried.call_count == 1
    show("Independent strategies disagree", result)

    question = CASES[8][0]
    opt = clean_solve(question, [], [])
    solver = recompute(store, opt.plan, "en")
    solver.analysis_evidence[0]["arguments"]["formulation"]["selected_sites"] = ["999999"]
    assert "infeasible" in compare(solver, opt)[0]
    solver.analysis_evidence[0]["arguments"]["budget"] = 3
    assert "optimization constraints" in compare(solver, opt)[0]


def check_mocked_llm(store):
    # The source solver is called first and receives only the original question and pre-turn context.
    q = CASES[4][0]
    independent = clean_solve(q, [], [])
    area, mode = independent.plan.areas[0], independent.plan.mode
    calls = deque([
        ("analyze_table", {"dataset":"stops", "scope":[area], "mode":mode, "measures":[{"op":"count"}]}),
        ("analyze_spatial", {"operation":"join", "area":area}),
        ("calculate", {"operation":"percent", "left":"e1r1m0", "right":"e2r1m0"}),
        ("present_analysis", {"refs":["e3", "e1", "e2"], "framing":"comparison"}),
    ])
    def transport(_model, _key, payload, _timeout):
        name, args = calls.popleft()
        assert q in payload["contents"][0]["parts"][0]["text"]
        return {"candidates":[{"content":{"role":"model", "parts":[{"functionCall":{"name":name,"args":args}}]}}]}
    primary = call_agent(q, store, [], [], "en", "mock-transport-key", DEFAULT_GEMINI_MODEL,
                         deque(), GeminiBudget(), transport=transport)
    assert not calls and primary.facts
    result = verify_answer(q, store, [], [], independent, primary, "en")
    assert result.verification["status"] == "verified", result.verification
    show(q + " (mocked Gemini; real execution)", result)


if __name__ == "__main__":
    store = FactStore()
    check_cases(store)
    check_failures(store)
    check_mocked_llm(store)
    print("PASS 13 new questions, independent tool evidence, mocked function calls, two-retry recovery and fail-closed cases")
