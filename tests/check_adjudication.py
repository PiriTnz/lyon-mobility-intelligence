"""Real source checks for the three-way adjudication path. No provider calls."""
from dataclasses import fields, replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adjudicator import compare_blind
from analytical_tools import Executor
from assistant import FactStore
from gemini_agent import Presentation, render
from third_solver import BlindInput, freeze, solve_blind
from verification import clean_solve, compare, recompute, same, verify_answer

CASES = (
    ("Count recorded bus boarding points in Lyon 1.", ()),
    ("Combien de points d’arrêt de tram dans Lyon 3 ?", ()),
    ("Count metro stop points recorded in Lyon 6.", ()),
    ("Count the bus stops recorded in Lyon 8.", ()),
    ("Count tram stops inside IRIS 693820503.", ()),
    ("What proportion of stops in Lyon 3 have a tram service?", ()),
    ("What percentage of stop points in Lyon 6 have bus service?", ()),
    ("Give aggregate stop density in Lyon 8.", ()),
    ("Mesurez la densité dans Lyon 4.", ()),
    ("Report the 500 m coverage of IRIS 693820501.", ()),
    ("Quelle est la couverture à 300 m de Lyon 1 ?", ()),
    ("Compare their coverage at 500 m.", ("693820503", "693820501")),
    ("Compare the degree of route T2 and route T5.", ()),
    ("Maximize coverage in IRIS 693820503 using candidates 10520, 2933, 33767 with budget 2 and 300 m radius.", ()),
    ("How many tram boarding points are recorded in Centre?", ()),
    ("What is the travel time between Lyon 1 and Lyon 7?", ()),
)


def tested(question, outcome):
    detail = outcome.verification
    print(json.dumps({"question": question, "status": detail["status"],
                      "values": [fact.value for fact in outcome.facts],
                      "second_runtime_s": detail["independent"]["runtime_s"],
                      "third_runtime_s": detail.get("third", {}).get("runtime_s"),
                      "adjudication_s": detail.get("adjudication_s"),
                      "corrections": max(0, len(detail["attempts"])-1),
                      "issues": detail.get("disagreement"),
                      "provider_calls": 0}))


def run():
    store = FactStore()
    for question, context in CASES:
        blind = clean_solve(question, [], context)
        third = solve_blind(freeze(question, [], context))
        if blind.status != "ok":
            assert blind.status in {"unsupported", "ambiguous"} and third["status"] in {"unsupported", "ambiguous"}
            print(json.dumps({"question": question, "blind": blind.status, "third": third["status"]}))
            continue
        assert not compare_blind(blind, third, same), (question, blind, third)
        primary = recompute(store, blind.plan, "en")
        with patch("third_solver.solve_blind", side_effect=AssertionError("unneeded third computation")):
            outcome = verify_answer(question, store, [], context, blind, primary, "en")
        assert outcome.verification["status"] == "verified"
        tested(question, outcome)

    # General regressions for alternate but equivalent operations on actual stop data.
    for question, context in (*CASES[:3], ("Count the tram boarding points recorded in Lyon 2.", ())):
        blind = clean_solve(question, [], context)
        frozen = freeze(question, [], context)
        third = solve_blind(frozen)  # no primary answer exists yet
        assert not compare_blind(blind, third, same)
        for filters, scope, measure in (
            ([], list(blind.plan.areas), {"op": "count_distinct", "column": "id"}),
            ([{"column": "insee", "op": "eq", "value": blind.plan.areas[0]}], [], {"op": "count"}),
        ):
            executor = Executor(store)
            executor.run("analyze_table", {"dataset":"stops", "scope":scope, "filters":filters,
                                           "mode":blind.plan.mode, "measures":[measure]})
            primary = render(executor, Presentation(refs=["e1"]), "en", {})
            outcome = verify_answer(question, store, [], context, blind, primary, "en")
            # Recorded insee can legitimately have a different stop population.
            if filters and outcome.verification["status"] != "verified":
                assert "identities" in " ".join(outcome.verification["attempts"][0]["issues"])
            else:
                assert outcome.verification["status"] == "verified"
            if "recorded in Lyon 2" in question:
                print(json.dumps({"question": question, "primary": primary.analysis_evidence,
                                  "second": outcome.verification["independent"], "third_blind": third,
                                  "outcome": outcome.verification["status"],
                                  "issues": outcome.verification["attempts"][0]["issues"]}, ensure_ascii=False))

    q, context = CASES[0]
    blind = clean_solve(q, [], context)
    base = recompute(store, blind.plan, "en")
    real_third = solve_blind
    def spy(request):
        assert isinstance(request, BlindInput)
        assert {f.name for f in fields(request)} == {"question", "selected", "previous", "versions"}
        assert request.question == q
        return real_third(request)

    def fault(kind):
        answer = base.model_copy(deep=True)
        entry = answer.analysis_evidence[0]
        args = entry["arguments"]
        if kind == "value":
            entry["rows"][0]["metrics"][0]["value"] += 1
            answer.facts[0].value += 1
        elif kind == "scope":
            args["scope"] = ["69382"]
        elif kind == "mode":
            args["mode"] = "tram"
        elif kind == "version":
            entry["versions"]["processed/stops.geojson"] = "outdated"
        elif kind == "identities":
            args["stop_ids_sha256"] = "different stop population"
        return answer

    for kind in ("value", "scope", "mode", "version", "identities"):
        with patch("third_solver.solve_blind", side_effect=spy) as called:
            outcome = verify_answer(q, store, [], context, blind, fault(kind), "en")
        assert called.call_count == 1
        assert len(outcome.verification["attempts"]) <= 3
        assert outcome.verification["status"] == ("disputed" if kind == "version" else "corrected_verified")
        tested(kind, outcome)

    # Initial numeric agreement is insufficient without identity proof. The third
    # solver's source evidence vetoes the matching primary/second numeric claim.
    altered_detail = {**blind.detail, blind.plan.areas[0]: {**blind.detail[blind.plan.areas[0]],
                         "matched_ids_sha256": "incorrect shared input", "matched_ids": ["999999"]}}
    shared = replace(blind, detail=altered_detail)
    decision = verify_answer(q, store, [], context, shared, fault("identities"), "en")
    assert decision.verification["status"] == "disputed" and not decision.facts
    assert "identity mismatch" in str(decision.verification["disagreement"])
    tested("shared assumption", decision)

    with patch("third_solver.solve_blind", side_effect=lambda request: real_third(request, seconds=0)):
        result = verify_answer(q, store, [], context, blind, fault("value"), "en")
    assert result.verification["third"]["status"] == "timeout" and not result.facts
    tested("third timeout", result)
    print("PASS 16 novel questions, real source evidence, alternate count forms, blind inputs, lazy activation and seven controlled failures")


if __name__ == "__main__":
    run()
