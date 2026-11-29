"""Test isolated provider plans and reviewers against the real deterministic GIS sources."""
from collections import deque
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError, URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assistant import FactStore, GeminiBudget
from consensus import AnalysisPlan, PlanRejection, PlanReview, decode_plan, ollama_review, report_hash, run_analysis
from gemini_agent import GeminiTiming, gemini_settings
from verification import clean_solve

QUESTION = "Combien y a-t-il de points d’arrêt de tramway dans le 7ᵉ arrondissement de Lyon ?"
BASE = AnalysisPlan(operation="count", scope=["69387"], mode="tram", dataset="stops",
                    aggregation="distinct_count", unit="stop points").model_dump()
RANK_QUESTION = ("Quel arrondissement de Lyon possède le plus grand nombre de points d’arrêt de tramway, "
                 "et combien en compte-t-il ?")


def response(plan):
    return {"candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [
        {"thought": True, "text": "private trace"},
        {"text": json.dumps(plan)},
    ]}}]}


def check_planner_diagnostics(store):
    compact = {"operation": "count", "scope": ["69387"], "mode": "tram"}
    assert decode_plan(response(compact)).model_dump() == BASE
    legacy_conflict = {**BASE, "dataset": "indicators"}
    # The old wire schema accepted each enum independently.
    assert AnalysisPlan.model_validate(legacy_conflict).dataset == "indicators"
    cases = [
        (response({**compact, "scope": [69387]}), "schema_string_type", "scope"),
        (response(legacy_conflict), "operation_metadata_mismatch", "dataset"),
        (response({**compact, "operation": "compose"}), "composition_requires_metrics", "metrics"),
        (response({**compact, "operation": "compose", "metrics": ["stop_count"], "derived": "ratio"}),
         "derived_requires_two_scopes", "scope"),
        (response({**compact, "fixture-secret-field": "fixture-secret-value"}), "schema_extra_forbidden", "unknown"),
        ({"candidates": [{"finishReason": "MAX_TOKENS"}]}, "truncated", "response"),
        ({"candidates": []}, "missing_candidate", "response"),
    ]
    for message, rule, field in cases:
        try:
            decode_plan(message)
        except PlanRejection as exc:
            assert (exc.rule, exc.field) == (rule, field)
        else:
            raise AssertionError(rule)
    with patch("consensus.event") as diagnostic:
        result, report, _, _ = run(store, [
            {**compact, "scope": [69387]}, compact,
            {**compact, "fixture-secret-field": "fixture-secret-value"}, compact, compact,
        ])
    assert result.facts[0].value == 25 and report["consensus_status"] == "consensus"
    assert [row.get("validation_failures") for row in report["gemini_plans"]] == [
        [{"rule": "schema_string_type", "field": "scope"}],
        [{"rule": "schema_extra_forbidden", "field": "unknown"}], None,
    ]
    assert "fixture-secret" not in json.dumps(report)
    assert [entry.kwargs["category"] for entry in diagnostic.call_args_list if entry.args[1] == "planner_rejected"] == [
        "schema_string_type:scope", "schema_extra_forbidden:unknown",
    ]
    print("PASS compact planner wire format, field-level rejection diagnostics, and sanitized retry")


def run(store, messages, *, cloud=False, enable_review=True, reviewer=None, question=QUESTION,
        selected=(), previous=()):
    sent = []
    queue = iter(messages)

    def transport(model, key, payload, timeout):
        sent.append(payload)
        item = next(queue)
        if isinstance(item, Exception):
            raise item
        return response(item)

    provider = dict(key="fixture-credential", model="gemini-2.5-flash-lite", session_requests=deque(),
                    budget=GeminiBudget(), timing=GeminiTiming(retries=0), transport=transport)
    kwargs = {"reviewer": reviewer} if reviewer else {}
    result, report = run_analysis(question, store, selected, previous, "fr", provider=provider, cloud=cloud,
                                  local_reviews=enable_review, llm_first=False, **kwargs)
    contents = [json.loads(item["contents"][0]["parts"][0]["text"]) for item in sent]
    copy = dict(report)
    assert report_hash({key: value for key, value in copy.items() if key != "sha256"}) == report["sha256"]
    serialized = json.dumps(report)
    assert "fixture-credential" not in serialized and "private trace" not in serialized
    return result, report, contents, sent


def check_settings():
    with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
        root = Path(directory)
        module = root / "gemini_agent.py"
        (root / ".streamlit").mkdir()
        (root / ".env").write_text("GEMINI_API_KEY=dotenv-fixture\n", encoding="utf-8")
        (root / ".env.local").write_text("GEMINI_API_KEY=local-fixture\n", encoding="utf-8")
        secrets = root / ".streamlit/secrets.toml"
        with patch("gemini_agent.__file__", str(module)), patch("gemini_agent.Path.home", return_value=root / "home"):
            assert gemini_settings()[0] == "local-fixture"
            secrets.write_text('[gemini]\nGEMINI_API_KEY="toml-fixture"\n', encoding="utf-8")
            assert gemini_settings()[0] == "toml-fixture"
            assert "GEMINI_API_KEY" not in os.environ
            with patch.dict(os.environ, {"GEMINI_API_KEY": "exported-fixture"}):
                assert gemini_settings()[0] == "exported-fixture"
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                assert gemini_settings()[0] == ""
            with patch.dict(os.environ, {"RENDER": "true"}):
                assert gemini_settings()[0] == ""


def check_district_ranking(store):
    import independent_solver
    from verification import compare, recompute

    outside_iris = ["690030000", "690290101"]
    plan = dict(BASE, operation="rank_stops", aggregation="rank_distinct_count", scope=["69123"])
    wrong = dict(plan, scope=["69387"])
    # The geometry replay independently confirmed this nine-district breakdown.
    breakdown = [(8, 45), (7, 25), (3, 22), (2, 10), (6, 4), (1, 0), (4, 0), (5, 0), (9, 0)]
    for plans, resolution in (([plan] * 3, "accepted"), ([wrong, wrong, plan], "resolved_by_gis")):
        result, report, prompts, _ = run(store, plans, cloud=True, question=RANK_QUESTION,
                                         selected=outside_iris, previous=["69387"])
        assert report["validated_parameters"] == plan and report["resolution"] == resolution
        assert report["independent_verification"]["status"] == "verified"
        assert [(int(row["scope"][-1]), row["value"]) for row in report["district_ranking"]] == breakdown
        assert [row["rank"] for row in report["district_ranking"]] == [1, 2, 3, 4, 5, 6, 6, 6, 6]
        assert "Lyon 8ᵉ arrondissement" in result.explanation and "45 points" in result.explanation
        assert all(p["question"] == RANK_QUESTION and not p["selected"] and not p["previous"] for p in prompts)
        if resolution == "resolved_by_gis":
            assert report["independent_verification"]["independent_disagreement"] == []
            assert all(row["status"] == "skipped" for row in report["local_reviews"])

    english = "Which Lyon district has the most tram stop points?"
    _, report = run_analysis(english, store, outside_iris, [], "en", cloud=True)
    assert report["district_ranking"][0] == {"scope": "69388", "rank": 1, "value": 45}
    _, report = run_analysis("Quel arrondissement de Lyon compte le plus d’arrêts de tram ?", store,
                             outside_iris, [], "fr", cloud=True)
    assert report["district_ranking"][0]["value"] == 45
    for question in (
        "Which Lyon district has the most weekday bus stops?",
        "Which Lyon district has the most train stops?",
        "Which Lyon district has the most metro and tram stops?",
        "Which Lyon district has the most tram stops with shelters?",
        "Which Lyon district has the most bus stops, excluding Lyon 8?",
        "Quel arrondissement de Lyon a plus de 15 arrêts de tram ?",
    ):
        result, report = run_analysis(question, store, outside_iris, [], "en", cloud=True)
        assert not result.facts and "district_ranking" not in report
        assert "unsupported" in result.explanation

    independent = clean_solve(RANK_QUESTION, [], [])
    primary = recompute(store, independent.plan, "fr")
    primary.analysis_evidence[0]["rows"][0]["stop_ids_sha256"] = "wrong identities"
    assert compare(primary, independent) == ["District stop record identities differ"]
    records = independent_solver.records
    with patch.object(independent_solver, "records", side_effect=lambda name: (
            (*records(name), records(name)[0]) if name == "stops" else records(name))):
        result, report = run_analysis(RANK_QUESTION, store, [], [], "fr", cloud=True)
        assert not result.facts and "district_ranking" not in report
    print("PASS nine-district stop ranking, ties, scope precedence, blind dispute, identity checks and unsupported filters")


def main():
    check_settings()
    from data_catalog import geometry_table, tabular
    before = geometry_table.cache_info().currsize
    assert {"code_ligne", "famille_transport"} <= set(tabular("bus").columns)
    assert geometry_table.cache_info().currsize == before
    store = FactStore()
    check_planner_diagnostics(store)
    check_district_ranking(store)
    expected = clean_solve(QUESTION, [], [])
    assert expected.plan.areas == ("69387",) and expected.plan.mode == "tram"
    assert expected.values[0]["value"] == 25
    calls = []

    def reviewer(model, question, rows):
        assert question == QUESTION
        calls.append(model)
        if model.startswith("llama"):
            raise URLError("unavailable")
        return PlanReview(verdict="missing_filter", preferred_agent="A", issues=["missing_filter"])

    result, report, contexts, payloads = run(store, [BASE] * 3, reviewer=reviewer)
    assert [len(context["examples"]) for context in contexts] == [0, 1, 3]
    assert all(set(context) == {"question", "selected", "previous", "examples"} for context in contexts)
    assert all(context["question"] == QUESTION for context in contexts)
    assert len({json.dumps(p["generationConfig"]["responseJsonSchema"], sort_keys=True) for p in payloads}) == 1
    for payload, context in zip(payloads, contexts):
        schema = payload["generationConfig"]["responseJsonSchema"]
        assert set(schema["required"]) == {"operation", "scope", "mode"}
        assert not {"dataset", "aggregation", "unit"} & set(schema["properties"])
        assert all(set(example["plan"]) <= set(schema["properties"]) for example in context["examples"])
    assert report["consensus_status"] == "consensus" and not calls
    assert result.facts[0].value == expected.values[0]["value"]
    assert "25 points d’arrêt" in report["simple_explanation"]
    assert "identifiants" in report["expert_explanation"]

    wrong = dict(BASE, mode="all")
    other = dict(BASE, scope=["69388"])
    for inputs, status in (([BASE, BASE, wrong], "partial_disagreement"),
                           ([BASE, wrong, other], "complete_disagreement"),
                           ([wrong] * 3, "consensus")):
        calls.clear()
        result, report, _, _ = run(store, inputs, reviewer=reviewer)
        assert report["consensus_status"] == status
        assert "mode" in report["disagreements"]
        assert calls == ["llama3.2:1b", "phi3:mini"]
        assert [entry["status"] for entry in report["local_reviews"]] == ["unavailable", "ok"]
        assert report["validated_parameters"]["mode"] == "tram" and result.facts[0].value == 25
        assert not report["independent_verification"]["independent_disagreement"]

    calls.clear()
    _, cloud_report, _, _ = run(store, [BASE, wrong, other], cloud=True, reviewer=reviewer)
    assert not calls
    assert [entry["status"] for entry in cloud_report["local_reviews"]] == ["skipped", "skipped"]
    assert cloud_report["independent_verification"]["status"] == "verified"
    run(store, [BASE, wrong, other], enable_review=False, reviewer=reviewer)
    assert not calls
    with patch("consensus.solve_blind", return_value={"status": "unavailable"}):
        result, report, _, _ = run(store, [BASE, wrong, other], cloud=True)
        assert result.status == "unverified" and not result.facts and report["gis_result"] == []

    invalid = dict(BASE, radius_m="500", injected_value=170)
    result, report, _, _ = run(store, [invalid, invalid, BASE, BASE], cloud=True)
    assert report["gemini_plans"][0]["status"] == "unavailable"
    assert report["consensus_status"] == "incomplete" and result.facts[0].value == 25
    for code in (429, 503):
        failure = HTTPError("https://example.invalid", code, "", {}, BytesIO())
        result, report, contexts, _ = run(store, [failure], reviewer=reviewer)
        assert len(contexts) == 1 and report["consensus_status"] == "provider_unavailable"
        assert str(code) in result.fallback_reason and result.facts[0].value == 25

    with patch("consensus.build_opener") as opener:
        rules = []
        for model in ("llama3.2:1b", "phi3:mini"):
            reviewer_json = {"verdict": "wrong_scope", "preferred_agent": "none", "issues": ["wrong_scope"]}
            opener.return_value.open.return_value = BytesIO(json.dumps(
                {"message": {"content": json.dumps(reviewer_json)}}).encode())
            review = ollama_review(model, QUESTION, [{"agent": "A", "plan": BASE}])
            request = opener.return_value.open.call_args.args[0]
            sent = json.loads(request.data)
            assert request.full_url == "http://localhost:11434/api/chat"
            assert sent["model"] == model and sent["keep_alive"] == 0
            assert sent["options"]["num_ctx"] == 2048 and sent["options"]["num_predict"] == 128
            assert review.verdict == "wrong_scope"
            rules.append(sent["messages"][0]["content"])
        assert len(set(rules)) == 2

    print("PASS independent prompts, shared schema, consensus/disagreement, sequential review, cloud guard,")
    print("     429/503 fallback, unresolved holdback, GIS verification and report integrity")


if __name__ == "__main__":
    main()
