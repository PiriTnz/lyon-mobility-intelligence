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
from consensus import AnalysisPlan, PlanReview, ollama_review, report_hash, run_analysis
from gemini_agent import GeminiTiming, gemini_settings
from verification import clean_solve

QUESTION = "Combien y a-t-il de points d’arrêt de tramway dans le 7ᵉ arrondissement de Lyon ?"
BASE = AnalysisPlan(operation="count", scope=["69387"], mode="tram", dataset="stops",
                    aggregation="distinct_count", unit="stop points").model_dump()


def response(plan):
    return {"candidates": [{"content": {"parts": [
        {"thought": True, "text": "private trace"},
        {"text": json.dumps(plan)},
    ]}}]}


def run(store, messages, *, cloud=False, enable_review=True, reviewer=None):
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
    result, report = run_analysis(QUESTION, store, [], [], "fr", provider=provider, cloud=cloud,
                                  local_reviews=enable_review, **kwargs)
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


def main():
    check_settings()
    from data_catalog import geometry_table, tabular
    before = geometry_table.cache_info().currsize
    assert {"code_ligne", "famille_transport"} <= set(tabular("bus").columns)
    assert geometry_table.cache_info().currsize == before
    store = FactStore()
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
