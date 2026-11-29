"""Authenticate and exercise a real Gemini tool-call sequence when configured."""
from collections import deque
import argparse
from functools import partial
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assistant import FactStore, GEMINI_MODELS, GeminiBudget, NoRedirect
from consensus import report_hash, run_analysis
from gemini_agent import GeminiTiming, call_agent, gemini_settings, provider_reason, request_turn
from verification import clean_solve, verify_answer


CASES = (
    ("Count the tram boarding points recorded in Lyon 2.", "en", ()),
    ("Combien de points d’arrêt de bus dans Lyon 9 ?", "fr", ()),
    ("What percentage of boarding points in Lyon 8 have a tram service?", "en", ()),
    ("What is the aggregate stop density in Lyon 3?", "en", ()),
    ("Quelle est la couverture à 300 m de Lyon 1 ?", "fr", ()),
    ("Compare their coverage at 500 m.", "en", ("693820503", "693820501")),
    ("Compare the degree of route T4 and route T6.", "en", ()),
    ("Maximize coverage in IRIS 693820503 using candidates 10520, 2933, 33767 with budget 1 and 400 m radius.",
     "en", ()),
)
CASE_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError)
LYON_7 = "Combien y a-t-il de points d’arrêt de tramway dans le 7ᵉ arrondissement de Lyon ?"


def record(label, data):
    print(json.dumps({"stage": label, **data}), file=sys.stderr, flush=True)


def network_probe(timing):
    curl = shutil.which("curl")
    if not curl:
        record("network probe", {"result": "curl unavailable"})
        return
    try:
        result = subprocess.run([curl, "-q", "--noproxy", "*", "--silent", "--output", os.devnull,
                                 "--connect-timeout", str(timing.connect), "--max-time", str(timing.response),
                                 "--write-out", "%{http_code} %{time_namelookup} %{time_connect} %{time_appconnect} %{time_starttransfer} %{time_total}",
                                 "https://generativelanguage.googleapis.com/v1beta/models"],
                                capture_output=True, text=True, timeout=timing.response + 1, check=False)
        status, dns, tcp, tls, first_byte, total = result.stdout.split()
        record("unauthenticated network probe", {
            "http_status": int(status) or None, "curl_exit": result.returncode,
            "dns_s": float(dns), "tcp_after_dns_s": round(float(tcp)-float(dns), 4) if float(tcp) else None,
            "tls_after_tcp_s": round(float(tls)-float(tcp), 4) if float(tls) else None,
            "first_byte_s": float(first_byte) or None, "elapsed_s": float(total),
        })
    except (ValueError, OSError, subprocess.TimeoutExpired):
        record("network probe", {"result": "timing unavailable"})


def generation_probes(key, model, timing):
    parts = lambda text: [{"role": "user", "parts": [{"text": text}]}]
    base = {"generationConfig": {"maxOutputTokens": 256, "thinkingConfig":
            {"thinkingBudget": 0} if model.startswith("gemini-2.5") else {"thinkingLevel": "minimal"}}}
    request_turn(model, key, {**base, "contents": parts("Reply with the word ready.")},
                 timing.response, connect_timeout=timing.connect,
                 observer=partial(record, "minimal generation without tools"))
    response = request_turn(model, key, {**base, "contents": parts("Call echo with the value ready."),
        "tools": [{"functionDeclarations": [{"name": "echo", "parametersJsonSchema": {
            "type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}}]}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}},
        timing.response, connect_timeout=timing.connect, observer=partial(record, "minimal echo tool"))
    calls = [part["functionCall"] for candidate in response.get("candidates", [])
             for part in candidate.get("content", {}).get("parts", []) if "functionCall" in part]
    if not any(call.get("name") == "echo" and call.get("args", {}).get("value") == "ready" for call in calls):
        raise SystemExit("Minimal tool probe returned no matching echo function call.")


def verify(key, model, timing):
    print(f"Checking model metadata for {model}…", file=sys.stderr, flush=True)
    started = monotonic()
    request = Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}",
                      headers={"x-goog-api-key": key})
    with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=min(timing.connect + timing.response, timing.total)) as result:
        body = result.read(64_001)
        record("model metadata", {"http_status": result.status, "elapsed_s": round(monotonic()-started, 3)})
    if len(body) > 64_000:
        raise ValueError("Unexpected model metadata size")
    metadata = json.loads(body)
    if metadata.get("name") != f"models/{model}" or "generateContent" not in metadata.get("supportedGenerationMethods", []):
        raise SystemExit("Model metadata check failed: the configured model did not advertise generateContent.")
    print("Model metadata accepted. Starting authenticated function calling.", file=sys.stderr, flush=True)
    generation_probes(key, model, timing)
    store = FactStore()
    budget = GeminiBudget()
    passed = 0
    for index, (question, language, selected) in enumerate(CASES, 1):
        if index > 1:
            sleep(12)
        print(f"Running authenticated question {index}/{len(CASES)}…", file=sys.stderr, flush=True)
        started = monotonic()
        transport = partial(request_turn, connect_timeout=timing.connect,
                            observer=partial(record, f"analytical schema question {index} HTTP attempt"))
        try:
            independent = clean_solve(question, selected, [])
            result = call_agent(question, store, selected, [], language, key, model, deque(), budget,
                                transport=transport, timing=timing)
            verified = verify_answer(question, store, selected, [], independent, result, language)
        except CASE_ERRORS as exc:
            print(json.dumps({"question": question, "diagnostic": provider_reason(exc, budget, "en"),
                              "passed": False}), flush=True)
            if isinstance(exc, HTTPError) and exc.code == 429 and index < len(CASES):
                sleep(48)
            continue
        success = bool(result.facts and result.analysis_evidence
                       and verified.verification["status"] == "verified")
        passed += success
        print(json.dumps({"question": question, "model": model, "actual_tool_calls": result.analysis_evidence,
                          "passed": success,
                          "independent_status": verified.verification["status"],
                          "verification_comparison": verified.verification,
                          "final_values": [fact.value for fact in verified.facts], "usage": result.agent_usage,
                          "elapsed_s": round(monotonic()-started, 3)}), flush=True)
    print(f"{passed}/{len(CASES)} authenticated questions passed.", file=sys.stderr, flush=True)
    if passed != len(CASES):
        raise SystemExit(1)


def verify_consensus(key, model, timing):
    request_turn(model, key, {"contents": [{"parts": [{"text": "Reply with ready."}]}]},
                 timing.response, connect_timeout=timing.connect,
                 observer=partial(record, "minimal authenticated generation"))
    result, report = run_analysis(
        LYON_7, FactStore(), [], [], "fr", cloud=True, llm_first=False,
        provider={"key": key, "model": model, "session_requests": deque(),
                  "budget": GeminiBudget(), "timing": timing},
    )
    digest = report.pop("sha256")
    safe = digest == report_hash(report) and key not in json.dumps(report, ensure_ascii=False)
    independent = clean_solve(LYON_7, [], [])
    plans = report["gemini_plans"]
    valid = report["validated_parameters"] or {}
    passed = (safe and report["consensus_status"] == "consensus"
              and all(row["status"] == "ok" and row["attempts"] == 1 for row in plans)
              and valid.get("scope") == ["69387"] and valid.get("mode") == "tram"
              and valid.get("aggregation") == "distinct_count"
              and valid.get("unit") == "stop points"
              and report["independent_verification"].get("status") == "verified"
              and independent.status == "ok" and len(result.facts) == 1
              and result.facts[0].value == independent.values[0]["value"])
    if not safe:
        raise SystemExit("Report security or integrity check failed.")
    print(json.dumps({**report, "sha256": digest, "passed": passed}, ensure_ascii=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network-only", action="store_true", help="Measure network phases without using credentials.")
    parser.add_argument("--consensus", action="store_true", help="Run a minimal authenticated request and the Lyon 7 consensus workflow.")
    args = parser.parse_args()
    try:
        timing = GeminiTiming.from_env()
    except ValueError as exc:
        raise SystemExit(provider_reason(exc, GeminiBudget(), "en")) from None
    if args.network_only:
        network_probe(timing)
        raise SystemExit(0)
    key, model = gemini_settings()
    model = model.removeprefix("models/")
    if not key:
        raise SystemExit("Gemini is not configured in a supported source. No authenticated calls were made.")
    if model not in GEMINI_MODELS:
        raise SystemExit("Unsupported GEMINI_MODEL configuration.")
    try:
        if args.consensus:
            verify_consensus(key, model, timing)
        else:
            network_probe(timing)
            verify(key, model, timing)
    except CASE_ERRORS as exc:
        raise SystemExit(provider_reason(exc, GeminiBudget(), "en")) from None
