"""Opt-in live acceptance with an independent GIS oracle and a hard transport cap."""

import argparse
import hashlib
import json
import math
import os
import resource
import runpy
import statistics
import sys
from functools import partial
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--suite", choices=("original", "generalization", "all"), default="all"
)
parser.add_argument(
    "--case",
    type=int,
    action="append",
    choices=range(1, 15),
    help="Run only the selected case numbers",
)
options = parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.update(
    TCL_MODE="local",
    TCL_ENABLE_OLLAMA_REVIEW="0",
    TCL_ENABLE_AGENTIC_ANALYSIS="1",
    GEMINI_MAX_RETRIES="0",
)
from gemini_agent import gemini_settings, request_turn

key, model = gemini_settings()
print(json.dumps({"credential_resolved": bool(key), "model": model}), flush=True)
if not key:
    sys.exit(1)
from data_catalog import stop_identity_digest
import consensus
from streamlit.testing.v1 import AppTest

cases = [
    (
        "en",
        "How many tram stop points are recorded in Lyon 5?",
        ["69385"],
        "tram",
        "count",
    ),
    (
        "fr",
        "Compare le nombre de points d’arrêt de bus à Lyon 4 et Lyon 1 et calcule l’écart.",
        ["69384", "69381"],
        "bus",
        "compose",
    ),
    (
        "en",
        "Give me a tally of metro boarding records within Lyon 8.",
        ["69388"],
        "metro",
        "count",
    ),
    (
        "fr",
        "Combien de pints d’embarqement du tram à Lyon 3 ?",
        ["69383"],
        "tram",
        "count",
    ),
    ("en", "how many bus istations are there in lyon 4?", [], None, "ambiguous"),
    (
        "fr",
        "Combien de points d’arrêt de bus à Lyon 5 sont desservis le dimanche ?",
        [],
        None,
        "unsupported",
    ),
    ("en", "How many bus stop points are in Bron?", ["69029"], "bus", "count"),
    (
        "en",
        "Compare the number of metro stop points in Lyon 9 and Lyon 2 and give the difference.",
        ["69389", "69382"],
        "metro",
        "compose",
    ),
    (
        "en",
        "How many funicular stop points are recorded in Lyon 2?",
        ["69382"],
        "funicular",
        "count",
    ),
    (
        "fr",
        "Compare le nombre de points d’arrêt de tramway à Lyon 8 et Lyon 4 et donne la différence.",
        ["69388", "69384"],
        "tram",
        "compose",
    ),
    (
        "fr",
        "Quelle est la couverture géographique à 300 m à Bron ?",
        ["69029"],
        "all",
        "coverage_300",
    ),
    (
        "en",
        "Compare density and coverage at 500 m in Lyon 1 and Lyon 6.",
        ["69381", "69386"],
        "all",
        "density_coverage",
    ),
    (
        "fr",
        "Quelle est la part PMR parmi les statuts connus à Lyon 3 ?",
        ["69383"],
        "all",
        "pmr_share",
    ),
    (
        "en",
        "How many metro stop points with shelters are in Villeurbanne?",
        [],
        None,
        "unsupported",
    ),
]
oracle = runpy.run_path(str(ROOT / "scripts/evaluate-multi-agent.py"))["source_data"]()
stops, district, indicators = oracle[:3]
case_num = 0
calls = []
MAX_CALLS = 34


class CapReached(BaseException):
    pass


def transport(model, key, payload, timeout):
    if len(calls) >= MAX_CALLS:
        raise CapReached()
    row = {
        "case": case_num,
        "attempt": len(calls) + 1,
        "stage": "tool" if "tools" in payload else "planner",
    }
    calls.append(row)
    started = monotonic()
    try:
        response = request_turn(model, key, payload, timeout)
        row["http"] = 200
        usage = response.get("usageMetadata", {})
        row["total_tokens"] = (
            usage.get("totalTokenCount")
            if type(usage.get("totalTokenCount")) is int
            else None
        )
        if row["stage"] == "planner":
            context = {}
            try:
                plan = consensus.decode_plan(response, context=context)
                row["shape"] = {
                    "operation": plan.operation,
                    "places": len(context["places"]),
                    "has_measure_quote": bool(context["measure_text"]),
                    "unit": context["unit_basis"],
                    "clarification": context["clarification"],
                }
            except consensus.PlanRejection as exc:
                row["decoder"] = {"rule": exc.rule, "field": exc.field}
        return response
    except Exception as exc:
        row.update(
            error=type(exc).__name__,
            http=getattr(exc, "code", None),
            cause=type(getattr(exc, "reason", None)).__name__,
        )
        raise
    finally:
        row["seconds"] = round(monotonic() - started, 3)
        print(json.dumps({"transport": row}), flush=True)


agent = consensus.call_agent


def call_agent(*args, **kwargs):
    kwargs["transport"] = transport
    return agent(*args, **kwargs)


def hashes_match(report, scopes, id_sets, operation):
    replay = report["independent_verification"]["source_solver"]
    detail = replay["detail"]
    if operation == "compose":
        return all(
            detail.get(scope, {}).get("stop_count", {}).get("matched_ids_sha256")
            == stop_identity_digest(ids)
            for scope, ids in zip(scopes, id_sets)
        )
    return all(
        detail.get(scope, {}).get("matched_ids_sha256") == stop_identity_digest(ids)
        for scope, ids in zip(scopes, id_sets)
    )


rows = []
last_start = None
with patch.object(
    consensus, "collect", partial(consensus.collect, transport=transport)
), patch.object(consensus, "call_agent", call_agent):
    for case_num, (locale, question, scopes, mode, operation) in enumerate(cases, 1):
        if (
            options.suite == "original"
            and case_num > 8
            or options.suite == "generalization"
            and case_num <= 8
        ):
            continue
        if options.case and case_num not in options.case:
            continue
        if len(calls) >= MAX_CALLS:
            break
        id_sets = [
            {
                s
                for s, i, _, m in stops
                if (i == scope or district.get(i) == scope) and mode in m
            }
            for scope in scopes
        ]
        expected = [len(ids) for ids in id_sets]
        if operation == "compose":
            expected.append(expected[0] - expected[1])
        if operation in {"coverage_300", "density_coverage", "pmr_share"}:
            expected = []
            for scope in scopes:
                source = [
                    r
                    for r in indicators
                    if r["insee"] == scope or r["iris_code"] == scope
                ]

                def total(key):
                    return math.fsum(float(r[key]) for r in source)

                if operation == "coverage_300":
                    expected.append(100 * total("covered_300m_km2") / total("area_km2"))
                elif operation == "density_coverage":
                    expected.extend(
                        [
                            total("stops") / total("area_km2"),
                            100 * total("covered_500m_km2") / total("area_km2"),
                        ]
                    )
                else:
                    expected.append(
                        100
                        * total("pmr_positive")
                        / (total("pmr_positive") + total("pmr_negative"))
                    )
        print(
            json.dumps(
                {
                    "case": case_num,
                    "question": question,
                    "expected": expected,
                    "expected_outcome": operation,
                    "geography": scopes,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        startup_begin = monotonic()
        app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=90).run()
        startup_s = round(monotonic() - startup_begin, 3)
        if locale == "en":
            app.sidebar.radio(key="dashboard_locale").set_value("🇬🇧 English").run()
        choices = app.multiselect(key=f"gis_chat_areas_{locale}")
        reference = next(
            option for option in choices.options if option.endswith("(690030000)")
        )
        choices.set_value([reference]).run()
        if last_start is not None:
            sleep(max(0, 12.3 - (monotonic() - last_start)))
        last_start = monotonic()
        first_attempt = len(calls)
        try:
            app.chat_input[0].set_value(question).run()
        except CapReached:
            print(json.dumps({"case": case_num, "stop": "transport_cap"}), flush=True)
            break
        if app.exception:
            print(
                json.dumps(
                    {
                        "case": case_num,
                        "stop": "app_exception",
                        "count": len(app.exception),
                    }
                ),
                flush=True,
            )
            break
        elapsed = monotonic() - last_start
        history = "gis_conversation" if locale == "fr" else "gis_conversation_en"
        _, answer, *_, report = app.session_state[history][-1]
        payload = {k: v for k, v in report.items() if k != "sha256"}
        digest = hashlib.sha256(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()
        assert digest == report["sha256"] and key not in json.dumps(report)
        values = [f["value"] for f in report["gis_result"]]
        status = report["independent_verification"]["status"]
        scope = report["request_contract"]["scope"]
        tooling = report["tool_execution"]
        row = {
            "case": case_num,
            "calls": len(calls) - first_attempt,
            "values": values,
            "scope": scope,
            "expected": expected,
            "contract": report["request_contract"],
            "execution": report["execution"],
            "proof": status,
            "identity_digests_match": (
                hashes_match(report, scopes, id_sets, operation)
                if values and operation in {"count", "compose"}
                else None
            ),
            "tooling": {k: v for k, v in tooling.items() if k != "steps"},
            "agents": [
                {
                    k: r.get(k)
                    for k in (
                        "agent",
                        "status",
                        "plan",
                        "validation_failures",
                        "category",
                        "attempts",
                        "seconds",
                        "normalization",
                        "repair_attempted",
                    )
                }
                for r in report["gemini_plans"]
            ],
            "semantic_numerical_match": (
                len(values) == len(expected)
                and all(
                    math.isclose(x, y, rel_tol=1e-9) for x, y in zip(values, expected)
                )
                and scope == scopes
                and status == "verified"
                and report.get("validated_parameters", {}).get("mode") == mode
                if expected
                else not values
                and report["execution"]["query_status"] == operation
                and (
                    operation != "ambiguous"
                    or report["request_contract"]["clarification"] == "unit"
                )
            ),
            "answer": answer.explanation,
            "startup_s": startup_s,
            "elapsed_s": round(elapsed, 3),
            "server_s": report["execution_times_s"]["total"],
            "stage_seconds": report["execution_times_s"],
            "peak_rss_mib": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1048576 if sys.platform == "darwin" else 1024),
                1,
            ),
        }
        if values and case_num in {1, 2, 8, 13}:
            app.sidebar.selectbox(key=f"dashboard_mode_{locale}").set_value(
                "Expert mode" if locale == "en" else "Mode expert"
            ).run()
            row["same_mode_report"] = (
                not app.exception
                and app.session_state[history][-1][5] == report
                and bool(app.get("download_button"))
            )
        if (
            not row["semantic_numerical_match"]
            or row["identity_digests_match"] is False
        ):
            row["classification"] = "failed"
        elif expected:
            row["classification"] = (
                "direct_compiled"
                if tooling.get("used_for_answer")
                else "deterministic_fallback"
            )
        else:
            row["classification"] = operation
        rows.append(row)
        print(json.dumps({"result": row}, ensure_ascii=False), flush=True)
        if any(
            r.get("http") in {400, 401, 403, 404, 429} for r in calls[first_attempt:]
        ):
            print(
                json.dumps({"stop": "provider_endpoint_or_quota_failure"}), flush=True
            )
            break
times = sorted(r["seconds"] for r in calls)
print(
    json.dumps(
        {
            "total_calls": len(calls),
            "completed_questions": len(rows),
            "p50": statistics.median(times) if times else None,
            "p95": times[(95 * len(times) + 99) // 100 - 1] if times else None,
            "total_tokens": sum(r.get("total_tokens") or 0 for r in calls),
            "peak_rss_mib": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1048576 if sys.platform == "darwin" else 1024),
                1,
            ),
        }
    ),
    flush=True,
)
