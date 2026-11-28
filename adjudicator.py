"""Evidence-gated third-solver adjudication, never a vote on numeric values."""
from time import monotonic

from assistant import LYON_ARRONDISSEMENTS, localized


def classify(issues):
    text = " ".join(issues).lower()
    categories = {
        "dataset_version": ("version", "snapshot"),
        "record_identity": ("identit", "duplicat"),
        "geographic_scope": ("scope", "geographic"),
        "mode_filter": ("mode", "filter"),
        "precision_or_value": ("row ", "number", "numeric"),
        "mathematical_formulation": ("formula", "assumption", "constraint", "objective", "feasible"),
        "units": ("unit",),
        "insufficient_evidence": ("omit", "missing", "unavailable", "timeout"),
    }
    return [category for category, hints in categories.items() if any(hint in text for hint in hints)] or ["implementation_or_unsupported"]


def compare_blind(second, third, same):
    if third["status"] != "ok":
        return [f"third solver {third['status']}"]
    plan = second.plan
    expected = {"intent": plan.kind, "areas": list(plan.areas), "mode": plan.mode,
                "nodes": list(plan.nodes), "radius": plan.radius}
    if plan.kind == "optimize":
        expected.update(budget=plan.budget, grid=plan.grid, candidates=list(plan.candidates))
    issues = [f"{key} differs between blind solvers" for key, value in expected.items() if third.get(key) != value]
    if any(third.get("datasets", {}).get(path) != digest for path, digest in second.versions.items()):
        issues.append("blind solver dataset version or provenance differs")
    scopes = LYON_ARRONDISSEMENTS if plan.kind == "rank_stops" else plan.areas or (None,)
    for area in scopes:
        expected_ids = second.detail.get(str(area), {}).get("matched_ids_sha256")
        record = third.get("records", {}).get(str(area), {})
        if expected_ids and record.get("sha256") != expected_ids:
            left = set(second.detail[str(area)].get("matched_ids", []))
            right = set(third.get("records", {}).get(str(area), {}).get("ids", []))
            issues.append(f"stop identity mismatch; sampled only in solver 2={sorted(left-right)}, only in solver 3={sorted(right-left)}")
        if plan.kind == "share" and record.get("all_sha256") != second.detail.get(str(area), {}).get("all_ids_sha256"):
            issues.append("share denominator record identities differ")
    for route, digest in second.detail.get("route_stop_ids_sha256", {}).items():
        if third.get("records", {}).get(route, {}).get("sha256") != digest:
            issues.append(f"route membership identity mismatch for {route}")
    values = third.get("values", [])
    if len(values) != len(second.values) or any(a["unit"] != b["unit"] or not same(a["value"], b["value"], a["unit"])
                                                for a, b in zip(second.values, values)):
        issues.append("blind solver numerical values or units differ")
    return issues


def adjudicate(question, store, selected, previous, second, primary, language, detail, *,
              compare, same, retry_source, recompute, max_retries):
    # Freeze only the permitted context. No answer, evidence package or comparison
    # is ever passed to Solver 3. Import lazily on the dispute path.
    from third_solver import freeze, solve_blind

    started = monotonic()
    try:
        request = freeze(question, selected, previous)
        third = solve_blind(request)
    except (ValueError, OSError):
        third = {"solver": "solver_3", "status": "unavailable", "reason": "source snapshot unavailable"}
    detail["third"] = third
    initial = detail["attempts"][0]["issues"]
    blind_issues = compare_blind(second, third, same) if second.status == "ok" else ["insufficient second-solver evidence"]
    detail["disagreement"] = {"categories": classify(initial + blind_issues),
                              "blind_comparison": blind_issues}
    if second.status == "ok" and not blind_issues and not any("version" in issue for issue in initial):
        if max_retries >= 1:
            alternate = retry_source(question, selected, previous, 1)
            issues = compare_blind(alternate, third, same) if alternate.status == "ok" else ["retry source unavailable"]
            detail["attempts"].append({"strategy": "alternative source computation compared to blind solver 3", "issues": issues})
            if not issues and max_retries >= 2:
                try:
                    corrected = recompute(store, second.plan, language)
                    issues = compare(corrected, second)
                except (ValueError, OSError, TimeoutError, KeyError, TypeError):
                    issues = ["deterministic recomputation failed"]
                detail["attempts"].append({"strategy": "validated question plan and deterministic recomputation",
                                           "issues": issues})
                if not issues:
                    detail.update(status="corrected_verified", original_primary=primary.analysis_evidence,
                                  adjudication_s=round(monotonic()-started, 6),
                                  resolution="Matched source versions, scope, units and available record identities.")
                    return corrected.model_copy(update={"verification": detail})
    detail.update(status="disputed", adjudication_s=round(monotonic()-started, 6),
                  resolution="Numerical verification withheld.",
                  uncertainty=blind_issues or initial)
    message = localized(language, "Le désaccord reste non résolu. Consultez les preuves.",
                        "The disagreement remains unresolved. The numerical evidence is available for inspection.")
    return primary.model_copy(update={"status": "unverified", "explanation": message, "facts": [],
                                      "verification": detail})
