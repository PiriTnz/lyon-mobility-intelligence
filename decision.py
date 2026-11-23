"""Reproducible exploratory priority index over the validated Phase 2 indicators."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "phase2" / "iris_indicators.csv"
COMPONENTS = ["coverage", "density", "pmr"]


class Weights(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    coverage: float = Field(default=.6, ge=0, le=100)
    density: float = Field(default=.2, ge=0, le=100)
    pmr: float = Field(default=.2, ge=0, le=100)
    near_share: float = Field(default=.5, ge=0, le=1)

    @model_validator(mode="after")
    def validate_weights(self):
        if self.coverage + self.density <= 0:
            raise ValueError("Couverture ou densité doit avoir un poids positif.")
        return self


def read_indicators(path=SOURCE):
    frame = pd.read_csv(path, dtype={"iris_code": str, "insee": str})
    validation_path = path.parent / "validation.json"
    if validation_path.exists():
        validation = json.loads(validation_path.read_text())
        if len(frame) != validation["iris_count"] or int(frame.stops.sum()) != validation["assigned"]:
            raise ValueError("IRIS counts do not reconcile with Phase 2 validation")
    if not frame.iris_code.is_unique:
        raise ValueError("Duplicate IRIS codes")
    if not ((frame.pmr_positive + frame.pmr_negative + frame.pmr_unknown == frame.stops)
            & (frame.pmr_positive >= 0) & (frame.pmr_negative >= 0) & (frame.pmr_unknown >= 0)
            & (frame.area_km2 > 0) & (frame.stops_per_km2 >= 0)
            & frame.coverage_300m_pct.between(0, 100)
            & frame.coverage_500m_pct.between(0, 100)
            & (frame.coverage_300m_pct <= frame.coverage_500m_pct + 1e-8)).all():
        raise ValueError("Phase 2 indicators violate score input constraints")
    return frame


def score(frame, weights=Weights()):
    rows = frame.copy()
    cap = max(float(rows.stops_per_km2.quantile(.90)), 1e-12)
    density_gap = 1 - (np.log1p(rows.stops_per_km2) / np.log1p(cap)).clip(upper=1)
    coverage_gap = 1 - (weights.near_share * rows.coverage_300m_pct
                        + (1-weights.near_share) * rows.coverage_500m_pct) / 100
    total = rows.stops.where(rows.stops > 0)
    unknown_share = rows.pmr_unknown / total
    pmr_floor = rows.pmr_negative / total
    pmr_gap = pmr_floor + .5 * unknown_share
    pmr_weight = weights.pmr * total.notna()
    weight_sum = weights.coverage + weights.density + pmr_weight
    rows["coverage_contribution"] = 100 * weights.coverage * coverage_gap / weight_sum
    rows["density_contribution"] = 100 * weights.density * density_gap / weight_sum
    rows["pmr_contribution"] = 100 * pmr_weight * pmr_gap.fillna(0) / weight_sum
    rows["priority_score"] = rows[[f"{c}_contribution" for c in COMPONENTS]].sum(axis=1)
    half_width = 50 * pmr_weight * unknown_share.fillna(0) / weight_sum
    rows["priority_low"] = (rows.priority_score - half_width).clip(0, 100)
    rows["priority_high"] = (rows.priority_score + half_width).clip(0, 100)
    rows["pmr_completeness_pct"] = 100 * (1 - unknown_share)
    rows["priority_rank"] = rows.priority_score.rank(method="min", ascending=False).astype(int)
    return rows


SCENARIOS = {
    "reference": Weights(),
    "coverage_heavy": Weights(coverage=.8, density=.1, pmr=.1),
    "density_heavy": Weights(coverage=.5, density=.35, pmr=.15),
    "pmr_heavy": Weights(coverage=.5, density=.1, pmr=.4),
    "near_heavy": Weights(near_share=.8),
    "far_heavy": Weights(near_share=.2),
    "without_pmr": Weights(pmr=0),
}


def rank_uncertainty(frame, code, weights):
    """Best and worst attainable ranks when unknown PMR statuses vary by IRIS."""
    current = frame.loc[code]
    others = frame.drop(index=code)
    without_pmr = score(frame, weights.model_copy(update={"pmr": 0}))
    return {
        "active": int(current.priority_rank),
        "best": 1 + int(others.priority_low.gt(current.priority_high).sum()),
        "worst": 1 + int(others.priority_high.gt(current.priority_low).sum()),
        "without_pmr": int(without_pmr.loc[code, "priority_rank"]),
    }


def diagnose(frame):
    metrics = ["coverage_300m_pct", "coverage_500m_pct", "stops_per_km2",
               "pmr_positive_known_pct", "pmr_unknown_pct"]
    ranks = frame[metrics].rank()
    correlations = ranks.corr()
    pair_counts = frame[metrics].notna().astype(int).T @ frame[metrics].notna().astype(int)
    baseline = score(frame)
    k = max(1, round(len(frame) * .1))
    top_codes = lambda rows: set(rows.sort_values(
        ["priority_score", "iris_code"], ascending=[False, True]).head(k).iris_code)
    base_top = top_codes(baseline)
    output = {}
    for name, weights in SCENARIOS.items():
        scenario = score(frame, weights)
        shift = scenario.priority_rank - baseline.priority_rank
        output[name] = dict(weights=weights.model_dump(),
                            rank_spearman=float(baseline.priority_rank.corr(scenario.priority_rank)),
                            top_decile_retained=len(base_top & top_codes(scenario)),
                            median_abs_rank_change=float(shift.abs().median()),
                            max_rank_change=int(shift.abs().max()))
        if name == "without_pmr":
            extremes = baseline.assign(scenario_rank=scenario.priority_rank, shift=shift,
                                       abs_shift=shift.abs()).sort_values(
                                           ["abs_shift", "iris_code"], ascending=[False, True]).head(5)
            output[name]["largest_changes"] = extremes[
                ["iris_code", "iris_name", "priority_rank", "scenario_rank", "shift", "pmr_unknown",
                 "stops", "pmr_contribution"]].to_dict("records")
    return dict(correlations=correlations.to_dict(), correlation_counts=pair_counts.to_dict(),
                density_p90=float(frame.stops_per_km2.quantile(.90)), top_decile_size=k,
                zero_stop_count=int(frame.stops.eq(0).sum()),
                scenarios=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "decision_results")
    args = parser.parse_args()
    data = read_indicators()
    args.output.mkdir(parents=True, exist_ok=True)
    report = diagnose(data)
    report["source_sha256"] = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    (args.output / "sensitivity.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    score(data).to_csv(args.output / "priority_indicators.csv", index=False)
