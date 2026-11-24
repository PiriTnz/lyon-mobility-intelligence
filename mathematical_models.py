"""Established formulations and bounded optimization over real IRIS geometry."""
from itertools import combinations
import math
from time import monotonic
from typing import Annotated, Literal

import numpy as np
from pydantic import Field
from shapely import contains_xy, union_all

from assistant import StrictModel
from data_catalog import tabular


class FormulationArgs(StrictModel):
    model: Literal["density", "coverage", "weighted_mean", "max_coverage"]


class OptimizationArgs(StrictModel):
    area: Annotated[str, Field(pattern=r"^\d{5}(?:\d{4})?$")]
    candidate_stop_ids: list[Annotated[str, Field(pattern=r"^\d{1,14}$")]] = Field(min_length=1, max_length=12)
    budget: int = Field(ge=1, le=12)
    radius_m: float = Field(gt=0, le=1000)
    grid_m: int = Field(default=100, ge=50, le=500)


def formulation(name):
    import sympy as sp

    area, covered, stops, total = sp.symbols("A C N W", nonnegative=True)
    i, j = sp.symbols("i j", integer=True, positive=True)
    n, m, budget = sp.symbols("n m B", integer=True, nonnegative=True)
    w, v, a, x, y = [sp.IndexedBase(symbol) for symbol in ("w", "v", "a", "x", "y")]
    expressions = {
        "density": (stops / area, {"N": "stop points", "A": "km²"}, "stop points/km²",
                    ["A > 0"], ["indicators"], "finite arithmetic"),
        "coverage": (100 * covered / area, {"C": "covered km²", "A": "total km²"}, "%",
                     ["A > 0", "0 <= C <= A"], ["iris", "stops"], "Lambert-93 union and intersection"),
        "weighted_mean": (sp.Sum(w[i] * v[i], (i, 1, n)) / total,
                          {"w": "nonnegative weights", "v": "values in a common unit", "W": "sum of weights"},
                          "unit of v", ["W > 0", "exclude pairs with missing values"], ["selected numeric table"], "finite arithmetic"),
        "max_coverage": (sp.Sum(y[i], (i, 1, n)),
                         {"x": "binary candidate choices", "y": "binary sample coverage",
                          "a": "binary sample/candidate incidence", "B": "maximum sites", "n": "sample centres", "m": "candidates"},
                         "covered sample centres", ["binary x and y", "explicit candidates and radius"], ["iris", "stops"], "SciPy HiGHS MILP"),
    }
    expression, variables, unit, constraints, datasets, method = expressions[name]
    equations = [sp.latex(expression)]
    if name == "max_coverage":
        equations += [sp.latex(sp.Le(sp.Sum(x[j], (j, 1, m)), budget)),
                      sp.latex(sp.Le(y[i], sp.Sum(a[i, j] * x[j], (j, 1, m))))]
    return dict(model=name, classification="Established mathematical formulation; local scenario is exploratory",
                decision_variables=["x", "y"] if name == "max_coverage" else [],
                variables=variables, equations=equations, constraints=constraints,
                method=method, result_unit=unit, datasets=datasets,
                assumptions=["Equal weight per grid sample inside the IRIS footprint; no population model."]
                if name == "max_coverage" else ["Valid compatible units and observed inputs."])


def optimize(executor, spec):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix, eye, hstack
    from analytical_tools import Evidence, projected
    if len(set(spec.candidate_stop_ids)) != len(spec.candidate_stop_ids) or spec.budget > len(spec.candidate_stop_ids):
        raise ValueError("Use unique candidates and a feasible budget")
    iris, _ = projected("iris")
    ids = executor.area_codes(spec.area)
    region = union_all(iris[tabular("iris").codeiris.isin(ids).to_numpy(dtype=bool)])
    if region.is_empty or region.area <= 0:
        raise ValueError("No valid study polygon")
    stops, _ = projected("stops")
    lookup = {key: i for i, key in enumerate(tabular("stops").id)}
    if not set(spec.candidate_stop_ids).issubset(lookup):
        raise ValueError("Candidate IDs must identify recorded stop points")
    points = [stops[lookup[key]] for key in spec.candidate_stop_ids]
    if any(not region.covers(point) for point in points):
        raise ValueError("Candidates must be inside the selected geography")
    xmin, ymin, xmax, ymax = region.bounds
    step = spec.grid_m
    if math.ceil((xmax - xmin) / step) * math.ceil((ymax - ymin) / step) > 6000:
        raise ValueError("Grid exceeds the resource limit")
    xx, yy = np.meshgrid(np.arange(xmin + step / 2, xmax, step), np.arange(ymin + step / 2, ymax, step))
    xx, yy = xx.flatten(), yy.flatten()
    inside = contains_xy(region, xx, yy)
    xx, yy = xx[inside], yy[inside]
    n, m = len(xx), len(points)
    if not 0 < n <= 3000:
        raise ValueError("Grid must contain between one and 3000 sample centres")
    incidence = np.column_stack([(xx - p.x) ** 2 + (yy - p.y) ** 2 <= spec.radius_m ** 2 for p in points])
    capped = hstack([csc_matrix(-incidence.astype(float)), eye(n)], format="csc")
    constraints = [LinearConstraint(capped, -np.inf, 0),
                   LinearConstraint(np.r_[np.ones(m), np.zeros(n)], 0, spec.budget)]
    # The small tie-break penalty chooses fewer sites and never changes the coverage objective.
    result = milp(np.r_[np.full(m, 0.5 / m), -np.ones(n)], integrality=np.ones(m + n),
                  bounds=Bounds(0, 1), constraints=constraints,
                  options={"time_limit": max(0.01, min(3., executor.deadline - monotonic())), "mip_rel_gap": 0.0})
    if result.status != 0 or result.x is None:
        raise ValueError("Solver did not verify an optimal feasible result")
    rounded = np.rint(result.x)
    if np.max(np.abs(rounded - result.x)) > 1e-5 or np.any((rounded < 0) | (rounded > 1)):
        raise ValueError("Solver returned nonbinary decisions")
    selected = rounded[:m].astype(bool)
    covered = incidence[:, selected].any(axis=1)
    objective = int(covered.sum())
    if selected.sum() > spec.budget or not np.array_equal(rounded[m:].astype(bool), covered):
        raise ValueError("Solver feasibility or objective recomputation failed")
    # Exhaustive bounded cross-check of the unweighted objective on small instances.
    if m <= 8:
        expected = max(int(incidence[:, group].any(axis=1).sum())
                       for group in combinations(range(m), spec.budget))
        if objective != expected:
            raise ValueError("Solver differs from independent enumeration")
    chosen = [key for key, keep in zip(spec.candidate_stop_ids, selected) if keep]
    discs = union_all([point.buffer(spec.radius_m, quad_segs=32) for point, keep in zip(points, selected) if keep])
    exact = min(100., 100 * region.intersection(discs).area / region.area)
    trace = dict(formulation("max_coverage"), status="optimal", feasible=True, selected_sites=chosen)
    args = {**spec.model_dump(), "formulation": trace}
    cells = [
        dict(value=objective, unit="grid samples", calculation="covered_grid_samples"),
        dict(value=n, unit="grid samples", calculation="total_grid_samples"),
        dict(value=100 * objective / n, unit="%", calculation="sample_coverage"),
        dict(value=exact, unit="%", calculation="selected_sites_polygon_coverage"),
        dict(value=len(chosen), unit="sites", calculation="selected_sites"),
    ]
    return Evidence("optimize_coverage", args, ["processed/iris.geojson", "processed/stops.geojson"],
                    "Optimizes sampled coverage from candidate sites alone. Polygon coverage is a separate verification, "
                    "not the optimized objective. No demand, cost, service, pedestrian network or operational approval.",
                    [{"group": [spec.area], "metrics": cells}])
