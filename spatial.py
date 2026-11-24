"""Audit the IRIS spatial join and produce Lambert-93 coverage indicators."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shapely import STRtree, make_valid, transform, union_all
from shapely.geometry import mapping, shape

# IGN Lambert-93 constants for RGF93 longitude/latitude.
N, C, XS, YS, E = 0.7256077650, 11754255.426, 700000.0, 12655612.050, 0.08181919112


def isometric(latitude):
    sine = np.sin(latitude)
    return np.arcsinh(np.tan(latitude)) - E * np.arctanh(E * sine)


def forward(coordinates):
    lon, lat = np.radians(coordinates.T)
    distance = C * np.exp(-N * isometric(lat))
    angle = N * (lon - np.radians(3))
    return np.column_stack((XS + distance * np.sin(angle), YS - distance * np.cos(angle)))


def inverse(coordinates):
    x, y = coordinates.T
    angle = np.arctan2(x - XS, YS - y)
    iso = -np.log(np.hypot(x - XS, YS - y) / C) / N
    latitude = np.arctan(np.sinh(iso))
    for _ in range(6):
        latitude = np.arctan(np.sinh(iso + E * np.arctanh(E * np.sin(latitude))))
    return np.degrees(np.column_stack((np.radians(3) + angle / N, latitude)))


def read_layer(root, name):
    features = json.loads((root / f"{name}.geojson").read_text())["features"]
    native = np.array([shape(feature["geometry"]) for feature in features], dtype=object)
    projected = transform(native, forward)
    if not all(g.is_valid and not g.is_empty for g in projected):
        raise ValueError(f"{name} has invalid or empty Lambert-93 geometries")
    return features, native, projected


def memberships(points, polygons):
    rows = [[] for _ in points]
    for point, polygon in STRtree(polygons).query(points, predicate="covered_by").T:
        rows[point].append(int(polygon))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_geojson(path, features):
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features},
                               ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def polygon_parts(geometry):
    if geometry.geom_type in {"Polygon", "MultiPolygon"}:
        return geometry
    return union_all([polygon_parts(part) for part in getattr(geometry, "geoms", ())])


def output_feature(geometry, properties):
    geographic = transform(geometry, inverse)
    if not geographic.is_valid:
        # Floating-point slivers along shared clip edges can self-intersect in the export.
        geographic = polygon_parts(make_valid(geographic))
    if not geographic.is_valid:
        raise ValueError(f"Invalid exported footprint for {properties}")
    if geographic.is_empty:
        return None
    return {"type": "Feature", "properties": properties, "geometry": mapping(geographic)}


def audit_join(output, stop_features, raw_stops, stops, irises, raw_irises, polygons, alternate):
    main = memberships(stops, polygons)
    geographic = memberships(raw_stops, raw_irises)
    strict_matched = len(set(STRtree(polygons).query(stops, predicate="within")[0]))
    alt = memberships(stops, alternate)
    extent = union_all(polygons)
    represented = {str(f["properties"]["insee"]) for f in irises}
    groups = defaultdict(Counter)
    reasons = Counter()
    unmatched = []
    for index, (feature, matches) in enumerate(zip(stop_features, main)):
        if matches:
            continue
        props = feature["properties"]
        commune = props.get("commune") or "(Missing commune)"
        code = str(props.get("insee") or "")
        point = stops[index]
        distance = extent.distance(point)
        if extent.covers(point) or distance <= 0:
            raise ValueError("Unmatched stop lies in the primary IRIS footprint")
        if alt[index]:
            reason = "inside_alternate_iris"
        elif not code:
            reason = "missing_commune_code"
        elif code in represented:
            reason = "represented_commune_outside_both"
        else:
            reason = "commune_code_absent_from_iris"
        reasons[reason] += 1
        groups[commune, code][reason] += 1
        groups[commune, code]["unmatched_stops"] += 1
        detail = dict(stop_id=props["id"], commune=commune, insee=code, reason=reason,
                      nearest_iris_m=round(distance, 3))
        unmatched.append({**feature, "properties": {**props, **detail}})
    reason_fields = ["inside_alternate_iris", "missing_commune_code",
                     "represented_commune_outside_both", "commune_code_absent_from_iris"]
    breakdown = [
        dict(commune=commune, insee=code, unmatched_stops=counts["unmatched_stops"],
             **{reason: counts[reason] for reason in reason_fields})
        for (commune, code), counts in sorted(groups.items(), key=lambda item: (-item[1]["unmatched_stops"], item[0]))
    ]
    write_csv(output / "unmatched_by_commune.csv", breakdown)
    write_geojson(output / "unmatched_stops.geojson", unmatched)
    distances = [f["properties"]["nearest_iris_m"] for f in unmatched]
    original_codes = [f["properties"]["iris_code"] for f in stop_features]
    recomputed_codes = [irises[m[0]]["properties"]["codeiris"] if len(m) == 1 else None for m in main]
    validation = dict(
        total_stops=len(stops), assigned=sum(len(m) == 1 for m in main),
        ambiguous=sum(len(m) > 1 for m in main), unmatched=len(unmatched),
        geographic_vs_projected_changed=sum(g != sorted(m) for g, m in
                                            zip(map(sorted, geographic), main)),
        phase1_assignment_changes=sum(a != b for a, b in zip(original_codes, recomputed_codes)),
        boundary_only_matches=sum(bool(m) for m in main) - strict_matched,
        alternate_matched=sum(bool(m) for m in alt),
        unmatched_within_1m=sum(d <= 1 for d in distances),
        unmatched_within_300m=sum(d <= 300 for d in distances),
        unmatched_within_500m=sum(d <= 500 for d in distances),
        unmatched_distance_m={"min": min(distances), "median": float(np.median(distances)),
                              "max": max(distances)},
        unmatched_reasons=dict(reasons),
    )
    if validation["phase1_assignment_changes"] or validation["ambiguous"]:
        raise ValueError(f"Review changed or ambiguous IRIS assignments: {validation}")
    return main, validation, breakdown


def calculate(output, irises, polygons, stop_features, stops, memberships_by_stop):
    residents = defaultdict(list)
    for stop_index, matches in enumerate(memberships_by_stop):
        if len(matches) == 1:
            residents[matches[0]].append(stop_index)
    radii = (300, 500)
    # Keep one indexed collection of projected buffers per radius.
    buffers = {radius: np.array([p.buffer(radius, quad_segs=32) for p in stops], dtype=object)
               for radius in radii}
    indexes = {radius: STRtree(items) for radius, items in buffers.items()}
    coverage = {(radius, status): [] for radius in radii for status in ("covered", "uncovered")}
    rows, indicator_features = [], []
    for index, (feature, polygon) in enumerate(zip(irises, polygons)):
        properties = feature["properties"]
        code = str(properties["codeiris"])
        local = residents[index]
        count = len(local)
        pmr = Counter(stop_features[i]["properties"]["pmr_status_normalized"] for i in local)
        area = polygon.area
        known = pmr["yes"] + pmr["no"]
        row = dict(iris_code=code, iris_name=properties["libelle"],
                   commune=properties["commune"], insee=properties["insee"],
                   area_km2=area / 1e6, stops=count, stops_per_km2=count / (area / 1e6),
                   pmr_positive=pmr["yes"], pmr_negative=pmr["no"], pmr_unknown=pmr["unknown"],
                   pmr_positive_known_pct=100 * pmr["yes"] / known if known else None,
                   pmr_unknown_pct=100 * pmr["unknown"] / count if count else None)
        for radius in radii:
            candidates = indexes[radius].query(polygon, predicate="intersects")
            covered = polygon_parts(polygon.intersection(union_all(buffers[radius][candidates])))
            uncovered = polygon_parts(polygon.difference(covered))
            internal_candidates = np.intersect1d(candidates, local).astype(int)
            internal_area = polygon.intersection(union_all(buffers[radius][internal_candidates])).area
            assert abs(covered.area + uncovered.area - area) < max(0.001, area * 1e-8)
            row[f"coverage_{radius}m_pct"] = min(100, 100 * covered.area / area)
            row[f"covered_{radius}m_km2"] = covered.area / 1e6
            row[f"coverage_{radius}m_added_by_external_stops_pp"] = max(0, 100 * (covered.area - internal_area) / area)
            for status, geometry in (("covered", covered), ("uncovered", uncovered)):
                if not geometry.is_empty:
                    exported = output_feature(geometry, {"iris_code": code, "radius_m": radius})
                    if exported:
                        coverage[radius, status].append(exported)
        assert row["coverage_300m_pct"] <= row["coverage_500m_pct"] + 1e-8
        rows.append(row)
        indicator_features.append({**feature, "properties": row})
    assert len(rows) == len({row["iris_code"] for row in rows}) == 512
    assert sum(row["stops"] for row in rows) == sum(len(m) == 1 for m in memberships_by_stop)
    assert all(row["stops"] == row["pmr_positive"] + row["pmr_negative"] + row["pmr_unknown"] for row in rows)
    write_csv(output / "iris_indicators.csv", rows)
    write_geojson(output / "iris_indicators.geojson", indicator_features)
    for (radius, status), features in coverage.items():
        write_geojson(output / f"{status}_{radius}m.geojson", features)
    return rows


def report(output, audit, breakdown, rows):
    reasons = audit["unmatched_reasons"]
    findings = [
        f"Every one of the **{audit['unmatched']:,}** unmatched stops is outside the union of "
        "the 512 primary IRIS polygons. All points and both boundary layers passed validity checks.",
        f"Lambert-93 point-in-polygon testing changed **{audit['phase1_assignment_changes']}** "
        f"Phase 1 assignments. Geographic vs. projected membership differences: "
        f"**{audit['geographic_vs_projected_changed']}**. Boundary-only matches: "
        f"**{audit['boundary_only_matches']}**.",
        f"The alternate IRIS layer contains **{reasons.get('inside_alternate_iris', 0)}** primary "
        f"unmatched stop. **{audit['unmatched_within_1m']}** lie within 1 m of the primary footprint. "
        "These are useful sensitivity checks for boundary interpretation.",
        f"**{reasons.get('commune_code_absent_from_iris', 0):,}** are outside both layers and "
        "have a source commune code absent from the IRIS dataset. "
        f"**{reasons.get('represented_commune_outside_both', 0):,}** have a represented code "
        "but lie outside both footprints. "
        f"**{reasons.get('missing_commune_code', 0):,}** have no source commune code.",
        f"**{audit['unmatched_within_500m']:,}** unmatched stops are within 500 m of the primary "
        "footprint and were included in the coverage calculation.",
    ]
    warnings = [
        f"{audit['unmatched']:,} stops are outside the primary IRIS footprint and remain available for coverage.",
        "PMR unknown is a separate status. Positive share uses stops with a known PMR value.",
        "Low geographic coverage flags areas for further investigation.",
    ]
    audit["warnings"] = warnings
    audit["iris_count"] = len(rows)
    audit["findings"] = findings
    (output / "validation.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    lines = ["# Phase 2 spatial analysis and data quality", "", "## Spatial join investigation", ""]
    lines += [f"- {text}" for text in findings]
    lines += ["", "### Unmatched stop counts by source commune", "",
              "The complete breakdown is in `unmatched_by_commune.csv`. Commune and INSEE labels "
              "are supplied by TCL. No independent commune polygons were used.", "",
              "| Commune | INSEE | Unmatched | Alternate IRIS | Represented code | Absent code | Missing code |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in breakdown:
        fields = ("commune", "insee", "unmatched_stops", "inside_alternate_iris",
                  "represented_commune_outside_both", "commune_code_absent_from_iris", "missing_commune_code")
        lines.append("| " + " | ".join(str(row[field]).replace("|", "\\|") for field in fields) + " |")
    lines += ["", "## Indicator methodology", "",
              "- Distance and area calculations use EPSG:2154. The projection uses the published "
              "[IGN Lambert-93 formulas and constants](https://geodesie.ign.fr/files/geodesie/2025-02/NTG_71.pdf). "
              "The source RGF93 coordinate values are preserved in Phase 1, and GeoJSON exports use longitude and latitude.",
              "- Stops per km² divide the uniquely assigned stop count by the full projected IRIS area. "
              "The join uses boundary-inclusive point-in-polygon membership.",
              "- Geographic coverage divides the area of the dissolved buffers clipped to the IRIS "
              "by the full IRIS area. The spatial index considers all 9,769 stop points, including points "
              "in other IRIS areas and outside the primary footprint. Buffers use 32 segments per quadrant.",
              "- The external contribution is the percentage-point gain over a calculation using only "
              "stops assigned to that IRIS. Uncovered geometry is the IRIS polygon minus covered geometry.",
              "- Geographic coverage exports remove nonpolygon fragments and repair numerical edge slivers "
              "when needed after inverse projection. Indicators use the original Lambert-93 areas.",
              "- PMR positive, negative and unknown counts use assigned stops. The positive percentage "
              "uses known values only. A percentage with a zero denominator is blank.",
              "- The 300 m and 500 m radii represent straight-line distance. Actual walking distance depends "
              "on the pedestrian network, barriers and access points.",
              "- Low geographic coverage flags areas for further investigation. Passenger demand, service "
              "frequency and transport quality cannot be inferred from these datasets.",
              "", "## Validation", "",
              f"All {len(rows)} IRIS codes are unique. Stop counts reconcile to the spatial join. "
              "PMR counts reconcile to assigned stops. Coverage at 300 m is at most coverage at 500 m. "
              "Covered and uncovered areas reconcile with each IRIS area.", ""]
    (output / "METHODOLOGY.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("processed"))
    parser.add_argument("--output", type=Path, default=Path("phase2"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    assert np.allclose(forward(np.array([[3, 46.5]])), [[700000, 6600000]], atol=0.002, rtol=0)
    stop_features, raw_stops, stops = read_layer(args.source, "stops")
    irises, raw_irises, polygons = read_layer(args.source, "iris")
    _, _, alternate = read_layer(args.source, "iris_ge")
    coordinates = np.array([[p.x, p.y] for p in raw_stops])
    assert np.max(np.abs(inverse(forward(coordinates)) - coordinates)) < 1e-9
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        output = Path(temporary) / "results"
        output.mkdir()
        matches, audit, breakdown = audit_join(output, stop_features, raw_stops, stops,
                                              irises, raw_irises, polygons, alternate)
        rows = calculate(output, irises, polygons, stop_features, stops, matches)
        report(output, audit, breakdown, rows)
        output.rename(args.output)
    print(args.output / "METHODOLOGY.md")


if __name__ == "__main__":
    main()
