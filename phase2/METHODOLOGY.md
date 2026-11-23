# Phase 2 spatial analysis and data quality

## Spatial join investigation

- Every one of the **4,628** unmatched stops is outside the union of the 512 primary IRIS polygons. All points and both boundary layers passed validity checks.
- Lambert-93 point-in-polygon testing changed **0** Phase 1 assignments. Geographic vs. projected membership differences: **0**. Boundary-only matches: **0**.
- The alternate IRIS layer contains **1** primary unmatched stop. **0** lie within 1 m of the primary footprint. These are useful sensitivity checks for boundary interpretation.
- **478** are outside both layers and have a source commune code absent from the IRIS dataset. **9** have a represented code but lie outside both footprints. **4,140** have no source commune code.
- **140** unmatched stops are within 500 m of the primary footprint and were included in the coverage calculation.

### Unmatched stop counts by source commune

The complete breakdown is in `unmatched_by_commune.csv`. Commune and INSEE labels are supplied by TCL. No independent commune polygons were used.

| Commune | INSEE | Unmatched | Alternate IRIS | Represented code | Absent code | Missing code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| (Missing commune) |  | 4140 | 0 | 0 | 0 | 4140 |
| Genas | 69277 | 69 | 0 | 0 | 69 | 0 |
| Chaponost | 69043 | 48 | 0 | 0 | 48 | 0 |
| Brindas | 69028 | 47 | 0 | 0 | 47 | 0 |
| Saint-Pierre-de-Chandieu | 69289 | 39 | 0 | 0 | 39 | 0 |
| Grézieu-la-Varenne | 69094 | 29 | 0 | 0 | 29 | 0 |
| Pusignan | 69285 | 27 | 0 | 0 | 27 | 0 |
| Brignais | 69027 | 26 | 0 | 0 | 26 | 0 |
| Colombier-Saugnieu | 69299 | 25 | 0 | 0 | 25 | 0 |
| Messimy | 69131 | 21 | 0 | 0 | 21 | 0 |
| Saint-Laurent-de-Mure | 69288 | 21 | 0 | 0 | 21 | 0 |
| Toussieu | 69298 | 19 | 0 | 0 | 19 | 0 |
| Saint-Bonnet-de-Mure | 69287 | 18 | 0 | 0 | 18 | 0 |
| Sainte-Consorce | 69190 | 16 | 0 | 0 | 16 | 0 |
| Vourles | 69268 | 14 | 0 | 0 | 14 | 0 |
| Chasselay | 69049 | 13 | 0 | 0 | 13 | 0 |
| Thurins | 69249 | 12 | 0 | 0 | 12 | 0 |
| Chaponnay | 69270 | 7 | 0 | 0 | 7 | 0 |
| Jons | 69280 | 7 | 0 | 0 | 7 | 0 |
| Lentilly | 69112 | 7 | 0 | 0 | 7 | 0 |
| Lissieu | 69117 | 4 | 0 | 4 | 0 | 0 |
| Millery | 69133 | 3 | 0 | 0 | 3 | 0 |
| Chassieu | 69271 | 2 | 0 | 2 | 0 | 0 |
| Saint-Priest | 69290 | 2 | 0 | 2 | 0 | 0 |
| Saint-Symphorien-d'Ozon | 69291 | 2 | 1 | 0 | 1 | 0 |
| Satolas-et-Bonce | 38475 | 2 | 0 | 0 | 2 | 0 |
| Sourcieux-les-Mines | 69177 | 2 | 0 | 0 | 2 | 0 |
| Vaugneray | 69255 | 2 | 0 | 0 | 2 | 0 |
| Civrieux-d'Azergues | 69059 | 1 | 0 | 0 | 1 | 0 |
| Dagneux | 01142 | 1 | 0 | 0 | 1 | 0 |
| Sain-Bel | 69171 | 1 | 0 | 0 | 1 | 0 |
| Solaize | 69296 | 1 | 0 | 1 | 0 | 0 |

## Indicator methodology

- Distance and area calculations use EPSG:2154. The projection uses the published [IGN Lambert-93 formulas and constants](https://geodesie.ign.fr/files/geodesie/2025-02/NTG_71.pdf). The source RGF93 coordinate values are preserved in Phase 1, and GeoJSON exports use longitude and latitude.
- Stops per km² divide the uniquely assigned stop count by the full projected IRIS area. The join uses boundary-inclusive point-in-polygon membership.
- Geographic coverage divides the area of the dissolved buffers clipped to the IRIS by the full IRIS area. The spatial index considers all 9,769 stop points, including points in other IRIS areas and outside the primary footprint. Buffers use 32 segments per quadrant.
- The external contribution is the percentage-point gain over a calculation using only stops assigned to that IRIS. Uncovered geometry is the IRIS polygon minus covered geometry.
- Geographic coverage exports remove nonpolygon fragments and repair numerical edge slivers when needed after inverse projection. Indicators use the original Lambert-93 areas.
- PMR positive, negative and unknown counts use assigned stops. The positive percentage uses known values only. A percentage with a zero denominator is blank.
- The 300 m and 500 m radii represent straight-line distance. Actual walking distance depends on the pedestrian network, barriers and access points.
- Low geographic coverage flags areas for further investigation. Passenger demand, service frequency and transport quality cannot be inferred from these datasets.

## Validation

All 512 IRIS codes are unique. Stop counts reconcile to the spatial join. PMR counts reconcile to assigned stops. Coverage at 300 m is at most coverage at 500 m. Covered and uncovered areas reconcile with each IRIS area.
