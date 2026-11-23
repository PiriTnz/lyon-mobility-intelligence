# Lyon Mobility Intelligence — Data Quality

Source archive: `Lyon_Mobility_Intelligence_JSON_Datasets.zip`

| Output layer | Input | Clean | Exact duplicate rows | Rejected | PMR yes / no / unknown |
| --- | ---: | ---: | ---: | ---: | --- |
| pedestrian_planning | 348 | 348 | 0 | 0 | 0 / 0 / 0 |
| iris_ge | 512 | 512 | 0 | 0 | 0 / 0 / 0 |
| iris | 512 | 512 | 0 | 0 | 0 / 0 / 0 |
| stops | 9769 | 9769 | 0 | 0 | 4561 / 2787 / 2421 |
| bus | 1749 | 1749 | 0 | 0 | 958 / 588 / 203 |
| metro_funicular | 12 | 12 | 0 | 0 | 12 / 0 / 0 |
| tram | 18 | 18 | 0 | 0 | 16 / 2 / 0 |
| stations | 169 | 169 | 0 | 0 | 0 / 0 / 169 |

## Archive inventory

- `contours-iris-metropole-lyon.json` — attribute_export · 512 attribute rows from ter_territoire.teriris_latest; no source geometry
- `entrees-sorties-stations-metro-reseau-transports-commun-lyonnais.json` — attribute_export · 169 attribute rows from tcl_sytral.tclstation; no source geometry
- `lignes-bus-reseau-transports-commun-lyonnais-v2.json` — attribute_export · 1749 attribute rows from tcl_sytral.tcllignebus_3; no source geometry
- `lignes-metro-funiculaire-reseau-transports-commun-lyonnais-v2.json` — attribute_export · 12 attribute rows from tcl_sytral.tcllignemf_3; no source geometry
- `lignes-tramway-reseau-transports-commun-lyonnais-v2.json` — attribute_export · 18 attribute rows from tcl_sytral.tcllignetram_3; no source geometry
- `metropole-de-lyon_plu_h_opposable.plupieton.json` — processed · pedestrian_planning.geojson
- `metropole-de-lyon_ter_territoire.teriris_ge_latest.json` — processed · iris_ge.geojson
- `metropole-de-lyon_ter_territoire.teriris_latest.json` — processed · iris.geojson
- `prescriptions-relatives-deplacements-debouche-pietonnier-plu-h-metropole-lyon.json` — attribute_export · 348 attribute rows from plu_h_opposable.plupieton; no source geometry
- `sytral_tcl_sytral.tclarret.json` — processed · stops.geojson
- `sytral_tcl_sytral.tcllignebus_2_0_0.json` — processed · bus.geojson
- `sytral_tcl_sytral.tcllignemf_2_0_0.json` — processed · metro_funicular.geojson
- `sytral_tcl_sytral.tcllignetram_2_0_0.json` — processed · tram.geojson
- `sytral_tcl_sytral.tclstation.json` — processed · stations.geojson
- `metropole-de-lyon_ter_territoire.teriris_ge_latest-2.json` — row_content_duplicate · metropole-de-lyon_ter_territoire.teriris_ge_latest.json
- `metropole-de-lyon_ter_territoire.teriris_latest-2.json` — row_content_duplicate · metropole-de-lyon_ter_territoire.teriris_latest.json
- `sytral_tcl_sytral.tcllignetram_2_0_0-2.json` — row_content_duplicate · sytral_tcl_sytral.tcllignetram_2_0_0.json
- `sytral_tcl_sytral.tcllignetram_2_0_0-3.json` — row_content_duplicate · sytral_tcl_sytral.tcllignetram_2_0_0.json
- `sytral_tcl_sytral.tclstation-2.json` — row_content_duplicate · sytral_tcl_sytral.tclstation.json

## IRIS assignments

- stops — assigned: 5141, unmatched: 4628, ambiguous: 0
- stations — assigned: 169, unmatched: 0, ambiguous: 0

### Stop PMR by IRIS assignment

| Assignment | Yes | No | Unknown |
| --- | ---: | ---: | ---: |
| assigned | 3802 | 1243 | 96 |
| unmatched | 759 | 1544 | 2325 |

## Method and limitations

- Source geometries declare EPSG:4171. WGS84 GeoJSON uses the [EPSG:1671 approximation](https://epsg.org/transformation_1671/RGF93-v1-to-WGS-84-1.html), with unchanged longitude and latitude and nominal 1 m accuracy.
- Geometry without CRS metadata is interpreted as WGS84 longitude/latitude.
- The primary spatial join uses the IRIS contours layer. The alternate IRIS geometry is exported separately.
- Attribute-only exports are inventoried. The geometry-bearing exports supply the clean spatial layers.
- The station layer contains metro entrances and exits. Its rows are separate from TCL stop points.
- Route-level PMR values are audited independently of stop-level PMR.
- Invalid geometries are excluded. The JSON report records source row numbers and reasons.
- Distinct variants are exported separately. Conflicting versions are excluded from the spatial join.
- Numeric and undocumented PMR values are kept as unknown. Raw PMR values appear in the JSON report.
- Stops and stations are audited separately. The pipeline does not infer relationships to routes.
- Stops without an IRIS assignment remain in the output for later cross-boundary coverage analysis.
- Coverage and distances belong to the spatial analysis stage.
