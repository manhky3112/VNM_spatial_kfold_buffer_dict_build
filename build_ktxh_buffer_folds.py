import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.ops import unary_union


COMMUNE_SHP = "VNM_admin_shapes/Census2019_All_of_Vietnam.shp"
REGION_SHP = "VNM_admin_shapes/vietnam_ktxh_6_regions.shp"
OUTPUT_JSON = "ktxh_buffer_folds.json"
OUTPUT_COMMUNE_ROLES_SHP = "ktxh_buffer_commune_roles.shp"
OUTPUT_BUFFER_BY_FOLD_SHP = "ktxh_buffer_communes_by_fold.shp"
OUTPUT_BUFFER_BY_FOLD_QML = "ktxh_buffer_communes_by_fold.qml"

COMMUNE_ID_COL = "OBJECTID"
DISTRICT_COL = "district_1"
REGION_COL = "KTXH"

# Projected CRS for meter-based buffering in Vietnam
PROJECTED_CRS = "EPSG:32648"
DEFAULT_BUFFER_KM = 20.0


def _to_int_list(values):
    return sorted({int(v) for v in values if v is not None and np.isfinite(v)})


def assign_communes_to_regions(communes_gdf, regions_gdf):
    """Assign each commune to one KTXH region using centroid-within, fallback to max overlap area."""
    communes = communes_gdf.copy()
    regions = regions_gdf.copy()

    # Work in projected CRS for geometric robustness
    communes_proj = communes.to_crs(PROJECTED_CRS)
    regions_proj = regions.to_crs(PROJECTED_CRS)

    centroids = communes_proj[[COMMUNE_ID_COL, DISTRICT_COL, "geometry"]].copy()
    centroids["geometry"] = communes_proj.geometry.centroid

    region_min = regions_proj[[REGION_COL, "geometry"]].copy()

    joined = gpd.sjoin(centroids, region_min, how="left", predicate="within")
    region_by_commune = joined[[COMMUNE_ID_COL, REGION_COL]].drop_duplicates(COMMUNE_ID_COL)

    # Fallback for edge cases where centroid falls exactly on boundary or outside due geometry issues
    assigned_non_null = region_by_commune[region_by_commune[REGION_COL].notnull()].copy()
    missing_ids = set(communes_proj[COMMUNE_ID_COL].astype(int)) - set(assigned_non_null[COMMUNE_ID_COL].astype(int))
    if missing_ids:
        region_lookup = {}
        for _, rr in regions_proj.iterrows():
            region_lookup[int(rr[REGION_COL])] = rr.geometry

        for cid in missing_ids:
            cgeom = communes_proj.loc[communes_proj[COMMUNE_ID_COL].astype(int) == int(cid), "geometry"].iloc[0]
            best_region = None
            best_area = -1.0
            for rid, rgeom in region_lookup.items():
                inter_area = cgeom.intersection(rgeom).area
                if inter_area > best_area:
                    best_area = inter_area
                    best_region = rid
            if best_region is None:
                # Last fallback: nearest region by centroid distance
                ccent = cgeom.centroid
                distances = {rid: ccent.distance(rgeom) for rid, rgeom in region_lookup.items()}
                best_region = min(distances, key=distances.get)

            assigned_non_null = assigned_non_null._append(
                {COMMUNE_ID_COL: int(cid), REGION_COL: int(best_region)},
                ignore_index=True,
            )

    region_by_commune = assigned_non_null.copy()
    region_by_commune[COMMUNE_ID_COL] = region_by_commune[COMMUNE_ID_COL].astype(int)
    region_by_commune[REGION_COL] = region_by_commune[REGION_COL].astype(int)

    return region_by_commune


def build_buffer_fold_dictionary(
    commune_shp=COMMUNE_SHP,
    region_shp=REGION_SHP,
    buffer_km=DEFAULT_BUFFER_KM,
):
    communes = gpd.read_file(commune_shp)
    regions = gpd.read_file(region_shp)

    communes = communes[[COMMUNE_ID_COL, DISTRICT_COL, "geometry"]].copy()
    communes = communes[communes.geometry.notnull()].copy()
    communes = communes[~communes.geometry.is_empty].copy()
    communes = communes[communes[DISTRICT_COL].notnull()].copy()

    communes[COMMUNE_ID_COL] = communes[COMMUNE_ID_COL].astype(int)
    communes[DISTRICT_COL] = communes[DISTRICT_COL].astype(int)
    regions[REGION_COL] = regions[REGION_COL].astype(int)

    assigned = assign_communes_to_regions(communes, regions)
    communes = communes.merge(assigned, on=COMMUNE_ID_COL, how="left")

    communes_proj = communes.to_crs(PROJECTED_CRS)
    regions_proj = regions.to_crs(PROJECTED_CRS)

    all_commune_ids = set(communes_proj[COMMUNE_ID_COL].astype(int).tolist())

    folds = {}
    for fold_index, region_id in enumerate(sorted(regions_proj[REGION_COL].unique().tolist())):
        region_geom = unary_union(regions_proj.loc[regions_proj[REGION_COL] == region_id, "geometry"])

        core_mask = communes_proj[REGION_COL] == region_id
        core_commune_ids = set(communes_proj.loc[core_mask, COMMUNE_ID_COL].astype(int).tolist())

        buffer_geom = region_geom.buffer(float(buffer_km) * 1000.0)
        near_mask = communes_proj.geometry.intersects(buffer_geom)
        buffer_commune_ids = set(
            communes_proj.loc[near_mask & (~core_mask), COMMUNE_ID_COL].astype(int).tolist()
        )

        blocked_commune_ids = core_commune_ids | buffer_commune_ids
        train_commune_ids = all_commune_ids - blocked_commune_ids

        core_district_ids = set(communes_proj.loc[communes_proj[COMMUNE_ID_COL].isin(core_commune_ids), DISTRICT_COL].astype(int).tolist())
        buffer_district_ids = set(communes_proj.loc[communes_proj[COMMUNE_ID_COL].isin(buffer_commune_ids), DISTRICT_COL].astype(int).tolist())
        blocked_district_ids = core_district_ids | buffer_district_ids
        train_district_ids = set(communes_proj.loc[communes_proj[COMMUNE_ID_COL].isin(train_commune_ids), DISTRICT_COL].astype(int).tolist())

        folds[f"ktxh_{region_id}"] = {
            "fold_index": int(fold_index),
            "region_id": int(region_id),
            "buffer_km": float(buffer_km),
            "core_commune_ids": _to_int_list(core_commune_ids),
            "buffer_commune_ids": _to_int_list(buffer_commune_ids),
            "blocked_commune_ids": _to_int_list(blocked_commune_ids),
            "train_commune_ids": _to_int_list(train_commune_ids),
            "core_district_ids": _to_int_list(core_district_ids),
            "buffer_district_ids": _to_int_list(buffer_district_ids),
            "blocked_district_ids": _to_int_list(blocked_district_ids),
            "train_district_ids": _to_int_list(train_district_ids),
        }

    payload = {
        "meta": {
            "commune_shp": commune_shp,
            "region_shp": region_shp,
            "region_column": REGION_COL,
            "commune_id_column": COMMUNE_ID_COL,
            "district_column": DISTRICT_COL,
            "buffer_km": float(buffer_km),
            "projected_crs_for_buffer": PROJECTED_CRS,
            "n_folds": int(len(folds)),
        },
        "folds": folds,
    }

    return payload


def save_fold_dictionary(output_path=OUTPUT_JSON, buffer_km=DEFAULT_BUFFER_KM):
    payload = build_buffer_fold_dictionary(buffer_km=buffer_km)
    out = Path(output_path)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_commune_roles_shapefile(
    fold_payload,
    commune_shp=COMMUNE_SHP,
    output_shp=OUTPUT_COMMUNE_ROLES_SHP,
    default_fold_index=0,
):
    """
    Export commune polygons with role per fold:
      - core: test region communes for that fold
      - buffer: excluded buffer communes for that fold
      - train: communes used for training in that fold
    """
    communes = gpd.read_file(commune_shp)[[COMMUNE_ID_COL, DISTRICT_COL, "geometry"]].copy()
    communes = communes[communes.geometry.notnull()].copy()
    communes = communes[~communes.geometry.is_empty].copy()
    communes = communes[communes[DISTRICT_COL].notnull()].copy()
    communes[COMMUNE_ID_COL] = communes[COMMUNE_ID_COL].astype(int)
    communes[DISTRICT_COL] = communes[DISTRICT_COL].astype(int)

    # Assign each commune to a KTXH region for reference
    regions = gpd.read_file(REGION_SHP)
    regions[REGION_COL] = regions[REGION_COL].astype(int)
    assigned = assign_communes_to_regions(communes, regions)
    communes = communes.merge(assigned, on=COMMUNE_ID_COL, how="left")

    # Add role columns per fold. Keep field names short for ESRI shapefile.
    role_color = {
        "core": "#2E86DE",   # blue
        "buffer": "#E74C3C", # red
        "train": "#B3B3B3",  # gray
    }

    for fold_name, fold_info in fold_payload["folds"].items():
        fold_index = int(fold_info["fold_index"])
        role_col = f"f{fold_index}_role"
        color_col = f"f{fold_index}_col"

        core_ids = set(int(v) for v in fold_info["core_commune_ids"])
        buffer_ids = set(int(v) for v in fold_info["buffer_commune_ids"])

        role = np.full(len(communes), "train", dtype=object)
        commune_ids = communes[COMMUNE_ID_COL].values
        role[np.isin(commune_ids, list(buffer_ids))] = "buffer"
        role[np.isin(commune_ids, list(core_ids))] = "core"
        communes[role_col] = role
        communes[color_col] = [role_color[r] for r in role]

    # Default fields for immediate GIS visualization (e.g., fold 0)
    default_role_col = f"f{int(default_fold_index)}_role"
    default_color_col = f"f{int(default_fold_index)}_col"
    if default_role_col in communes.columns and default_color_col in communes.columns:
        communes["show_role"] = communes[default_role_col]
        communes["show_col"] = communes[default_color_col]
    else:
        communes["show_role"] = "train"
        communes["show_col"] = role_color["train"]

    # Keep concise columns for QA in GIS
    keep_cols = [COMMUNE_ID_COL, DISTRICT_COL, REGION_COL] + [
        c for c in communes.columns if c.endswith("_role") or c.endswith("_col")
    ] + ["geometry"]
    communes_out = communes[keep_cols].copy().to_crs("EPSG:4326")
    communes_out.to_file(output_shp, driver="ESRI Shapefile")
    return communes_out


def export_buffer_communes_by_fold_shapefile(
    fold_payload,
    commune_shp=COMMUNE_SHP,
    output_shp=OUTPUT_BUFFER_BY_FOLD_SHP,
):
    """Export buffer communes as one layer where each fold has a distinct color field."""
    communes = gpd.read_file(commune_shp)[[COMMUNE_ID_COL, DISTRICT_COL, "geometry"]].copy()
    communes = communes[communes.geometry.notnull()].copy()
    communes = communes[~communes.geometry.is_empty].copy()
    communes[COMMUNE_ID_COL] = communes[COMMUNE_ID_COL].astype(int)
    communes[DISTRICT_COL] = communes[DISTRICT_COL].fillna(-1).astype(int)

    fold_palette = [
        "#E74C3C",  # red
        "#1F78B4",  # blue
        "#33A02C",  # green
        "#FF7F00",  # orange
        "#6A3D9A",  # purple
        "#A6761D",  # brown
        "#FB9A99",  # pink
        "#17BECF",  # cyan
    ]

    records = []
    for fold_name, fold_info in fold_payload["folds"].items():
        fold_idx = int(fold_info["fold_index"])
        color_hex = fold_palette[fold_idx % len(fold_palette)]
        buffer_ids = set(int(v) for v in fold_info["buffer_commune_ids"])
        if not buffer_ids:
            continue

        fold_buffer = communes[communes[COMMUNE_ID_COL].isin(buffer_ids)].copy()
        fold_buffer["fold_name"] = fold_name
        fold_buffer["fold_idx"] = fold_idx
        fold_buffer["role"] = "buffer"
        fold_buffer["col_hex"] = color_hex
        records.append(fold_buffer)

    if records:
        out_gdf = pd.concat(records, ignore_index=True)
        out_gdf = gpd.GeoDataFrame(out_gdf, geometry="geometry", crs=communes.crs)
    else:
        out_gdf = gpd.GeoDataFrame(columns=[COMMUNE_ID_COL, DISTRICT_COL, "fold_name", "fold_idx", "role", "col_hex", "geometry"], geometry="geometry", crs=communes.crs)

    out_gdf = out_gdf.to_crs("EPSG:4326")
    out_gdf.to_file(output_shp, driver="ESRI Shapefile")
    return out_gdf


def write_buffer_by_fold_qml(output_qml=OUTPUT_BUFFER_BY_FOLD_QML):
    """Write QGIS categorized style for fold_idx to display each fold buffer in different color."""
    qml = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" styleCategories="AllStyleCategories">
  <renderer-v2 type="categorizedSymbol" attr="fold_idx" symbollevels="0" enableorderby="0" forceraster="0">
    <categories>
      <category render="true" value="0" label="Buffer - Fold 0 (ktxh_1)" symbol="0"/>
      <category render="true" value="1" label="Buffer - Fold 1 (ktxh_2)" symbol="1"/>
      <category render="true" value="2" label="Buffer - Fold 2 (ktxh_3)" symbol="2"/>
      <category render="true" value="3" label="Buffer - Fold 3 (ktxh_4)" symbol="3"/>
      <category render="true" value="4" label="Buffer - Fold 4 (ktxh_5)" symbol="4"/>
      <category render="true" value="5" label="Buffer - Fold 5 (ktxh_6)" symbol="5"/>
    </categories>
    <symbols>
      <symbol type="fill" name="0" alpha="1.0"><layer class="SimpleFill" pass="0" locked="0"><prop k="border_width_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="color" v="231,76,60,255"/><prop k="joinstyle" v="bevel"/><prop k="offset" v="0,0"/><prop k="offset_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="offset_unit" v="MM"/><prop k="outline_color" v="0,0,0,255"/><prop k="outline_style" v="solid"/><prop k="outline_width" v="0.26"/><prop k="outline_width_unit" v="MM"/><prop k="style" v="solid"/></layer></symbol>
      <symbol type="fill" name="1" alpha="1.0"><layer class="SimpleFill" pass="0" locked="0"><prop k="border_width_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="color" v="31,120,180,255"/><prop k="joinstyle" v="bevel"/><prop k="offset" v="0,0"/><prop k="offset_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="offset_unit" v="MM"/><prop k="outline_color" v="0,0,0,255"/><prop k="outline_style" v="solid"/><prop k="outline_width" v="0.26"/><prop k="outline_width_unit" v="MM"/><prop k="style" v="solid"/></layer></symbol>
      <symbol type="fill" name="2" alpha="1.0"><layer class="SimpleFill" pass="0" locked="0"><prop k="border_width_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="color" v="51,160,44,255"/><prop k="joinstyle" v="bevel"/><prop k="offset" v="0,0"/><prop k="offset_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="offset_unit" v="MM"/><prop k="outline_color" v="0,0,0,255"/><prop k="outline_style" v="solid"/><prop k="outline_width" v="0.26"/><prop k="outline_width_unit" v="MM"/><prop k="style" v="solid"/></layer></symbol>
      <symbol type="fill" name="3" alpha="1.0"><layer class="SimpleFill" pass="0" locked="0"><prop k="border_width_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="color" v="255,127,0,255"/><prop k="joinstyle" v="bevel"/><prop k="offset" v="0,0"/><prop k="offset_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="offset_unit" v="MM"/><prop k="outline_color" v="0,0,0,255"/><prop k="outline_style" v="solid"/><prop k="outline_width" v="0.26"/><prop k="outline_width_unit" v="MM"/><prop k="style" v="solid"/></layer></symbol>
      <symbol type="fill" name="4" alpha="1.0"><layer class="SimpleFill" pass="0" locked="0"><prop k="border_width_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="color" v="106,61,154,255"/><prop k="joinstyle" v="bevel"/><prop k="offset" v="0,0"/><prop k="offset_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="offset_unit" v="MM"/><prop k="outline_color" v="0,0,0,255"/><prop k="outline_style" v="solid"/><prop k="outline_width" v="0.26"/><prop k="outline_width_unit" v="MM"/><prop k="style" v="solid"/></layer></symbol>
      <symbol type="fill" name="5" alpha="1.0"><layer class="SimpleFill" pass="0" locked="0"><prop k="border_width_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="color" v="166,118,29,255"/><prop k="joinstyle" v="bevel"/><prop k="offset" v="0,0"/><prop k="offset_map_unit_scale" v="3x:0,0,0,0,0,0"/><prop k="offset_unit" v="MM"/><prop k="outline_color" v="0,0,0,255"/><prop k="outline_style" v="solid"/><prop k="outline_width" v="0.26"/><prop k="outline_width_unit" v="MM"/><prop k="style" v="solid"/></layer></symbol>
    </symbols>
    <source-symbol>
      <symbol type="fill" name="0"><layer class="SimpleFill"><prop k="color" v="125,139,172,255"/><prop k="outline_color" v="35,35,35,255"/><prop k="outline_width" v="0.26"/></layer></symbol>
    </source-symbol>
  </renderer-v2>
</qgis>
"""
    Path(output_qml).write_text(qml, encoding="utf-8")
    return output_qml


if __name__ == "__main__":
    payload = save_fold_dictionary(output_path=OUTPUT_JSON, buffer_km=DEFAULT_BUFFER_KM)
    print(f"Saved fold dictionary to: {OUTPUT_JSON}")

    try:
        communes_gdf = export_commune_roles_shapefile(payload, output_shp=OUTPUT_COMMUNE_ROLES_SHP)
        print(f"Saved commune role map to: {OUTPUT_COMMUNE_ROLES_SHP}")
        print(f"Exported commune features: {len(communes_gdf)}")
    except Exception as e:
        print(f"WARNING: Could not write {OUTPUT_COMMUNE_ROLES_SHP}: {e}")

    try:
        buffer_fold_gdf = export_buffer_communes_by_fold_shapefile(payload, output_shp=OUTPUT_BUFFER_BY_FOLD_SHP)
        qml_path = write_buffer_by_fold_qml(OUTPUT_BUFFER_BY_FOLD_QML)
        print(f"Saved buffer-by-fold map to: {OUTPUT_BUFFER_BY_FOLD_SHP}")
        print(f"Exported buffer-by-fold features: {len(buffer_fold_gdf)}")
        print(f"Saved QGIS style file to: {qml_path}")
    except Exception as e:
        print(f"WARNING: Could not write {OUTPUT_BUFFER_BY_FOLD_SHP}: {e}")

    print(f"Number of folds: {payload['meta']['n_folds']}")
    for fold_name, info in payload["folds"].items():
        print(
            f"{fold_name}: core_communes={len(info['core_commune_ids'])}, "
            f"buffer_communes={len(info['buffer_commune_ids'])}, "
            f"train_communes={len(info['train_commune_ids'])}"
        )
