# -*- coding: utf-8 -*-
"""
Snowline line-to-line accuracy assessment.

Designed for workflows where:
1) predicted snowline is a vector line layer (e.g., SHP/GDB feature class),
2) manually interpreted snowline is a vector line layer (often cloud-free only),
3) optional valid-area mask is used to clip both lines before evaluation.

Core outputs:
- manual->auto line-distance stats (MAE/RMSE/median/p95),
- matching quality stats (matched/unmatched/unmatched_rate under max match distance),
- optional local subregion-constrained matching to avoid cross-area jumps,
- overlap metric under a chosen buffer distance,
- optional elevation metrics if DEM is provided.
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from fiona import listlayers
from pyproj import CRS, Transformer
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    Point,
    Polygon,
    shape as shapely_shape,
)
from shapely.ops import unary_union


DEFAULT_REF_GDB = r"D:\seceret\merged\temp_mantual\mantual_SLAs.gdb"
DEFAULT_OUT_DIR = r"D:\seceret\merged\output_accuracy"
DEFAULT_PREFIX = "snowline_tc2025_manual_cloudmask_v3"
DEFAULT_PRED_SHP = r"D:\seceret\merged\output_2\finalslas.shp"
DEFAULT_CLOUD_MASK_TIF = r"D:\seceret\merged\temp_mantual\mantual_cloud.gdb"
DEFAULT_DEM_FILE = r"D:\seceret\30mdem\merged_astgtm.tif"
DEFAULT_SAMPLE_STEP_M = 50.0
DEFAULT_MAX_MATCH_DISTANCE_M = 500.0
_RASTER_EXTS = {".tif", ".tiff", ".img", ".vrt", ".jp2"}


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den != 0 else float("nan")


def _float_or_none(v: float) -> Optional[float]:
    return None if not np.isfinite(v) else float(v)


def _format_float(v: Optional[float], n: int = 3) -> str:
    if v is None:
        return "None"
    if isinstance(v, float) and (not np.isfinite(v)):
        return "None"
    return f"{float(v):.{n}f}"


def _log(msg: str) -> None:
    print(msg, flush=True)


def _parse_vector_source(path_str: str, layer: Optional[str]) -> Tuple[str, Optional[str]]:
    """
    Support:
    - normal vector path (e.g., *.shp, *.gpkg),
    - file geodatabase path (*.gdb) with --layer,
    - inline feature class path like: D:\\xx\\yy.gdb\\feature_class_name
    """
    p = os.path.normpath(path_str.strip().strip('"'))
    low = p.lower()

    gdb_idx = low.find(".gdb" + os.sep)
    if gdb_idx >= 0:
        gdb_path = p[: gdb_idx + 4]
        inline_layer = p[gdb_idx + 5 :]
        if not inline_layer:
            inline_layer = None
        if layer and inline_layer and layer != inline_layer:
            raise ValueError(
                f"Conflicting layers: --layer='{layer}' but inline='{inline_layer}'."
            )
        final_layer = layer or inline_layer
        return gdb_path, final_layer

    if low.endswith(".gdb"):
        return p, layer

    return p, layer


def _resolve_gdb_layer(gdb_path: str, layer: Optional[str]) -> str:
    if layer:
        return layer
    layers = listlayers(gdb_path)
    if not layers:
        raise RuntimeError(f"No layers found in geodatabase: {gdb_path}")
    if len(layers) == 1:
        return layers[0]
    raise ValueError(
        f"Geodatabase has multiple layers. Please specify --layer. Available: {layers}"
    )


def _read_vector(path_str: str, layer: Optional[str], role: str) -> gpd.GeoDataFrame:
    src_path, src_layer = _parse_vector_source(path_str, layer)
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"{role} path not found: {src_path}")

    low = src_path.lower()
    if low.endswith(".gdb"):
        resolved_layer = _resolve_gdb_layer(src_path, src_layer)
        gdf = gpd.read_file(src_path, layer=resolved_layer)
    else:
        gdf = gpd.read_file(src_path, layer=src_layer) if src_layer else gpd.read_file(src_path)

    if gdf.empty:
        raise RuntimeError(f"{role} layer is empty: {path_str}")
    if gdf.crs is None:
        raise RuntimeError(f"{role} layer has no CRS: {path_str}")
    return gdf


def _looks_like_raster(path_str: str) -> bool:
    ext = os.path.splitext(path_str)[1].lower()
    return ext in _RASTER_EXTS


def _read_mask_geometry(
    path_str: str,
    layer: Optional[str],
    role: str,
    raster_positive_min: float = 1.0,
) -> gpd.GeoDataFrame:
    """
    Read mask geometry from:
    - vector polygon source (SHP/GDB/GPKG), or
    - raster mask where value >= raster_positive_min is treated as mask=True.
    """
    p = os.path.normpath(path_str.strip().strip('"'))
    if _looks_like_raster(p):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{role} raster not found: {p}")
        with rasterio.open(p) as ds:
            if ds.crs is None:
                raise RuntimeError(f"{role} raster has no CRS: {p}")
            arr = ds.read(1)
            valid = np.isfinite(arr) & (arr >= float(raster_positive_min))
            nodata = ds.nodata
            if nodata is not None:
                valid &= arr != nodata
            if not np.any(valid):
                raise RuntimeError(
                    f"{role} raster has no positive mask pixels (threshold={raster_positive_min})."
                )
            geoms = []
            mask_u8 = valid.astype(np.uint8)
            for geom, val in shapes(mask_u8, mask=valid, transform=ds.transform):
                if int(val) == 1:
                    geoms.append(shapely_shape(geom))
            if not geoms:
                raise RuntimeError(f"{role} raster could not be polygonized: {p}")
            return gpd.GeoDataFrame({"geometry": geoms}, crs=ds.crs)

    return _read_vector(path_str, layer, role=role)


def _resolve_pred_path(pred_path: Optional[str]) -> str:
    """
    Resolve predicted snowline path for one-click usage.
    Priority:
    1) explicit --pred
    2) latest *.shp under DEFAULT_PRED_SHP parent directory
    3) DEFAULT_PRED_SHP
    """
    if pred_path:
        p = os.path.normpath(str(pred_path).strip().strip('"'))
        if not os.path.exists(p):
            raise FileNotFoundError(f"Predicted line path not found: {p}")
        return p

    parent = os.path.dirname(DEFAULT_PRED_SHP)
    if os.path.isdir(parent):
        shp_list = list(Path(parent).glob("*.shp"))
        if shp_list:
            shp_list = sorted(
                shp_list,
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )
            return str(shp_list[0])

    if os.path.exists(DEFAULT_PRED_SHP):
        return DEFAULT_PRED_SHP

    raise FileNotFoundError(
        "Predicted snowline not found. Please provide --pred explicitly."
    )


def _auto_detect_cloud_mask(
    user_cloud_mask: Optional[str],
    pred_path: str,
    disable_auto: bool,
) -> Optional[str]:
    """
    Resolve cloud-mask path for one-click usage.
    Priority:
    1) explicit --cloud-mask
    2) auto-detect (unless disabled):
       - DEFAULT_CLOUD_MASK_TIF
       - cloud_mask.tif in pred parent directory
       - latest *cloud*mask*.tif / *cloud*.tif in pred parent directory
    """
    if user_cloud_mask:
        p = os.path.normpath(str(user_cloud_mask).strip().strip('"'))
        if not os.path.exists(p):
            raise FileNotFoundError(f"Cloud mask path not found: {p}")
        return p

    if disable_auto:
        return None

    candidates: List[Path] = []
    if os.path.exists(DEFAULT_CLOUD_MASK_TIF):
        candidates.append(Path(DEFAULT_CLOUD_MASK_TIF))

    pred_parent = Path(pred_path).parent
    p1 = pred_parent / "cloud_mask.tif"
    if p1.exists():
        candidates.append(p1)

    if pred_parent.is_dir():
        patterns = ["*cloud*mask*.tif", "*cloud*.tif"]
        for pat in patterns:
            for f in pred_parent.glob(pat):
                if f.exists():
                    candidates.append(f)

    if not candidates:
        return None

    # pick newest existing file
    candidates = sorted(
        list({str(c): c for c in candidates}.values()),
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    return str(candidates[0])


def _resolve_dem_path(dem_path: Optional[str], method: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Resolve DEM path.
    - If user provides --dem, use it.
    - In tc2025 mode, DEM is required; auto-try default candidates.
    """
    if dem_path:
        p = os.path.normpath(str(dem_path).strip().strip('"'))
        if not os.path.exists(p):
            raise FileNotFoundError(f"DEM not found: {p}")
        return p, "user"

    if str(method).lower() != "tc2025":
        return None, None

    candidates: List[Tuple[str, str]] = []
    if os.path.exists(DEFAULT_DEM_FILE):
        candidates.append((DEFAULT_DEM_FILE, "default_constant"))

    try:
        import snow_mapping  # local module

        sm_dem = getattr(snow_mapping, "DEFAULT_DEM_FILE", None)
        if sm_dem and os.path.exists(sm_dem):
            candidates.append((str(sm_dem), "snow_mapping.DEFAULT_DEM_FILE"))
    except Exception:
        pass

    if candidates:
        # pick the first candidate (already prioritized)
        return candidates[0][0], candidates[0][1]

    raise FileNotFoundError(
        "tc2025 mode requires DEM, but no default DEM was found. Please provide --dem."
    )


def _split_line_by_vertex_gap(line: LineString, gap_m: float) -> List[LineString]:
    """
    Split a line whenever consecutive vertices are farther apart than gap_m.
    This approximates the 'break large disconnected gaps' treatment in tc2025-style cleanup.
    """
    if line is None or line.is_empty:
        return []
    if gap_m <= 0:
        return [line]

    coords = list(line.coords)
    if len(coords) < 2:
        return []

    out: List[LineString] = []
    current: List[Tuple[float, float]] = [coords[0]]

    for i in range(1, len(coords)):
        x0, y0 = coords[i - 1]
        x1, y1 = coords[i]
        seg_len = math.hypot(float(x1 - x0), float(y1 - y0))

        if seg_len > gap_m:
            if len(current) >= 2:
                seg = LineString(current)
                if (not seg.is_empty) and seg.length > 0:
                    out.append(seg)
            current = [coords[i]]
            continue

        current.append(coords[i])

    if len(current) >= 2:
        seg = LineString(current)
        if (not seg.is_empty) and seg.length > 0:
            out.append(seg)

    return out


def _tc2025_clean_lines(
    lines: gpd.GeoDataFrame,
    gap_threshold_m: float,
    min_segment_length_m: float,
    role: str,
) -> Tuple[gpd.GeoDataFrame, Dict[str, object]]:
    """
    tc2025-style line cleanup:
    1) split with large vertex gaps,
    2) remove short segments.
    """
    base_lines: List[LineString] = []
    for geom in lines.geometry:
        base_lines.extend(_flatten_lines(geom))

    before_count = int(len(base_lines))
    before_length = float(sum(float(ln.length) for ln in base_lines))

    split_parts: List[LineString] = []
    for ln in base_lines:
        split_parts.extend(_split_line_by_vertex_gap(ln, gap_threshold_m))

    after_split_count = int(len(split_parts))
    removed_short_count = 0

    kept: List[LineString] = []
    for ln in split_parts:
        if float(ln.length) < float(min_segment_length_m):
            removed_short_count += 1
            continue
        kept.append(ln)

    if not kept:
        raise RuntimeError(
            f"{role} has no segments left after tc2025 cleanup "
            f"(gap>{gap_threshold_m} split, min_len={min_segment_length_m})."
        )

    out = gpd.GeoDataFrame({"geometry": kept}, crs=lines.crs)
    after_count = int(len(kept))
    after_length = float(sum(float(ln.length) for ln in kept))

    stats = {
        "role": role,
        "gap_threshold_m": float(gap_threshold_m),
        "min_segment_length_m": float(min_segment_length_m),
        "before_count": before_count,
        "after_split_count": after_split_count,
        "removed_short_count": int(removed_short_count),
        "after_count": after_count,
        "before_total_length_m": _float_or_none(before_length),
        "after_total_length_m": _float_or_none(after_length),
    }
    return out, stats


def _normalize_path_list(items: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not items:
        return None
    out: List[str] = []
    for raw in items:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        text = text.replace(";", ",")
        for part in text.split(","):
            p = part.strip().strip('"').strip("'")
            if p:
                out.append(os.path.normpath(p))
    if not out:
        return None
    # unique keep-order
    uniq: List[str] = []
    seen = set()
    for p in out:
        key = os.path.normcase(os.path.normpath(p))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    return uniq


def _generate_cloud_mask_via_snow_mapping(
    out_dir: str,
    prefix: str,
    mapping_core_folder: Optional[str],
    mapping_clip_shp: Optional[str],
    cloud_prob_paths: Optional[Sequence[str]],
    cloud_prob_threshold: Optional[float],
    generated_cloud_mask_out: Optional[str],
) -> Dict[str, object]:
    """
    Generate cloud_mask.tif by reusing the same algorithm used in snow_mapping.py:
    merge 20m cloud-prob tiles -> clip to study area -> reproject to B02 10m grid -> threshold.
    """
    try:
        import snow_mapping  # local project module
    except Exception as exc:
        raise RuntimeError(f"Failed to import snow_mapping.py: {exc}") from exc

    core_folder = mapping_core_folder or snow_mapping.DEFAULT_CORE_FOLDER
    clip_shp = mapping_clip_shp or snow_mapping.DEFAULT_CLIP_SHP
    cld_paths = _normalize_path_list(cloud_prob_paths)
    if not cld_paths:
        if hasattr(snow_mapping, "discover_cloud_probability_paths"):
            search_root = getattr(snow_mapping, "DEFAULT_CLD_SEARCH_ROOT", None)
            cld_paths = snow_mapping.discover_cloud_probability_paths(search_root)
        else:
            cld_paths = list(getattr(snow_mapping, "DEFAULT_CLD_PATHS", []))
    threshold = (
        float(cloud_prob_threshold)
        if cloud_prob_threshold is not None
        else float(snow_mapping.CLOUD_PROB_THRESHOLD)
    )

    if not os.path.isdir(core_folder):
        raise FileNotFoundError(f"core_folder not found: {core_folder}")
    if not os.path.exists(clip_shp):
        raise FileNotFoundError(f"clip_shp not found: {clip_shp}")
    if not cld_paths:
        raise FileNotFoundError("No cloud probability raster found for auto cloud-mask generation.")
    for p in cld_paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"cloud probability file not found: {p}")

    b02_name = snow_mapping.find_band_file(core_folder, "B02")
    b02_path = os.path.join(core_folder, b02_name)
    if not os.path.exists(b02_path):
        raise FileNotFoundError(f"B02 raster not found: {b02_path}")

    clip_area = gpd.read_file(clip_shp)
    if clip_area.empty:
        raise RuntimeError(f"clip_shp is empty: {clip_shp}")
    _, meta_b02 = snow_mapping.crop_raster_to_shp(b02_path, clip_area)

    from contextlib import ExitStack
    from rasterio.io import MemoryFile
    from rasterio.mask import mask as rio_mask
    from rasterio.merge import merge
    from rasterio.warp import Resampling, reproject

    with ExitStack() as stack:
        datasets = [stack.enter_context(rasterio.open(p)) for p in cld_paths]
        merged_cld_20m, out_trans = merge(datasets, method="first")
        cld_crs = datasets[0].crs

    with MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=merged_cld_20m.shape[1],
            width=merged_cld_20m.shape[2],
            count=1,
            dtype=merged_cld_20m.dtype,
            crs=cld_crs,
            transform=out_trans,
            nodata=0,
        ) as mem_ds:
            mem_ds.write(merged_cld_20m)
            clip_reproj = clip_area.to_crs(cld_crs)
            cld_clipped_20m, cld_transform_20m = rio_mask(
                mem_ds, clip_reproj["geometry"], crop=True, all_touched=True
            )

    dst_h = int(meta_b02["height"])
    dst_w = int(meta_b02["width"])
    cloud_prob_10m = np.zeros((dst_h, dst_w), dtype=np.float32)
    reproject(
        source=cld_clipped_20m[0].astype(np.float32),
        destination=cloud_prob_10m,
        src_transform=cld_transform_20m,
        src_crs=cld_crs,
        dst_transform=meta_b02["transform"],
        dst_crs=meta_b02["crs"],
        resampling=Resampling.bilinear,
    )

    cloud_mask = (cloud_prob_10m > threshold).astype(np.uint8)
    cloud_ratio = float(cloud_mask.mean() * 100.0)

    out_path = generated_cloud_mask_out
    if out_path:
        out_path = os.path.normpath(str(out_path).strip().strip('"'))
    else:
        out_path = os.path.join(out_dir, f"{prefix}_auto_cloud_mask.tif")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    profile = dict(meta_b02)
    profile.update(count=1, dtype=rasterio.uint8, compress="lzw", nodata=0)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(cloud_mask[np.newaxis, :, :])

    return {
        "cloud_mask_path": out_path,
        "core_folder": core_folder,
        "clip_shp": clip_shp,
        "cloud_prob_paths": cld_paths,
        "cloud_prob_threshold": threshold,
        "cloud_ratio_pct": cloud_ratio,
        "b02_ref_raster": b02_path,
    }


def _flatten_lines(geom) -> List[LineString]:
    if geom is None or geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "LineString":
        return [geom]
    if gt == "MultiLineString":
        return [g for g in geom.geoms if (g is not None and (not g.is_empty))]
    if gt == "LinearRing":
        return [LineString(geom)]
    if gt == "Polygon":
        return _flatten_lines(geom.boundary)
    if gt == "MultiPolygon":
        out = []
        for g in geom.geoms:
            out.extend(_flatten_lines(g.boundary))
        return out
    if gt == "GeometryCollection":
        out = []
        for g in geom.geoms:
            out.extend(_flatten_lines(g))
        return out
    return []


def _to_line_gdf(gdf: gpd.GeoDataFrame, role: str) -> gpd.GeoDataFrame:
    rows = []
    for geom in gdf.geometry:
        for ln in _flatten_lines(geom):
            if ln is None or ln.is_empty:
                continue
            if ln.length <= 0:
                continue
            rows.append({"geometry": ln})
    if not rows:
        raise RuntimeError(f"{role} has no valid line geometry after normalization.")
    return gpd.GeoDataFrame(rows, crs=gdf.crs)


def _is_meter_crs(crs: CRS) -> bool:
    if crs is None:
        return False
    if crs.is_geographic:
        return False
    try:
        if crs.axis_info and len(crs.axis_info) > 0:
            unit_name = (crs.axis_info[0].unit_name or "").lower()
            if "metre" in unit_name or "meter" in unit_name:
                return True
    except Exception:
        pass
    # fallback: many projected CRS do use meters; keep conservative
    return False


def _choose_eval_crs(
    ref_gdf: gpd.GeoDataFrame,
    pred_gdf: gpd.GeoDataFrame,
    eval_epsg: Optional[int],
) -> CRS:
    if eval_epsg is not None:
        return CRS.from_epsg(int(eval_epsg))

    ref_crs = CRS.from_user_input(ref_gdf.crs)
    pred_crs = CRS.from_user_input(pred_gdf.crs)

    if _is_meter_crs(ref_crs):
        return ref_crs
    if _is_meter_crs(pred_crs):
        return pred_crs

    est = ref_gdf.estimate_utm_crs()
    if est is None:
        raise RuntimeError(
            "Cannot determine a projected metric CRS automatically. Please set --eval-epsg."
        )
    return CRS.from_user_input(est)


def _clip_by_mask(
    lines: gpd.GeoDataFrame, mask_gdf: gpd.GeoDataFrame, role: str
) -> gpd.GeoDataFrame:
    mask_union = unary_union([g for g in mask_gdf.geometry if g is not None and (not g.is_empty)])
    if mask_union is None or mask_union.is_empty:
        raise RuntimeError("Valid mask has no usable geometry.")
    out = lines.copy()
    out.geometry = out.geometry.intersection(mask_union)
    out = out[~out.geometry.is_empty].copy()
    out = out[out.geometry.notna()].copy()
    out = _to_line_gdf(out, role=role)
    return out


def _erase_by_mask(
    lines: gpd.GeoDataFrame, mask_gdf: gpd.GeoDataFrame, role: str
) -> gpd.GeoDataFrame:
    """
    Remove line segments that fall inside mask polygons.
    Typical use: mask is cloud-covered area polygon.
    """
    mask_union = unary_union([g for g in mask_gdf.geometry if g is not None and (not g.is_empty)])
    if mask_union is None or mask_union.is_empty:
        raise RuntimeError("Cloud mask has no usable geometry.")
    out = lines.copy()
    out.geometry = out.geometry.difference(mask_union)
    out = out[~out.geometry.is_empty].copy()
    out = out[out.geometry.notna()].copy()
    out = _to_line_gdf(out, role=role)
    return out


def _sample_points_on_lines(lines: Sequence[LineString], step_m: float) -> List[Point]:
    if step_m <= 0:
        raise ValueError("sample step must be > 0")
    pts: List[Point] = []
    for ln in lines:
        if ln is None or ln.is_empty:
            continue
        length = float(ln.length)
        if length <= 0:
            continue
        d = 0.0
        while d < length:
            pts.append(ln.interpolate(d))
            d += step_m
        pts.append(ln.interpolate(length))
    return pts


def _sample_points_on_lines_with_parent(
    lines: Sequence[LineString],
    parent_ids: Sequence[int],
    step_m: float,
) -> Tuple[List[Point], List[int]]:
    if len(lines) != len(parent_ids):
        raise ValueError("lines and parent_ids must have the same length")
    if step_m <= 0:
        raise ValueError("sample step must be > 0")

    pts: List[Point] = []
    out_parent: List[int] = []
    for ln, pid in zip(lines, parent_ids):
        if ln is None or ln.is_empty:
            continue
        length = float(ln.length)
        if length <= 0:
            continue
        d = 0.0
        while d < length:
            pts.append(ln.interpolate(d))
            out_parent.append(int(pid))
            d += step_m
        pts.append(ln.interpolate(length))
        out_parent.append(int(pid))
    return pts, out_parent


def _distance_stats(dist_arr: np.ndarray) -> Dict[str, Optional[float]]:
    valid = dist_arr[np.isfinite(dist_arr)]
    if valid.size == 0:
        return {
            "n_samples": 0,
            "mae_m": None,
            "mean_m": None,
            "median_m": None,
            "rmse_m": None,
            "std_m": None,
            "p68_m": None,
            "p90_m": None,
            "p95_m": None,
            "max_m": None,
        }
    d = valid.astype(np.float64)
    return {
        "n_samples": int(d.size),
        "mae_m": _float_or_none(float(np.mean(np.abs(d)))),
        "mean_m": _float_or_none(float(np.mean(d))),
        "median_m": _float_or_none(float(np.median(d))),
        "rmse_m": _float_or_none(float(np.sqrt(np.mean(d**2)))),
        "std_m": _float_or_none(float(np.std(d))),
        "p68_m": _float_or_none(float(np.percentile(d, 68))),
        "p90_m": _float_or_none(float(np.percentile(d, 90))),
        "p95_m": _float_or_none(float(np.percentile(d, 95))),
        "max_m": _float_or_none(float(np.max(d))),
    }


def _flatten_polygons(geom) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "Polygon":
        return [geom]
    if gt == "MultiPolygon":
        return [g for g in geom.geoms if (g is not None and (not g.is_empty))]
    if gt == "GeometryCollection":
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_flatten_polygons(g))
        return out
    return []


def _build_subregion_polygons(ref_union, subregion_buffer_m: float) -> List[Polygon]:
    d = float(subregion_buffer_m)
    if d <= 0:
        raise ValueError("subregion_buffer_m must be > 0")
    buffered = ref_union.buffer(d)
    polys = [p for p in _flatten_polygons(buffered) if p is not None and (not p.is_empty)]
    if not polys:
        raise RuntimeError("No subregion polygons generated from reference lines.")
    return polys


def _assign_lines_to_subregion(lines: Sequence[LineString], subregions: Sequence[Polygon]) -> List[int]:
    out: List[int] = []
    for ln in lines:
        mid = ln.interpolate(float(ln.length) * 0.5)
        zone_idx = None
        for i, poly in enumerate(subregions):
            if poly.covers(mid):
                zone_idx = i
                break
        if zone_idx is None:
            d_arr = np.asarray([float(mid.distance(poly)) for poly in subregions], dtype=np.float64)
            zone_idx = int(np.argmin(d_arr))
        out.append(int(zone_idx))
    return out


def _prepare_pred_geom_by_subregion(pred_union, subregions: Sequence[Polygon]) -> Tuple[List[object], int]:
    zone_geoms: List[object] = []
    empty_count = 0
    for poly in subregions:
        inter = pred_union.intersection(poly)
        inter_lines = _flatten_lines(inter)
        if not inter_lines:
            zone_geoms.append(None)
            empty_count += 1
            continue
        zone_geoms.append(unary_union(inter_lines))
    return zone_geoms, int(empty_count)


def _match_manual_to_auto(
    ref_points: Sequence[Point],
    ref_zone_ids: Optional[Sequence[int]],
    pred_union,
    pred_zone_geoms: Optional[Sequence[object]],
    max_match_distance_m: float,
) -> Tuple[np.ndarray, List[Optional[Point]], np.ndarray]:
    max_d = float(max_match_distance_m)
    if max_d <= 0:
        raise ValueError("max_match_distance_m must be > 0")

    n = len(ref_points)
    dists = np.full(n, np.nan, dtype=np.float64)
    nearest_pred_points: List[Optional[Point]] = [None] * n

    for i, rp in enumerate(ref_points):
        target_geom = pred_union
        if ref_zone_ids is not None and pred_zone_geoms is not None:
            zid = int(ref_zone_ids[i])
            if zid < 0 or zid >= len(pred_zone_geoms):
                continue
            target_geom = pred_zone_geoms[zid]

        if target_geom is None or target_geom.is_empty:
            continue

        s = float(target_geom.project(rp))
        npnt = target_geom.interpolate(s)
        d = float(rp.distance(npnt))
        if d <= max_d:
            dists[i] = d
            nearest_pred_points[i] = npnt

    matched = np.isfinite(dists)
    return dists, nearest_pred_points, matched


def _distance_stats_with_matching(
    all_dist_arr: np.ndarray,
    total_samples: int,
    max_match_distance_m: float,
) -> Dict[str, Optional[float]]:
    stats = _distance_stats(all_dist_arr)
    matched = int(np.isfinite(all_dist_arr).sum())
    unmatched = int(total_samples - matched)
    stats.update(
        {
            "total_samples": int(total_samples),
            "matched_samples": int(matched),
            "unmatched_samples": int(unmatched),
            "unmatched_rate": _float_or_none(float(unmatched / total_samples) if total_samples > 0 else float("nan")),
            "max_match_distance_m": _float_or_none(float(max_match_distance_m)),
        }
    )
    return stats


def _overlap_metric(
    ref_union,
    pred_union,
    overlap_buffer_m: float,
) -> Dict[str, Optional[float]]:
    """
    单一重叠度指标（与用户旧脚本口径一致）：
    overlap_rate = length(pred ∩ buffer(ref, d)) / length(pred)
    """
    d = float(overlap_buffer_m)
    if d <= 0:
        raise ValueError("overlap_buffer_m must be > 0")
    pred_len = float(pred_union.length)
    if pred_len <= 0:
        return {
            "buffer_m": d,
            "pred_total_length_m": None,
            "pred_overlap_length_m": None,
            "overlap_rate": None,
        }

    ref_buf = ref_union.buffer(d)
    pred_overlap_len = float(pred_union.intersection(ref_buf).length)
    overlap_rate = _safe_div(pred_overlap_len, pred_len)
    return {
        "buffer_m": d,
        "pred_total_length_m": _float_or_none(pred_len),
        "pred_overlap_length_m": _float_or_none(pred_overlap_len),
        "overlap_rate": _float_or_none(overlap_rate),
    }


def _points_to_xy(points: Sequence[Point]) -> List[Tuple[float, float]]:
    return [(float(p.x), float(p.y)) for p in points]


def _sample_dem_values(
    dem_path: str,
    xy: Sequence[Tuple[float, float]],
    src_crs: CRS,
) -> np.ndarray:
    if not xy:
        return np.asarray([], dtype=np.float64)

    with rasterio.open(dem_path) as ds:
        dem_crs = CRS.from_user_input(ds.crs)
        coords = list(xy)
        if dem_crs != src_crs:
            tfm = Transformer.from_crs(src_crs, dem_crs, always_xy=True)
            coords = [tfm.transform(x, y) for x, y in coords]

        vals = np.asarray([v[0] for v in ds.sample(coords)], dtype=np.float64)
        nodata = ds.nodata
        valid = np.isfinite(vals)
        if nodata is not None:
            valid &= vals != float(nodata)

        out = np.full(vals.shape, np.nan, dtype=np.float64)
        out[valid] = vals[valid]
        return out


def _array_stats(arr: np.ndarray) -> Dict[str, Optional[float]]:
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "p10": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    return {
        "n": int(valid.size),
        "mean": _float_or_none(float(np.mean(valid))),
        "median": _float_or_none(float(np.median(valid))),
        "std": _float_or_none(float(np.std(valid))),
        "p10": _float_or_none(float(np.percentile(valid, 10))),
        "p90": _float_or_none(float(np.percentile(valid, 90))),
        "min": _float_or_none(float(np.min(valid))),
        "max": _float_or_none(float(np.max(valid))),
    }


def _elevation_assessment(
    dem_path: str,
    eval_crs: CRS,
    ref_points: Sequence[Point],
    pred_points: Sequence[Point],
    ref_points_for_pair: Sequence[Point],
    pred_points_for_pair: Sequence[Point],
) -> Dict[str, object]:
    ref_xy = _points_to_xy(ref_points)
    pred_xy = _points_to_xy(pred_points)

    z_ref = _sample_dem_values(dem_path, ref_xy, eval_crs)
    z_pred = _sample_dem_values(dem_path, pred_xy, eval_crs)

    ref_stats = _array_stats(z_ref)
    pred_stats = _array_stats(z_pred)

    pair_ref_xy = _points_to_xy(ref_points_for_pair)
    pair_pred_xy = _points_to_xy(pred_points_for_pair)

    z_ref_for_pair = _sample_dem_values(dem_path, pair_ref_xy, eval_crs)
    z_near_pred = _sample_dem_values(dem_path, pair_pred_xy, eval_crs)

    valid = np.isfinite(z_ref_for_pair) & np.isfinite(z_near_pred)
    dz = z_near_pred[valid] - z_ref_for_pair[valid]  # pred minus ref

    if dz.size == 0:
        pair_stats = {
            "n_pairs": 0,
            "mean_dz_m": None,
            "median_dz_m": None,
            "mae_m": None,
            "rmse_m": None,
            "p90_abs_m": None,
        }
    else:
        pair_stats = {
            "n_pairs": int(dz.size),
            "mean_dz_m": _float_or_none(float(np.mean(dz))),
            "median_dz_m": _float_or_none(float(np.median(dz))),
            "mae_m": _float_or_none(float(np.mean(np.abs(dz)))),
            "rmse_m": _float_or_none(float(np.sqrt(np.mean(dz**2)))),
            "p90_abs_m": _float_or_none(float(np.percentile(np.abs(dz), 90))),
        }

    med_diff = None
    if (ref_stats["median"] is not None) and (pred_stats["median"] is not None):
        med_diff = float(pred_stats["median"] - ref_stats["median"])

    return {
        "dem_path": dem_path,
        "reference_line_elevation_stats_m": ref_stats,
        "predicted_line_elevation_stats_m": pred_stats,
        "pred_minus_ref_median_elev_m": _float_or_none(med_diff) if med_diff is not None else None,
        "nearest_pair_elevation_diff_stats_m": pair_stats,
    }


def _write_report_txt(result: Dict[str, object], txt_path: str) -> None:
    inp = result["inputs"]
    counts = result["counts"]
    lengths = result["length_m"]
    dist = result["distance_m"]["manual_to_auto"]
    overlap = result.get("overlap", {})
    elev = result.get("elevation")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("雪线精度评定报告\n")
        f.write("=" * 72 + "\n")
        f.write(f"算法雪线：{inp['pred_path']}\n")
        f.write(f"手工雪线：{inp['ref_path']}\n")
        f.write(f"评估方法：{inp.get('method')}\n")
        f.write(f"有效区掩膜：{inp.get('valid_mask_path')}\n")
        f.write(f"云掩膜（已剔除）：{inp.get('cloud_mask_path')}\n")
        f.write(f"评估坐标系：{inp['eval_crs']}\n")
        f.write(f"像元大小（m）：{inp['pixel_size_m']}\n")
        f.write(f"采样间隔（m）：{inp['sample_step_m']}\n")
        f.write(
            f"match_scope={inp.get('match_scope')}, "
            f"max_match_distance_m={_format_float(inp.get('max_match_distance_m'))}, "
            f"subregion_buffer_m={_format_float(inp.get('subregion_buffer_m'))}, "
            f"subregion_count={inp.get('subregion_count')}, "
            f"subregion_without_pred_count={inp.get('subregion_without_pred_count')}\n"
        )
        cloud_gen = inp.get("cloud_mask_generation")
        if cloud_gen:
            f.write("云掩膜来源：自动生成（snow_mapping算法）\n")
            f.write(f"  生成路径：{cloud_gen.get('cloud_mask_path')}\n")
            f.write(f"  云占比（%）：{_format_float(cloud_gen.get('cloud_ratio_pct'), 2)}\n")
            f.write(f"  云概率阈值：{cloud_gen.get('cloud_prob_threshold')}\n")
            f.write(f"  裁剪范围：{cloud_gen.get('clip_shp')}\n")
        if inp.get("dem_path"):
            f.write(f"DEM: {inp.get('dem_path')}\n")
            f.write(f"DEM来源：{inp.get('dem_source')}\n")
        f.write("\n")

        tc = result.get("tc2025_metrics")
        if tc:
            f.write("TC2025核心指标\n")
            dist_tc = tc.get("manual_to_auto_distance_m", dist)
            f.write(
                "  手工->自动最近距离："
                f"n={dist_tc.get('n_samples')}, "
                f"MAE={_format_float(dist_tc.get('mae_m'))}, "
                f"RMSE={_format_float(dist_tc.get('rmse_m'))}, "
                f"median={_format_float(dist_tc.get('median_m'))}, "
                f"p95={_format_float(dist_tc.get('p95_m'))}, "
                f"max={_format_float(dist_tc.get('max_m'))}\n"
            )
            f.write(
                f"  total={dist_tc.get('total_samples')}, "
                f"matched={dist_tc.get('matched_samples')}, "
                f"unmatched={dist_tc.get('unmatched_samples')}, "
                f"unmatched_rate={_format_float(dist_tc.get('unmatched_rate'), 4)}, "
                f"max_match_distance_m={_format_float(dist_tc.get('max_match_distance_m'))}\n"
            )
            f.write(
                f"  SLA median（手工）：{_format_float(tc.get('reference_sla_median_m'))}\n"
            )
            f.write(
                f"  SLA median（自动）：{_format_float(tc.get('predicted_sla_median_m'))}\n"
            )
            f.write(
                f"  SLA median diff（自动-手工）：{_format_float(tc.get('sla_median_diff_m'))}\n"
            )
            cleanup = tc.get("line_cleanup", {})
            if cleanup:
                f.write("  短线段清理统计：\n")
                for key in ["pred", "ref"]:
                    rec = cleanup.get(key)
                    if not rec:
                        continue
                    name = "算法线" if key == "pred" else "手工线"
                    f.write(
                        f"    {name}: gap={_format_float(rec.get('gap_threshold_m'))}m, "
                        f"min_len={_format_float(rec.get('min_segment_length_m'))}m, "
                        f"条数 {rec.get('before_count')} -> {rec.get('after_count')}, "
                        f"长度 {_format_float(rec.get('before_total_length_m'))} -> "
                        f"{_format_float(rec.get('after_total_length_m'))}\n"
                    )
            f.write("\n")

        f.write("样本数量\n")
        f.write(f"  算法线要素数：{counts['pred_line_count']}\n")
        f.write(f"  手工线要素数：{counts['ref_line_count']}\n")
        f.write(f"  手工线采样点数：{counts['ref_sample_points']}\n")
        f.write(f"  算法线采样点数：{counts['pred_sample_points']}\n")
        f.write("\n")

        f.write("线长度（m）\n")
        f.write(f"  算法线总长：{_format_float(lengths['pred_total_m'])}\n")
        f.write(f"  手工线总长：{_format_float(lengths['ref_total_m'])}\n")
        f.write("\n")

        f.write("平面距离误差（手工->自动，单位m）\n")
        f.write(
            f"  MAE={_format_float(dist.get('mae_m'))}, "
            f"RMSE={_format_float(dist.get('rmse_m'))}, "
            f"median={_format_float(dist.get('median_m'))}, "
            f"p95={_format_float(dist.get('p95_m'))}, "
            f"max={_format_float(dist.get('max_m'))}\n"
        )
        f.write(
            f"  total={dist.get('total_samples')}, "
            f"matched={dist.get('matched_samples')}, "
            f"unmatched={dist.get('unmatched_samples')}, "
            f"unmatched_rate={_format_float(dist.get('unmatched_rate'), 4)}, "
            f"max_match_distance_m={_format_float(dist.get('max_match_distance_m'))}\n"
        )
        f.write("\n")

        f.write("重叠度指标\n")
        f.write(
            f"  缓冲距离（m）：{_format_float(overlap.get('buffer_m'))}\n"
            f"  算法线落入手工缓冲区长度（m）：{_format_float(overlap.get('pred_overlap_length_m'))}\n"
            f"  算法线总长度（m）：{_format_float(overlap.get('pred_total_length_m'))}\n"
            f"  重叠度（overlap_rate）：{_format_float(overlap.get('overlap_rate'), 4)}\n"
        )

        if elev:
            f.write("\n高程误差指标（单位m）\n")
            f.write(f"  DEM: {elev['dem_path']}\n")
            ref_stats = elev["reference_line_elevation_stats_m"]
            pred_stats = elev["predicted_line_elevation_stats_m"]
            pair_stats = elev["nearest_pair_elevation_diff_stats_m"]
            f.write(
                f"  手工线高程median={_format_float(ref_stats['median'])}, "
                f"自动线高程median={_format_float(pred_stats['median'])}, "
                f"高程中位差（自动-手工）={_format_float(elev['pred_minus_ref_median_elev_m'])}\n"
            )
            f.write(
                f"  最近点高程差（dZ）: n={pair_stats['n_pairs']}, "
                f"mean={_format_float(pair_stats['mean_dz_m'])}, "
                f"MAE={_format_float(pair_stats['mae_m'])}, "
                f"RMSE={_format_float(pair_stats['rmse_m'])}, "
                f"p90_abs={_format_float(pair_stats['p90_abs_m'])}\n"
            )

        f.write("=" * 72 + "\n")


def run_assessment(args: argparse.Namespace) -> Dict[str, object]:
    os.makedirs(args.out_dir, exist_ok=True)
    _log("[stage] init")

    method = str(getattr(args, "method", "default")).strip().lower()
    if method not in {"default", "tc2025"}:
        raise ValueError(f"Unsupported method: {method}")

    dem_path, dem_source = _resolve_dem_path(args.dem, method=method)
    if (args.dem is None) and dem_path:
        _log(f"[auto] dem: {dem_path} (source={dem_source})")

    pred_path = _resolve_pred_path(args.pred)
    cloud_mask_path_resolved = _auto_detect_cloud_mask(
        user_cloud_mask=args.cloud_mask,
        pred_path=pred_path,
        disable_auto=bool(args.disable_auto_cloud_mask),
    )

    if args.pred is None:
        _log(f"[auto] predicted line: {pred_path}")
    if (args.cloud_mask is None) and (cloud_mask_path_resolved is not None):
        _log(f"[auto] cloud mask: {cloud_mask_path_resolved}")

    cloud_mask_generation = None
    if (args.cloud_mask is None) and (cloud_mask_path_resolved is None):
        if bool(args.disable_auto_generate_cloud_mask):
            _log("[auto] cloud mask not found, auto-generation is disabled; continue without cloud-mask erasing.")
        else:
            _log("[auto] cloud mask not found, generating from snow_mapping algorithm ...")
            cloud_mask_generation = _generate_cloud_mask_via_snow_mapping(
                out_dir=args.out_dir,
                prefix=args.prefix,
                mapping_core_folder=args.mapping_core_folder,
                mapping_clip_shp=args.mapping_clip_shp,
                cloud_prob_paths=args.cloud_prob_paths,
                cloud_prob_threshold=args.cloud_prob_threshold,
                generated_cloud_mask_out=args.generated_cloud_mask_out,
            )
            cloud_mask_path_resolved = str(cloud_mask_generation["cloud_mask_path"])
            _log(
                "[auto] cloud mask generated: "
                f"{cloud_mask_path_resolved} "
                f"(ratio={_format_float(cloud_mask_generation.get('cloud_ratio_pct'), 2)}%)"
            )

    _log("[stage] read vectors")
    ref_raw = _read_vector(args.ref, args.ref_layer, role="Reference")
    pred_raw = _read_vector(pred_path, args.pred_layer, role="Predicted")

    ref_lines = _to_line_gdf(ref_raw, role="Reference")
    pred_lines = _to_line_gdf(pred_raw, role="Predicted")

    _log("[stage] project to metric CRS")
    eval_crs = _choose_eval_crs(ref_lines, pred_lines, eval_epsg=args.eval_epsg)
    ref_lines = ref_lines.to_crs(eval_crs)
    pred_lines = pred_lines.to_crs(eval_crs)

    valid_mask_path = None
    if args.valid_mask:
        _log("[stage] apply valid-area mask")
        valid_mask = _read_mask_geometry(
            args.valid_mask,
            args.valid_mask_layer,
            role="Valid-mask",
            raster_positive_min=float(args.valid_mask_min_value),
        )
        valid_mask = valid_mask.to_crs(eval_crs)
        ref_lines = _clip_by_mask(ref_lines, valid_mask, role="Reference(clipped)")
        pred_lines = _clip_by_mask(pred_lines, valid_mask, role="Predicted(clipped)")
        valid_mask_path = args.valid_mask

    cloud_mask_path = None
    if cloud_mask_path_resolved:
        _log("[stage] erase cloud-mask area from both lines")
        cloud_mask = _read_mask_geometry(
            cloud_mask_path_resolved,
            args.cloud_mask_layer,
            role="Cloud-mask",
            raster_positive_min=float(args.cloud_mask_min_value),
        )
        cloud_mask = cloud_mask.to_crs(eval_crs)
        ref_lines = _erase_by_mask(ref_lines, cloud_mask, role="Reference(cloud-erased)")
        pred_lines = _erase_by_mask(pred_lines, cloud_mask, role="Predicted(cloud-erased)")
        cloud_mask_path = cloud_mask_path_resolved

    line_cleanup: Dict[str, object] = {}
    if method == "tc2025":
        _log("[stage] tc2025 short-segment cleanup")
        cleanup_target = str(getattr(args, "tc_cleanup_target", "pred")).strip().lower()
        gap_th = float(getattr(args, "tc_gap_threshold_m", 100.0))
        min_len = float(getattr(args, "tc_min_segment_length_m", 100.0))
        if gap_th <= 0:
            raise ValueError("tc_gap_threshold_m must be > 0")
        if min_len <= 0:
            raise ValueError("tc_min_segment_length_m must be > 0")

        if cleanup_target in {"pred", "both"}:
            pred_lines, pred_cleanup = _tc2025_clean_lines(
                pred_lines,
                gap_threshold_m=gap_th,
                min_segment_length_m=min_len,
                role="Predicted",
            )
            line_cleanup["pred"] = pred_cleanup
            _log(
                "[tc2025] pred cleanup: "
                f"{pred_cleanup['before_count']} -> {pred_cleanup['after_count']} segments, "
                f"len { _format_float(pred_cleanup['before_total_length_m']) } -> "
                f"{ _format_float(pred_cleanup['after_total_length_m']) } m"
            )

        if cleanup_target in {"ref", "both"}:
            ref_lines, ref_cleanup = _tc2025_clean_lines(
                ref_lines,
                gap_threshold_m=gap_th,
                min_segment_length_m=min_len,
                role="Reference",
            )
            line_cleanup["ref"] = ref_cleanup
            _log(
                "[tc2025] ref cleanup: "
                f"{ref_cleanup['before_count']} -> {ref_cleanup['after_count']} segments, "
                f"len { _format_float(ref_cleanup['before_total_length_m']) } -> "
                f"{ _format_float(ref_cleanup['after_total_length_m']) } m"
            )

    ref_geom_list = [g for g in ref_lines.geometry if g is not None and (not g.is_empty)]
    pred_geom_list = [g for g in pred_lines.geometry if g is not None and (not g.is_empty)]
    if not ref_geom_list:
        raise RuntimeError("Reference line is empty after preprocessing.")
    if not pred_geom_list:
        raise RuntimeError("Predicted line is empty after preprocessing.")

    ref_union = unary_union(ref_geom_list)
    pred_union = unary_union(pred_geom_list)
    ref_len_m = float(ref_union.length)
    pred_len_m = float(pred_union.length)
    if ref_len_m <= 0 or pred_len_m <= 0:
        raise RuntimeError("Total line length is zero after preprocessing.")

    pixel_size = float(args.pixel_size)
    sample_step = float(args.sample_step if args.sample_step is not None else DEFAULT_SAMPLE_STEP_M)
    max_match_distance = float(
        args.max_match_distance_m
        if getattr(args, "max_match_distance_m", None) is not None
        else DEFAULT_MAX_MATCH_DISTANCE_M
    )
    if max_match_distance <= 0:
        raise ValueError("max_match_distance_m must be > 0")
    match_scope = str(getattr(args, "match_scope", "subregion")).strip().lower()
    if match_scope not in {"global", "subregion"}:
        raise ValueError("match_scope must be one of: global, subregion")
    subregion_buffer_m = (
        float(args.subregion_buffer_m)
        if getattr(args, "subregion_buffer_m", None) is not None
        else max_match_distance
    )
    if subregion_buffer_m <= 0:
        raise ValueError("subregion_buffer_m must be > 0")

    _log("[stage] sample points on lines")
    ref_line_parts = _flatten_lines(ref_union)
    pred_line_parts = _flatten_lines(pred_union)
    subregion_polygons: List[Polygon] = []
    pred_subregion_geoms = None
    ref_pt_zone_ids: Optional[List[int]] = None
    subregion_without_pred_count = 0

    if match_scope == "subregion":
        _log("[stage] build subregions and local matching targets")
        subregion_polygons = _build_subregion_polygons(ref_union, subregion_buffer_m)
        ref_part_zone_ids = _assign_lines_to_subregion(ref_line_parts, subregion_polygons)
        pred_subregion_geoms, subregion_without_pred_count = _prepare_pred_geom_by_subregion(
            pred_union,
            subregion_polygons,
        )
        ref_pts, ref_pt_zone_ids = _sample_points_on_lines_with_parent(
            ref_line_parts,
            ref_part_zone_ids,
            sample_step,
        )
    else:
        ref_pts = _sample_points_on_lines(ref_line_parts, sample_step)
    pred_pts = _sample_points_on_lines(pred_line_parts, sample_step)
    if len(ref_pts) == 0 or len(pred_pts) == 0:
        raise RuntimeError("No sampled points generated; check line geometry and sample step.")

    _log("[stage] compute nearest distances (manual->auto)")
    d_ref_to_pred, nearest_pred_pts, matched_mask = _match_manual_to_auto(
        ref_points=ref_pts,
        ref_zone_ids=ref_pt_zone_ids,
        pred_union=pred_union,
        pred_zone_geoms=pred_subregion_geoms,
        max_match_distance_m=max_match_distance,
    )
    dist_stats = {
        "manual_to_auto": _distance_stats_with_matching(
            all_dist_arr=d_ref_to_pred,
            total_samples=len(ref_pts),
            max_match_distance_m=max_match_distance,
        ),
    }
    matched_ref_pts = [p for p, m in zip(ref_pts, matched_mask) if bool(m)]
    matched_pred_pts = [p for p, m in zip(nearest_pred_pts, matched_mask) if bool(m) and (p is not None)]
    if len(matched_ref_pts) != len(matched_pred_pts):
        raise RuntimeError("Matched reference/predicted point counts are inconsistent.")

    _log("[stage] compute overlap metric")
    overlap = _overlap_metric(
        ref_union=ref_union,
        pred_union=pred_union,
        overlap_buffer_m=float(args.overlap_buffer_m),
    )

    elevation = None
    if dem_path:
        _log("[stage] compute elevation metrics")
        elevation = _elevation_assessment(
            dem_path=dem_path,
            eval_crs=CRS.from_user_input(eval_crs),
            ref_points=ref_pts,
            pred_points=pred_pts,
            ref_points_for_pair=matched_ref_pts,
            pred_points_for_pair=matched_pred_pts,
        )

    tc2025_metrics = None
    if method == "tc2025":
        tc2025_metrics = {
            "manual_to_auto_distance_m": dist_stats["manual_to_auto"],
            "reference_sla_median_m": (
                elevation["reference_line_elevation_stats_m"]["median"] if elevation else None
            ),
            "predicted_sla_median_m": (
                elevation["predicted_line_elevation_stats_m"]["median"] if elevation else None
            ),
            "sla_median_diff_m": (
                elevation["pred_minus_ref_median_elev_m"] if elevation else None
            ),
            "line_cleanup": line_cleanup,
        }

    result = {
        "inputs": {
            "method": method,
            "pred_path": pred_path,
            "pred_layer": args.pred_layer,
            "ref_path": args.ref,
            "ref_layer": args.ref_layer,
            "valid_mask_path": valid_mask_path,
            "valid_mask_layer": args.valid_mask_layer,
            "valid_mask_min_value": float(args.valid_mask_min_value),
            "cloud_mask_path": cloud_mask_path,
            "cloud_mask_layer": args.cloud_mask_layer,
            "cloud_mask_min_value": float(args.cloud_mask_min_value),
            "cloud_mask_generation": cloud_mask_generation,
            "dem_path": dem_path,
            "dem_source": dem_source,
            "eval_crs": str(eval_crs),
            "pixel_size_m": pixel_size,
            "sample_step_m": sample_step,
            "overlap_buffer_m": float(args.overlap_buffer_m),
            "match_scope": match_scope,
            "max_match_distance_m": max_match_distance,
            "subregion_buffer_m": _float_or_none(subregion_buffer_m),
            "subregion_count": int(len(subregion_polygons)) if match_scope == "subregion" else None,
            "subregion_without_pred_count": (
                int(subregion_without_pred_count) if match_scope == "subregion" else None
            ),
            "tc_cleanup_target": getattr(args, "tc_cleanup_target", None),
            "tc_gap_threshold_m": _float_or_none(float(getattr(args, "tc_gap_threshold_m", 0.0))),
            "tc_min_segment_length_m": _float_or_none(float(getattr(args, "tc_min_segment_length_m", 0.0))),
        },
        "counts": {
            "pred_line_count": int(len(pred_lines)),
            "ref_line_count": int(len(ref_lines)),
            "pred_sample_points": int(len(pred_pts)),
            "ref_sample_points": int(len(ref_pts)),
            "matched_ref_points": int(dist_stats["manual_to_auto"]["matched_samples"]),
            "unmatched_ref_points": int(dist_stats["manual_to_auto"]["unmatched_samples"]),
        },
        "length_m": {
            "pred_total_m": _float_or_none(pred_len_m),
            "ref_total_m": _float_or_none(ref_len_m),
        },
        "distance_m": dist_stats,
        "overlap": overlap,
        "elevation": elevation,
        "tc2025_metrics": tc2025_metrics,
        "line_cleanup": line_cleanup,
    }

    prefix = args.prefix
    json_path = os.path.join(args.out_dir, f"{prefix}_report.json")
    txt_path = os.path.join(args.out_dir, f"{prefix}_report.txt")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    _log("[stage] write reports")
    _write_report_txt(result, txt_path)

    print("=" * 72)
    print("[snowline line assessment] done")
    print(f"  method: {method}")
    print(f"  report json: {json_path}")
    print(f"  report txt : {txt_path}")
    print("  manual->auto MAE(m): " f"{_format_float(result['distance_m']['manual_to_auto']['mae_m'])}")
    print("  manual->auto RMSE(m): " f"{_format_float(result['distance_m']['manual_to_auto']['rmse_m'])}")
    print("  manual->auto median(m): " f"{_format_float(result['distance_m']['manual_to_auto']['median_m'])}")
    print(
        "  manual->auto unmatched_rate: "
        f"{_format_float(result['distance_m']['manual_to_auto']['unmatched_rate'], 4)} "
        f"(max_match_distance={_format_float(result['distance_m']['manual_to_auto']['max_match_distance_m'])}m)"
    )
    if method == "tc2025":
        print("  SLA median diff pred-ref (m): " f"{_format_float(result['tc2025_metrics']['sla_median_diff_m'])}")
    print(
        "  overlap_rate@"
        f"{_format_float(result['overlap']['buffer_m'])}m: "
        f"{_format_float(result['overlap']['overlap_rate'], 4)}"
    )
    print("=" * 72)

    return result


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Assess extracted snowline against manual interpreted snowline "
            "(supports SHP/GDB, optional valid-area mask, cloud-mask erasing, DEM stats, "
            "and tc2025-style evaluation)."
        )
    )
    p.add_argument(
        "--method",
        choices=["default", "tc2025"],
        default="tc2025",
        help="Evaluation method. tc2025 focuses on manual->auto distance + SLA median diff with short-segment cleanup.",
    )
    p.add_argument(
        "--pred",
        default=DEFAULT_PRED_SHP,
        help=(
            "Predicted snowline vector path. "
            "If omitted, auto-use default path or latest *.shp in default output folder."
        ),
    )
    p.add_argument("--pred-layer", default=None, help="Layer/feature-class name for --pred if needed.")

    p.add_argument("--ref", default=DEFAULT_REF_GDB, help="Reference manual snowline vector path.")
    p.add_argument("--ref-layer", default="Snowlines", help="Layer/feature-class name for --ref if needed.")

    p.add_argument(
        "--valid-mask",
        default=None,
        help="Optional valid-area mask path (polygon vector or raster mask).",
    )
    p.add_argument(
        "--valid-mask-layer",
        default=None,
        help="Layer name for --valid-mask if the source is GDB/GPKG.",
    )
    p.add_argument(
        "--valid-mask-min-value",
        type=float,
        default=1.0,
        help="If --valid-mask is raster: pixels >= this value are treated as valid area.",
    )
    p.add_argument(
        "--cloud-mask",
        default=DEFAULT_CLOUD_MASK_TIF,
        help="Optional cloud-area mask path (polygon vector or raster mask). "
             "Line parts inside cloud mask will be removed.",
    )
    p.add_argument(
        "--cloud-mask-layer",
        default="cloud",
        help="Layer name for --cloud-mask if the source is GDB/GPKG.",
    )
    p.add_argument(
        "--cloud-mask-min-value",
        type=float,
        default=1.0,
        help="If --cloud-mask is raster: pixels >= this value are treated as cloud.",
    )
    p.add_argument(
        "--disable-auto-cloud-mask",
        action="store_true",
        help="Disable automatic cloud-mask detection when --cloud-mask is not provided.",
    )
    p.add_argument(
        "--disable-auto-generate-cloud-mask",
        action="store_true",
        help="When no cloud-mask file is found, disable auto-generating cloud mask from snow_mapping defaults.",
    )
    p.add_argument(
        "--tc-cleanup-target",
        choices=["pred", "ref", "both", "none"],
        default="pred",
        help="In tc2025 mode, choose which line set receives short-segment cleanup.",
    )
    p.add_argument(
        "--tc-gap-threshold-m",
        type=float,
        default=100.0,
        help="In tc2025 mode, split lines when consecutive vertex gap exceeds this distance (m).",
    )
    p.add_argument(
        "--tc-min-segment-length-m",
        type=float,
        default=100.0,
        help="In tc2025 mode, remove segments shorter than this length (m).",
    )
    p.add_argument(
        "--mapping-core-folder",
        default=None,
        help="Optional override for snow_mapping core_folder when auto-generating cloud mask.",
    )
    p.add_argument(
        "--mapping-clip-shp",
        default=None,
        help="Optional override for snow_mapping clip_shp when auto-generating cloud mask.",
    )
    p.add_argument(
        "--cloud-prob-paths",
        nargs="+",
        default=None,
        help="Optional override cloud probability raster paths for auto-generation. "
             "Accepts multiple paths or comma/semicolon-separated list.",
    )
    p.add_argument(
        "--cloud-prob-threshold",
        type=float,
        default=None,
        help="Optional override cloud probability threshold for auto-generation.",
    )
    p.add_argument(
        "--generated-cloud-mask-out",
        default=None,
        help="Optional output path for auto-generated cloud mask raster.",
    )

    p.add_argument(
        "--dem",
        default=DEFAULT_DEM_FILE,
        help="DEM path for elevation metrics. In tc2025 mode, DEM is required but auto-detected if omitted.",
    )

    p.add_argument("--pixel-size", type=float, default=10.0, help="Nominal image resolution in meters.")
    p.add_argument(
        "--sample-step",
        type=float,
        default=None,
        help=f"Sampling step along line in meters. Default: {DEFAULT_SAMPLE_STEP_M:.0f} m.",
    )
    p.add_argument(
        "--max-match-distance-m",
        type=float,
        default=DEFAULT_MAX_MATCH_DISTANCE_M,
        help=(
            "Maximum allowed manual->auto nearest distance (m). "
            "Samples beyond this distance are treated as unmatched."
        ),
    )
    p.add_argument(
        "--match-scope",
        choices=["global", "subregion"],
        default="subregion",
        help=(
            "Nearest-search scope. "
            "'subregion' restricts matching to local zones built from manual lines to avoid cross-area jumps."
        ),
    )
    p.add_argument(
        "--subregion-buffer-m",
        type=float,
        default=None,
        help=(
            "Buffer distance (m) to build local subregions from manual lines when --match-scope subregion. "
            "Default: same as --max-match-distance-m."
        ),
    )
    p.add_argument(
        "--overlap-buffer-m",
        type=float,
        default=50.0,
        help="Buffer distance (m) used to compute overlap_rate.",
    )
    p.add_argument(
        "--eval-epsg",
        type=int,
        default=None,
        help="Force evaluation CRS EPSG code (must be projected metric CRS).",
    )

    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory.")
    p.add_argument("--prefix", default=DEFAULT_PREFIX, help="Output filename prefix.")
    return p


if __name__ == "__main__":
    cli = _build_parser().parse_args()
    run_assessment(cli)



