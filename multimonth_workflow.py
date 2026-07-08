# -*- coding: utf-8 -*-
"""
Multi-month snow workflow (new project entry).

Current status:
1) Module-1: multi-month preprocessing (S2 mosaic/shadow+cloud, S1 preprocess/collocation).
2) Module-2: multi-model mapping (optical/sar/full), cross-month training, binary outputs.
3) Module-3: snowline extraction from selected mapping outputs.
4) Module-4: mapping and snowline accuracy assessment.

This file is designed to live in a copied project directory so it can share
the same virtual environment with your legacy codebase.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import pickle
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge as rio_merge
from rasterio.mask import mask as rio_mask
from rasterio.windows import Window
from rasterio.warp import Resampling, calculate_default_transform, reproject
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold, ParameterSampler, StratifiedKFold
from sklearn.preprocessing import StandardScaler
try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:  # pragma: no cover - sklearn compatibility fallback
    StratifiedGroupKFold = None

import snap_sar_batch_preprocess as sarprep
import snow_accuracy_assessment
import snow_mapping
import snowline_extraction
import snowline_line_accuracy_assessment


LOGGER = logging.getLogger("multimonth_workflow")

BAND_CODES = ["B02", "B03", "B04", "B08", "B11"]
RASTER_EXTS = {".tif", ".tiff", ".jp2"}

OPTICAL_FEATURE_NAMES = [
    "NDSI",
    "B03",
    "B02",
    "B04",
    "DEM",
    "B11",
    "B08",
    "Slope",
    "Incidence",
    "Aspect_sin",
    "Aspect_cos",
    "Month_sin",
    "Month_cos",
]
SAR_FEATURE_NAMES = [
    "DEM",
    "VV",
    "VH",
    "Slope",
    "VV-VH",
    "Incidence",
    "Aspect_sin",
    "Aspect_cos",
    "Month_sin",
    "Month_cos",
]
FULL_FEATURE_NAMES = [
    "NDSI",
    "B02",
    "B03",
    "B04",
    "DEM",
    "B08",
    "B11",
    "Slope",
    "VV",
    "Incidence",
    "VV-VH",
    "VH",
    "Aspect_sin",
    "Aspect_cos",
    "Month_sin",
    "Month_cos",
]

def _compute_month_sincos(group_name: str):
    """Return (month_sin, month_cos) from a YYYYMM group name."""
    import re as _re
    m = _re.match(r"(\d{4})(\d{2})", str(group_name).strip())
    if not m:
        return 0.0, 0.0
    month_num = int(m.group(2))
    rad = month_num * 2.0 * np.pi / 12.0
    return float(np.sin(rad)), float(np.cos(rad))

def _compute_aspect_sincos(aspect_arr: np.ndarray):
    """Convert aspect degree array to sin/cos encoding."""
    rad = np.deg2rad(np.asarray(aspect_arr, dtype=np.float32))
    return np.sin(rad).astype(np.float32), np.cos(rad).astype(np.float32)

DEFAULT_CLASS_MAP_4 = {
    "pure_snow": 1,
    "dirty_snow": 1,
    "shadow_snow": 1,
    "snow_shadow": 1,
    "shaded_snow": 1,
    "debris_ice": 0,
    "rock": 0,
    "rock_soil": 0,
    "rock\\soil": 0,
    "vegetation": 0,
    "veg": 0,
    "forest": 0,
    "grass": 0,
}

DEFAULT_BINARY_SNOW_CLASS_IDS_FALLBACK = (1,)
BINARY_SNOW_LABEL = 1
BINARY_NON_SNOW_LABEL = 0

DEFAULT_SAR_INCIDENCE_DEG = 39.0
DEFAULT_SAR_ROW_CHUNK = 512
DEFAULT_SAR_RESOLUTION_M = 10.0
MODULE1_SHADOW_MAX_GAIN_CAP = 1.8
MODULE1_SHADOW_CLIP_PERCENTILE = 98.5


def _str2bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse bool value: {value}")


@dataclass
class MonthFolder:
    group_name: str
    folder_path: str
    month_date: Optional[dt.date]
    s1_products: List[str]
    s2_products: List[str]


@dataclass
class OpticalMonthResult:
    group_name: str
    month_date: Optional[dt.date]
    cache_dir: str
    optical_master_b02_tif: str
    optical_stack_tif: str
    false_color_tif: str
    true_color_tif: str
    cloud_prob_tif: str
    cloud_mask_tif: str
    shadow_mask_tif: str
    source_s2_products: List[str]


@dataclass
class MonthAssets:
    group_name: str
    month_date: Optional[dt.date]
    cache_dir: str
    optical_stack_tif: Optional[str]
    cloud_mask_tif: Optional[str]
    shadow_mask_tif: Optional[str]
    sar_collocated_tifs: List[str]
    sar_collocated_merged_tif: Optional[str]
    train_shp: Optional[str]
    val_shp: Optional[str]
    test_shp: Optional[str]


@dataclass
class ModelBundle:
    kind: str
    feature_names: List[str]
    class_ids: List[int]
    scaler: StandardScaler
    model: RandomForestClassifier
    feature_mask: Optional[np.ndarray] = None


MODEL_KINDS = ("optical", "sar", "full")


def _has_file(path_str: Optional[str]) -> bool:
    return bool(path_str) and os.path.exists(str(path_str))


def _supports_labeled_sample_stage(month_asset: MonthAssets, model_kind: str) -> bool:
    """
    Whether this month is eligible for labeled stages (train/val/test evaluation)
    for a given model kind.
    Policy:
    - optical: requires optical raster
    - sar: requires SAR raster and optical raster (labels come from optical-month ROI workflow)
    - full: requires both optical and SAR
    """
    has_optical = _has_file(month_asset.optical_stack_tif)
    has_sar = _has_file(month_asset.sar_collocated_merged_tif)
    if model_kind == "optical":
        return has_optical
    if model_kind == "sar":
        return has_sar and has_optical
    if model_kind == "full":
        return has_sar and has_optical
    raise ValueError(f"Unknown model_kind: {model_kind}")


def _supports_inference_stage(month_asset: MonthAssets, model_kind: str) -> bool:
    """
    Whether this month is eligible for map inference.
    Policy:
    - optical: any month with optical
    - sar: any month with SAR (including SAR-only months)
    - full: months with both optical and SAR
    """
    has_optical = _has_file(month_asset.optical_stack_tif)
    has_sar = _has_file(month_asset.sar_collocated_merged_tif)
    if model_kind == "optical":
        return has_optical
    if model_kind == "sar":
        return has_sar
    if model_kind == "full":
        return has_sar and has_optical
    raise ValueError(f"Unknown model_kind: {model_kind}")


def _build_month_model_protocol(month_asset: MonthAssets) -> Dict[str, object]:
    has_optical = _has_file(month_asset.optical_stack_tif)
    has_sar = _has_file(month_asset.sar_collocated_merged_tif)
    has_train_roi = _has_file(month_asset.train_shp)
    has_val_roi = _has_file(month_asset.val_shp)
    has_test_roi = _has_file(month_asset.test_shp)

    # Test-area folders (e.g. "rb") are inference-only — never enter training/CV
    is_test_area = month_asset.group_name.strip().lower() in ALLOWED_TEST_AREA_FOLDER_NAMES

    per_model = {}
    for model_kind in MODEL_KINDS:
        can_labeled = _supports_labeled_sample_stage(month_asset, model_kind)
        can_predict = _supports_inference_stage(month_asset, model_kind)
        per_model[model_kind] = {
            "train": False if is_test_area else bool(can_labeled and has_train_roi),
            "val": False if is_test_area else bool(can_labeled and has_val_roi),
            "test_eval": bool(can_labeled and has_test_roi),
            "predict": bool(can_predict),
        }

    return {
        "has_optical": bool(has_optical),
        "has_sar": bool(has_sar),
        "has_train_roi": bool(has_train_roi),
        "has_val_roi": bool(has_val_roi),
        "has_test_roi": bool(has_test_roi),
        "per_model": per_model,
    }


def _safe_name(text: str, max_len: int = 100) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())
    clean = clean.strip("._")
    if not clean:
        clean = "unknown"
    return clean[:max_len]


def _parse_month_from_text(text: str) -> Optional[dt.date]:
    s = str(text).strip()
    if not s:
        return None

    m = re.search(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)", s)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), 1)
        except Exception:
            pass

    m = re.search(r"(?<!\d)(\d{4})[-_]?(\d{2})(?!\d)", s)
    if m:
        try:
            year = int(m.group(1))
            month = int(m.group(2))
            if 1 <= month <= 12:
                return dt.date(year, month, 1)
        except Exception:
            return None
    return None


ALLOWED_TEST_AREA_FOLDER_NAMES = {"rb", "rongbuk"}  # inference-only test area folder names


def _parse_strict_yyyymm_folder_name(text: str) -> Optional[dt.date]:
    s = str(text).strip()
    m = re.fullmatch(r"(\d{4})(\d{2})", s)
    if not m:
        return None
    try:
        year = int(m.group(1))
        month = int(m.group(2))
        if 1 <= month <= 12:
            return dt.date(year, month, 1)
    except Exception:
        return None
    return None


def _month_distance(a: dt.date, b: dt.date) -> int:
    return abs((a.year - b.year) * 12 + (a.month - b.month))


def _is_probably_s1(path_str: str) -> bool:
    name = Path(path_str).name.upper()
    full = str(path_str).upper()
    if "S1A" in name or "S1B" in name:
        return True
    if "SENTINEL-1" in full:
        return True
    if "_IW_" in name or "_EW_" in name:
        return True
    if name.endswith(".N1"):
        return True
    return False


def _is_probably_s2(path_str: str) -> bool:
    name = Path(path_str).name.upper()
    full = str(path_str).upper()
    if "S2A" in name or "S2B" in name:
        return True
    if "SENTINEL-2" in full:
        return True
    if "MSIL1C" in name or "MSIL2A" in name:
        return True
    if "_L1C_" in name or "_L2A_" in name:
        return True
    return False


def _norm_unique_paths(paths: Sequence[str]) -> List[str]:
    out = []
    seen = set()
    for p in paths:
        npth = os.path.normcase(os.path.normpath(str(p)))
        if npth in seen:
            continue
        seen.add(npth)
        out.append(os.path.normpath(str(p)))
    return out


def _product_logical_key(path_str: str) -> str:
    p = Path(path_str)
    name = p.name
    up = name.upper()
    if up.endswith(".SAFE"):
        base = name[:-5]
    else:
        base = p.stem
    return base.upper()


def _product_preference_score(path_str: str) -> int:
    p = Path(path_str)
    if p.is_dir() and p.name.upper().endswith(".SAFE"):
        return 4
    ext = p.suffix.lower()
    if ext == ".zip":
        return 1
    if ext in {".dim", ".n1"}:
        return 3
    if ext in {".tif", ".tiff", ".jp2"}:
        return 2
    if p.is_dir():
        return 2
    return 0


def _dedup_products_prefer_extracted(paths: Sequence[str]) -> List[str]:
    by_key: Dict[str, Tuple[int, str]] = {}
    for raw in paths:
        p = os.path.normpath(str(raw))
        key = _product_logical_key(p)
        score = _product_preference_score(p)
        old = by_key.get(key)
        if old is None or score > old[0]:
            by_key[key] = (score, p)

    chosen = [v[1] for v in by_key.values()]
    chosen = sorted(chosen, key=lambda x: os.path.normcase(x))
    return chosen


def discover_month_folders(monthly_root: str) -> List[MonthFolder]:
    root = Path(monthly_root).resolve()
    if (not root.exists()) or (not root.is_dir()):
        raise FileNotFoundError(f"monthly_root not found or not a directory: {monthly_root}")

    month_items: List[MonthFolder] = []
    for child in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda x: x.name):
        group_name = child.name
        month_date = _parse_strict_yyyymm_folder_name(group_name)
        # Allow known test-area folder names (e.g. "rb" for Rongbuk Glacier)
        _is_test_area = group_name.strip().lower() in ALLOWED_TEST_AREA_FOLDER_NAMES
        if month_date is None and not _is_test_area:
            continue
        if month_date is None:
            LOGGER.info("Test-area folder '%s' discovered, inference-only.", group_name)

        all_s1 = sarprep._discover_products(
            inputs=[str(child)],
            allowed_suffixes=sarprep.SAR_FILE_SUFFIXES,
            include_safe_dir=True,
        )
        all_s2 = sarprep._discover_products(
            inputs=[str(child)],
            allowed_suffixes=sarprep.S2_FILE_SUFFIXES,
            include_safe_dir=True,
        )

        s1_products = _norm_unique_paths([p for p in all_s1 if _is_probably_s1(p)])
        s2_products = _norm_unique_paths([p for p in all_s2 if _is_probably_s2(p)])
        s1_products = _dedup_products_prefer_extracted(s1_products)
        s2_products = _dedup_products_prefer_extracted(s2_products)

        month_items.append(
            MonthFolder(
                group_name=group_name,
                folder_path=str(child),
                month_date=month_date,
                s1_products=s1_products,
                s2_products=s2_products,
            )
        )
    return month_items


def discover_month_folders_from_dual_roots(s1_root: str, s2_root: str) -> List[MonthFolder]:
    s1r = Path(s1_root).resolve()
    s2r = Path(s2_root).resolve()
    if (not s1r.exists()) or (not s1r.is_dir()):
        raise FileNotFoundError(f"s1_root not found or not a directory: {s1_root}")
    if (not s2r.exists()) or (not s2r.is_dir()):
        raise FileNotFoundError(f"s2_root not found or not a directory: {s2_root}")

    s1_children = {p.name: p for p in s1r.iterdir() if p.is_dir()}
    s2_children = {p.name: p for p in s2r.iterdir() if p.is_dir()}
    all_names = sorted(set(s1_children.keys()) | set(s2_children.keys()), key=lambda x: x)

    out: List[MonthFolder] = []
    for name in all_names:
        s1_dir = s1_children.get(name)
        s2_dir = s2_children.get(name)

        s1_products = []
        s2_products = []
        if s1_dir is not None:
            all_s1 = sarprep._discover_products(
                inputs=[str(s1_dir)],
                allowed_suffixes=sarprep.SAR_FILE_SUFFIXES,
                include_safe_dir=True,
            )
            s1_products = _norm_unique_paths([p for p in all_s1 if _is_probably_s1(p)])
            s1_products = _dedup_products_prefer_extracted(s1_products)

        if s2_dir is not None:
            all_s2 = sarprep._discover_products(
                inputs=[str(s2_dir)],
                allowed_suffixes=sarprep.S2_FILE_SUFFIXES,
                include_safe_dir=True,
            )
            s2_products = _norm_unique_paths([p for p in all_s2 if _is_probably_s2(p)])
            s2_products = _dedup_products_prefer_extracted(s2_products)

        month_date = _parse_strict_yyyymm_folder_name(name)
        _is_test_area = name.strip().lower() in ALLOWED_TEST_AREA_FOLDER_NAMES
        if month_date is None and not _is_test_area:
            continue
        if month_date is None:
            LOGGER.info("Test-area folder '%s' discovered, inference-only.", name)

        out.append(
            MonthFolder(
                group_name=name,
                folder_path=f"S1:{str(s1_dir) if s1_dir else ''};S2:{str(s2_dir) if s2_dir else ''}",
                month_date=month_date,
                s1_products=s1_products,
                s2_products=s2_products,
            )
        )
    return out


def _resolve_search_root(product_path: str) -> Path:
    p = Path(product_path)
    if p.is_dir() and p.name.upper().endswith(".SAFE"):
        return p
    if p.is_dir():
        safe_dirs = sorted([x for x in p.rglob("*.SAFE") if x.is_dir()], key=lambda x: x.name)
        if safe_dirs:
            return safe_dirs[0]
        return p
    return p.parent


def _prepare_s2_product_path(product_path: str, extract_root: Path, overwrite: bool) -> str:
    p = Path(product_path)
    if p.suffix.lower() != ".zip":
        return str(p)

    out_dir = extract_root / _s2_extract_cache_name(p)
    marker = out_dir / ".extract_complete"
    if out_dir.exists() and (not overwrite):
        if marker.exists() or _s2_extracted_product_looks_complete(out_dir):
            try:
                marker.touch(exist_ok=True)
            except Exception:
                pass
            return str(out_dir)
        LOGGER.warning("S2 extract cache incomplete, re-extract: %s", out_dir)
        shutil.rmtree(out_dir, ignore_errors=True)
    elif out_dir.exists() and overwrite:
        shutil.rmtree(out_dir, ignore_errors=True)

    tmp_dir = out_dir.with_name(out_dir.name + ".__extracting__")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Extract S2 zip: %s -> %s", p, out_dir)
    try:
        with zipfile.ZipFile(p, "r") as zf:
            zf.extractall(path=tmp_dir)
        marker_tmp = tmp_dir / ".extract_complete"
        marker_tmp.write_text(dt.datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
        tmp_dir.rename(out_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return str(out_dir)


def _s2_extract_cache_name(product_path: Path) -> str:
    key = str(product_path.resolve() if product_path.exists() else product_path)
    digest = hashlib.sha1(key.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"s2_{digest}"


def _choose_best_band_file(search_root: Path, band_code: str) -> Optional[str]:
    code = str(band_code).upper()
    files = []
    for p in search_root.rglob("*"):
        if (not p.is_file()) or (p.suffix.lower() not in RASTER_EXTS):
            continue
        nm = p.name.upper()
        if code not in nm:
            continue
        score = 0
        if code in {"B02", "B03", "B04", "B08"} and "10M" in nm:
            score += 30
        if code == "B11" and "20M" in nm:
            score += 30
        if "_RESAMPLED" in nm or "_MOSAIC" in nm:
            score += 5
        if p.suffix.lower() == ".jp2":
            score += 2
        files.append((score, str(p)))
    if not files:
        return None
    files.sort(key=lambda t: t[0], reverse=True)
    return files[0][1]


def _s2_extracted_product_looks_complete(out_dir: Path) -> bool:
    if (not out_dir.exists()) or (not out_dir.is_dir()):
        return False
    try:
        root = _resolve_search_root(str(out_dir))
        if (not root.exists()) or (not root.is_dir()):
            return False
        return all(_choose_best_band_file(root, b) is not None for b in BAND_CODES)
    except Exception:
        return False


def _choose_best_cloud_file(search_root: Path) -> Optional[str]:
    files = []
    for p in search_root.rglob("*"):
        if (not p.is_file()) or (p.suffix.lower() not in RASTER_EXTS):
            continue
        nm = p.name.upper()
        if ("CLDPRB" not in nm) and ("CLOUD" not in nm):
            continue
        score = 0
        if "MSK_CLDPRB_20M" in nm:
            score += 30
        if "20M" in nm:
            score += 10
        files.append((score, str(p)))
    if not files:
        return None
    files.sort(key=lambda t: t[0], reverse=True)
    return files[0][1]


def _merge_single_band(paths: Sequence[str]) -> Tuple[np.ndarray, object, object]:
    if not paths:
        raise RuntimeError("Empty input paths for merge.")
    datasets = []
    try:
        for p in paths:
            datasets.append(rasterio.open(p))
        merged, transform = rio_merge(datasets)
        crs = datasets[0].crs
        return merged[0].astype(np.float32), transform, crs
    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass


def _reproject_array_to_ref(
    src_arr: np.ndarray,
    src_transform,
    src_crs,
    ref_shape: Tuple[int, int],
    ref_transform,
    ref_crs,
    resampling: Resampling,
) -> np.ndarray:
    dst = np.full(ref_shape, np.nan, dtype=np.float32)
    reproject(
        source=src_arr.astype(np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=ref_transform,
        dst_crs=ref_crs,
        resampling=resampling,
        num_threads=2,
    )
    return dst


def _write_multiband_float_tif(
    out_path: str,
    arrays: Sequence[np.ndarray],
    transform,
    crs,
    nodata: float = -9999.0,
) -> None:
    if not arrays:
        raise ValueError("No arrays to write.")
    arr_list = [np.asarray(a, dtype=np.float32) for a in arrays]
    h, w = arr_list[0].shape
    for arr in arr_list:
        if arr.shape != (h, w):
            raise ValueError("All arrays must share the same shape.")
    stack = np.stack(arr_list, axis=0)
    stack[~np.isfinite(stack)] = float(nodata)

    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": stack.shape[0],
        "dtype": rasterio.float32,
        "transform": transform,
        "crs": crs,
        "nodata": float(nodata),
        "compress": "lzw",
        "BIGTIFF": "IF_SAFER",
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(stack)


def _write_single_band_u8_tif(
    out_path: str,
    arr: np.ndarray,
    transform,
    crs,
    nodata: int = 0,
) -> None:
    img = np.asarray(arr, dtype=np.uint8)
    profile = {
        "driver": "GTiff",
        "height": img.shape[0],
        "width": img.shape[1],
        "count": 1,
        "dtype": rasterio.uint8,
        "transform": transform,
        "crs": crs,
        "nodata": int(nodata),
        "compress": "lzw",
        "BIGTIFF": "IF_SAFER",
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(img[np.newaxis, :, :])


def _is_readable_raster(path: str, min_count: int = 1, expected_count: Optional[int] = None) -> bool:
    try:
        if (not path) or (not os.path.exists(path)):
            return False
        if os.path.getsize(path) <= 0:
            return False
        with rasterio.open(path) as ds:
            if ds.count < int(min_count):
                return False
            if expected_count is not None and ds.count != int(expected_count):
                return False
            if ds.width <= 0 or ds.height <= 0:
                return False
            _ = ds.read(1, window=Window(0, 0, min(1, ds.width), min(1, ds.height)))
        return True
    except Exception:
        return False


def _bounds_intersect(bounds_a: tuple, bounds_b: tuple) -> bool:
    """Check if two bounding boxes (minx, miny, maxx, maxy) intersect."""
    return not (
        bounds_a[2] <= bounds_b[0]  # A right <= B left
        or bounds_b[2] <= bounds_a[0]  # B right <= A left
        or bounds_a[3] <= bounds_b[1]  # A top <= B bottom
        or bounds_b[3] <= bounds_a[1]  # B top <= A bottom
    )


def _resolve_dem_file(
    month_item,  # MonthFolder
    main_dem: str,
    extra_dem: Optional[str],
    extra_clip_shp: Optional[str],
) -> str:
    """Return extra_dem if the month intersects extra_clip_shp, else main_dem."""
    if not extra_dem or not extra_clip_shp:
        return main_dem
    if not os.path.exists(extra_dem) or not os.path.exists(extra_clip_shp):
        return main_dem
    try:
        extra_gdf = gpd.read_file(extra_clip_shp)
        # Try S2 products first to get bounds
        for s2_path in getattr(month_item, "s2_products", []) or []:
            try:
                s2_src = None
                s2_fs = str(s2_path)
                if s2_fs.lower().endswith(".zip"):
                    s2_src = rasterio.open(s2_fs)
                elif os.path.isdir(s2_fs):
                    for root, _, files in os.walk(s2_fs):
                        for fn in files:
                            if fn.lower().endswith(".jp2"):
                                s2_src = rasterio.open(os.path.join(root, fn))
                                break
                        if s2_src is not None:
                            break
                if s2_src is not None:
                    t_bounds = s2_src.bounds
                    t_crs = s2_src.crs
                    s2_src.close()
                    g_in_crs = extra_gdf.to_crs(t_crs) if extra_gdf.crs != t_crs else extra_gdf
                    if _bounds_intersect(t_bounds, g_in_crs.total_bounds):
                        return str(extra_dem)
                    break  # one S2 product is enough to decide
            except Exception:
                continue
    except Exception:
        pass
    return main_dem


def _resolve_dem_for_asset(
    asset,  # MonthAssets (has optical_stack_tif)
    main_dem: str,
    extra_dem: Optional[str],
    extra_clip_shp: Optional[str],
) -> str:
    """Return extra_dem if the asset's optical_stack intersects extra_clip_shp, else main_dem."""
    if not extra_dem or not extra_clip_shp:
        return main_dem
    if not os.path.exists(extra_dem) or not os.path.exists(extra_clip_shp):
        return main_dem
    stack_tif = getattr(asset, "optical_stack_tif", None)
    if not stack_tif or not os.path.exists(str(stack_tif)):
        return main_dem
    try:
        extra_gdf = gpd.read_file(extra_clip_shp)
        with rasterio.open(str(stack_tif)) as src:
            g_in_crs = extra_gdf.to_crs(src.crs) if extra_gdf.crs != src.crs else extra_gdf
            if _bounds_intersect(src.bounds, g_in_crs.total_bounds):
                return str(extra_dem)
    except Exception:
        pass
    return main_dem


def _load_dem_to_ref(
    dem_file: str,
    ref_shape: Tuple[int, int],
    ref_transform,
    ref_crs,
) -> np.ndarray:
    with rasterio.open(dem_file) as dem_src:
        arr = np.full(ref_shape, np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(dem_src, 1),
            destination=arr,
            src_transform=dem_src.transform,
            src_crs=dem_src.crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            resampling=Resampling.bilinear,
            num_threads=2,
        )
    return arr


def _xml_mean_sun_angle_from_text(xml_text: str, source_name: str) -> Optional[Dict[str, object]]:
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return None

    def _local(tag: str) -> str:
        return str(tag).split("}", 1)[-1] if "}" in str(tag) else str(tag)

    def _to_float(text: object) -> Optional[float]:
        try:
            value = float(str(text).strip())
        except Exception:
            return None
        return value if np.isfinite(value) else None

    for elem in root.iter():
        if _local(elem.tag) != "Mean_Sun_Angle":
            continue
        zenith = None
        azimuth = None
        for child in list(elem):
            local = _local(child.tag)
            if local == "ZENITH_ANGLE":
                zenith = _to_float(child.text)
            elif local == "AZIMUTH_ANGLE":
                azimuth = _to_float(child.text)
        if zenith is not None and azimuth is not None:
            return {
                "zenith": float(zenith),
                "azimuth": float(azimuth),
                "source_xml": str(source_name),
            }
    return None


def _resolve_sun_angles_from_s2_products(s2_products: Sequence[str]) -> Tuple[float, float, str, List[str]]:
    parsed: List[Tuple[float, float]] = []
    used_xmls: List[str] = []

    for raw in s2_products or []:
        try:
            p = Path(str(raw))
        except Exception:
            continue

        if p.is_dir():
            candidates = []
            for name in ["MTD_MSIL2A.xml", "MTD_MSIL1C.xml"]:
                direct = p / name
                if direct.exists():
                    candidates.append(direct)
            if not candidates:
                candidates.extend(sorted(p.rglob("MTD_MSIL2A.xml")))
                candidates.extend(sorted(p.rglob("MTD_MSIL1C.xml")))
            for xml_path in candidates:
                info = snow_mapping._extract_mean_sun_angles_from_xml(str(xml_path))
                if not info:
                    continue
                parsed.append((float(info["zenith"]), float(info["azimuth"])))
                used_xmls.append(str(info["source_xml"]))
            continue

        if p.is_file() and p.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(str(p), "r") as zf:
                    names = [
                        n
                        for n in zf.namelist()
                        if n.upper().endswith(("MTD_MSIL2A.XML", "MTD_MSIL1C.XML"))
                    ]
                    for name in sorted(names):
                        try:
                            text = zf.read(name).decode("utf-8", errors="ignore")
                        except Exception:
                            continue
                        info = _xml_mean_sun_angle_from_text(text, f"{p}!{name}")
                        if not info:
                            continue
                        parsed.append((float(info["zenith"]), float(info["azimuth"])))
                        used_xmls.append(str(info["source_xml"]))
            except Exception as exc:
                LOGGER.warning("Cannot read S2 zip metadata for sun angles: %s | %s", p, exc)

    if parsed:
        zenith = float(np.mean([x[0] for x in parsed]))
        azimuth = float(np.mean([x[1] for x in parsed]))
        return zenith, azimuth, f"metadata_mean_{len(parsed)}", used_xmls

    return float(snow_mapping.ZENITH), float(snow_mapping.AZIMUTH), "default_constant", used_xmls


def _estimate_c_param_from_samples(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y) & (x > 1e-6) & (y > 0.0)
    if int(np.count_nonzero(valid)) < 200:
        return None
    x = x[valid]
    y = y[valid]
    try:
        m, b = np.linalg.lstsq(np.column_stack((x, np.ones_like(x))), y, rcond=None)[0]
    except Exception:
        return None
    if (not np.isfinite(m)) or (not np.isfinite(b)) or abs(float(m)) < 1e-8:
        return None
    c_param = float(b) / float(m)
    return c_param if np.isfinite(c_param) else None


def _estimate_c_params_for_stack(
    stack_tif: str,
    cos_i: np.ndarray,
    max_samples: int,
    sample_stride: int,
    row_chunk: int,
) -> Dict[str, Optional[float]]:
    max_samples = max(200, int(max_samples))
    sample_stride = max(1, int(sample_stride))
    row_chunk = max(1, int(row_chunk))
    x_parts: List[np.ndarray] = []
    y_parts: Dict[str, List[np.ndarray]] = {band: [] for band in BAND_CODES}
    total = 0

    with rasterio.open(stack_tif) as src:
        height = int(src.height)
        width = int(src.width)
        for row0 in range(0, height, row_chunk):
            if total >= max_samples:
                break
            h = min(row_chunk, height - row0)
            win = Window(0, row0, width, h)
            block = src.read(indexes=list(range(1, len(BAND_CODES) + 1)), window=win).astype(np.float32)
            cos_blk = cos_i[row0 : row0 + h, :].astype(np.float32, copy=False)
            cos_sample = cos_blk[::sample_stride, ::sample_stride].reshape(-1)
            band_samples = [
                block[i, ::sample_stride, ::sample_stride].reshape(-1)
                for i in range(len(BAND_CODES))
            ]
            valid = np.isfinite(cos_sample) & (cos_sample > 1e-6)
            for arr in band_samples:
                valid &= np.isfinite(arr) & (arr > 0.0)
            if not np.any(valid):
                continue

            remaining = max_samples - total
            idx = np.flatnonzero(valid)
            if idx.size > remaining:
                idx = idx[:remaining]
            x_parts.append(cos_sample[idx].astype(np.float32))
            for band, arr in zip(BAND_CODES, band_samples):
                y_parts[band].append(arr[idx].astype(np.float32))
            total += int(idx.size)

    if not x_parts:
        return {band: None for band in BAND_CODES}

    x = np.concatenate(x_parts)
    out: Dict[str, Optional[float]] = {}
    for band in BAND_CODES:
        y = np.concatenate(y_parts[band]) if y_parts[band] else np.array([], dtype=np.float32)
        out[band] = _estimate_c_param_from_samples(x, y)
    return out


def _write_c_corrected_stack(
    src_stack_tif: str,
    out_stack_tif: str,
    cos_i: np.ndarray,
    cos_s: float,
    c_params: Dict[str, Optional[float]],
    row_chunk: int,
) -> None:
    row_chunk = max(1, int(row_chunk))
    with rasterio.open(src_stack_tif) as src:
        profile = src.profile.copy()
        profile.update(count=len(BAND_CODES), dtype=rasterio.float32, compress="lzw", BIGTIFF="IF_SAFER")
        Path(out_stack_tif).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_stack_tif, "w", **profile) as dst:
            height = int(src.height)
            width = int(src.width)
            for row0 in range(0, height, row_chunk):
                h = min(row_chunk, height - row0)
                win = Window(0, row0, width, h)
                block = src.read(indexes=list(range(1, len(BAND_CODES) + 1)), window=win).astype(np.float32)
                cos_blk = cos_i[row0 : row0 + h, :].astype(np.float32, copy=False)
                out_block = np.empty_like(block, dtype=np.float32)
                for i, band in enumerate(BAND_CODES):
                    out_block[i] = snow_mapping.apply_c_correction_band(
                        block[i],
                        cos_blk,
                        float(cos_s),
                        c_params.get(band),
                    ).astype(np.float32)
                dst.write(out_block, window=win)


def _collect_s2_product_bands(
    s2_products: Sequence[str],
    extract_root: Path,
    overwrite_extract: bool,
) -> List[Dict[str, str]]:
    out = []
    for product in s2_products:
        prepared = _prepare_s2_product_path(product, extract_root=extract_root, overwrite=overwrite_extract)
        root = _resolve_search_root(prepared)

        rec = {"product": str(product)}
        ok = True
        for b in BAND_CODES:
            fp = _choose_best_band_file(root, b)
            if fp is None:
                ok = False
                break
            rec[b] = fp
        if not ok:
            LOGGER.warning("Skip S2 product (missing required bands): %s", product)
            continue

        rec["CLD"] = _choose_best_cloud_file(root) or ""
        out.append(rec)
    return out


def process_optical_month(
    month_item: MonthFolder,
    out_root: str,
    dem_file: str,
    cloud_prob_threshold: float,
    enable_shadow_correction: bool,
    shadow_mode: str,
    overwrite: bool,
    keep_temp_extract: bool,
    s2_temp_root: Optional[str] = None,
) -> Optional[OpticalMonthResult]:
    cache_dir = Path(out_root) / month_item.group_name / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not month_item.s2_products:
        LOGGER.info("[%s] No S2 products, skip optical.", month_item.group_name)
        return None

    optical_master_b02_tif = str(cache_dir / "optical_master_B02.tif")
    optical_stack_tif = str(cache_dir / "optical_stack_B02_B03_B04_B08_B11.tif")
    false_color_tif = str(cache_dir / "B8B4B3_false_color.tif")
    true_color_tif = str(cache_dir / "B4B3B2_true_color.tif")
    cloud_prob_tif = str(cache_dir / "cloud_probability.tif")
    cloud_mask_tif = str(cache_dir / "cloud_mask.tif")
    shadow_mask_tif = str(cache_dir / "optical_shadow_mask.tif")

    if (not overwrite):
        ready = (
            _is_readable_raster(optical_master_b02_tif, min_count=1)
            and _is_readable_raster(optical_stack_tif, min_count=5)
            and _is_readable_raster(false_color_tif, min_count=3)
            and _is_readable_raster(true_color_tif, min_count=3)
            and _is_readable_raster(cloud_prob_tif, min_count=1)
            and _is_readable_raster(cloud_mask_tif, min_count=1)
            and _is_readable_raster(shadow_mask_tif, min_count=1)
        )
        if ready:
            LOGGER.info("[%s] Optical cache hit, skip recompute.", month_item.group_name)
            return OpticalMonthResult(
                group_name=month_item.group_name,
                month_date=month_item.month_date,
                cache_dir=str(cache_dir),
                optical_master_b02_tif=optical_master_b02_tif,
                optical_stack_tif=optical_stack_tif,
                false_color_tif=false_color_tif,
                true_color_tif=true_color_tif,
                cloud_prob_tif=cloud_prob_tif,
                cloud_mask_tif=cloud_mask_tif,
                shadow_mask_tif=shadow_mask_tif,
                source_s2_products=month_item.s2_products,
            )

    if s2_temp_root:
        extract_root = Path(s2_temp_root).resolve() / month_item.group_name / "s2_extract"
    else:
        extract_root = cache_dir / "_tmp_s2_extract"
    extract_root.mkdir(parents=True, exist_ok=True)

    product_recs = _collect_s2_product_bands(
        month_item.s2_products,
        extract_root=extract_root,
        overwrite_extract=overwrite,
    )
    if not product_recs:
        LOGGER.warning("[%s] No valid S2 products after inspection.", month_item.group_name)
        return None

    merged_band = {}
    b02_paths = [rec["B02"] for rec in product_recs]
    b02_arr, ref_transform, ref_crs = _merge_single_band(b02_paths)
    ref_shape = b02_arr.shape
    merged_band["B02"] = b02_arr

    for b in ["B03", "B04", "B08", "B11"]:
        arr_m, tr_m, crs_m = _merge_single_band([rec[b] for rec in product_recs])
        if (
            arr_m.shape == ref_shape
            and str(crs_m) == str(ref_crs)
            and tuple(tr_m) == tuple(ref_transform)
        ):
            merged_band[b] = arr_m
        else:
            resampling = Resampling.bilinear
            merged_band[b] = _reproject_array_to_ref(
                arr_m,
                src_transform=tr_m,
                src_crs=crs_m,
                ref_shape=ref_shape,
                ref_transform=ref_transform,
                ref_crs=ref_crs,
                resampling=resampling,
            )

    cloud_paths = [rec["CLD"] for rec in product_recs if rec.get("CLD")]
    if cloud_paths:
        cld_arr, cld_tr, cld_crs = _merge_single_band(cloud_paths)
        cld_prob = _reproject_array_to_ref(
            cld_arr,
            src_transform=cld_tr,
            src_crs=cld_crs,
            ref_shape=ref_shape,
            ref_transform=ref_transform,
            ref_crs=ref_crs,
            resampling=Resampling.bilinear,
        )
    else:
        cld_prob = np.zeros(ref_shape, dtype=np.float32)
        LOGGER.warning("[%s] No cloud probability band found, cloud_prob set to zeros.", month_item.group_name)

    cloud_mask = (np.asarray(cld_prob, dtype=np.float32) > float(cloud_prob_threshold)).astype(np.uint8)

    try:
        sun_zenith_deg, sun_azimuth_deg, sun_source, _ = snow_mapping.resolve_sun_angles(
            cld_paths=cloud_paths,
            sun_angle_mode="auto",
            sun_zenith=None,
            sun_azimuth=None,
        )
        LOGGER.info(
            "[%s] Sun angles resolved: source=%s, zenith=%.4f, azimuth=%.4f",
            month_item.group_name,
            sun_source,
            float(sun_zenith_deg),
            float(sun_azimuth_deg),
        )
    except Exception:
        sun_zenith_deg = float(snow_mapping.ZENITH)
        sun_azimuth_deg = float(snow_mapping.AZIMUTH)
        LOGGER.warning(
            "[%s] Sun angle auto-resolve failed, fallback to defaults: zenith=%.4f, azimuth=%.4f",
            month_item.group_name,
            sun_zenith_deg,
            sun_azimuth_deg,
        )

    dem_ref = _load_dem_to_ref(
        dem_file=dem_file,
        ref_shape=ref_shape,
        ref_transform=ref_transform,
        ref_crs=ref_crs,
    )
    dem_features = snow_mapping.compute_dem_features(
        dem_ref.astype(np.float32),
        zenith_deg=float(sun_zenith_deg),
        azimuth_deg=float(sun_azimuth_deg),
    )
    incidence = dem_features[3]

    corrected = dict(merged_band)
    if enable_shadow_correction:
        mode = str(shadow_mode or "legacy").strip().lower()
        if mode == "conservative":
            base_shadow_mask, _shadow_detect_info = snow_mapping.detect_shadow_mask_from_incidence(
                corrected["B08"],
                incidence,
                min_shadow_pixels=snow_mapping.SHADOW_MIN_PIXELS,
                illumination_percentile=snow_mapping.SHADOW_ILLUMINATION_PERCENTILE,
                dark_percentile=snow_mapping.SHADOW_DARK_PERCENTILE,
            )
            # Keep cloud pixels out of shadow brightening to avoid cloud-edge overbright artifacts.
            shadow_mask_for_correction = np.asarray(base_shadow_mask, dtype=np.bool_) & (cloud_mask == 0)
            corrected, shadow_mask, shadow_info = snow_mapping.apply_shadow_correction_optical(
                corrected,
                incidence,
                band_order=BAND_CODES,
                shadow_mask=shadow_mask_for_correction,
                min_shadow_pixels=snow_mapping.SHADOW_MIN_PIXELS,
                max_gain=min(float(snow_mapping.SHADOW_MAX_GAIN), float(MODULE1_SHADOW_MAX_GAIN_CAP)),
                dark_percentile=snow_mapping.SHADOW_DARK_PERCENTILE,
                illumination_percentile=snow_mapping.SHADOW_ILLUMINATION_PERCENTILE,
                clip_percentile=float(MODULE1_SHADOW_CLIP_PERCENTILE),
            )
            LOGGER.info(
                "[%s] Shadow correction(conservative): applied=%s, shadow_ratio=%.4f, max_gain_cap=%.2f, clip_p=%.1f",
                month_item.group_name,
                bool(shadow_info.get("applied", False)),
                float(shadow_info.get("shadow_pixel_ratio", 0.0)),
                float(min(float(snow_mapping.SHADOW_MAX_GAIN), float(MODULE1_SHADOW_MAX_GAIN_CAP))),
                float(MODULE1_SHADOW_CLIP_PERCENTILE),
            )
        else:
            # Legacy mode: same call pattern as original snow_mapping main workflow.
            corrected, shadow_mask, shadow_info = snow_mapping.apply_shadow_correction_optical(
                corrected,
                incidence,
                band_order=BAND_CODES,
                shadow_mask=None,
                min_shadow_pixels=snow_mapping.SHADOW_MIN_PIXELS,
                max_gain=snow_mapping.SHADOW_MAX_GAIN,
                dark_percentile=snow_mapping.SHADOW_DARK_PERCENTILE,
                illumination_percentile=snow_mapping.SHADOW_ILLUMINATION_PERCENTILE,
            )
            LOGGER.info(
                "[%s] Shadow correction(legacy): applied=%s, shadow_ratio=%.4f",
                month_item.group_name,
                bool(shadow_info.get("applied", False)),
                float(shadow_info.get("shadow_pixel_ratio", 0.0)),
            )
    else:
        shadow_mask = np.zeros(ref_shape, dtype=np.uint8)
        LOGGER.info("[%s] Shadow correction disabled.", month_item.group_name)

    _write_multiband_float_tif(
        optical_master_b02_tif,
        arrays=[corrected["B02"]],
        transform=ref_transform,
        crs=ref_crs,
    )
    _write_multiband_float_tif(
        optical_stack_tif,
        arrays=[corrected["B02"], corrected["B03"], corrected["B04"], corrected["B08"], corrected["B11"]],
        transform=ref_transform,
        crs=ref_crs,
    )
    _write_multiband_float_tif(
        false_color_tif,
        arrays=[corrected["B08"], corrected["B04"], corrected["B03"]],
        transform=ref_transform,
        crs=ref_crs,
    )
    _write_multiband_float_tif(
        true_color_tif,
        arrays=[corrected["B04"], corrected["B03"], corrected["B02"]],
        transform=ref_transform,
        crs=ref_crs,
    )
    _write_multiband_float_tif(
        cloud_prob_tif,
        arrays=[cld_prob.astype(np.float32)],
        transform=ref_transform,
        crs=ref_crs,
    )
    _write_single_band_u8_tif(
        cloud_mask_tif,
        arr=cloud_mask.astype(np.uint8),
        transform=ref_transform,
        crs=ref_crs,
        nodata=0,
    )
    _write_single_band_u8_tif(
        shadow_mask_tif,
        arr=np.asarray(shadow_mask).astype(np.uint8),
        transform=ref_transform,
        crs=ref_crs,
        nodata=0,
    )

    if (not keep_temp_extract) and extract_root.exists():
        try:
            import shutil

            shutil.rmtree(extract_root, ignore_errors=True)
        except Exception:
            pass

    return OpticalMonthResult(
        group_name=month_item.group_name,
        month_date=month_item.month_date,
        cache_dir=str(cache_dir),
        optical_master_b02_tif=optical_master_b02_tif,
        optical_stack_tif=optical_stack_tif,
        false_color_tif=false_color_tif,
        true_color_tif=true_color_tif,
        cloud_prob_tif=cloud_prob_tif,
        cloud_mask_tif=cloud_mask_tif,
        shadow_mask_tif=shadow_mask_tif,
        source_s2_products=month_item.s2_products,
    )


def run_module1_c_correction(args: argparse.Namespace) -> int:
    src_manifest_path = Path(args.module1_manifest).resolve()
    with open(src_manifest_path, "r", encoding="utf-8") as f:
        src_manifest = json.load(f)

    if args.out_root:
        out_root = Path(args.out_root).resolve()
    else:
        parent = src_manifest_path.parent
        out_root = parent.with_name(parent.name + "_ccorrection")
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(json.dumps(src_manifest, ensure_ascii=False))
    manifest["source_module1_manifest"] = str(src_manifest_path)
    manifest["out_root"] = str(out_root)
    manifest["c_correction"] = {
        "enabled": True,
        "method": "C-correction",
        "formula": "L_corr = L * (cos_s + C) / (cos_i + C)",
        "bands": list(BAND_CODES),
        "dem_file": str(Path(args.dem_file).resolve()),
        "suffix": str(args.suffix),
        "row_chunk": int(args.row_chunk),
        "max_samples": int(args.max_samples),
        "sample_stride": int(args.sample_stride),
    }

    months = list(manifest.get("months", []))
    done_count = 0
    skip_count = 0
    fail_count = 0

    for month_rec in months:
        group_name = str(month_rec.get("group_name") or "")
        mod_out = dict(month_rec.get("module1_output") or {})
        src_stack = mod_out.get("optical_stack_tif")
        if not _is_readable_raster(str(src_stack or ""), min_count=len(BAND_CODES)):
            LOGGER.info("[%s] C-correction skip: missing optical stack.", group_name)
            mod_out["c_correction"] = {
                "enabled": True,
                "status": "skipped",
                "reason": "missing_optical_stack",
            }
            month_rec["module1_output"] = mod_out
            skip_count += 1
            continue

        src_stack_path = Path(str(src_stack)).resolve()
        out_stack_path = src_stack_path.with_name(src_stack_path.stem + str(args.suffix) + src_stack_path.suffix)
        params_path = out_stack_path.with_name(out_stack_path.stem + "_params.json")

        if (not bool(args.overwrite)) and _is_readable_raster(str(out_stack_path), min_count=len(BAND_CODES)):
            LOGGER.info("[%s] C-correction cache hit: %s", group_name, out_stack_path)
            mod_out["optical_stack_tif_uncorrected"] = str(src_stack_path)
            mod_out["optical_stack_tif"] = str(out_stack_path)
            mod_out["c_correction"] = {
                "enabled": True,
                "status": "cache_hit",
                "source_optical_stack_tif": str(src_stack_path),
                "corrected_optical_stack_tif": str(out_stack_path),
                "params_json": str(params_path) if params_path.exists() else None,
            }
            month_rec["module1_output"] = mod_out
            done_count += 1
            continue

        try:
            with rasterio.open(str(src_stack_path)) as src:
                ref_shape = (int(src.height), int(src.width))
                ref_transform = src.transform
                ref_crs = src.crs
                if int(src.count) < len(BAND_CODES):
                    raise ValueError(f"Expected at least {len(BAND_CODES)} bands, got {src.count}.")

            s2_products = list(dict(month_rec.get("input") or {}).get("s2_products") or [])
            sun_zenith_deg, sun_azimuth_deg, sun_source, sun_xmls = _resolve_sun_angles_from_s2_products(s2_products)
            LOGGER.info(
                "[%s] C-correction sun angles: source=%s, zenith=%.4f, azimuth=%.4f",
                group_name,
                sun_source,
                float(sun_zenith_deg),
                float(sun_azimuth_deg),
            )

            dem_ref = _load_dem_to_ref(
                dem_file=str(args.dem_file),
                ref_shape=ref_shape,
                ref_transform=ref_transform,
                ref_crs=ref_crs,
            )
            dem_features = snow_mapping.compute_dem_features(
                dem_ref.astype(np.float32),
                zenith_deg=float(sun_zenith_deg),
                azimuth_deg=float(sun_azimuth_deg),
            )
            incidence = dem_features[3]
            cos_i = np.cos(np.radians(incidence.astype(np.float32)))
            cos_i = np.where(np.isfinite(cos_i), np.clip(cos_i, 1e-3, 1.0), np.nan).astype(np.float32)
            cos_s = float(np.cos(np.radians(float(sun_zenith_deg))))
            del dem_ref, incidence

            c_params = _estimate_c_params_for_stack(
                stack_tif=str(src_stack_path),
                cos_i=cos_i,
                max_samples=int(args.max_samples),
                sample_stride=int(args.sample_stride),
                row_chunk=int(args.row_chunk),
            )
            LOGGER.info("[%s] C-correction params: %s", group_name, c_params)

            _write_c_corrected_stack(
                src_stack_tif=str(src_stack_path),
                out_stack_tif=str(out_stack_path),
                cos_i=cos_i,
                cos_s=cos_s,
                c_params=c_params,
                row_chunk=int(args.row_chunk),
            )
            del cos_i

            meta = {
                "enabled": True,
                "status": "done",
                "method": "C-correction",
                "source_optical_stack_tif": str(src_stack_path),
                "corrected_optical_stack_tif": str(out_stack_path),
                "bands": list(BAND_CODES),
                "c_params": {k: (None if v is None else float(v)) for k, v in c_params.items()},
                "sun_zenith_deg": float(sun_zenith_deg),
                "sun_azimuth_deg": float(sun_azimuth_deg),
                "sun_angle_source": sun_source,
                "sun_angle_xmls": sun_xmls,
                "params_json": str(params_path),
            }
            with open(params_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            mod_out["optical_stack_tif_uncorrected"] = str(src_stack_path)
            mod_out["optical_stack_tif"] = str(out_stack_path)
            mod_out["c_correction"] = meta
            month_rec["module1_output"] = mod_out
            done_count += 1
        except Exception as exc:
            LOGGER.exception("[%s] C-correction failed: %s", group_name, exc)
            mod_out["c_correction"] = {
                "enabled": True,
                "status": "failed",
                "reason": str(exc),
                "source_optical_stack_tif": str(src_stack_path),
                "corrected_optical_stack_tif": str(out_stack_path),
            }
            month_rec["module1_output"] = mod_out
            fail_count += 1

    manifest["generated_at"] = dt.datetime.now().isoformat(timespec="seconds")
    manifest["c_correction"]["summary"] = {
        "done": int(done_count),
        "skipped": int(skip_count),
        "failed": int(fail_count),
    }

    manifest_path = out_root / "module1_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    LOGGER.info(
        "Module-1 C-correction done. Manifest: %s | done=%d skipped=%d failed=%d",
        manifest_path,
        done_count,
        skip_count,
        fail_count,
    )
    return 0 if fail_count == 0 else 1


def _pick_optical_for_sar(
    source_group: str,
    sar_date: Optional[dt.date],
    optical_results: Sequence[OpticalMonthResult],
    nearest_month_limit: Optional[int],
) -> Optional[Tuple[OpticalMonthResult, str]]:
    by_group = {x.group_name: x for x in optical_results}
    if source_group in by_group:
        return by_group[source_group], "same_group"

    candidates = [x for x in optical_results if x.month_date is not None]
    if not candidates:
        return None

    if sar_date is None:
        return candidates[0], "fallback_first"

    sar_month = dt.date(sar_date.year, sar_date.month, 1)
    same_month = [x for x in candidates if x.month_date == sar_month]
    if same_month:
        return same_month[0], "same_month"

    ranked = sorted(candidates, key=lambda x: _month_distance(x.month_date, sar_month))
    best = ranked[0]
    gap = _month_distance(best.month_date, sar_month)
    if (nearest_month_limit is not None) and (gap > int(nearest_month_limit)):
        return None
    return best, f"nearest_month_{gap}"


def _xml_local_tag(tag: str) -> str:
    return str(tag).split("}", 1)[-1]


def _first_float_in_text(text: str) -> Optional[float]:
    if not text:
        return None
    m = re.search(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", str(text))
    if not m:
        return None
    try:
        val = float(m.group(0))
    except Exception:
        return None
    if not np.isfinite(val):
        return None
    return float(val)


def _all_floats_in_text(text: str) -> List[float]:
    if not text:
        return []
    vals = []
    for tok in re.findall(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", str(text)):
        try:
            x = float(tok)
        except Exception:
            continue
        if np.isfinite(x):
            vals.append(float(x))
    return vals


def _guess_pol_from_name(name: str) -> Optional[str]:
    low = str(name).lower()
    for pol in ["vv", "vh", "hh", "hv"]:
        if f"-{pol}-" in low or f"_{pol}_" in low or low.endswith(f"_{pol}.xml") or low.endswith(f"-{pol}.xml"):
            return pol.upper()
    return None


def _iter_s1_xml_entries(product_path: str, include_calibration: bool) -> List[Tuple[str, bytes]]:
    p = Path(product_path)
    out: List[Tuple[str, bytes]] = []

    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            for name in zf.namelist():
                low = name.lower()
                if not low.endswith(".xml"):
                    continue
                if "/annotation/" not in low:
                    continue
                is_cal = "/annotation/calibration/" in low
                if include_calibration != is_cal:
                    continue
                try:
                    out.append((name, zf.read(name)))
                except Exception:
                    continue
        return out

    safe_root: Optional[Path] = None
    if p.is_dir() and p.name.upper().endswith(".SAFE"):
        safe_root = p
    elif p.is_file() and p.name.lower() == "manifest.safe" and p.parent.name.upper().endswith(".SAFE"):
        safe_root = p.parent
    elif p.is_dir():
        safe_dirs = sorted([x for x in p.rglob("*.SAFE") if x.is_dir()], key=lambda x: x.name)
        if safe_dirs:
            safe_root = safe_dirs[0]

    if safe_root is None:
        return out

    if include_calibration:
        xml_files = sorted((safe_root / "annotation" / "calibration").glob("*.xml"))
    else:
        xml_files = sorted((safe_root / "annotation").glob("*.xml"))
    for fp in xml_files:
        try:
            out.append((str(fp), fp.read_bytes()))
        except Exception:
            continue
    return out


def _resolve_s1_manifest_path(product_path: str) -> str:
    p = Path(product_path)

    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            names = zf.namelist()
        candidates = [n for n in names if n.lower().endswith("manifest.safe")]
        if not candidates:
            raise FileNotFoundError(f"No manifest.safe found in zip: {product_path}")
        preferred = [n for n in candidates if ".safe/" in n.lower()]
        inner = preferred[0] if preferred else candidates[0]
        return f"/vsizip/{p.resolve().as_posix()}/{inner}"

    if p.is_file() and p.name.lower() == "manifest.safe":
        return str(p.resolve())

    if p.is_dir() and p.name.upper().endswith(".SAFE"):
        man = p / "manifest.safe"
        if man.exists():
            return str(man.resolve())
        raise FileNotFoundError(f"manifest.safe not found under SAFE: {product_path}")

    if p.is_dir():
        man_list = sorted(list(p.rglob("manifest.safe")), key=lambda x: x.as_posix())
        if man_list:
            return str(man_list[0].resolve())

    raise FileNotFoundError(f"Cannot resolve Sentinel-1 manifest.safe from path: {product_path}")


def _resolve_s1_subdatasets(manifest_path: str) -> Dict[str, str]:
    with rasterio.open(manifest_path) as ds:
        subs = list(ds.subdatasets or [])
    if not subs:
        raise RuntimeError(f"No Sentinel-1 subdatasets found from manifest: {manifest_path}")

    vv = None
    vh = None
    hh = None
    hv = None
    for s in subs:
        up = s.upper()
        if (":_VV:" in up) or ("_VV:" in up):
            vv = s if vv is None else vv
        if (":_VH:" in up) or ("_VH:" in up):
            vh = s if vh is None else vh
        if (":_HH:" in up) or ("_HH:" in up):
            hh = s if hh is None else hh
        if (":_HV:" in up) or ("_HV:" in up):
            hv = s if hv is None else hv

    if vv is None or vh is None:
        for s in subs:
            up = s.upper()
            if vv is None and ("VV" in up):
                vv = s
            if vh is None and ("VH" in up):
                vh = s

    if vv is None and hh is not None:
        vv = hh
    if vh is None and hv is not None:
        vh = hv

    if vv is None or vh is None:
        raise RuntimeError(
            "Cannot resolve VV/VH-like Sentinel-1 subdatasets from manifest. "
            f"Available subdatasets: {subs}"
        )
    return {"VV": vv, "VH": vh}


def _parse_s1_product_metadata(product_path: str) -> Dict[str, object]:
    orbit_pass = None
    heading_values: List[float] = []
    incidence_values: List[float] = []
    sigma_vals: Dict[str, List[float]] = {"VV": [], "VH": [], "HH": [], "HV": []}

    for name, blob in _iter_s1_xml_entries(product_path, include_calibration=False):
        pol = _guess_pol_from_name(name)
        try:
            root = ET.fromstring(blob)
        except Exception:
            continue
        for elem in root.iter():
            tag = _xml_local_tag(elem.tag).lower()
            txt = (elem.text or "").strip()
            if not txt:
                continue
            if (tag == "pass") and (orbit_pass is None):
                orbit_pass = txt.upper()
            elif tag == "platformheading":
                hd = _first_float_in_text(txt)
                if hd is not None:
                    heading_values.append(float(hd))
            elif tag == "incidenceanglemidswath":
                inc = _first_float_in_text(txt)
                if inc is not None:
                    incidence_values.append(float(inc))
            elif (tag == "incidenceangle") and (not incidence_values):
                inc = _first_float_in_text(txt)
                if inc is not None:
                    incidence_values.append(float(inc))

    for name, blob in _iter_s1_xml_entries(product_path, include_calibration=True):
        pol = _guess_pol_from_name(name)
        if pol not in sigma_vals:
            continue
        try:
            root = ET.fromstring(blob)
        except Exception:
            continue
        for elem in root.iter():
            tag = _xml_local_tag(elem.tag).lower()
            if tag != "sigmanought":
                continue
            vals = _all_floats_in_text((elem.text or "").strip())
            if vals:
                sigma_vals[pol].extend(vals)

    heading = float(np.mean(heading_values)) if heading_values else None
    incidence = float(np.mean(incidence_values)) if incidence_values else float(DEFAULT_SAR_INCIDENCE_DEG)
    if heading is not None:
        look_azimuth = float((heading + 90.0) % 360.0)
    else:
        if str(orbit_pass or "").upper().startswith("DESC"):
            look_azimuth = 270.0
        else:
            look_azimuth = 90.0

    sigma_mean = {
        "VV": float(np.mean(sigma_vals["VV"])) if sigma_vals["VV"] else None,
        "VH": float(np.mean(sigma_vals["VH"])) if sigma_vals["VH"] else None,
        "HH": float(np.mean(sigma_vals["HH"])) if sigma_vals["HH"] else None,
        "HV": float(np.mean(sigma_vals["HV"])) if sigma_vals["HV"] else None,
    }
    if sigma_mean["VV"] is None and sigma_mean["HH"] is not None:
        sigma_mean["VV"] = sigma_mean["HH"]
    if sigma_mean["VH"] is None and sigma_mean["HV"] is not None:
        sigma_mean["VH"] = sigma_mean["HV"]
    if sigma_mean["VV"] is None:
        sigma_mean["VV"] = 600.0
    if sigma_mean["VH"] is None:
        sigma_mean["VH"] = 600.0

    return {
        "orbit_pass": orbit_pass or "UNKNOWN",
        "platform_heading_deg": heading,
        "look_azimuth_deg": float(look_azimuth),
        "incidence_deg": float(incidence),
        "sigma_mean": sigma_mean,
    }


def _resolve_sar_src_georef(
    src: rasterio.DatasetReader,
    dst_crs: str,
    resolution_m: float,
) -> Dict[str, object]:
    gcps, gcp_crs = src.gcps
    if gcps and gcp_crs:
        transform, width, height = calculate_default_transform(
            gcp_crs,
            dst_crs,
            src.width,
            src.height,
            gcps=gcps,
            resolution=float(resolution_m),
        )
        return {
            "mode": "gcps",
            "src_crs": gcp_crs,
            "gcps": gcps,
            "src_transform": None,
            "dst_transform": transform,
            "dst_width": int(width),
            "dst_height": int(height),
        }

    if src.crs is None:
        raise RuntimeError("SAR source has neither GCP georeference nor CRS transform.")

    left, bottom, right, top = src.bounds
    transform, width, height = calculate_default_transform(
        src.crs,
        dst_crs,
        src.width,
        src.height,
        left,
        bottom,
        right,
        top,
        resolution=float(resolution_m),
    )
    return {
        "mode": "affine",
        "src_crs": src.crs,
        "gcps": None,
        "src_transform": src.transform,
        "dst_transform": transform,
        "dst_width": int(width),
        "dst_height": int(height),
    }


def _reproject_sar_chunk(
    src: rasterio.DatasetReader,
    src_georef: Dict[str, object],
    dst_arr: np.ndarray,
    dst_transform,
    dst_crs: str,
) -> None:
    kwargs = {
        "source": rasterio.band(src, 1),
        "destination": dst_arr,
        "dst_transform": dst_transform,
        "dst_crs": dst_crs,
        "resampling": Resampling.bilinear,
        "dst_nodata": np.nan,
        "num_threads": 2,
    }
    if src_georef["mode"] == "gcps":
        kwargs["gcps"] = src_georef["gcps"]
        kwargs["src_crs"] = src_georef["src_crs"]
    else:
        kwargs["src_transform"] = src_georef["src_transform"]
        kwargs["src_crs"] = src_georef["src_crs"]
    reproject(**kwargs)


def _compute_sar_db_from_amp(
    amp: np.ndarray,
    dem: np.ndarray,
    sigma_scale: float,
    incidence_deg: float,
    look_azimuth_deg: float,
) -> np.ndarray:
    out = np.full(amp.shape, np.nan, dtype=np.float32)
    a = np.asarray(amp, dtype=np.float32)
    valid_amp = np.isfinite(a) & (a > 0.0)
    if not np.any(valid_amp):
        return out

    sigma_scale = float(max(1.0, float(sigma_scale)))
    sigma0 = np.full(a.shape, np.nan, dtype=np.float32)
    sigma0[valid_amp] = (a[valid_amp] / sigma_scale) ** 2

    cos_lia = None
    if np.any(np.isfinite(dem)):
        try:
            dem_features = snow_mapping.compute_dem_features(
                np.asarray(dem, dtype=np.float32),
                zenith_deg=float(incidence_deg),
                azimuth_deg=float(look_azimuth_deg),
            )
            local_inc = dem_features[3]
            cos_lia = np.cos(np.radians(local_inc.astype(np.float32)))
        except Exception:
            cos_lia = None

    gamma0 = sigma0.copy()
    if cos_lia is not None:
        valid_lia = np.isfinite(cos_lia) & (cos_lia > 0.02) & np.isfinite(gamma0)
        gamma0[:] = np.nan
        gamma0[valid_lia] = sigma0[valid_lia] / np.clip(cos_lia[valid_lia], 0.10, 1.0)

    valid_gamma = np.isfinite(gamma0) & (gamma0 > 0.0)
    out[valid_gamma] = 10.0 * np.log10(np.maximum(1.0e-10, gamma0[valid_gamma]))
    out = np.clip(out, -45.0, 10.0)
    return out


def _run_sar_preprocess_python(
    sar_input: str,
    dem_file: str,
    epsg: str,
    output_tif: str,
    sar_resolution_m: float,
    row_chunk: int,
) -> None:
    manifest = _resolve_s1_manifest_path(sar_input)
    pol_subds = _resolve_s1_subdatasets(manifest)
    meta = _parse_s1_product_metadata(sar_input)

    incidence_deg = float(meta["incidence_deg"])
    look_azimuth_deg = float(meta["look_azimuth_deg"])
    sigma_vv = float((meta["sigma_mean"] or {}).get("VV") or 600.0)
    sigma_vh = float((meta["sigma_mean"] or {}).get("VH") or 600.0)

    with rasterio.open(pol_subds["VV"]) as vv_src, rasterio.open(pol_subds["VH"]) as vh_src, rasterio.open(dem_file) as dem_src:
        georef_vv = _resolve_sar_src_georef(vv_src, dst_crs=epsg, resolution_m=float(sar_resolution_m))
        georef_vh = _resolve_sar_src_georef(vh_src, dst_crs=epsg, resolution_m=float(sar_resolution_m))

        dst_transform = georef_vv["dst_transform"]
        dst_width = int(georef_vv["dst_width"])
        dst_height = int(georef_vv["dst_height"])
        nodata = -9999.0

        profile = {
            "driver": "GTiff",
            "height": dst_height,
            "width": dst_width,
            "count": 2,
            "dtype": rasterio.float32,
            "transform": dst_transform,
            "crs": epsg,
            "nodata": nodata,
            "compress": "lzw",
            "BIGTIFF": "IF_SAFER",
        }

        Path(output_tif).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_tif, "w", **profile) as dst:
            total_rows = max(1, int(row_chunk))
            n_parts = int(np.ceil(dst_height / float(total_rows)))

            for part_idx, row0 in enumerate(range(0, dst_height, total_rows), start=1):
                h = min(total_rows, dst_height - row0)
                win = Window(col_off=0, row_off=row0, width=dst_width, height=h)
                win_transform = rasterio.windows.transform(win, dst_transform)

                vv_amp = np.full((h, dst_width), np.nan, dtype=np.float32)
                vh_amp = np.full((h, dst_width), np.nan, dtype=np.float32)
                dem_arr = np.full((h, dst_width), np.nan, dtype=np.float32)

                _reproject_sar_chunk(
                    src=vv_src,
                    src_georef=georef_vv,
                    dst_arr=vv_amp,
                    dst_transform=win_transform,
                    dst_crs=epsg,
                )
                _reproject_sar_chunk(
                    src=vh_src,
                    src_georef=georef_vh,
                    dst_arr=vh_amp,
                    dst_transform=win_transform,
                    dst_crs=epsg,
                )
                reproject(
                    source=rasterio.band(dem_src, 1),
                    destination=dem_arr,
                    src_transform=dem_src.transform,
                    src_crs=dem_src.crs,
                    dst_transform=win_transform,
                    dst_crs=epsg,
                    resampling=Resampling.bilinear,
                    dst_nodata=np.nan,
                    num_threads=2,
                )

                vv_db = _compute_sar_db_from_amp(
                    amp=vv_amp,
                    dem=dem_arr,
                    sigma_scale=sigma_vv,
                    incidence_deg=incidence_deg,
                    look_azimuth_deg=look_azimuth_deg,
                )
                vh_db = _compute_sar_db_from_amp(
                    amp=vh_amp,
                    dem=dem_arr,
                    sigma_scale=sigma_vh,
                    incidence_deg=incidence_deg,
                    look_azimuth_deg=look_azimuth_deg,
                )

                block = np.stack([vv_db, vh_db], axis=0).astype(np.float32)
                block[~np.isfinite(block)] = nodata
                dst.write(block, window=win)

                if part_idx % 5 == 0 or part_idx == n_parts:
                    LOGGER.info(
                        "[SAR step1-7][python] chunk %d/%d | %s",
                        part_idx,
                        n_parts,
                        Path(sar_input).name,
                    )

            try:
                dst.set_band_description(1, "VV_db")
                dst.set_band_description(2, "VH_db")
            except Exception:
                pass

    LOGGER.info(
        "[SAR step1-7][python] done: %s | pass=%s | incidence=%.3f | lookAz=%.3f | sigma(vv,vh)=(%.3f, %.3f)",
        output_tif,
        meta["orbit_pass"],
        incidence_deg,
        look_azimuth_deg,
        sigma_vv,
        sigma_vh,
    )


def _run_collocation_python(
    master_optical: str,
    secondary_sar: str,
    out_tif: str,
    row_chunk: int,
) -> None:
    with rasterio.open(master_optical) as master, rasterio.open(secondary_sar) as sar:
        if master.crs is None:
            raise RuntimeError(f"Optical master has no CRS: {master_optical}")
        if sar.crs is None:
            raise RuntimeError(f"SAR preprocessed raster has no CRS: {secondary_sar}")

        sar_map = snow_mapping.resolve_sar_vh_vv_band_indices(sar)
        vv_idx = int(sar_map["vv_band"])
        vh_idx = int(sar_map["vh_band"])

        nodata = -9999.0
        out_count = 2
        profile = master.profile.copy()
        profile.update(
            {
                "driver": "GTiff",
                "count": out_count,
                "dtype": rasterio.float32,
                "nodata": nodata,
                "compress": "lzw",
                "BIGTIFF": "IF_SAFER",
                "tiled": True,
                "blockxsize": 512,
                "blockysize": 512,
            }
        )

        Path(out_tif).parent.mkdir(parents=True, exist_ok=True)
        if os.path.exists(out_tif):
            try:
                os.remove(out_tif)
            except Exception:
                pass
        with rasterio.open(out_tif, "w", **profile) as dst:
            step = max(1, int(row_chunk))
            n_parts = int(np.ceil(master.height / float(step)))
            for part_idx, row0 in enumerate(range(0, master.height, step), start=1):
                h = min(step, master.height - row0)
                win = Window(col_off=0, row_off=row0, width=master.width, height=h)
                win_transform = rasterio.windows.transform(win, master.transform)

                vv = np.full((h, master.width), np.nan, dtype=np.float32)
                vh = np.full((h, master.width), np.nan, dtype=np.float32)

                reproject(
                    source=rasterio.band(sar, vv_idx),
                    destination=vv,
                    src_transform=sar.transform,
                    src_crs=sar.crs,
                    dst_transform=win_transform,
                    dst_crs=master.crs,
                    resampling=Resampling.bilinear,
                    dst_nodata=np.nan,
                    num_threads=2,
                )
                reproject(
                    source=rasterio.band(sar, vh_idx),
                    destination=vh,
                    src_transform=sar.transform,
                    src_crs=sar.crs,
                    dst_transform=win_transform,
                    dst_crs=master.crs,
                    resampling=Resampling.bilinear,
                    dst_nodata=np.nan,
                    num_threads=2,
                )

                block = np.full((out_count, h, master.width), nodata, dtype=np.float32)
                block[0, :, :] = vv
                block[1, :, :] = vh
                block[~np.isfinite(block)] = nodata
                dst.write(block, window=win)

                if part_idx % 10 == 0 or part_idx == n_parts:
                    LOGGER.info("[SAR step9-10][python] chunk %d/%d", part_idx, n_parts)

            try:
                dst.set_band_description(1, "VV_db")
                dst.set_band_description(2, "VH_db")
            except Exception:
                pass


def _run_sar_preprocess_graph_with_fallback(
    sar_input: str,
    dem_file: str,
    epsg: str,
    output_tif: str,
    gpt_path: str,
    cache_size: str,
    threads: int,
) -> None:
    def _band_label(src: rasterio.DatasetReader, band_idx: int) -> str:
        desc = ""
        if src.descriptions and len(src.descriptions) >= band_idx:
            desc = str(src.descriptions[band_idx - 1] or "")
        tags = src.tags(band_idx) or {}
        return (desc + " " + " ".join([f"{k}:{v}" for k, v in tags.items()])).strip()

    def _looks_db(arr: np.ndarray, label: str) -> bool:
        txt = str(label).lower()
        if "db" in txt:
            return True
        v = arr[np.isfinite(arr)]
        if v.size < 32:
            return False
        p1, p99 = np.percentile(v, [1, 99])
        return bool((p1 > -80.0) and (p99 < 40.0) and (np.mean(v) < 10.0))

    def _convert_raw_to_vhvv_db(raw_tif: str, out_tif: str) -> None:
        with rasterio.open(raw_tif) as src:
            band_map = snow_mapping.resolve_sar_vh_vv_band_indices(src)
            vh_idx = int(band_map["vh_band"])
            vv_idx = int(band_map["vv_band"])

            vh = src.read(vh_idx).astype(np.float32)
            vv = src.read(vv_idx).astype(np.float32)

            vh_is_db = _looks_db(vh, _band_label(src, vh_idx))
            vv_is_db = _looks_db(vv, _band_label(src, vv_idx))

            vh_db = vh if vh_is_db else (10.0 * np.log10(np.maximum(1.0e-10, vh)))
            vv_db = vv if vv_is_db else (10.0 * np.log10(np.maximum(1.0e-10, vv)))

            profile = src.profile.copy()
            profile.update(
                {
                    "driver": "GTiff",
                    "count": 2,
                    "dtype": rasterio.float32,
                    "compress": "lzw",
                }
            )

            Path(out_tif).parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(out_tif, "w", **profile) as dst:
                dst.write(vv_db.astype(np.float32), 1)
                dst.write(vh_db.astype(np.float32), 2)
                try:
                    dst.set_band_description(1, "VV_db")
                    dst.set_band_description(2, "VH_db")
                except Exception:
                    pass

    raw_tif = str(Path(output_tif).with_suffix(".raw_tmp.tif"))
    base_graph = sarprep._build_preprocess_graph_xml(
        sar_input=sar_input,
        dem_file=dem_file,
        epsg=epsg,
        output_tif=raw_tif,
    )
    variants = [
        ("sigma0_true", base_graph),
        (
            "sigma0_false",
            base_graph.replace("<outputSigma0>true</outputSigma0>", "<outputSigma0>false</outputSigma0>"),
        ),
    ]

    errors = []
    for variant_name, graph_xml in variants:
        try:
            if os.path.exists(raw_tif):
                try:
                    os.remove(raw_tif)
                except Exception:
                    pass

            LOGGER.info("[SAR step1-7] preprocess variant try: %s", variant_name)
            sarprep._run_gpt_graph(
                graph_xml=graph_xml,
                gpt_path=gpt_path,
                cache_size=cache_size,
                threads=int(threads),
            )
            _convert_raw_to_vhvv_db(raw_tif, output_tif)
            try:
                os.remove(raw_tif)
            except Exception:
                pass
            return
        except Exception as exc:
            errors.append(f"{variant_name}: {exc}")
            LOGGER.warning("[SAR step1-7] preprocess variant failed: %s", variant_name)

    raise RuntimeError("SAR preprocess failed for all graph variants:\n  - " + "\n  - ".join(errors))


def run_sar_preprocess_and_collocation(
    month_items: Sequence[MonthFolder],
    optical_results: Sequence[OpticalMonthResult],
    out_root: str,
    dem_file: str,
    epsg: str,
    sar_backend: str,
    sar_resolution_m: float,
    sar_row_chunk: int,
    gpt_path: str,
    cache_size: str,
    threads: int,
    mosaic_gap_m: float,
    nearest_month_limit: Optional[int],
    overwrite: bool,
    s1_temp_root: Optional[str] = None,
    collocation_root: Optional[str] = None,
) -> Dict[str, List[str]]:
    backend = str(sar_backend or "python").strip().lower()
    if backend not in {"python", "snap"}:
        raise ValueError(f"Unsupported sar_backend: {sar_backend}. Use 'python' or 'snap'.")

    out_root_path = Path(out_root)
    colloc_root_path = Path(collocation_root).resolve() if collocation_root else out_root_path
    if s1_temp_root:
        temp_root = Path(s1_temp_root).resolve()
        pre_dir = temp_root / "sar_preprocessed_db"
        mosaic_dir = temp_root / "sar_mosaic_db"
    else:
        pre_dir = out_root_path / "_intermediate" / "sar_preprocessed_db"
        mosaic_dir = out_root_path / "_intermediate" / "sar_mosaic_db"
    pre_dir.mkdir(parents=True, exist_ok=True)
    mosaic_dir.mkdir(parents=True, exist_ok=True)

    sar_items: List[sarprep.SarInputItem] = []
    seen_sar = set()
    for m in month_items:
        for p in m.s1_products:
            norm = os.path.normcase(os.path.normpath(p))
            if norm in seen_sar:
                continue
            seen_sar.add(norm)
            acq = sarprep._extract_date_from_name(p)
            month_date = m.month_date
            if month_date is None and acq is not None:
                month_date = dt.date(acq.year, acq.month, 1)
            sar_items.append(
                sarprep.SarInputItem(
                    source_path=p,
                    source_group=m.group_name,
                    group_date=month_date,
                )
            )

    if not sar_items:
        LOGGER.info("No SAR products discovered, skip SAR preprocessing.")
        return {}

    preprocess_records: List[sarprep.SarPreprocessRecord] = []
    for idx, sar_item in enumerate(sar_items, start=1):
        sar_path = sar_item.source_path
        acq = sarprep._extract_date_from_name(sar_path)
        if acq is None:
            acq = sar_item.group_date
        period_tag = sarprep._format_month_tag(acq)
        out_group_dir = pre_dir / sar_item.source_group
        out_group_dir.mkdir(parents=True, exist_ok=True)
        sar_name = _safe_name(Path(sar_path).stem, max_len=80)
        out_tif = str(out_group_dir / f"{idx:03d}_{period_tag}_{sar_name}_vhvv_db.tif")

        if os.path.exists(out_tif) and (not overwrite):
            if _is_readable_raster(out_tif, min_count=2, expected_count=2):
                LOGGER.info("[SAR step1-7] exists, skip: %s", out_tif)
            else:
                LOGGER.warning("[SAR step1-7] invalid existing raster, regenerate: %s", out_tif)
                try:
                    os.remove(out_tif)
                except Exception:
                    pass
                if backend == "python":
                    _run_sar_preprocess_python(
                        sar_input=sar_path,
                        dem_file=dem_file,
                        epsg=epsg,
                        output_tif=out_tif,
                        sar_resolution_m=float(sar_resolution_m),
                        row_chunk=int(sar_row_chunk),
                    )
                else:
                    _run_sar_preprocess_graph_with_fallback(
                        sar_input=sar_path,
                        dem_file=dem_file,
                        epsg=epsg,
                        output_tif=out_tif,
                        gpt_path=gpt_path,
                        cache_size=cache_size,
                        threads=int(threads),
                    )
        else:
            LOGGER.info(
                "[SAR step1-7][%s] (%d/%d) process: %s | group=%s",
                backend,
                idx,
                len(sar_items),
                sar_path,
                sar_item.source_group,
            )
            if backend == "python":
                _run_sar_preprocess_python(
                    sar_input=sar_path,
                    dem_file=dem_file,
                    epsg=epsg,
                    output_tif=out_tif,
                    sar_resolution_m=float(sar_resolution_m),
                    row_chunk=int(sar_row_chunk),
                )
            else:
                _run_sar_preprocess_graph_with_fallback(
                    sar_input=sar_path,
                    dem_file=dem_file,
                    epsg=epsg,
                    output_tif=out_tif,
                    gpt_path=gpt_path,
                    cache_size=cache_size,
                    threads=int(threads),
                )

        preprocess_records.append(
            sarprep.SarPreprocessRecord(
                source_path=sar_path,
                acquisition_date=acq,
                source_group=sar_item.source_group,
                preprocessed_tif=out_tif,
            )
        )

    merged_records = sarprep._group_and_mosaic_same_date_adjacent(
        records=preprocess_records,
        out_dir=str(mosaic_dir),
        mosaic_gap_meters=float(mosaic_gap_m),
    )

    LOGGER.info("SAR step8 done, merged/mosaic records: %d", len(merged_records))

    out_by_group: Dict[str, List[str]] = {}
    for idx, rec in enumerate(merged_records, start=1):
        picked = _pick_optical_for_sar(
            source_group=rec.source_group,
            sar_date=rec.acquisition_date,
            optical_results=optical_results,
            nearest_month_limit=nearest_month_limit,
        )
        if picked is None:
            LOGGER.warning(
                "[SAR step9-10] no optical found (within limit), skip: %s | group=%s",
                rec.merged_tif,
                rec.source_group,
            )
            continue

        optical_res, pair_mode = picked
        target_dir = colloc_root_path / rec.source_group / "cache"
        target_dir.mkdir(parents=True, exist_ok=True)
        period_tag = sarprep._format_month_tag(rec.acquisition_date)
        sar_stem = _safe_name(Path(rec.merged_tif).stem, max_len=80)
        out_tif = str(target_dir / f"{idx:03d}_{period_tag}_{sar_stem}_collocated.tif")

        if os.path.exists(out_tif) and (not overwrite):
            if _is_readable_raster(out_tif, min_count=2, expected_count=2):
                LOGGER.info("[SAR step9-10] exists, skip: %s", out_tif)
                out_by_group.setdefault(rec.source_group, []).append(out_tif)
                continue
            LOGGER.warning("[SAR step9-10] invalid existing collocation, regenerate: %s", out_tif)
            try:
                os.remove(out_tif)
            except Exception:
                pass

        LOGGER.info(
            "[SAR step9-10][%s] collocate (%d/%d): group=%s, pair_mode=%s",
            backend,
            idx,
            len(merged_records),
            rec.source_group,
            pair_mode,
        )
        if backend == "python":
            _run_collocation_python(
                master_optical=optical_res.optical_stack_tif,
                secondary_sar=rec.merged_tif,
                out_tif=out_tif,
                row_chunk=int(sar_row_chunk),
            )
        else:
            sarprep._run_collocation_with_fallback(
                gpt_path=gpt_path,
                cache_size=cache_size,
                threads=int(threads),
                master_optical=optical_res.optical_stack_tif,
                secondary_sar=rec.merged_tif,
                out_tif=out_tif,
            )
        out_by_group.setdefault(rec.source_group, []).append(out_tif)

    return out_by_group


def run_module1(args: argparse.Namespace) -> int:
    overwrite_pre = bool(getattr(args, "overwrite_preprocess", args.overwrite))
    if args.monthly_root:
        month_items = discover_month_folders(args.monthly_root)
        input_info = {
            "mode": "single_root",
            "monthly_root": str(Path(args.monthly_root).resolve()),
            "s1_root": None,
            "s2_root": None,
        }
    else:
        if (not args.s1_root) or (not args.s2_root):
            raise ValueError("Either --monthly-root or both --s1-root and --s2-root must be provided.")
        month_items = discover_month_folders_from_dual_roots(args.s1_root, args.s2_root)
        input_info = {
            "mode": "dual_root",
            "monthly_root": None,
            "s1_root": str(Path(args.s1_root).resolve()),
            "s2_root": str(Path(args.s2_root).resolve()),
        }

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    optical_root = Path(args.s2_temp_root).resolve() if args.s2_temp_root else out_root
    colloc_root = Path(args.s1_temp_root).resolve() if args.s1_temp_root else out_root
    optical_root.mkdir(parents=True, exist_ok=True)
    colloc_root.mkdir(parents=True, exist_ok=True)

    for m in month_items:
        (optical_root / m.group_name / "cache").mkdir(parents=True, exist_ok=True)
        (colloc_root / m.group_name / "cache").mkdir(parents=True, exist_ok=True)

    LOGGER.info("Discovered month folders: %d", len(month_items))
    for m in month_items:
        LOGGER.info(
            "  - %s | month=%s | S2=%d | S1=%d",
            m.group_name,
            (m.month_date.isoformat() if m.month_date else "None"),
            len(m.s2_products),
            len(m.s1_products),
        )
    LOGGER.info(
        "Module1 SAR backend: %s | resolution=%.2fm | row_chunk=%d",
        str(args.sar_backend).lower(),
        float(args.sar_resolution_m),
        int(args.sar_row_chunk),
    )

    optical_results: List[OpticalMonthResult] = []
    for m in month_items:
        month_dem = _resolve_dem_file(m, args.dem_file, getattr(args, "extra_test_dem_file", None), getattr(args, "extra_test_clip_shp", None))
        result = process_optical_month(
            month_item=m,
            out_root=str(optical_root),
            dem_file=month_dem,
            cloud_prob_threshold=float(args.cloud_prob_threshold),
            enable_shadow_correction=bool(args.enable_shadow_correction),
            shadow_mode=str(args.shadow_mode),
            overwrite=overwrite_pre,
            keep_temp_extract=bool(args.keep_temp_extract),
            s2_temp_root=args.s2_temp_root,
        )
        if result is not None:
            optical_results.append(result)

    # SAR preprocessing — split months by DEM if extra test DEM exists
    _extra_clip = getattr(args, "extra_test_clip_shp", None)
    _extra_dem = getattr(args, "extra_test_dem_file", None)
    _main_months = []
    _extra_months = []
    if _extra_dem and _extra_clip and os.path.exists(str(_extra_dem)) and os.path.exists(str(_extra_clip)):
        for _m in month_items:
            _resolved = _resolve_dem_file(_m, args.dem_file, _extra_dem, _extra_clip)
            if _resolved == _extra_dem:
                _extra_months.append(_m)
            else:
                _main_months.append(_m)
    else:
        _main_months = list(month_items)

    sar_colloc: Dict[str, List[str]] = {}
    if _main_months:
        sar_colloc.update(
            run_sar_preprocess_and_collocation(
                month_items=_main_months,
                optical_results=optical_results,
                out_root=str(out_root),
                dem_file=args.dem_file,
                epsg=args.epsg,
                sar_backend=args.sar_backend,
                sar_resolution_m=float(args.sar_resolution_m),
                sar_row_chunk=int(args.sar_row_chunk),
                gpt_path=args.gpt_path,
                cache_size=args.cache_size,
                threads=int(args.threads),
                mosaic_gap_m=float(args.mosaic_gap_m),
                nearest_month_limit=args.nearest_month_limit,
                overwrite=overwrite_pre,
                s1_temp_root=args.s1_temp_root,
                collocation_root=str(colloc_root),
            ) or {}
        )
    if _extra_months:
        sar_colloc.update(
            run_sar_preprocess_and_collocation(
                month_items=_extra_months,
                optical_results=optical_results,
                out_root=str(out_root),
                dem_file=_extra_dem,
                epsg=args.epsg,
                sar_backend=args.sar_backend,
                sar_resolution_m=float(args.sar_resolution_m),
                sar_row_chunk=int(args.sar_row_chunk),
                gpt_path=args.gpt_path,
                cache_size=args.cache_size,
                threads=int(args.threads),
                mosaic_gap_m=float(args.mosaic_gap_m),
                nearest_month_limit=args.nearest_month_limit,
                overwrite=overwrite_pre,
                s1_temp_root=args.s1_temp_root,
                collocation_root=str(colloc_root),
            ) or {}
        )

    optical_by_group = {x.group_name: x for x in optical_results}

    # ---- 裁剪预处理结果到研究区边界 ----
    enable_clip = not bool(getattr(args, "no_clip", False))
    if enable_clip:
        _clip_shps: List[str] = []
        _primary = getattr(args, "clip_shp", None)
        if _primary and str(_primary).strip() and os.path.exists(str(_primary)):
            _clip_shps.append(str(_primary))
        _extra = getattr(args, "extra_test_clip_shp", None)
        if _extra and str(_extra).strip() and os.path.exists(str(_extra)):
            _clip_shps.append(str(_extra))
        if _clip_shps:
            LOGGER.info("Clipping enabled, %d shp(s) to apply.", len(_clip_shps))
            for _shp_path in _clip_shps:
                LOGGER.info("  - %s", _shp_path)
                try:
                    _clip_gdf = gpd.read_file(_shp_path)
                except Exception as _e:
                    LOGGER.warning("  [clip] cannot read %s: %s", _shp_path, _e)
                    continue
                for m_idx, m in enumerate(month_items):
                    o = optical_by_group.get(m.group_name)
                    if o is None:
                        continue
                    _stack_tif = o.optical_stack_tif
                    if not _stack_tif or not os.path.exists(str(_stack_tif)):
                        continue
                    # Check intersection before attempting
                    try:
                        with rasterio.open(str(_stack_tif)) as _test_src:
                            _t_bounds = _test_src.bounds
                            _t_crs = _test_src.crs
                    except Exception:
                        continue
                    _g_in_raster_crs = _clip_gdf.to_crs(_t_crs) if _clip_gdf.crs != _t_crs else _clip_gdf
                    _g_bounds = _g_in_raster_crs.total_bounds  # minx miny maxx maxy
                    if not _bounds_intersect(_t_bounds, _g_bounds):
                        continue  # shp doesn't overlap this month's image → skip

                    _clip_targets = [
                        ("optical_stack", o.optical_stack_tif),
                        ("cloud_mask", o.cloud_mask_tif),
                        ("shadow_mask", o.shadow_mask_tif),
                    ]
                    _sar_files = sar_colloc.get(m.group_name, [])
                    _sar_merged_candidates = [p for p in _sar_files if "merged" in Path(p).name.lower()]
                    if _sar_merged_candidates:
                        _clip_targets.append(("sar_merged", _sar_merged_candidates[0]))
                    elif len(_sar_files) == 1:
                        _clip_targets.append(("sar", _sar_files[0]))
                    elif len(_sar_files) > 1:
                        # Multiple SAR files without a merged one — mosaic then clip
                        _tmp_merged = str(Path(_sar_files[0]).parent / "_tmp_sar_merged_for_clip.tif")
                        if not os.path.exists(_tmp_merged):
                            _mosaic_multiband_tifs(_sar_files, _tmp_merged)
                        _clip_targets.append(("sar_merged", _tmp_merged))

                    for _tag, _src_path in _clip_targets:
                        if not _src_path or not os.path.exists(str(_src_path)):
                            continue
                        try:
                            _prof = None
                            _crop_geom_out = None
                            _fill_nodata = None
                            with rasterio.open(str(_src_path)) as _src:
                                _crop_geom_out = (_clip_gdf.to_crs(_src.crs) if _clip_gdf.crs != _src.crs else _clip_gdf)
                                _fill_nodata = _src.nodata
                                _arr, _tr = rio_mask(
                                    _src,
                                    _crop_geom_out.geometry,
                                    crop=True,
                                    filled=True,
                                    nodata=_fill_nodata,
                                    all_touched=False,
                                )
                                _prof = _src.profile.copy()
                            if _prof is None:
                                continue
                            if _arr.ndim == 2:
                                _arr = _arr[np.newaxis, :, :]
                            elif _arr.ndim == 3:
                                _arr = _arr[: _prof["count"]]
                            # Mask pixels outside the actual polygon (not just bounding box)
                            if _crop_geom_out is not None and _fill_nodata is not None:
                                from rasterio.features import geometry_mask
                                _shape = (_arr.shape[1], _arr.shape[2])
                                _inside = ~geometry_mask(
                                    _crop_geom_out.geometry,
                                    out_shape=_shape,
                                    transform=_tr,
                                    invert=False,
                                )
                                for _b in range(_arr.shape[0]):
                                    _arr[_b][~_inside] = float(_fill_nodata)
                            _tmp_path = str(Path(_src_path).with_suffix(".clip_tmp.tif"))
                            _prof.update(
                                height=_arr.shape[1],
                                width=_arr.shape[2],
                                transform=_tr,
                                count=_arr.shape[0],
                                compress="lzw",
                                BIGTIFF="IF_SAFER",
                            )
                            with rasterio.open(_tmp_path, "w", **_prof) as _dst:
                                _dst.write(_arr)
                            os.replace(_tmp_path, str(_src_path))
                            LOGGER.info("  [clip][%s] %s: %s -> h=%d w=%d", m.group_name, _tag, os.path.basename(str(_src_path)), _arr.shape[1], _arr.shape[2])
                        except Exception as _e:
                            LOGGER.warning("  [clip][%s] FAIL %s: %s", m.group_name, _tag, _e)
        else:
            LOGGER.info("Clip enabled but no valid shp files found.")
    else:
        LOGGER.info("Clipping disabled (use --enable-clip to activate).")

    manifest = {
        "module": "module1_preprocess",
        "input": input_info,
        "out_root": str(out_root),
        "temp_roots": {
            "s1_temp_root": str(Path(args.s1_temp_root).resolve()) if args.s1_temp_root else None,
            "s2_temp_root": str(Path(args.s2_temp_root).resolve()) if args.s2_temp_root else None,
        },
        "sar_config": {
            "backend": str(args.sar_backend).lower(),
            "epsg": str(args.epsg),
            "resolution_m": float(args.sar_resolution_m),
            "row_chunk": int(args.sar_row_chunk),
        },
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "months": [],
    }
    for m in month_items:
        o = optical_by_group.get(m.group_name)
        manifest["months"].append(
            {
                "group_name": m.group_name,
                "month_date": (m.month_date.isoformat() if m.month_date else None),
                "input": {
                    "month_folder": m.folder_path,
                    "s1_products": m.s1_products,
                    "s2_products": m.s2_products,
                },
                "cache_dir": str(optical_root / m.group_name / "cache"),
                "optical_cache_dir": str(optical_root / m.group_name / "cache"),
                "collocation_cache_dir": str(colloc_root / m.group_name / "cache"),
                "module1_output": {
                    "optical_master_b02_tif": (o.optical_master_b02_tif if o else None),
                    "optical_stack_tif": (o.optical_stack_tif if o else None),
                    "false_color_tif": (o.false_color_tif if o else None),
                    "true_color_tif": (o.true_color_tif if o else None),
                    "cloud_prob_tif": (o.cloud_prob_tif if o else None),
                    "cloud_mask_tif": (o.cloud_mask_tif if o else None),
                    "shadow_mask_tif": (o.shadow_mask_tif if o else None),
                    "sar_collocated_tifs": sar_colloc.get(m.group_name, []),
                },
            }
        )

    manifest_path = out_root / "module1_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    LOGGER.info("Module-1 done. Manifest: %s", manifest_path)
    return 0


def _normalize_class_name(value) -> str:
    return str(value).strip().lower().replace(" ", "_")


def _rio_mask_as_float(
    src: rasterio.DatasetReader,
    geom,
    indexes,
):
    arr, out_tr = rio_mask(
        src,
        [geom],
        crop=True,
        filled=False,
        indexes=indexes,
    )
    marr = np.ma.asarray(arr)
    if np.ma.isMaskedArray(marr):
        data = marr.astype(np.float32).filled(np.nan)
    else:
        data = np.asarray(marr, dtype=np.float32)
    return data, out_tr


def _compute_dem_features_safe(
    dem_arr: np.ndarray,
    zenith_deg: float,
    azimuth_deg: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute DEM-derived features with safety for tiny ROI windows.
    numpy.gradient requires each axis length >= 2, so we edge-pad tiny arrays.
    """
    dem = np.asarray(dem_arr, dtype=np.float32)
    h, w = dem.shape[:2]
    pad_h = max(0, 2 - int(h))
    pad_w = max(0, 2 - int(w))
    if pad_h > 0 or pad_w > 0:
        dem_pad = np.pad(dem, ((0, pad_h), (0, pad_w)), mode="edge")
        d, s, a, i, t, r = snow_mapping.compute_dem_features(
            dem_pad.astype(np.float32),
            zenith_deg=float(zenith_deg),
            azimuth_deg=float(azimuth_deg),
        )
        return (
            d[:h, :w].astype(np.float32),
            s[:h, :w].astype(np.float32),
            a[:h, :w].astype(np.float32),
            i[:h, :w].astype(np.float32),
            t[:h, :w].astype(np.float32),
            r[:h, :w].astype(np.float32),
        )
    return snow_mapping.compute_dem_features(
        dem.astype(np.float32),
        zenith_deg=float(zenith_deg),
        azimuth_deg=float(azimuth_deg),
    )


def _resolve_binary_snow_class_ids(
    class_map: Dict[str, int],
    explicit_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    all_ids = sorted({int(v) for v in class_map.values()})
    if explicit_ids:
        out = sorted({int(x) for x in explicit_ids if int(x) in set(all_ids)})
        if not out:
            raise ValueError(f"Provided binary snow class ids are not in class_map values: {list(explicit_ids)}")
        return out

    inferred = set()
    for k, v in class_map.items():
        name = _normalize_class_name(k)
        if ("snow" in name) or ("雪" in str(k)):
            inferred.add(int(v))
    if inferred:
        return sorted(inferred)

    fallback = [int(x) for x in DEFAULT_BINARY_SNOW_CLASS_IDS_FALLBACK if int(x) in set(all_ids)]
    if fallback:
        return sorted(set(fallback))
    raise ValueError("Cannot infer binary snow classes from class_map; please provide --binary-snow-class-ids.")


def _build_binary_class_map(
    class_map: Dict[str, int],
    snow_class_ids: Sequence[int],
) -> Dict[str, int]:
    snow_set = {int(x) for x in snow_class_ids}
    out = {}
    for k, v in class_map.items():
        out[str(k)] = BINARY_SNOW_LABEL if int(v) in snow_set else BINARY_NON_SNOW_LABEL
    return out


def _to_binary_labels(
    y: np.ndarray,
    snow_class_ids: Sequence[int],
) -> np.ndarray:
    y_i = np.asarray(y, dtype=np.int32).reshape(-1)
    snow_set = np.array(sorted({int(x) for x in snow_class_ids}), dtype=np.int32)
    if snow_set.size == 0:
        raise ValueError("snow_class_ids is empty.")
    return np.where(np.isin(y_i, snow_set), BINARY_SNOW_LABEL, BINARY_NON_SNOW_LABEL).astype(np.int32)


def _resolve_month_split_shp(
    roi_root: str,
    group_name: str,
    split_name: str,
    split_filename: str,
) -> Optional[str]:
    base = Path(roi_root) / group_name
    if not base.exists():
        return None

    expected = base / split_filename
    if expected.exists():
        return str(expected)

    key = split_name.lower()
    candidates = sorted(list(base.glob("*.shp")), key=lambda x: x.name.lower())
    for p in candidates:
        if key in p.name.lower():
            return str(p)
    return None


def _mosaic_multiband_tifs(paths: Sequence[str], out_tif: str) -> str:
    if not paths:
        raise ValueError("No paths to mosaic.")
    datasets = []
    try:
        for p in paths:
            datasets.append(rasterio.open(p))
        Path(out_tif).parent.mkdir(parents=True, exist_ok=True)
        if os.path.exists(out_tif):
            try:
                os.remove(out_tif)
            except Exception:
                pass

        nodata = datasets[0].nodata
        if nodata is None:
            nodata = -9999.0

        merge_kwargs = dict(
            sources=datasets,
            dst_path=out_tif,
            dst_kwds={
                "driver": "GTiff",
                "compress": "lzw",
                "BIGTIFF": "IF_SAFER",
                "nodata": float(nodata),
            },
            nodata=float(nodata),
            method="first",
        )
        try:
            rio_merge(mem_limit=256, **merge_kwargs)
        except TypeError:
            rio_merge(**merge_kwargs)

        with rasterio.open(out_tif, "r+") as dst:
            ref_desc = list(datasets[0].descriptions or [])
            for i in range(1, dst.count + 1):
                label = ""
                if (i - 1) < len(ref_desc) and ref_desc[i - 1]:
                    label = str(ref_desc[i - 1])
                if label:
                    try:
                        dst.set_band_description(i, label)
                    except Exception:
                        pass
        return out_tif
    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass


def _build_month_assets_from_module1(
    module1_manifest: Dict[str, object],
    roi_root: str,
    train_shp_name: str,
    val_shp_name: str,
    test_shp_name: str,
    overwrite: bool,
) -> List[MonthAssets]:
    months = list(module1_manifest.get("months", []))
    temp_roots = dict(module1_manifest.get("temp_roots") or {})
    s1_temp_root = temp_roots.get("s1_temp_root")
    out = []
    for m in months:
        group_name = str(m.get("group_name"))
        cache_dir = str(m.get("cache_dir") or "")
        m_date = m.get("month_date")
        month_date = None
        if isinstance(m_date, str) and m_date:
            try:
                d = dt.date.fromisoformat(m_date)
                month_date = dt.date(d.year, d.month, 1)
            except Exception:
                month_date = None

        mod1 = dict(m.get("module1_output") or {})
        optical_stack = mod1.get("optical_stack_tif")
        if optical_stack and (not os.path.exists(optical_stack)):
            optical_stack = None
        cloud_mask_tif = mod1.get("cloud_mask_tif")
        if cloud_mask_tif and (not os.path.exists(str(cloud_mask_tif))):
            cloud_mask_tif = None
        shadow_mask_tif = mod1.get("shadow_mask_tif")
        if shadow_mask_tif and (not os.path.exists(str(shadow_mask_tif))):
            shadow_mask_tif = None

        sar_list = [str(x) for x in list(mod1.get("sar_collocated_tifs") or []) if os.path.exists(str(x))]
        if (not sar_list) and s1_temp_root:
            # Fallback for manifests generated from S2-only scans:
            # reuse existing SAR collocation cache under s1_temp_root/<group>/cache.
            cdir = Path(str(s1_temp_root)) / group_name / "cache"
            if cdir.exists():
                sar_list = sorted(
                    [str(p) for p in cdir.glob("*collocated*.tif") if p.is_file()],
                    key=lambda x: str(x).lower(),
                )
        sar_merged = None
        if len(sar_list) == 1:
            sar_merged = sar_list[0]
        elif len(sar_list) > 1:
            merged_out = str(Path(cache_dir) / "sar_collocated_merged.tif")
            if (not os.path.exists(merged_out)) or overwrite:
                LOGGER.info("[%s] Merge %d collocated SAR files -> %s", group_name, len(sar_list), merged_out)
                _mosaic_multiband_tifs(sar_list, merged_out)
            sar_merged = merged_out

        out.append(
            MonthAssets(
                group_name=group_name,
                month_date=month_date,
                cache_dir=cache_dir,
                optical_stack_tif=optical_stack,
                cloud_mask_tif=(str(cloud_mask_tif) if cloud_mask_tif else None),
                shadow_mask_tif=(str(shadow_mask_tif) if shadow_mask_tif else None),
                sar_collocated_tifs=sar_list,
                sar_collocated_merged_tif=sar_merged,
                train_shp=_resolve_month_split_shp(roi_root, group_name, "train", train_shp_name),
                val_shp=_resolve_month_split_shp(roi_root, group_name, "val", val_shp_name),
                test_shp=_resolve_month_split_shp(roi_root, group_name, "test", test_shp_name),
            )
        )
    return out


def _enforce_month_roi_binding(month_asset: MonthAssets) -> None:
    """
    Ensure ROI files are bound to the same month folder by path structure.
    Expected structure: <roi_root>/<group_name>/<split>.shp
    Non-matching ROI will be dropped (set to None) with warning.
    """
    def _check(split_name: str, p: Optional[str]) -> Optional[str]:
        if not p:
            return None
        rp = Path(p).resolve()
        if rp.parent.name != month_asset.group_name:
            LOGGER.warning(
                "Drop %s ROI due to month mismatch: group=%s, roi=%s",
                split_name,
                month_asset.group_name,
                str(rp),
            )
            return None
        return str(rp)

    month_asset.train_shp = _check("train", month_asset.train_shp)
    month_asset.val_shp = _check("val", month_asset.val_shp)
    month_asset.test_shp = _check("test", month_asset.test_shp)


def _count_roi_records(shp_path: Optional[str]) -> int:
    if (not shp_path) or (not os.path.exists(str(shp_path))):
        return 0
    try:
        gdf = gpd.read_file(str(shp_path))
    except Exception:
        return 0
    return int(len(gdf))


def _count_roi_mapped_classes(
    shp_paths: Sequence[Optional[str]],
    class_field: str,
    class_map: Dict[str, int],
    class_ids: Sequence[int],
) -> Dict[int, int]:
    out = {int(cid): 0 for cid in class_ids}
    for p in shp_paths:
        if (not p) or (not os.path.exists(str(p))):
            continue
        try:
            gdf = gpd.read_file(str(p))
        except Exception:
            continue
        if gdf.empty or (class_field not in gdf.columns):
            continue
        for v in gdf[class_field].tolist():
            cls_name = _normalize_class_name(v)
            cid = class_map.get(cls_name)
            if cid is None:
                continue
            cid_i = int(cid)
            if cid_i in out:
                out[cid_i] = int(out[cid_i]) + 1
    return out


def _remove_vector_sidecars(path_str: str) -> None:
    p = Path(path_str)
    if (not p.parent.exists()) or (not p.stem):
        return
    for f in p.parent.glob(f"{p.stem}.*"):
        if f.is_file():
            try:
                f.unlink()
            except Exception:
                pass


def _build_holdout_test_shp(
    month_asset: MonthAssets,
    out_shp: str,
    overwrite: bool,
    include_val: bool = True,
) -> str:
    if (not month_asset.train_shp) or (not os.path.exists(month_asset.train_shp)):
        raise ValueError(f"Holdout month missing train ROI: {month_asset.group_name}")
    if include_val and ((not month_asset.val_shp) or (not os.path.exists(month_asset.val_shp))):
        raise ValueError(f"Holdout month missing val ROI (include_val=true): {month_asset.group_name}")

    out_path = Path(out_shp)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and (not overwrite):
        try:
            chk = gpd.read_file(str(out_path))
            if len(chk) > 0:
                return str(out_path)
        except Exception:
            pass

    gdf_tr = gpd.read_file(month_asset.train_shp)
    if include_val:
        gdf_va = gpd.read_file(month_asset.val_shp)
        if gdf_tr.empty and gdf_va.empty:
            raise RuntimeError(f"Holdout month train+val ROI are both empty: {month_asset.group_name}")

        if gdf_tr.crs is not None and gdf_va.crs is not None and gdf_tr.crs != gdf_va.crs:
            gdf_va = gdf_va.to_crs(gdf_tr.crs)
        target_crs = gdf_tr.crs if gdf_tr.crs is not None else gdf_va.crs
        merged = gpd.GeoDataFrame(pd.concat([gdf_tr, gdf_va], ignore_index=True), crs=target_crs)
    else:
        if gdf_tr.empty:
            raise RuntimeError(f"Holdout month train ROI is empty: {month_asset.group_name}")
        merged = gdf_tr.copy()

    _remove_vector_sidecars(str(out_path))
    merged.to_file(str(out_path), driver="ESRI Shapefile", encoding="utf-8")
    return str(out_path)


def _select_holdout_test_month(
    assets: Sequence[MonthAssets],
    explicit_group: Optional[str],
    require_val: bool,
    class_field: str,
    class_map: Dict[str, int],
    min_per_class: int,
) -> Tuple[MonthAssets, Dict[str, object]]:
    class_ids = sorted({int(v) for v in class_map.values()})
    candidates: List[Tuple[MonthAssets, Dict[int, int], int, int, int, int]] = []
    for a in assets:
        has_opt = _has_file(a.optical_stack_tif)
        has_sar = _has_file(a.sar_collocated_merged_tif)
        has_train = _has_file(a.train_shp)
        has_val = _has_file(a.val_shp) if require_val else True
        if not (has_opt and has_sar and has_train and has_val):
            continue

        shp_list = [a.train_shp]
        if require_val:
            shp_list.append(a.val_shp)
        cls_counts = _count_roi_mapped_classes(
            shp_paths=shp_list,
            class_field=class_field,
            class_map=class_map,
            class_ids=class_ids,
        )
        coverage = int(sum(1 for cid in class_ids if int(cls_counts.get(int(cid), 0)) > 0))
        min_cnt = int(min([int(cls_counts.get(int(cid), 0)) for cid in class_ids])) if class_ids else 0
        total = int(sum(int(v) for v in cls_counts.values()))
        threshold_hits = int(sum(1 for cid in class_ids if int(cls_counts.get(int(cid), 0)) >= int(min_per_class)))
        candidates.append((a, cls_counts, coverage, min_cnt, total, threshold_hits))

    if not candidates:
        if require_val:
            raise RuntimeError("No eligible holdout month found (requires optical+sar+train_shp+val_shp).")
        raise RuntimeError("No eligible holdout month found (requires optical+sar+train_shp).")

    min_per_class_eff = int(min_per_class)
    if min_per_class_eff <= 0:
        p25_vals = []
        for cid in class_ids:
            vals = [int(x[1].get(int(cid), 0)) for x in candidates if int(x[1].get(int(cid), 0)) > 0]
            if vals:
                p25_vals.append(float(np.percentile(np.asarray(vals, dtype=np.float32), 25)))
        if p25_vals:
            min_per_class_eff = int(max(1, min(30, np.floor(min(p25_vals)))))
        else:
            min_per_class_eff = 1

    strict = [
        x for x in candidates
        if (x[2] == len(class_ids)) and (x[3] >= int(min_per_class_eff))
    ]
    all_class_only = [
        x for x in candidates
        if (x[2] == len(class_ids))
    ]
    if not all_class_only:
        raise RuntimeError(
            "No holdout month contains all classes under current class_map. "
            "Please add samples or adjust class_map."
        )
    candidate_pool = strict if strict else all_class_only
    pool_mode = (
        "strict_all_class_min_count"
        if strict
        else "all_class_relaxed_min_count"
    )

    candidate_map = {a.group_name: (a, cnts, cov, minc, tot, thr) for a, cnts, cov, minc, tot, thr in candidate_pool}
    if explicit_group:
        key = str(explicit_group).strip()
        if key not in candidate_map:
            cands = sorted(candidate_map.keys())
            raise ValueError(f"Specified holdout group '{key}' is not eligible. Eligible: {cands}")
        chosen, cls_counts, coverage, min_cnt, total, threshold_hits = candidate_map[key]
        return chosen, {
            "mode": "manual",
            "pool_mode": pool_mode,
            "candidate_count": len(candidate_pool),
            "coverage_classes": int(coverage),
            "n_classes": int(len(class_ids)),
            "min_class_count": int(min_cnt),
            "total_samples": int(total),
            "threshold_hits": int(threshold_hits),
            "min_per_class": int(min_per_class_eff),
            "class_counts": {str(k): int(v) for k, v in cls_counts.items()},
        }

    candidates_sorted = sorted(
        candidate_pool,
        key=lambda x: (x[5], x[2], x[3], x[4], x[0].group_name),
        reverse=True,
    )
    chosen, cls_counts, coverage, min_cnt, total, threshold_hits = candidates_sorted[0]
    return chosen, {
        "mode": "auto_best_class_balance",
        "pool_mode": pool_mode,
        "candidate_count": len(candidate_pool),
        "coverage_classes": int(coverage),
        "n_classes": int(len(class_ids)),
        "min_class_count": int(min_cnt),
        "total_samples": int(total),
        "threshold_hits": int(threshold_hits),
        "min_per_class": int(min_per_class_eff),
        "class_counts": {str(k): int(v) for k, v in cls_counts.items()},
    }


def _select_holdout_test_months(
    assets: Sequence[MonthAssets],
    explicit_groups: Optional[str],
    require_val: bool,
    class_field: str,
    class_map: Dict[str, int],
    min_per_class: int,
    max_months: int,
) -> List[Tuple[MonthAssets, Dict[str, object]]]:
    class_ids = sorted({int(v) for v in class_map.values()})
    candidates: List[Tuple[MonthAssets, Dict[int, int], int, int, int, int]] = []
    for a in assets:
        has_opt = _has_file(a.optical_stack_tif)
        has_sar = _has_file(a.sar_collocated_merged_tif)
        has_train = _has_file(a.train_shp)
        has_val = _has_file(a.val_shp) if require_val else True
        if not (has_opt and has_sar and has_train and has_val):
            continue

        shp_list = [a.train_shp]
        if require_val:
            shp_list.append(a.val_shp)
        cls_counts = _count_roi_mapped_classes(
            shp_paths=shp_list,
            class_field=class_field,
            class_map=class_map,
            class_ids=class_ids,
        )
        coverage = int(sum(1 for cid in class_ids if int(cls_counts.get(int(cid), 0)) > 0))
        min_cnt = int(min([int(cls_counts.get(int(cid), 0)) for cid in class_ids])) if class_ids else 0
        total = int(sum(int(v) for v in cls_counts.values()))
        threshold_hits = int(sum(1 for cid in class_ids if int(cls_counts.get(int(cid), 0)) >= int(min_per_class)))
        candidates.append((a, cls_counts, coverage, min_cnt, total, threshold_hits))

    if not candidates:
        if require_val:
            raise RuntimeError("No eligible holdout months found (requires optical+sar+train_shp+val_shp).")
        raise RuntimeError("No eligible holdout months found (requires optical+sar+train_shp).")

    min_per_class_eff = int(min_per_class)
    if min_per_class_eff <= 0:
        p25_vals = []
        for cid in class_ids:
            vals = [int(x[1].get(int(cid), 0)) for x in candidates if int(x[1].get(int(cid), 0)) > 0]
            if vals:
                p25_vals.append(float(np.percentile(np.asarray(vals, dtype=np.float32), 25)))
        min_per_class_eff = int(max(1, min(30, np.floor(min(p25_vals))))) if p25_vals else 1

    strict = [
        x for x in candidates
        if (x[2] == len(class_ids)) and (x[3] >= int(min_per_class_eff))
    ]
    all_class_only = [
        x for x in candidates
        if (x[2] == len(class_ids))
    ]
    if not all_class_only:
        raise RuntimeError(
            "No holdout month contains all classes under current class_map. "
            "Please add samples or adjust class_map."
        )
    candidate_pool = strict if strict else all_class_only
    pool_mode = "strict_all_class_min_count" if strict else "all_class_relaxed_min_count"

    candidate_map = {a.group_name: (a, cnts, cov, minc, tot, thr) for a, cnts, cov, minc, tot, thr in candidate_pool}
    explicit_keys = []
    if explicit_groups:
        explicit_keys = [x for x in re.split(r"[,;\s]+", str(explicit_groups).strip()) if x]

    chosen_rows: List[Tuple[MonthAssets, Dict[int, int], int, int, int, int]]
    if explicit_keys:
        chosen_rows = []
        for key in explicit_keys:
            if key not in candidate_map:
                cands = sorted(candidate_map.keys())
                raise ValueError(f"Specified holdout group '{key}' is not eligible. Eligible: {cands}")
            chosen_rows.append(candidate_map[key])
        mode = "manual"
    else:
        n_select = max(1, min(2, int(max_months)))
        candidates_sorted = sorted(
            candidate_pool,
            key=lambda x: (x[5], x[2], x[3], x[4], x[0].group_name),
            reverse=True,
        )
        chosen_rows = candidates_sorted[: min(n_select, len(candidates_sorted))]
        mode = "auto_best_class_balance"

    selected: List[Tuple[MonthAssets, Dict[str, object]]] = []
    for rank, (chosen, cls_counts, coverage, min_cnt, total, threshold_hits) in enumerate(chosen_rows, start=1):
        selected.append(
            (
                chosen,
                {
                    "mode": mode,
                    "rank": int(rank),
                    "selected_count": int(len(chosen_rows)),
                    "pool_mode": pool_mode,
                    "candidate_count": len(candidate_pool),
                    "coverage_classes": int(coverage),
                    "n_classes": int(len(class_ids)),
                    "min_class_count": int(min_cnt),
                    "total_samples": int(total),
                    "threshold_hits": int(threshold_hits),
                    "min_per_class": int(min_per_class_eff),
                    "class_counts": {str(k): int(v) for k, v in cls_counts.items()},
                },
            )
        )
    return selected


def _stack_optical_features(
    b02: np.ndarray,
    b03: np.ndarray,
    b04: np.ndarray,
    b08: np.ndarray,
    b11: np.ndarray,
    dem: np.ndarray,
    slope: np.ndarray,
    aspect: np.ndarray,
    incidence: np.ndarray,
) -> np.ndarray:
    ndsi, _, _ = snow_mapping.compute_optical_indices(b03, b04, b08, b11)
    aspect_sin, aspect_cos = _compute_aspect_sincos(aspect)
    dem_norm = _normalize_dem(dem)
    feat = np.stack(
        [
            ndsi, b03, b02, b04,
            dem_norm, b11, b08,
            slope, incidence,
            aspect_sin, aspect_cos,
        ],
        axis=-1,
    )
    return feat


def _stack_sar_features(
    vv: np.ndarray,
    vh: np.ndarray,
    dem: np.ndarray,
    slope: np.ndarray,
    aspect: np.ndarray,
    incidence: np.ndarray,
) -> np.ndarray:
    diff = vv - vh
    aspect_sin, aspect_cos = _compute_aspect_sincos(aspect)
    dem_norm = _normalize_dem(dem)
    feat = np.stack(
        [
            dem_norm, vv, vh,
            slope, diff, incidence,
            aspect_sin, aspect_cos,
        ],
        axis=-1,
    )
    return feat


def _normalize_dem(dem_arr: np.ndarray) -> np.ndarray:
    """Per-context min-max normalize DEM to [0,1] using p1-p99 to suppress outliers."""
    valid = np.isfinite(dem_arr) & (dem_arr > 0)
    if not np.any(valid):
        return np.zeros_like(dem_arr, dtype=np.float32)
    lo, hi = np.percentile(dem_arr[valid], [1, 99])
    if hi - lo < 1e-6:
        return np.zeros_like(dem_arr, dtype=np.float32)
    return np.clip((dem_arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _take_center_pixels(feat_2d: np.ndarray, n: int = 5) -> np.ndarray:
    """Extract center n×n pixels from a 2D feature array (h, w, n_feats)."""
    h, w = feat_2d.shape[0], feat_2d.shape[1]
    ch = min(n, h)
    cw = min(n, w)
    r0 = (h - ch) // 2
    c0 = (w - cw) // 2
    return feat_2d[r0:r0 + ch, c0:c0 + cw, :]


NON_SNOW_SUBCLASS_KEYS = {
    "debris_ice",
    "rock",
    "rock_soil",
    "rock\\soil",
    "vegetation",
    "veg",
    "forest",
    "grass",
}


_ST_NEED_SNOW = 120
_ST_NEED_NON_SNOW = 120


def _extract_samples_for_month_model(
    month_asset: MonthAssets,
    model_kind: str,
    roi_shp: str,
    class_field: str,
    class_map: Dict[str, int],
    dem_file: str,
    apply_sar_filter: bool,
    max_pixels_per_roi: int = 0,
    cv_group_mode: str = "month_roi_block",  # 已废弃，固定使用 month+ROI+空间块复合分组
    cv_block_size_m: float = 500.0,
    max_pixels_per_group_class: int = 0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Dict[str, int]]:
    stats = {
        "total_roi": 0,
        "used_roi": 0,
        "skipped_unmapped_roi": 0,
        "skipped_empty_roi": 0,
        "skipped_no_pixel_roi": 0,
        "pixels_before_cap": 0,
        "pixels_after_cap": 0,
        "pixels_after_group_class_cap": 0,
    }

    if (not roi_shp) or (not os.path.exists(roi_shp)):
        return None, None, None, None, stats

    if model_kind == "optical":
        if (not month_asset.optical_stack_tif) or (not os.path.exists(month_asset.optical_stack_tif)):
            return None, None, None, None, stats
    elif model_kind == "sar":
        if (not month_asset.sar_collocated_merged_tif) or (not os.path.exists(month_asset.sar_collocated_merged_tif)):
            return None, None, None, None, stats
    elif model_kind == "full":
        if (not month_asset.optical_stack_tif) or (not os.path.exists(month_asset.optical_stack_tif)):
            return None, None, None, None, stats
        if (not month_asset.sar_collocated_merged_tif) or (not os.path.exists(month_asset.sar_collocated_merged_tif)):
            return None, None, None, None, stats
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    roi_gdf = gpd.read_file(roi_shp)
    if roi_gdf.empty:
        return None, None, None, None, stats
    if class_field not in roi_gdf.columns:
        raise KeyError(f"ROI missing class field '{class_field}': {roi_shp}")

    X_parts = []
    y_parts = []
    g_parts: List[np.ndarray] = []
    r_parts: List[np.ndarray] = []   # ROI-level tracking for accuracy reporting
    roi_cls_names: List[str] = []     # original CLASS_NAME per ROI entry
    roi_centroids: List[Tuple[float, float]] = []  # (cx, cy) for farthest-point sampling

    def _roi_group_key(idx_val: Any, row_obj: Any) -> str:
        return str(month_asset.group_name)

    if model_kind == "optical":
        with rasterio.open(month_asset.optical_stack_tif) as opt_src, rasterio.open(dem_file) as dem_src:
            if roi_gdf.crs != opt_src.crs:
                roi_gdf = roi_gdf.to_crs(opt_src.crs)

            for _, row in roi_gdf.iterrows():
                stats["total_roi"] += 1
                geom = row.geometry
                if geom is None or geom.is_empty:
                    stats["skipped_empty_roi"] += 1
                    continue
                cls_name = _normalize_class_name(row[class_field])
                label = class_map.get(cls_name)
                if label is None:
                    stats["skipped_unmapped_roi"] += 1
                    continue
                group_key = _roi_group_key(_, row)

                try:
                    arr, _ = _rio_mask_as_float(opt_src, geom, indexes=[1, 2, 3, 4, 5])
                except Exception:
                    stats["skipped_no_pixel_roi"] += 1
                    continue
                if arr.ndim == 2:
                    arr = arr[np.newaxis, :, :]
                if arr.shape[1] <= 0 or arr.shape[2] <= 0:
                    stats["skipped_no_pixel_roi"] += 1
                    continue
                ref_shape = (arr.shape[1], arr.shape[2])
                try:
                    dem_arr, _ = _rio_mask_as_float(dem_src, geom, indexes=1)
                except Exception:
                    stats["skipped_no_pixel_roi"] += 1
                    continue
                dem_base = dem_arr[0] if dem_arr.ndim == 3 else dem_arr
                dem_ref = snow_mapping.align(dem_base.astype(np.float32), ref_shape)
                dem_feat, slope_feat, aspect_feat, incidence_feat, tpi_feat, roughness_feat = _compute_dem_features_safe(
                    dem_ref.astype(np.float32),
                    zenith_deg=float(snow_mapping.ZENITH),
                    azimuth_deg=float(snow_mapping.AZIMUTH),
                )
                b02, b03, b04, b08, b11 = [arr[i].astype(np.float32) for i in range(5)]
                feat = _stack_optical_features(
                    b02, b03, b04, b08, b11,
                    dem_feat, slope_feat, aspect_feat, incidence_feat,
                )
                # Take center 5×5
                feat_center = _take_center_pixels(feat, 5)
                ms, mc = _compute_month_sincos(month_asset.group_name)
                n_px = feat_center.shape[0] * feat_center.shape[1]
                month_sin = np.full((n_px, 1), ms, dtype=np.float32)
                month_cos = np.full((n_px, 1), mc, dtype=np.float32)

                flat = np.concatenate([feat_center.reshape(-1, feat_center.shape[-1]).astype(np.float32), month_sin, month_cos], axis=1)
                valid = np.all(np.isfinite(flat), axis=1)
                if not np.any(valid):
                    stats["skipped_no_pixel_roi"] += 1
                    continue
                vals = flat[valid]
                stats["pixels_before_cap"] += int(vals.shape[0])
                stats["pixels_after_cap"] += int(vals.shape[0])
                X_parts.append(vals)
                y_parts.append(np.full(vals.shape[0], int(label), dtype=np.int32))
                g_parts.append(np.full(vals.shape[0], group_key, dtype=object))
                r_parts.append(np.full(vals.shape[0], f"{month_asset.group_name}|roi|{_}", dtype=object))
                roi_cls_names.append(cls_name)
                cent = row.geometry.centroid
                roi_centroids.append((float(cent.x), float(cent.y)))
                stats["used_roi"] += 1

    elif model_kind == "sar":
        with rasterio.open(month_asset.sar_collocated_merged_tif) as sar_src, rasterio.open(dem_file) as dem_src:
            if roi_gdf.crs != sar_src.crs:
                roi_gdf = roi_gdf.to_crs(sar_src.crs)
            sar_band_map = snow_mapping.resolve_sar_vh_vv_band_indices(sar_src)
            vh_idx = int(sar_band_map["vh_band"])
            vv_idx = int(sar_band_map["vv_band"])

            for _, row in roi_gdf.iterrows():
                stats["total_roi"] += 1
                geom = row.geometry
                if geom is None or geom.is_empty:
                    stats["skipped_empty_roi"] += 1
                    continue
                cls_name = _normalize_class_name(row[class_field])
                label = class_map.get(cls_name)
                if label is None:
                    stats["skipped_unmapped_roi"] += 1
                    continue
                group_key = _roi_group_key(_, row)

                try:
                    arr, _ = _rio_mask_as_float(sar_src, geom, indexes=[vh_idx, vv_idx])
                except Exception:
                    stats["skipped_no_pixel_roi"] += 1
                    continue
                if arr.ndim == 2:
                    arr = arr[np.newaxis, :, :]
                if arr.shape[1] <= 0 or arr.shape[2] <= 0:
                    stats["skipped_no_pixel_roi"] += 1
                    continue
                ref_shape = (arr.shape[1], arr.shape[2])
                try:
                    dem_arr, _ = _rio_mask_as_float(dem_src, geom, indexes=1)
                except Exception:
                    stats["skipped_no_pixel_roi"] += 1
                    continue
                dem_base = dem_arr[0] if dem_arr.ndim == 3 else dem_arr
                dem_ref = snow_mapping.align(dem_base.astype(np.float32), ref_shape)
                dem_feat, slope_feat, aspect_feat, incidence_feat, tpi_feat, roughness_feat = _compute_dem_features_safe(
                    dem_ref.astype(np.float32),
                    zenith_deg=float(snow_mapping.ZENITH),
                    azimuth_deg=float(snow_mapping.AZIMUTH),
                )
                vh = arr[0].astype(np.float32)
                vv = arr[1].astype(np.float32)
                if apply_sar_filter:
                    vh, vv = snow_mapping.maybe_filter_sar_pair(
                        vh,
                        vv,
                        enabled=True,
                        window_size=snow_mapping.SAR_SPECKLE_WINDOW_SIZE,
                        values_are_db=snow_mapping.SAR_VALUES_ARE_DB,
                        context=f"train_{month_asset.group_name}",
                        log=False,
                    )
                feat = _stack_sar_features(vv, vh, dem_feat, slope_feat, aspect_feat,
                                           incidence_feat)
                feat_center = _take_center_pixels(feat, 5)
                ms, mc = _compute_month_sincos(month_asset.group_name)
                n_px = feat_center.shape[0] * feat_center.shape[1]
                month_sin = np.full((n_px, 1), ms, dtype=np.float32)
                month_cos = np.full((n_px, 1), mc, dtype=np.float32)

                flat = np.concatenate([feat_center.reshape(-1, feat_center.shape[-1]).astype(np.float32), month_sin, month_cos], axis=1)
                valid = np.all(np.isfinite(flat), axis=1)
                if not np.any(valid):
                    stats["skipped_no_pixel_roi"] += 1
                    continue
                vals = flat[valid]
                stats["pixels_before_cap"] += int(vals.shape[0])
                stats["pixels_after_cap"] += int(vals.shape[0])
                X_parts.append(vals)
                y_parts.append(np.full(vals.shape[0], int(label), dtype=np.int32))
                g_parts.append(np.full(vals.shape[0], group_key, dtype=object))
                r_parts.append(np.full(vals.shape[0], f"{month_asset.group_name}|roi|{_}", dtype=object))
                roi_cls_names.append(cls_name)
                cent = row.geometry.centroid
                roi_centroids.append((float(cent.x), float(cent.y)))
                stats["used_roi"] += 1

    else:
        with rasterio.open(month_asset.optical_stack_tif) as opt_src, rasterio.open(month_asset.sar_collocated_merged_tif) as sar_src, rasterio.open(dem_file) as dem_src:
            if opt_src.crs is None or sar_src.crs is None:
                raise RuntimeError(f"FULL model requires CRS on both optical and SAR rasters: {month_asset.group_name}")
            if roi_gdf.crs != opt_src.crs:
                roi_gdf = roi_gdf.to_crs(opt_src.crs)
            sar_band_map = snow_mapping.resolve_sar_vh_vv_band_indices(sar_src)
            vh_idx = int(sar_band_map["vh_band"])
            vv_idx = int(sar_band_map["vv_band"])

            for _, row in roi_gdf.iterrows():
                stats["total_roi"] += 1
                geom = row.geometry
                if geom is None or geom.is_empty:
                    stats["skipped_empty_roi"] += 1
                    continue
                cls_name = _normalize_class_name(row[class_field])
                label = class_map.get(cls_name)
                if label is None:
                    stats["skipped_unmapped_roi"] += 1
                    continue
                group_key = _roi_group_key(_, row)

                try:
                    opt_arr, _ = _rio_mask_as_float(opt_src, geom, indexes=[1, 2, 3, 4, 5])
                    sar_arr, _ = _rio_mask_as_float(sar_src, geom, indexes=[vh_idx, vv_idx])
                except Exception:
                    stats["skipped_no_pixel_roi"] += 1
                    continue

                if opt_arr.ndim == 2:
                    opt_arr = opt_arr[np.newaxis, :, :]
                if sar_arr.ndim == 2:
                    sar_arr = sar_arr[np.newaxis, :, :]
                if opt_arr.shape[1] <= 0 or opt_arr.shape[2] <= 0:
                    stats["skipped_no_pixel_roi"] += 1
                    continue

                ref_shape = (opt_arr.shape[1], opt_arr.shape[2])
                vh = snow_mapping.align(sar_arr[0].astype(np.float32), ref_shape)
                vv = snow_mapping.align(sar_arr[1].astype(np.float32), ref_shape)
                if apply_sar_filter:
                    vh, vv = snow_mapping.maybe_filter_sar_pair(
                        vh,
                        vv,
                        enabled=True,
                        window_size=snow_mapping.SAR_SPECKLE_WINDOW_SIZE,
                        values_are_db=snow_mapping.SAR_VALUES_ARE_DB,
                        context=f"train_{month_asset.group_name}",
                        log=False,
                    )

                try:
                    dem_arr, _ = _rio_mask_as_float(dem_src, geom, indexes=1)
                except Exception:
                    stats["skipped_no_pixel_roi"] += 1
                    continue
                dem_base = dem_arr[0] if dem_arr.ndim == 3 else dem_arr
                dem_ref = snow_mapping.align(dem_base.astype(np.float32), ref_shape)
                dem_feat, slope_feat, aspect_feat, incidence_feat, tpi_feat, roughness_feat = _compute_dem_features_safe(
                    dem_ref.astype(np.float32),
                    zenith_deg=float(snow_mapping.ZENITH),
                    azimuth_deg=float(snow_mapping.AZIMUTH),
                )

                b02, b03, b04, b08, b11 = [opt_arr[i].astype(np.float32) for i in range(5)]
                ndsi, _, _ = snow_mapping.compute_optical_indices(b03, b04, b08, b11)
                aspect_sin, aspect_cos = _compute_aspect_sincos(aspect_feat)
                diff = vv - vh
                dem_norm = _normalize_dem(dem_feat)
                feat = np.stack(
                    [
                        ndsi, b02, b03, b04,
                        dem_norm, b08, b11,
                        slope_feat, vv,
                        incidence_feat, diff, vh,
                        aspect_sin, aspect_cos,
                    ],
                    axis=-1,
                )
                feat_center = _take_center_pixels(feat, 5)
                ms, mc = _compute_month_sincos(month_asset.group_name)
                n_px = feat_center.shape[0] * feat_center.shape[1]
                month_sin = np.full((n_px, 1), ms, dtype=np.float32)
                month_cos = np.full((n_px, 1), mc, dtype=np.float32)

                flat = np.concatenate([feat_center.reshape(-1, feat_center.shape[-1]).astype(np.float32), month_sin, month_cos], axis=1)
                valid = np.all(np.isfinite(flat), axis=1)
                if not np.any(valid):
                    stats["skipped_no_pixel_roi"] += 1
                    continue
                vals = flat[valid]
                stats["pixels_before_cap"] += int(vals.shape[0])
                stats["pixels_after_cap"] += int(vals.shape[0])
                X_parts.append(vals)
                y_parts.append(np.full(vals.shape[0], int(label), dtype=np.int32))
                g_parts.append(np.full(vals.shape[0], group_key, dtype=object))
                r_parts.append(np.full(vals.shape[0], f"{month_asset.group_name}|roi|{_}", dtype=object))
                roi_cls_names.append(cls_name)
                cent = row.geometry.centroid
                roi_centroids.append((float(cent.x), float(cent.y)))
                stats["used_roi"] += 1

    # ==========  ROI cap: ≤120 snow + ≤120 non-snow (sub-class balanced) ==========
    if roi_cls_names and len(roi_cls_names) == len(X_parts) and len(roi_centroids) == len(X_parts):
        rng_cap = np.random.default_rng(42 + abs(hash(month_asset.group_name)) % 10000)
        snow_indices = []
        nonsnow_buckets: Dict[str, List[int]] = {}
        for i, (cn, yp) in enumerate(zip(roi_cls_names, y_parts)):
            lbl = int(yp[0]) if len(yp) > 0 else -1
            if lbl == 1:
                snow_indices.append(i)
            elif lbl == 0:
                cn_norm = _normalize_class_name(cn)
                nonsnow_buckets.setdefault(cn_norm, []).append(i)

        def _farthest_point_sample(candidates: List[int], n: int) -> List[int]:
            """Select up to n indices from candidates using farthest-point sampling for spatial diversity."""
            if len(candidates) <= n:
                return list(candidates)
            pts = np.array([roi_centroids[i] for i in candidates], dtype=np.float64)
            # Start from a random point
            selected = [candidates[int(rng_cap.integers(0, len(candidates)))]]
            selected_pts = [pts[candidates.index(selected[0])]]
            while len(selected) < n:
                # Distance from each remaining candidate to the closest selected point
                remaining = [i for i in candidates if i not in selected]
                if not remaining:
                    break
                r_pts = np.array([roi_centroids[i] for i in remaining], dtype=np.float64)
                dists = np.min(
                    np.sqrt(np.sum((r_pts[:, None, :] - np.array(selected_pts)[None, :, :]) ** 2, axis=2)),
                    axis=1,
                )
                best = remaining[int(np.argmax(dists))]
                selected.append(best)
                selected_pts.append(roi_centroids[best])
            return selected

        kept: List[int] = []

        # Snow: farthest-point sampling, ≤120
        if snow_indices:
            kept.extend(_farthest_point_sample(snow_indices, _ST_NEED_SNOW))

        # Non-snow: balance sub-classes first via round-robin, then spatial filter
        if nonsnow_buckets:
            sorted_buckets = sorted(nonsnow_buckets.items(), key=lambda kv: -len(kv[1]))
            bucket_idxs = [v.copy() for _, v in sorted_buckets]
            for idxs in bucket_idxs:
                rng_cap.shuffle(idxs)

            kept_nonsnow: List[int] = []
            ptrs = [0] * len(bucket_idxs)
            while len(kept_nonsnow) < _ST_NEED_NON_SNOW:
                any_left = False
                for bi in range(len(bucket_idxs)):
                    if ptrs[bi] < len(bucket_idxs[bi]):
                        kept_nonsnow.append(bucket_idxs[bi][ptrs[bi]])
                        ptrs[bi] += 1
                        any_left = True
                        if len(kept_nonsnow) >= _ST_NEED_NON_SNOW:
                            break
                if not any_left:
                    break
            # Spatial filter the round-robin selected non-snow
            kept_nonsnow = _farthest_point_sample(kept_nonsnow, _ST_NEED_NON_SNOW)
            kept.extend(kept_nonsnow)

        kept = sorted(set(kept))
        if kept:
            X_parts = [X_parts[i] for i in kept]
            y_parts = [y_parts[i] for i in kept]
            g_parts = [g_parts[i] for i in kept]
            r_parts = [r_parts[i] for i in kept]
            stats["used_roi"] = len(kept)
            stats["pixels_before_cap"] = sum(int(p.shape[0]) for p in X_parts)
            stats["pixels_after_cap"] = stats["pixels_before_cap"]

    if not X_parts:
        return None, None, None, None, stats

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int32)
    g = np.concatenate(g_parts).astype(object) if g_parts else np.array([], dtype=object)
    r = np.concatenate(r_parts).astype(object) if r_parts else np.array([], dtype=object)
    if g.shape[0] != y.shape[0] or r.shape[0] != y.shape[0]:
        raise RuntimeError(f"group/sample mismatch: g={g.shape[0]}, r={r.shape[0]}, y={y.shape[0]}")

    if int(max_pixels_per_group_class) > 0 and y.shape[0] > 0:
        cap = int(max_pixels_per_group_class)
        rng = np.random.default_rng(42)
        buckets: Dict[Tuple[str, int], List[int]] = {}
        for i, (gk, cls) in enumerate(zip(g.tolist(), y.tolist())):
            key = (str(gk), int(cls))
            if key not in buckets:
                buckets[key] = []
            buckets[key].append(int(i))
        keep_idx_parts: List[np.ndarray] = []
        for _, idxs in buckets.items():
            arr = np.asarray(idxs, dtype=np.int64)
            if arr.shape[0] > cap:
                arr = rng.choice(arr, size=cap, replace=False)
            keep_idx_parts.append(arr)
        if keep_idx_parts:
            keep = np.concatenate(keep_idx_parts).astype(np.int64)
            keep.sort()
            X = X[keep]
            y = y[keep]
            g = g[keep]
            r = r[keep]
        stats["pixels_after_group_class_cap"] = int(y.shape[0])
    else:
        stats["pixels_after_group_class_cap"] = int(y.shape[0])

    return X, y, g, r, stats


def _train_model_bundle(
    model_kind: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    rf_params_override: Optional[Dict[str, object]] = None,
) -> ModelBundle:
    if model_kind == "optical":
        feature_names = list(OPTICAL_FEATURE_NAMES)
        base_params = snow_mapping.get_rf_base_params("full")
    elif model_kind == "sar":
        feature_names = list(SAR_FEATURE_NAMES)
        base_params = snow_mapping.get_rf_base_params("sar")
    elif model_kind == "full":
        feature_names = list(FULL_FEATURE_NAMES)
        base_params = snow_mapping.get_rf_base_params("full")
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train)
    params = dict(base_params)
    if rf_params_override:
        params.update(dict(rf_params_override))
    params["random_state"] = 42
    params["class_weight"] = "balanced_subsample"
    model = RandomForestClassifier(**params)
    model.fit(Xs, y_train)

    class_ids = sorted(int(v) for v in np.unique(y_train))
    return ModelBundle(
        kind=model_kind,
        feature_names=feature_names,
        class_ids=class_ids,
        scaler=scaler,
        model=model,
    )


def _write_feature_importance_txt(model_kind: str, feature_names: List[str],
                                   importances: np.ndarray, out_path: str) -> str:
    """Write feature importance ranking as a formatted text file."""
    imp = np.asarray(importances, dtype=np.float64).reshape(-1)
    total = float(np.sum(imp))
    pct = (imp / total * 100.0) if total > 0 else np.zeros_like(imp)

    rows = []
    for i, name in enumerate(feature_names):
        rows.append((str(name), float(imp[i]), float(pct[i])))
    rows.sort(key=lambda r: r[1], reverse=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Feature Importance Report - Model: {model_kind.upper()}\n")
        f.write("=" * 60 + "\n")
        f.write(f"{'Rank':<6}{'Feature':<20}{'Importance':<16}{'Contribution %':<14}\n")
        f.write("-" * 60 + "\n")
        for rank, (name, val, contrib) in enumerate(rows, start=1):
            f.write(f"{rank:<6}{name:<20}{val:<16.10f}{contrib:<14.6f}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Total features: {len(rows)}\n")
    return out_path


def _compute_cls_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_ids: Sequence[int]) -> Dict[str, object]:
    y_true_i = np.asarray(y_true, dtype=np.int32)
    y_pred_i = np.asarray(y_pred, dtype=np.int32)
    rep = classification_report(
        y_true_i,
        y_pred_i,
        labels=[int(x) for x in class_ids],
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    return {
        "n_samples": int(y_true_i.shape[0]),
        "accuracy": float(accuracy_score(y_true_i, y_pred_i)),
        "kappa": float(cohen_kappa_score(y_true_i, y_pred_i, labels=[int(x) for x in class_ids])),
        "macro_f1": float(f1_score(y_true_i, y_pred_i, labels=[int(x) for x in class_ids], average="macro", zero_division=0)),
        "macro_precision": float(rep.get("macro avg", {}).get("precision", 0.0)),
        "macro_recall": float(rep.get("macro avg", {}).get("recall", 0.0)),
        "weighted_f1": float(rep.get("weighted avg", {}).get("f1-score", 0.0)),
        "report": rep,
    }


def _compute_binary_cls_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    snow_class_ids: Sequence[int],
) -> Dict[str, object]:
    yt = _to_binary_labels(y_true, snow_class_ids)
    yp = _to_binary_labels(y_pred, snow_class_ids)
    return _compute_cls_metrics(yt, yp, [BINARY_NON_SNOW_LABEL, BINARY_SNOW_LABEL])


def _safe_div(num: float, den: float) -> Optional[float]:
    if den == 0:
        return None
    return float(num) / float(den)


def _init_metric_accumulator(class_ids: Sequence[int]) -> Dict[str, Any]:
    uniq = sorted({int(v) for v in class_ids})
    return {
        "class_ids": uniq,
        "n_samples": 0,
        "n_correct": 0,
        "by_class": {
            int(cid): {
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "support": 0,
            }
            for cid in uniq
        },
    }


def _update_metric_accumulator(
    acc: Dict[str, Any],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    yt = np.asarray(y_true, dtype=np.int32).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int32).reshape(-1)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"y_true/y_pred length mismatch: {yt.shape[0]} vs {yp.shape[0]}")
    if yt.size == 0:
        return

    acc["n_samples"] = int(acc.get("n_samples", 0)) + int(yt.shape[0])
    acc["n_correct"] = int(acc.get("n_correct", 0)) + int(np.sum(yt == yp))

    by_class = dict(acc.get("by_class") or {})
    class_ids = list(acc.get("class_ids") or [])
    for cid in class_ids:
        c = int(cid)
        yt_c = (yt == c)
        yp_c = (yp == c)
        rec = by_class[c]
        rec["tp"] = int(rec.get("tp", 0)) + int(np.sum(yt_c & yp_c))
        rec["fp"] = int(rec.get("fp", 0)) + int(np.sum((~yt_c) & yp_c))
        rec["fn"] = int(rec.get("fn", 0)) + int(np.sum(yt_c & (~yp_c)))
        rec["support"] = int(rec.get("support", 0)) + int(np.sum(yt_c))
    acc["by_class"] = by_class


def _update_metric_accumulator_from_assessment(
    acc: Dict[str, Any],
    assessment_result: Dict[str, object],
) -> None:
    n_eval = int(assessment_result.get("n_eval_pixels") or 0)
    if n_eval <= 0:
        return
    acc["n_samples"] = int(acc.get("n_samples", 0)) + n_eval

    oa = assessment_result.get("overall_accuracy")
    if oa is not None:
        acc["n_correct"] = int(acc.get("n_correct", 0)) + int(round(float(oa) * n_eval))

    by_class = dict(acc.get("by_class") or {})
    class_ids = list(acc.get("class_ids") or [])
    for rec in list(assessment_result.get("class_metrics") or []):
        cid = int(rec.get("class_id"))
        if cid not in by_class:
            if cid not in class_ids:
                class_ids.append(cid)
            by_class[cid] = {"tp": 0, "fp": 0, "fn": 0, "support": 0}
        dst = by_class[cid]
        dst["tp"] = int(dst.get("tp", 0)) + int(rec.get("tp") or 0)
        dst["fp"] = int(dst.get("fp", 0)) + int(rec.get("fp") or 0)
        dst["fn"] = int(dst.get("fn", 0)) + int(rec.get("fn") or 0)
        dst["support"] = int(dst.get("support", 0)) + int(rec.get("support") or rec.get("support_pixels") or 0)
    acc["class_ids"] = sorted({int(x) for x in class_ids})
    acc["by_class"] = by_class


def _finalize_metric_accumulator(acc: Dict[str, Any]) -> Optional[Dict[str, object]]:
    n_samples = int(acc.get("n_samples") or 0)
    if n_samples <= 0:
        return None

    class_ids = [int(x) for x in list(acc.get("class_ids") or [])]
    by_class = dict(acc.get("by_class") or {})
    n_correct = int(acc.get("n_correct") or 0)

    class_metrics = []
    f1_vals = []
    prec_vals = []
    rec_vals = []
    iou_vals = []
    w_f1_num = 0.0
    w_f1_den = 0.0

    for cid in class_ids:
        rec = dict(by_class.get(cid) or {})
        tp = int(rec.get("tp") or 0)
        fp = int(rec.get("fp") or 0)
        fn = int(rec.get("fn") or 0)
        sup = int(rec.get("support") or 0)

        pa = _safe_div(tp, tp + fn)
        ua = _safe_div(tp, tp + fp)
        iou = _safe_div(tp, tp + fp + fn)
        f1 = _safe_div(2 * tp, 2 * tp + fp + fn)

        pa_v = float(pa) if pa is not None else 0.0
        ua_v = float(ua) if ua is not None else 0.0
        iou_v = float(iou) if iou is not None else 0.0
        f1_v = float(f1) if f1 is not None else 0.0

        rec_vals.append(pa_v)
        prec_vals.append(ua_v)
        iou_vals.append(iou_v)
        f1_vals.append(f1_v)
        w_f1_num += f1_v * float(sup)
        w_f1_den += float(sup)

        class_metrics.append(
            {
                "class_id": int(cid),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "support": sup,
                "pa_recall": pa,
                "ua_precision": ua,
                "iou": iou,
                "f1": f1,
            }
        )

    oa = _safe_div(n_correct, n_samples)
    macro_precision = float(np.mean(prec_vals)) if prec_vals else None
    macro_recall = float(np.mean(rec_vals)) if rec_vals else None
    macro_f1 = float(np.mean(f1_vals)) if f1_vals else None
    macro_iou = float(np.mean(iou_vals)) if iou_vals else None
    weighted_f1 = _safe_div(w_f1_num, w_f1_den)

    rows = [int((by_class.get(cid) or {}).get("support") or 0) for cid in class_ids]
    cols = [
        int((by_class.get(cid) or {}).get("tp") or 0) + int((by_class.get(cid) or {}).get("fp") or 0)
        for cid in class_ids
    ]
    pe_num = float(sum(r * c for r, c in zip(rows, cols)))
    pe = (pe_num / float(n_samples * n_samples)) if n_samples > 0 else None
    if pe is None or pe >= 1.0:
        kappa = None
    else:
        kappa = _safe_div((float(oa) if oa is not None else 0.0) - pe, 1.0 - pe)

    return {
        "n_samples": int(n_samples),
        "n_eval_pixels": int(n_samples),
        "overall_accuracy": oa,
        "accuracy": oa,
        "kappa": kappa,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_iou": macro_iou,
        "class_metrics": class_metrics,
    }


def _subsample_xy_stratified(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    if max_samples <= 0 or X.shape[0] <= max_samples:
        return X, y
    rng = np.random.default_rng(seed)
    y_i = np.asarray(y, dtype=np.int32).reshape(-1)
    idx_parts = []
    cls_vals, cls_counts = np.unique(y_i, return_counts=True)
    total = int(y_i.shape[0])
    remain = int(max_samples)
    for i, (cls, cnt) in enumerate(zip(cls_vals, cls_counts)):
        cls_idx = np.where(y_i == int(cls))[0]
        if i == len(cls_vals) - 1:
            take = min(len(cls_idx), remain)
        else:
            ratio = float(cnt) / float(total) if total > 0 else 0.0
            take = max(1, int(round(ratio * max_samples)))
            take = min(take, len(cls_idx), remain)
        if take > 0:
            idx_parts.append(rng.choice(cls_idx, size=take, replace=False))
            remain -= take
        if remain <= 0:
            break
    if not idx_parts:
        return X, y
    idx = np.concatenate(idx_parts)
    rng.shuffle(idx)
    return X[idx], y_i[idx]


def _subsample_indices_stratified(
    y: np.ndarray,
    max_samples: int,
    seed: int = 42,
) -> np.ndarray:
    y_i = np.asarray(y, dtype=np.int32).reshape(-1)
    n = int(y_i.shape[0])
    if max_samples <= 0 or n <= max_samples:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    idx_parts = []
    cls_vals, cls_counts = np.unique(y_i, return_counts=True)
    remain = int(max_samples)
    for i, (cls, cnt) in enumerate(zip(cls_vals, cls_counts)):
        cls_idx = np.where(y_i == int(cls))[0]
        if i == len(cls_vals) - 1:
            take = min(len(cls_idx), remain)
        else:
            ratio = float(cnt) / float(n) if n > 0 else 0.0
            take = max(1, int(round(ratio * max_samples)))
            take = min(take, len(cls_idx), remain)
        if take > 0:
            idx_parts.append(rng.choice(cls_idx, size=take, replace=False))
            remain -= take
        if remain <= 0:
            break
    if not idx_parts:
        return np.arange(n, dtype=np.int64)
    idx = np.concatenate(idx_parts).astype(np.int64)
    rng.shuffle(idx)
    return idx


def _rf_search_kind(model_kind: str) -> str:
    if model_kind == "sar":
        return "sar"
    if model_kind in {"optical", "full"}:
        return "full"
    raise ValueError(f"Unknown model_kind: {model_kind}")


def _rf_class_count_stats(y_values: Optional[np.ndarray]) -> Tuple[int, int, Counter]:
    if y_values is None:
        return 0, 0, Counter()
    y_arr = np.asarray(y_values, dtype=np.int32).reshape(-1)
    counts = Counter(int(v) for v in y_arr.tolist())
    n_samples = int(y_arr.shape[0])
    min_class_count = int(min(counts.values())) if counts else 0
    return n_samples, min_class_count, counts


def _get_adaptive_rf_search_space(model_kind: str, y_values: Optional[np.ndarray]) -> Dict[str, object]:
    kind = _rf_search_kind(model_kind)
    n_samples, min_class_count, counts = _rf_class_count_stats(y_values)
    n_eff = max(1, int(n_samples))
    min_cls_eff = max(1, int(min_class_count) if int(min_class_count) > 0 else n_eff)

    if kind == "full":
        leaf_min = max(50, int(np.floor(0.005 * n_eff)))
        leaf_max = min(
            300,
            int(np.floor(0.03 * n_eff)),
            int(np.floor(0.15 * min_cls_eff)),
        )
        leaf_max = max(leaf_min, leaf_max)
        return {
            "kind": kind,
            "n_samples": int(n_samples),
            "class_counts": {str(int(k)): int(v) for k, v in counts.items()},
            "min_class_count": int(min_class_count),
            "n_estimators_range": [100, 300],
            "max_depth_range": [5, 12],
            "min_samples_leaf_range": [int(leaf_min), int(leaf_max)],
            "min_samples_split_factor_range": [2.0, 5.0],
            "max_features_float_range": [0.30, 0.60],
            "max_leaf_nodes_range": [20, 200],
            "max_samples_range": [0.30, 0.80],
        }

    leaf_min = max(64, int(np.floor(0.006 * n_eff)))
    leaf_max = min(
        400,
        int(np.floor(0.04 * n_eff)),
        int(np.floor(0.15 * min_cls_eff)),
    )
    leaf_max = max(leaf_min, leaf_max)
    return {
        "kind": kind,
        "n_samples": int(n_samples),
        "class_counts": {str(int(k)): int(v) for k, v in counts.items()},
        "min_class_count": int(min_class_count),
        "n_estimators_range": [100, 300],
        "max_depth_range": [5, 12],
        "min_samples_leaf_range": [int(leaf_min), int(leaf_max)],
        "min_samples_split_factor_range": [2.0, 5.0],
        "max_features_float_range": [0.30, 0.60],
        "max_leaf_nodes_range": [20, 200],
        "max_samples_range": [0.30, 0.80],
    }


def _rf_candidate_base_params(model_kind: str) -> Dict[str, object]:
    params = dict(snow_mapping.get_rf_base_params(_rf_search_kind(model_kind)))
    params["class_weight"] = "balanced_subsample"
    params["n_jobs"] = -1
    params.pop("random_state", None)
    return params


def _rf_midpoint_candidate(model_kind: str, search_space: Dict[str, object]) -> Dict[str, object]:
    params = _rf_candidate_base_params(model_kind)
    n0, n1 = [int(v) for v in search_space["n_estimators_range"]]
    d0, d1 = [int(v) for v in search_space["max_depth_range"]]
    l0, l1 = [int(v) for v in search_space["min_samples_leaf_range"]]
    leaf = int(round((l0 + l1) / 2.0))
    params.update(
        {
            "n_estimators": int(round((n0 + n1) / 2.0 / 10.0) * 10),
            "max_depth": int(round((d0 + d1) / 2.0)),
            "min_samples_leaf": int(leaf),
            "min_samples_split": int(max(2 * leaf, 2)),
            "max_features": 0.45,
            "max_leaf_nodes": int(round((search_space.get("max_leaf_nodes_range", [50, 100])[0] + search_space.get("max_leaf_nodes_range", [50, 100])[1]) / 2.0)),
            "max_samples": float(round((search_space.get("max_samples_range", [0.5, 0.7])[0] + search_space.get("max_samples_range", [0.5, 0.7])[1]) / 2.0, 2)),
            "bootstrap": True,
        }
    )
    return params


def _sample_rf_params_from_space(
    model_kind: str,
    search_space: Dict[str, object],
    rng: np.random.RandomState,
) -> Dict[str, object]:
    params = _rf_candidate_base_params(model_kind)
    n0, n1 = [int(v) for v in search_space["n_estimators_range"]]
    d0, d1 = [int(v) for v in search_space["max_depth_range"]]
    l0, l1 = [int(v) for v in search_space["min_samples_leaf_range"]]
    f0, f1 = [float(v) for v in search_space["min_samples_split_factor_range"]]
    mf0, mf1 = [float(v) for v in search_space["max_features_float_range"]]
    ln0, ln1 = [int(v) for v in search_space.get("max_leaf_nodes_range", [50, 150])]
    ms0, ms1 = [float(v) for v in search_space.get("max_samples_range", [0.5, 0.8])]

    leaf = int(rng.randint(l0, l1 + 1))
    split_factor = float(rng.uniform(f0, f1))
    max_features = float(np.round(rng.uniform(mf0, mf1), 3))
    # max_leaf_nodes: None (unlimited) or a specific limit; 50% chance of None
    max_leaf_nodes = None if rng.randint(0, 2) == 0 else int(rng.randint(ln0, ln1 + 1))
    max_samples = float(np.round(rng.uniform(ms0, ms1), 2))

    params.update(
        {
            "n_estimators": int(rng.randint(int(np.ceil(n0 / 10)), int(np.floor(n1 / 10)) + 1) * 10),
            "max_depth": int(rng.randint(d0, d1 + 1)),
            "min_samples_leaf": int(leaf),
            "min_samples_split": int(max(2 * leaf, np.ceil(leaf * split_factor))),
            "max_features": max_features,
            "max_leaf_nodes": max_leaf_nodes,
            "max_samples": max_samples,
            "bootstrap": True,
        }
    )
    return params


def _build_adaptive_rf_candidates(
    model_kind: str,
    y_values: np.ndarray,
    n_random: int,
    seed: int,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    search_space = _get_adaptive_rf_search_space(model_kind, y_values)
    rng = np.random.RandomState(int(seed))
    candidates = [_rf_midpoint_candidate(model_kind, search_space)]
    seen = {tuple(sorted((k, str(v)) for k, v in candidates[0].items()))}
    attempts = 0
    target = max(1, int(n_random)) + 1
    max_attempts = max(100, int(n_random) * 20)
    while len(candidates) < target and attempts < max_attempts:
        attempts += 1
        cand = _sample_rf_params_from_space(model_kind, search_space, rng)
        key = tuple(sorted((k, str(v)) for k, v in cand.items()))
        if key in seen:
            continue
        seen.add(key)
        candidates.append(cand)
    return candidates, search_space


def _log_adaptive_rf_space(
    model_kind: str,
    label: str,
    search_space: Dict[str, object],
    n_candidates: int,
    split_name: Optional[str] = None,
    n_splits: Optional[int] = None,
) -> None:
    split_text = ""
    if split_name:
        split_text = f" | splitter={split_name}"
        if n_splits is not None:
            split_text += f", folds={int(n_splits)}"
    LOGGER.info(
        "[model=%s][%s] adaptive_space: N=%s, min_class=%s, max_depth=%s, leaf=%s, "
        "split_factor=%s, max_features=%s, max_leaf_nodes=%s, max_samples=%s, candidates=%d%s",
        model_kind,
        label,
        search_space.get("n_samples"),
        search_space.get("min_class_count"),
        search_space.get("max_depth_range"),
        search_space.get("min_samples_leaf_range"),
        search_space.get("min_samples_split_factor_range"),
        search_space.get("max_features_float_range"),
        search_space.get("max_leaf_nodes_range"),
        search_space.get("max_samples_range"),
        int(n_candidates),
        split_text,
    )


def _tune_rf_params_with_val(
    model_kind: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_ids: Sequence[int],
    n_iter: int,
    max_train_samples: int,
    max_val_samples: int,
    binary_snow_class_ids: Optional[Sequence[int]] = None,
    random_state: int = 42,
) -> Tuple[Optional[Dict[str, object]], List[Dict[str, object]]]:
    if n_iter <= 0:
        return None, []
    if X_train.shape[0] <= 0 or X_val.shape[0] <= 0:
        return None, []

    Xtr_s, ytr_s = _subsample_xy_stratified(X_train, y_train, int(max_train_samples), seed=random_state)
    Xva_s, yva_s = _subsample_xy_stratified(X_val, y_val, int(max_val_samples), seed=random_state + 7)

    sampled, search_space = _build_adaptive_rf_candidates(
        model_kind=model_kind,
        y_values=ytr_s,
        n_random=int(n_iter),
        seed=int(random_state),
    )
    _log_adaptive_rf_space(model_kind, "tune-val", search_space, len(sampled))
    trials: List[Dict[str, object]] = []
    best_params = None
    best_macro_f1 = -1.0
    best_acc = -1.0

    for i, cand in enumerate(sampled, start=1):
        bundle = _train_model_bundle(
            model_kind=model_kind,
            X_train=Xtr_s,
            y_train=ytr_s,
            rf_params_override=dict(cand),
        )
        yp = bundle.model.predict(bundle.scaler.transform(Xva_s))
        if binary_snow_class_ids:
            m = _compute_binary_cls_metrics(yva_s, yp, binary_snow_class_ids)
        else:
            m = _compute_cls_metrics(yva_s, yp, class_ids)
        macro_f1 = float(m.get("macro_f1") or 0.0)
        acc = float(m.get("accuracy") or 0.0)
        trials.append(
            {
                "iter": i,
                "params": dict(cand),
                "n_train": int(Xtr_s.shape[0]),
                "n_val": int(Xva_s.shape[0]),
                "accuracy": acc,
                "macro_f1": macro_f1,
            }
        )
        if (macro_f1 > best_macro_f1) or (macro_f1 == best_macro_f1 and acc > best_acc):
            best_macro_f1 = macro_f1
            best_acc = acc
            best_params = dict(cand)
        LOGGER.info(
            "[model=%s][tune] iter=%d/%d acc=%.4f macro_f1=%.4f params=%s",
            model_kind,
            i,
            len(sampled),
            acc,
            macro_f1,
            cand,
        )
    return best_params, trials


def _split_class_coverage_ok(
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    required_classes: Sequence[int],
    min_fold_class_coverage: float = 1.0,
) -> Tuple[bool, Dict[str, object]]:
    cov_thr = max(0.0, min(1.0, float(min_fold_class_coverage)))
    req = [int(c) for c in sorted(set(required_classes))]
    if not req:
        return True, {"required_classes": [], "folds": []}

    y_i = np.asarray(y, dtype=np.int32).reshape(-1)
    fold_infos = []
    ok_all = True
    min_ratio = 1.0
    for fi, (_, va_idx) in enumerate(splits, start=1):
        yv = y_i[va_idx]
        present = set(int(v) for v in np.unique(yv).tolist())
        hit = [c for c in req if c in present]
        ratio = float(len(hit)) / float(len(req))
        miss = [c for c in req if c not in present]
        min_ratio = min(min_ratio, ratio)
        fold_ok = ratio >= cov_thr
        if not fold_ok:
            ok_all = False
        fold_infos.append(
            {
                "fold": int(fi),
                "n_val": int(len(va_idx)),
                "coverage_ratio": float(ratio),
                "missing_classes": miss,
                "present_classes": sorted(list(present)),
                "required_classes": req,
            }
        )
    return ok_all, {
        "required_classes": req,
        "min_fold_coverage_ratio": float(min_ratio),
        "folds": fold_infos,
    }


def _build_cv_splits(
    y: np.ndarray,
    groups: Optional[np.ndarray],
    n_splits: int,
    seed: int,
    class_ids: Optional[Sequence[int]] = None,
    min_fold_class_coverage: float = 1.0,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], str, Dict[str, object]]:
    cov_thr = max(0.0, min(1.0, float(min_fold_class_coverage)))
    y_i = np.asarray(y, dtype=np.int32).reshape(-1)
    n = int(y_i.shape[0])
    if n <= 1:
        return [], "none", {"reason": "too_few_samples"}

    if class_ids is None:
        base_required = sorted(int(v) for v in np.unique(y_i))
    else:
        ys = set(int(v) for v in np.unique(y_i).tolist())
        base_required = sorted(int(c) for c in class_ids if int(c) in ys)
    if len(base_required) < 2:
        return [], "none", {"reason": "less_than_two_classes_in_train"}

    if groups is not None:
        g = np.asarray(groups).reshape(-1)
        unique_groups = np.unique(g)
        if unique_groups.size >= 2:
            g_splits_start = min(int(n_splits), int(unique_groups.size))
            # When k == number of unique groups, manually build one-per-fold
            # (GroupKFold's internal assignment can leave some folds empty at k=n).
            if int(n_splits) == int(unique_groups.size):
                splits: List[Tuple[np.ndarray, np.ndarray]] = []
                for gv in unique_groups:
                    va_idx = np.where(g == gv)[0]
                    tr_idx = np.where(g != gv)[0]
                    splits.append((tr_idx.astype(np.int64), va_idx.astype(np.int64)))
                ok, detail = _split_class_coverage_ok(
                    y=y_i, splits=splits, required_classes=base_required,
                    min_fold_class_coverage=cov_thr,
                )
                if ok:
                    detail.update({"selected_n_splits": int(unique_groups.size)})
                    return splits, f"one_month_per_fold_k{int(unique_groups.size)}", detail
            if int(n_splits) < int(unique_groups.size) and StratifiedGroupKFold is not None:
                for g_splits in range(g_splits_start, 1, -1):
                    req = [c for c in base_required if int(np.sum(y_i == c)) >= int(g_splits)]
                    if len(req) < 2:
                        continue
                    splitter = StratifiedGroupKFold(
                        n_splits=int(g_splits),
                        shuffle=True,
                        random_state=int(seed),
                    )
                    splits = list(splitter.split(np.zeros(n, dtype=np.uint8), y_i, g))
                    if not splits:
                        continue
                    ok, detail = _split_class_coverage_ok(
                        y=y_i,
                        splits=splits,
                        required_classes=req,
                        min_fold_class_coverage=cov_thr,
                    )
                    if ok:
                        detail.update({"selected_n_splits": int(g_splits)})
                        return splits, f"stratified_group_kfold_k{int(g_splits)}", detail
            for g_splits in range(g_splits_start, 1, -1):
                req = [c for c in base_required if int(np.sum(y_i == c)) >= int(g_splits)]
                if len(req) < 2:
                    continue
                splitter = GroupKFold(n_splits=int(g_splits))
                splits = list(splitter.split(np.zeros(n, dtype=np.uint8), y_i, g))
                if not splits:
                    continue
                ok, detail = _split_class_coverage_ok(
                    y=y_i,
                    splits=splits,
                    required_classes=req,
                    min_fold_class_coverage=cov_thr,
                )
                if ok:
                    detail.update({"selected_n_splits": int(g_splits)})
                    tag = "group_kfold_k" if int(g_splits) < int(unique_groups.size) else f"leave_one_month_out_{int(g_splits)}"
                    return splits, tag, detail

    cls_vals, cls_counts = np.unique(y_i, return_counts=True)
    if cls_vals.size < 2:
        return [], "none", {"reason": "less_than_two_classes_in_train"}
    s_splits_start = min(int(n_splits), int(np.min(cls_counts)))
    for s_splits in range(s_splits_start, 1, -1):
        req = [c for c in base_required if int(np.sum(y_i == c)) >= int(s_splits)]
        if len(req) < 2:
            continue
        splitter = StratifiedKFold(n_splits=int(s_splits), shuffle=True, random_state=int(seed))
        splits = list(splitter.split(np.zeros(n, dtype=np.uint8), y_i))
        if not splits:
            continue
        ok, detail = _split_class_coverage_ok(
            y=y_i,
            splits=splits,
            required_classes=req,
            min_fold_class_coverage=cov_thr,
        )
        if ok:
            detail.update({"selected_n_splits": int(s_splits)})
            return splits, f"stratified_kfold_k{int(s_splits)}", detail
    return [], "none", {"reason": "no_split_satisfies_class_coverage", "base_required_classes": base_required}


def _tune_rf_params_with_kfold(
    model_kind: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: Optional[np.ndarray],
    class_ids: Sequence[int],
    n_iter: int,
    n_splits: int,
    inner_splits: Optional[int],
    max_samples: int,
    min_fold_class_coverage: float,
    binary_snow_class_ids: Optional[Sequence[int]] = None,
    random_state: int = 42,
    roi_groups: Optional[np.ndarray] = None,
) -> Tuple[Optional[Dict[str, object]], List[Dict[str, object]], Optional[Dict[str, object]]]:
    if n_iter <= 0:
        return None, [], None
    if X_train.shape[0] <= 1:
        return None, [], None

    sub_idx = _subsample_indices_stratified(y_train, int(max_samples), seed=random_state)
    Xs = X_train[sub_idx].astype(np.float32)
    ys = np.asarray(y_train, dtype=np.int32)[sub_idx]
    gs = (np.asarray(groups)[sub_idx] if groups is not None else None)
    rs = (np.asarray(roi_groups)[sub_idx] if roi_groups is not None else None)
    ys_eval = _to_binary_labels(ys, binary_snow_class_ids) if binary_snow_class_ids else ys
    eval_class_ids = [BINARY_NON_SNOW_LABEL, BINARY_SNOW_LABEL] if binary_snow_class_ids else list(class_ids)
    outer_n_splits = int(n_splits)
    inner_n_splits = int(inner_splits) if inner_splits is not None else int(n_splits)

    outer_splits, outer_split_mode, outer_split_detail = _build_cv_splits(
        ys_eval,
        gs,
        n_splits=outer_n_splits,
        seed=int(random_state),
        class_ids=eval_class_ids,
        min_fold_class_coverage=float(min_fold_class_coverage),
    )
    if len(outer_splits) < 2:
        LOGGER.warning("[model=%s][tune] skip nested kfold: insufficient splitable samples. detail=%s", model_kind, outer_split_detail)
        return None, [], None

    sampled, search_space = _build_adaptive_rf_candidates(
        model_kind=model_kind,
        y_values=ys,
        n_random=int(n_iter),
        seed=int(random_state),
    )
    if not sampled:
        return None, [], None
    _log_adaptive_rf_space(
        model_kind=model_kind,
        label="nested-kfold",
        search_space=search_space,
        n_candidates=len(sampled),
        split_name=outer_split_mode,
        n_splits=len(outer_splits),
    )

    def _eval_params_on_splits(
        X_in: np.ndarray,
        y_in: np.ndarray,
        splits_in: Sequence[Tuple[np.ndarray, np.ndarray]],
        cand: Dict[str, object],
    ) -> Tuple[float, float]:
        fold_acc = []
        fold_f1 = []
        for tr_idx, va_idx in splits_in:
            bundle = _train_model_bundle(
                model_kind=model_kind,
                X_train=X_in[tr_idx],
                y_train=y_in[tr_idx],
                rf_params_override=dict(cand),
            )
            yp = bundle.model.predict(bundle.scaler.transform(X_in[va_idx]))
            if binary_snow_class_ids:
                m = _compute_binary_cls_metrics(y_in[va_idx], yp, binary_snow_class_ids)
            else:
                m = _compute_cls_metrics(y_in[va_idx], yp, class_ids)
            fold_acc.append(float(m.get("accuracy") or 0.0))
            fold_f1.append(float(m.get("macro_f1") or 0.0))
        return (
            float(np.mean(fold_acc)) if fold_acc else 0.0,
            float(np.mean(fold_f1)) if fold_f1 else 0.0,
        )

    trials: List[Dict[str, object]] = []
    outer_fold_metrics: List[Dict[str, object]] = []
    oof_pred = np.full(ys.shape[0], -9999, dtype=np.int32)

    for outer_i, (outer_tr_idx, outer_va_idx) in enumerate(outer_splits, start=1):
        X_outer_train = Xs[outer_tr_idx]
        y_outer_train = ys[outer_tr_idx]
        y_outer_train_eval = ys_eval[outer_tr_idx]
        g_outer_train = gs[outer_tr_idx] if gs is not None else None

        inner_splits, inner_split_mode, inner_split_detail = _build_cv_splits(
            y_outer_train_eval,
            g_outer_train,
            n_splits=inner_n_splits,
            seed=int(random_state) + int(outer_i) * 101,
            class_ids=eval_class_ids,
            min_fold_class_coverage=float(min_fold_class_coverage),
        )

        best_params_outer = dict(sampled[0])
        best_acc_outer = -1.0
        best_f1_outer = -1.0
        inner_trials = []

        if len(inner_splits) >= 2:
            for cand_i, cand in enumerate(sampled, start=1):
                mean_acc, mean_f1 = _eval_params_on_splits(
                    X_in=X_outer_train,
                    y_in=y_outer_train,
                    splits_in=inner_splits,
                    cand=dict(cand),
                )
                inner_trials.append(
                    {
                        "iter": int(cand_i),
                        "params": dict(cand),
                        "cv_accuracy": float(mean_acc),
                        "cv_macro_f1": float(mean_f1),
                    }
                )
                if (mean_f1 > best_f1_outer) or (mean_f1 == best_f1_outer and mean_acc > best_acc_outer):
                    best_f1_outer = float(mean_f1)
                    best_acc_outer = float(mean_acc)
                    best_params_outer = dict(cand)
                LOGGER.info(
                    "[model=%s][nested-kfold][inner outer=%d] iter=%d/%d cv_acc=%.4f cv_macro_f1=%.4f",
                    model_kind,
                    outer_i,
                    cand_i,
                    len(sampled),
                    float(mean_acc),
                    float(mean_f1),
                )
            trials.append(
                {
                    "phase": "inner_search",
                    "outer_fold": int(outer_i),
                    "split_mode": inner_split_mode,
                    "n_splits": int(len(inner_splits)),
                    "split_detail": inner_split_detail,
                    "best_params": dict(best_params_outer),
                    "best_cv_accuracy": float(best_acc_outer),
                    "best_cv_macro_f1": float(best_f1_outer),
                    "candidates": inner_trials,
                }
            )
        else:
            trials.append(
                {
                    "phase": "inner_search_skipped",
                    "outer_fold": int(outer_i),
                    "reason": "insufficient_inner_splits",
                    "split_detail": inner_split_detail,
                    "fallback_params": dict(best_params_outer),
                }
            )

        bundle_outer = _train_model_bundle(
            model_kind=model_kind,
            X_train=X_outer_train,
            y_train=y_outer_train,
            rf_params_override=dict(best_params_outer),
        )
        yp_outer = bundle_outer.model.predict(bundle_outer.scaler.transform(Xs[outer_va_idx])).astype(np.int32)
        oof_pred[outer_va_idx] = yp_outer
        if binary_snow_class_ids:
            outer_metric = _compute_binary_cls_metrics(ys[outer_va_idx], yp_outer, binary_snow_class_ids)
        else:
            outer_metric = _compute_cls_metrics(ys[outer_va_idx], yp_outer, class_ids)
        outer_fold_metrics.append(
            {
                "outer_fold": int(outer_i),
                "n_val": int(len(outer_va_idx)),
                "accuracy": float(outer_metric.get("accuracy") or 0.0),
                "macro_f1": float(outer_metric.get("macro_f1") or 0.0),
                "best_params": dict(best_params_outer),
            }
        )
        LOGGER.info(
            "[model=%s][nested-kfold][outer=%d/%d] val_acc=%.4f val_macro_f1=%.4f",
            model_kind,
            outer_i,
            len(outer_splits),
            float(outer_metric.get("accuracy") or 0.0),
            float(outer_metric.get("macro_f1") or 0.0),
        )

    valid = oof_pred != -9999
    if not np.any(valid):
        return None, trials, None

    y_true_cv = ys[valid]
    y_pred_cv = oof_pred[valid]
    if binary_snow_class_ids:
        cv_overall = _compute_binary_cls_metrics(y_true_cv, y_pred_cv, binary_snow_class_ids)
    else:
        cv_overall = _compute_cls_metrics(y_true_cv, y_pred_cv, class_ids)

    per_group = {}
    cv_group_level = None
    # 逐月 per_group (use gs — CV split month groups)
    if gs is not None:
        g_valid = np.asarray(gs)[valid]
        uniq = np.unique(g_valid)
        for gv in uniq:
            mask = g_valid == gv
            if not np.any(mask):
                continue
            if binary_snow_class_ids:
                per_group[str(int(gv))] = _compute_binary_cls_metrics(y_true_cv[mask], y_pred_cv[mask], binary_snow_class_ids)
            else:
                per_group[str(int(gv))] = _compute_cls_metrics(y_true_cv[mask], y_pred_cv[mask], class_ids)
    # ROI-level majority-vote accuracy (each ROI = 1 vote — independent of CV split grouping)
    if rs is not None:
        r_valid = np.asarray(rs)[valid]
        r_uniq = np.unique(r_valid)
        if len(r_uniq) >= 2:
            r_gt_maj, r_pr_maj = [], []
            for rv in r_uniq:
                m = r_valid == rv
                yt_r = y_true_cv[m]; yp_r = y_pred_cv[m]
                r_gt_maj.append(int(np.bincount(yt_r).argmax()))
                r_pr_maj.append(int(np.bincount(yp_r).argmax()))
            r_gt_a = np.array(r_gt_maj, dtype=np.int32)
            r_pr_a = np.array(r_pr_maj, dtype=np.int32)
            cv_group_level = {
                "level": "roi",
                "n_rois": int(len(r_uniq)),
                "overall_accuracy": float(np.mean(r_gt_a == r_pr_a)),
                "macro_f1": float(f1_score(r_gt_a, r_pr_a, labels=eval_class_ids, average="macro", zero_division=0)),
                "note": "Majority-vote per ROI polygon. Each ROI contributes 1 vote, mitigating inflated pixel-level OA from spatial autocorrelation within large ROIs.",
            }

    # Final parameter selection on full training pool using group-aware CV (after outer evaluation).
    final_splits, final_split_mode, final_split_detail = _build_cv_splits(
        ys_eval,
        gs,
        n_splits=inner_n_splits,
        seed=int(random_state) + 1313,
        class_ids=eval_class_ids,
        min_fold_class_coverage=float(min_fold_class_coverage),
    )
    best_params_final = dict(sampled[0])
    best_acc_final = -1.0
    best_f1_final = -1.0
    final_trials = []
    if len(final_splits) >= 2:
        for cand_i, cand in enumerate(sampled, start=1):
            mean_acc, mean_f1 = _eval_params_on_splits(
                X_in=Xs,
                y_in=ys,
                splits_in=final_splits,
                cand=dict(cand),
            )
            final_trials.append(
                {
                    "iter": int(cand_i),
                    "params": dict(cand),
                    "cv_accuracy": float(mean_acc),
                    "cv_macro_f1": float(mean_f1),
                }
            )
            LOGGER.info(
                "[model=%s][tune-kfold-final] iter=%d/%d split=%s folds=%d cv_acc=%.4f cv_macro_f1=%.4f params=%s",
                model_kind,
                cand_i,
                len(sampled),
                final_split_mode,
                len(final_splits),
                float(mean_acc),
                float(mean_f1),
                cand,
            )
            if (mean_f1 > best_f1_final) or (mean_f1 == best_f1_final and mean_acc > best_acc_final):
                best_f1_final = float(mean_f1)
                best_acc_final = float(mean_acc)
                best_params_final = dict(cand)
    else:
        final_trials.append(
            {
                "iter": 1,
                "params": dict(best_params_final),
                "cv_accuracy": None,
                "cv_macro_f1": None,
                "note": "final_param_selection_fallback_no_split",
            }
        )

    trials.append(
        {
            "phase": "final_full_cv_selection",
            "split_mode": final_split_mode,
            "n_splits": int(len(final_splits)),
            "split_detail": final_split_detail,
            "best_params": dict(best_params_final),
            "best_cv_accuracy": (None if best_acc_final < 0 else float(best_acc_final)),
            "best_cv_macro_f1": (None if best_f1_final < 0 else float(best_f1_final)),
            "candidates": final_trials,
        }
    )

    # Per-month equal-weight metrics (each month 1 vote, unlike pixel-level OA weighted by sample count)
    per_month_oa_vals = [float(v.get("accuracy") or 0.0) for v in per_group.values()]
    per_month_mf1_vals = [float(v.get("macro_f1") or 0.0) for v in per_group.values()]
    per_month_kappa_vals = [float(v.get("kappa") or 0.0) for v in per_group.values()]
    per_month_stats = None
    if per_month_oa_vals:
        per_month_stats = {
            "n_months": len(per_month_oa_vals),
            "oa_mean": float(np.mean(per_month_oa_vals)),
            "oa_std": float(np.std(per_month_oa_vals, ddof=1)),
            "oa_min": float(np.min(per_month_oa_vals)),
            "oa_max": float(np.max(per_month_oa_vals)),
            "mf1_mean": float(np.mean(per_month_mf1_vals)),
            "mf1_std": float(np.std(per_month_mf1_vals, ddof=1)),
            "kappa_mean": float(np.mean(per_month_kappa_vals)),
            "kappa_std": float(np.std(per_month_kappa_vals, ddof=1)),
            "note": "Equal-weight per-month mean (each month 1 vote). Unaffected by unequal monthly sample sizes.",
        }

    cv_metrics = {
        "source": "nested_kfold_from_train",
        "split_mode": outer_split_mode,
        "n_splits": len(outer_splits),
        "outer_n_splits": len(outer_splits),
        "inner_requested_splits": int(inner_n_splits),
        "split_detail": outer_split_detail,
        "rf_search_space": search_space,
        "n_samples": int(np.sum(valid)),
        "overall": cv_overall,
        "per_group_code": per_group,
        "per_month_stats": per_month_stats,
        "group_level": cv_group_level,
        "outer_fold_metrics": outer_fold_metrics,
        "final_param_selection": {
            "split_mode": final_split_mode,
            "n_splits": len(final_splits),
            "split_detail": final_split_detail,
            "best_params": dict(best_params_final),
            "best_cv_accuracy": (None if best_acc_final < 0 else float(best_acc_final)),
            "best_cv_macro_f1": (None if best_f1_final < 0 else float(best_f1_final)),
        },
    }
    return best_params_final, trials, cv_metrics


def _read_rows(src: rasterio.DatasetReader, band_idx: int, row_start: int, row_end: int, width: int) -> np.ndarray:
    return src.read(
        band_idx,
        window=Window(col_off=0, row_off=row_start, width=width, height=(row_end - row_start)),
    ).astype(np.float32)


def _predict_map_with_model(
    month_asset: MonthAssets,
    model_bundle: ModelBundle,
    dem_file: str,
    out_tif: str,
    block_size: int,
    apply_sar_filter: bool,
    force_cloud_non_snow: bool = True,
) -> str:
    kind = model_bundle.kind
    if kind == "optical":
        if (not month_asset.optical_stack_tif) or (not os.path.exists(month_asset.optical_stack_tif)):
            raise FileNotFoundError(f"Source raster not found for optical: {month_asset.optical_stack_tif}")
        opt_src = rasterio.open(month_asset.optical_stack_tif)
        sar_src = None
    elif kind == "sar":
        if (not month_asset.sar_collocated_merged_tif) or (not os.path.exists(month_asset.sar_collocated_merged_tif)):
            raise FileNotFoundError(f"Source raster not found for sar: {month_asset.sar_collocated_merged_tif}")
        opt_src = None
        sar_src = rasterio.open(month_asset.sar_collocated_merged_tif)
    elif kind == "full":
        if (not month_asset.optical_stack_tif) or (not os.path.exists(month_asset.optical_stack_tif)):
            raise FileNotFoundError(f"Source optical raster not found for full: {month_asset.optical_stack_tif}")
        if (not month_asset.sar_collocated_merged_tif) or (not os.path.exists(month_asset.sar_collocated_merged_tif)):
            raise FileNotFoundError(f"Source SAR raster not found for full: {month_asset.sar_collocated_merged_tif}")
        opt_src = rasterio.open(month_asset.optical_stack_tif)
        sar_src = rasterio.open(month_asset.sar_collocated_merged_tif)
    else:
        raise ValueError(f"Unknown model kind: {kind}")

    cloud_src = None
    try:
        ref_src = opt_src if opt_src is not None else sar_src
        width = int(ref_src.width)
        height = int(ref_src.height)
        transform = ref_src.transform
        crs = ref_src.crs

        cloud_aligned = False
        if bool(force_cloud_non_snow) and kind in {"optical", "full"} and _has_file(month_asset.cloud_mask_tif):
            cloud_src = rasterio.open(str(month_asset.cloud_mask_tif))
            cloud_aligned = _rasters_aligned(ref_src, cloud_src)

        if opt_src is not None and opt_src.count < 5:
            raise RuntimeError(f"Optical raster has <5 bands: {month_asset.optical_stack_tif}")

        if sar_src is not None:
            sar_band_map = snow_mapping.resolve_sar_vh_vv_band_indices(sar_src)
            vh_idx = int(sar_band_map["vh_band"])
            vv_idx = int(sar_band_map["vv_band"])
        else:
            vh_idx = None
            vv_idx = None

        full_aligned = False
        if kind == "full":
            full_aligned = (
                (sar_src.crs == opt_src.crs)
                and (sar_src.width == opt_src.width)
                and (sar_src.height == opt_src.height)
                and (tuple(sar_src.transform) == tuple(opt_src.transform))
            )

        dem_ref = _load_dem_to_ref(
            dem_file=dem_file,
            ref_shape=(height, width),
            ref_transform=transform,
            ref_crs=crs,
        )
        dem_full, slope_full, aspect_full, incidence_full, tpi_full, roughness_full = snow_mapping.compute_dem_features(
            dem_ref.astype(np.float32),
            zenith_deg=float(snow_mapping.ZENITH),
            azimuth_deg=float(snow_mapping.AZIMUTH),
        )
        profile_curv_full = snow_mapping.compute_profile_curvature(dem_ref)

        cls = np.zeros((height, width), dtype=np.uint8)
        n_blocks = int(np.ceil(height / max(1, int(block_size))))
        for bi, row0 in enumerate(range(0, height, int(block_size)), start=1):
            row1 = min(height, row0 + int(block_size))
            h_blk = row1 - row0
            win = Window(col_off=0, row_off=row0, width=width, height=h_blk)
            win_transform = rasterio.windows.transform(win, transform)
            cloud_mask_blk = None
            if cloud_src is not None:
                if cloud_aligned:
                    cloud_arr = cloud_src.read(1, window=win)
                else:
                    cloud_arr = _read_reprojected_window(
                        src=cloud_src,
                        dst_window=win,
                        dst_transform=win_transform,
                        dst_crs=crs,
                        out_dtype=np.float32,
                        dst_nodata=0.0,
                        resampling=Resampling.nearest,
                    )
                cloud_mask_blk = np.asarray(cloud_arr) > 0

            if kind in {"optical", "full"}:
                b02 = _read_rows(opt_src, 1, row0, row1, width)
                b03 = _read_rows(opt_src, 2, row0, row1, width)
                b04 = _read_rows(opt_src, 3, row0, row1, width)
                b08 = _read_rows(opt_src, 4, row0, row1, width)
                b11 = _read_rows(opt_src, 5, row0, row1, width)

            if kind == "sar":
                vh = _read_rows(sar_src, vh_idx, row0, row1, width)
                vv = _read_rows(sar_src, vv_idx, row0, row1, width)
            elif kind == "full":
                if full_aligned:
                    vh = _read_rows(sar_src, vh_idx, row0, row1, width)
                    vv = _read_rows(sar_src, vv_idx, row0, row1, width)
                else:
                    vh = np.full((h_blk, width), np.nan, dtype=np.float32)
                    vv = np.full((h_blk, width), np.nan, dtype=np.float32)
                    reproject(
                        source=rasterio.band(sar_src, vh_idx),
                        destination=vh,
                        src_transform=sar_src.transform,
                        src_crs=sar_src.crs,
                        dst_transform=win_transform,
                        dst_crs=crs,
                        resampling=Resampling.bilinear,
                        dst_nodata=np.nan,
                        num_threads=2,
                    )
                    reproject(
                        source=rasterio.band(sar_src, vv_idx),
                        destination=vv,
                        src_transform=sar_src.transform,
                        src_crs=sar_src.crs,
                        dst_transform=win_transform,
                        dst_crs=crs,
                        resampling=Resampling.bilinear,
                        dst_nodata=np.nan,
                        num_threads=2,
                    )

            if kind in {"sar", "full"} and apply_sar_filter:
                vh, vv = snow_mapping.maybe_filter_sar_pair(
                    vh,
                    vv,
                    enabled=True,
                    window_size=snow_mapping.SAR_SPECKLE_WINDOW_SIZE,
                    values_are_db=snow_mapping.SAR_VALUES_ARE_DB,
                    context=f"pred_{month_asset.group_name}",
                    log=False,
                )

            dem_blk = dem_full[row0:row1, :]
            slope_blk = slope_full[row0:row1, :]
            aspect_blk = aspect_full[row0:row1, :]
            incidence_blk = incidence_full[row0:row1, :]
            tpi_blk = tpi_full[row0:row1, :]
            roughness_blk = roughness_full[row0:row1, :]
            profile_curv_blk = profile_curv_full[row0:row1, :]

            g_s = max(0, row0 - 1)
            g_e = min(height, row1 + 1)
            g_off = row0 - g_s

            # Month encoding (same for all pixels in this month)
            month_sin_val, month_cos_val = _compute_month_sincos(month_asset.group_name)

            if kind == "optical":
                ndsi, _, _ = snow_mapping.compute_optical_indices(b03, b04, b08, b11)
                aspect_sin_blk, aspect_cos_blk = _compute_aspect_sincos(aspect_blk)
                dem_norm_blk = _normalize_dem(dem_blk)
                feat = np.stack(
                    [
                        ndsi, b03, b02, b04,
                        dem_norm_blk, b11, b08,
                        slope_blk, incidence_blk,
                        aspect_sin_blk, aspect_cos_blk,
                    ],
                    axis=-1,
                )
            elif kind == "sar":
                diff_blk = vv - vh
                aspect_sin_blk, aspect_cos_blk = _compute_aspect_sincos(aspect_blk)
                dem_norm_blk = _normalize_dem(dem_blk)
                feat = np.stack(
                    [
                        dem_norm_blk, vv, vh,
                        slope_blk, diff_blk, incidence_blk,
                        aspect_sin_blk, aspect_cos_blk,
                    ],
                    axis=-1,
                )
            else:
                ndsi, _, _ = snow_mapping.compute_optical_indices(b03, b04, b08, b11)
                diff_blk = vv - vh
                aspect_sin_blk, aspect_cos_blk = _compute_aspect_sincos(aspect_blk)
                dem_norm_blk = _normalize_dem(dem_blk)
                feat = np.stack(
                    [
                        ndsi, b02, b03, b04,
                        dem_norm_blk, b08, b11,
                        slope_blk, vv,
                        incidence_blk, diff_blk, vh,
                        aspect_sin_blk, aspect_cos_blk,
                    ],
                    axis=-1,
                )

            # Append month sin/cos
            n_px_blk = feat.shape[0] * feat.shape[1]
            month_sin_arr = np.full((n_px_blk, 1), month_sin_val, dtype=np.float32)
            month_cos_arr = np.full((n_px_blk, 1), month_cos_val, dtype=np.float32)

            X = np.concatenate([feat.reshape(-1, feat.shape[-1]).astype(np.float32), month_sin_arr, month_cos_arr], axis=1)
            if model_bundle.feature_mask is not None:
                X = X[:, model_bundle.feature_mask]
            valid = np.all(np.isfinite(X), axis=1)
            if cloud_mask_blk is not None:
                valid = valid & (~cloud_mask_blk.reshape(-1))
            pred = np.full(X.shape[0], 255, dtype=np.uint8)
            if np.any(valid):
                Xv = model_bundle.scaler.transform(X[valid])
                pred[valid] = model_bundle.model.predict(Xv).astype(np.uint8)
            cls[row0:row1, :] = pred.reshape(h_blk, width)

            if bi % 10 == 0 or bi == n_blocks:
                LOGGER.info("[%s][%s] block %d/%d", month_asset.group_name, kind, bi, n_blocks)

        profile = ref_src.profile.copy()
        profile.update(
            {
                "driver": "GTiff",
                "count": 1,
                "dtype": rasterio.uint8,
                "compress": "lzw",
                "nodata": 255,
                "BIGTIFF": "IF_SAFER",
            }
        )
        Path(out_tif).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(cls[np.newaxis, :, :])
            snow_mapping._write_class_colormap(dst)
        rgb_tif = snow_mapping.export_classification_rgb_tif(out_tif)
        LOGGER.info("[%s][%s] RGB preview: %s", month_asset.group_name, kind, rgb_tif)
        return out_tif
    finally:
        if opt_src is not None:
            opt_src.close()
        if sar_src is not None:
            sar_src.close()
        if cloud_src is not None:
            cloud_src.close()


def _rasters_aligned(src_a: rasterio.DatasetReader, src_b: rasterio.DatasetReader) -> bool:
    return bool(
        (src_a.crs == src_b.crs)
        and (src_a.width == src_b.width)
        and (src_a.height == src_b.height)
        and (tuple(src_a.transform) == tuple(src_b.transform))
    )


def _read_reprojected_window(
    src: rasterio.DatasetReader,
    dst_window: Window,
    dst_transform,
    dst_crs,
    out_dtype: np.dtype,
    dst_nodata,
    resampling: Resampling = Resampling.nearest,
) -> np.ndarray:
    h = int(dst_window.height)
    w = int(dst_window.width)
    out = np.full((h, w), dst_nodata, dtype=out_dtype)
    reproject(
        source=rasterio.band(src, 1),
        destination=out,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=resampling,
        dst_nodata=dst_nodata,
        num_threads=2,
    )
    return out


def _run_full_sar_cloud_gapfill(
    month_asset: MonthAssets,
    full_tif: str,
    sar_tif: str,
    out_tif: str,
    overwrite: bool,
    include_shadow: bool = True,
) -> Optional[str]:
    if (not _has_file(full_tif)) or (not _has_file(sar_tif)):
        return None
    if os.path.exists(out_tif) and (not overwrite):
        return out_tif

    cloud_tif = month_asset.cloud_mask_tif if _has_file(month_asset.cloud_mask_tif) else None
    shadow_tif = month_asset.shadow_mask_tif if _has_file(month_asset.shadow_mask_tif) else None
    if (not cloud_tif) and ((not include_shadow) or (not shadow_tif)):
        return None

    Path(out_tif).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(out_tif):
        try:
            os.remove(out_tif)
        except Exception:
            pass

    with rasterio.open(full_tif) as full_src, rasterio.open(sar_tif) as sar_src:
        sar_aligned = _rasters_aligned(full_src, sar_src)
        cloud_src = rasterio.open(cloud_tif) if cloud_tif else None
        shadow_src = rasterio.open(shadow_tif) if (include_shadow and shadow_tif) else None
        cloud_aligned = bool(cloud_src and _rasters_aligned(full_src, cloud_src))
        shadow_aligned = bool(shadow_src and _rasters_aligned(full_src, shadow_src))

        try:
            profile = full_src.profile.copy()
            profile.update(
                {
                    "driver": "GTiff",
                    "count": 1,
                    "dtype": rasterio.uint8,
                    "compress": "lzw",
                    "nodata": 255,
                    "BIGTIFF": "IF_SAFER",
                }
            )
            with rasterio.open(out_tif, "w", **profile) as dst:
                for _, win in full_src.block_windows(1):
                    full_blk = full_src.read(1, window=win).astype(np.uint8)
                    if sar_aligned:
                        sar_blk = sar_src.read(1, window=win).astype(np.uint8)
                    else:
                        win_transform = rasterio.windows.transform(win, full_src.transform)
                        sar_blk = _read_reprojected_window(
                            src=sar_src,
                            dst_window=win,
                            dst_transform=win_transform,
                            dst_crs=full_src.crs,
                            out_dtype=np.uint8,
                            dst_nodata=0,
                            resampling=Resampling.nearest,
                        )

                    mask_cloud = np.zeros(full_blk.shape, dtype=bool)
                    mask_shadow = np.zeros(full_blk.shape, dtype=bool)

                    if cloud_src is not None:
                        if cloud_aligned:
                            cloud_blk = cloud_src.read(1, window=win)
                        else:
                            win_transform = rasterio.windows.transform(win, full_src.transform)
                            cloud_blk = _read_reprojected_window(
                                src=cloud_src,
                                dst_window=win,
                                dst_transform=win_transform,
                                dst_crs=full_src.crs,
                                out_dtype=np.float32,
                                dst_nodata=0.0,
                                resampling=Resampling.nearest,
                            )
                        mask_cloud = np.asarray(cloud_blk) > 0

                    if shadow_src is not None:
                        if shadow_aligned:
                            shadow_blk = shadow_src.read(1, window=win)
                        else:
                            win_transform = rasterio.windows.transform(win, full_src.transform)
                            shadow_blk = _read_reprojected_window(
                                src=shadow_src,
                                dst_window=win,
                                dst_transform=win_transform,
                                dst_crs=full_src.crs,
                                out_dtype=np.float32,
                                dst_nodata=0.0,
                                resampling=Resampling.nearest,
                            )
                        mask_shadow = np.asarray(shadow_blk) > 0

                    fill_mask = mask_cloud | mask_shadow
                    out_blk = full_blk.copy()
                    out_blk[fill_mask] = sar_blk[fill_mask]
                    dst.write(out_blk[np.newaxis, :, :], window=win)
        finally:
            if cloud_src is not None:
                cloud_src.close()
            if shadow_src is not None:
                shadow_src.close()
    rgb_tif = snow_mapping.export_classification_rgb_tif(out_tif)
    LOGGER.info("[gapfill] RGB preview: %s", rgb_tif)
    return out_tif


def _convert_classification_to_binary_tif(
    src_tif: str,
    out_tif: str,
    snow_class_ids: Sequence[int],
    overwrite: bool,
) -> Optional[str]:
    if (not src_tif) or (not os.path.exists(str(src_tif))):
        return None
    if os.path.exists(str(out_tif)) and (not overwrite):
        return str(out_tif)

    snow_set = {int(x) for x in snow_class_ids}
    Path(out_tif).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(out_tif):
        try:
            os.remove(out_tif)
        except Exception:
            pass

    with rasterio.open(src_tif) as src:
        src_nodata = src.nodata
        profile = src.profile.copy()
        profile.update(
            {
                "driver": "GTiff",
                "count": 1,
                "dtype": rasterio.uint8,
                "compress": "lzw",
                "nodata": 255,
                "BIGTIFF": "IF_SAFER",
            }
        )
        with rasterio.open(out_tif, "w", **profile) as dst:
            for _, win in src.block_windows(1):
                arr = src.read(1, window=win).astype(np.int32)
                out = np.full(arr.shape, 255, dtype=np.uint8)
                if src_nodata is not None:
                    valid = arr != int(src_nodata)
                else:
                    valid = np.isfinite(arr)
                out[valid] = np.where(np.isin(arr[valid], list(snow_set)), BINARY_SNOW_LABEL, BINARY_NON_SNOW_LABEL).astype(np.uint8)
                dst.write(out[np.newaxis, :, :], window=win)
    return str(out_tif)



def _run_ablation_full(args, model_bundles, model_training, data_usage, asset_protocols, assets, class_map, binary_snow_class_ids):
    """
    Full-pipeline ablation: for each feature, train -> predict -> test accuracy.
    Reports only OA and MacroF1 to D:\seceret\report\img\dropout.
    """
    import json, os, datetime as dt, numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score

    skip_enabled = bool(getattr(args, "ablation_skip", False))
    out_dir = r"D:\seceret\report\img\dropout"
    progress_dir = os.path.join(out_dir, "progress")
    os.makedirs(out_dir, exist_ok=True)

    # 从已有报告反推进度标记（用于断点续跑）
    if skip_enabled:
        import re as _re
        for _mk in MODEL_KINDS:
            _rpt = os.path.join(out_dir, f"ablation_{_mk}.txt")
            if not os.path.exists(_rpt):
                continue
            with open(_rpt, encoding="utf-8") as _f:
                for _line in _f:
                    _m = _re.match(r"(\S+)\s+([0-9.]+)\s+([+-][0-9.]+)", _line)
                    if _m:
                        _fn, _oa, _doa = _m.group(1), float(_m.group(2)), float(_m.group(3))
                        if np.isfinite(_oa):
                            _mp = os.path.join(progress_dir, _mk, f"{_fn}.ok")
                            os.makedirs(os.path.dirname(_mp), exist_ok=True)
                            if not os.path.exists(_mp):
                                with open(_mp, "w") as _pf:
                                    _pf.write(f"{_oa:.6f}\n")
                    # Also catch group ablation lines
                    _gm = _re.match(r"(\S+)\s+\d+\s+([0-9.]+)\s+([+-][0-9.]+)", _line)
                    if _gm and not _m:  # group lines have a count column
                        _gn, _goa = _gm.group(1), float(_gm.group(2))
                        if np.isfinite(_goa) and "_GROUP_" not in _gn:
                            _gmp = os.path.join(progress_dir, _mk, f"_GROUP_{_gn}.ok")
                            os.makedirs(os.path.dirname(_gmp), exist_ok=True)
                            if not os.path.exists(_gmp):
                                with open(_gmp, "w") as _pf:
                                    _pf.write(f"{_goa:.6f}\n")
        _rebuilt = sum(1 for _r, _ds, _fs in os.walk(progress_dir) for _f in _fs if _f.endswith(".ok"))
        if _rebuilt > 0:
            LOGGER.info("[ablation] rebuilt %d progress markers from existing reports", _rebuilt)

    LOGGER.info("=== Ablation Study (Full Pipeline) === (skip=%s)", skip_enabled)

    # Find holdout test months
    test_months = [a for a in assets if _has_file(a.test_shp)]
    if not test_months:
        LOGGER.warning("[ablation] No test months found, abort.")
        return

    # Find prediction months for each model kind
    pred_months = {}
    for mk in MODEL_KINDS:
        du = data_usage.get(mk, {})
        pm = du.get("predict_months", [])
        pred_months[mk] = [a for a in assets if a.group_name in pm]

    for mk in MODEL_KINDS:
        bundle = model_bundles.get(mk)
        if bundle is None: continue
        fnames = list(bundle.feature_names)
        n_feat = len(fnames)

        # Use CV-tuned optimal params from main training
        tuned_params = (model_training.get(mk, {}).get("rf_params_tuned") or
                        model_training.get(mk, {}).get("rf_params_final"))

        # Get prediction and test assets
        pred = pred_months.get(mk, [])
        test = [a for a in test_months if
            dict(asset_protocols.get(a.group_name, {}).get("per_model", {}).get(mk, {})).get("test_eval")]

        if not pred or not test:
            LOGGER.info("[ablation][%s] skip: pred=%d test=%d", mk, len(pred), len(test))
            continue

        # Baseline: re-train with all features + tuned params (same pipeline as ablated)
        base_results = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                all_idx = list(range(n_feat))
                base_bundle = _train_ablation_model(
                    mk, assets, asset_protocols, args, class_map,
                    all_idx, list(fnames), binary_snow_class_ids,
                    rf_params_override=tuned_params,
                )
            except Exception as e:
                LOGGER.warning("[ablation][%s] baseline train failed: %s", mk, e)
                continue
            for ta in test:
                out_tif = str(Path(tmpdir) / f"ablated_{mk}_baseline.tif")
                try:
                    _predict_map_with_model(
                        month_asset=ta,
                        model_bundle=base_bundle,
                        dem_file=_asset_dem.get(ta.group_name, args.dem_file),
                        out_tif=out_tif,
                        block_size=int(args.block_size),
                        apply_sar_filter=(not bool(args.disable_sar_filter)),
                        force_cloud_non_snow=(not bool(args.disable_cloud_mask_on_optical_full)),
                    )
                    r = _run_mapping_accuracy(
                        class_tif=out_tif, test_shp=ta.test_shp,
                        out_dir=str(Path(ta.cache_dir) / "accuracy_mapping_ablation"),
                        prefix=f"{mk}_baseline", class_field=args.class_field, class_map=class_map,
                    )
                    base_results[ta.group_name] = r
                except Exception as e:
                    LOGGER.warning("[ablation][%s] baseline predict %s: %s", mk, ta.group_name, e)

        if not base_results:
            LOGGER.warning("[ablation][%s] no baseline results", mk)
            continue

        base_oa = float(np.mean([r.get("overall_accuracy", 0) for r in base_results.values()]))
        base_kappa = float(np.mean([r.get("kappa", 0) or 0 for r in base_results.values()]))
        base_macro_f1 = float(np.mean([r.get("macro_f1", 0) or 0 for r in base_results.values()]))
        LOGGER.info("[ablation][%s] baseline: %d features, OA=%.4f, Kappa=%.4f, MacroF1=%.4f", mk, n_feat, base_oa, base_kappa, base_macro_f1)

        rows = []  # (drop_name, oa, dOA, kappa, dKappa, mf1, dMF1)
        for drop_idx, drop_name in enumerate(fnames):
            marker = os.path.join(progress_dir, mk, f"{drop_name}.ok")
            if skip_enabled and os.path.exists(marker):
                LOGGER.info("[ablation][%s] SKIP %s (already done)", mk, drop_name)
                rows.append((drop_name, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan")))
                continue

            keep_idx = [i for i in range(n_feat) if i != drop_idx]
            keep_names = [fnames[i] for i in keep_idx]

            with tempfile.TemporaryDirectory() as tmpdir:
                try:
                    ablated_bundle = _train_ablation_model(
                        mk, assets, asset_protocols, args, class_map,
                        keep_idx, keep_names, binary_snow_class_ids,
                        rf_params_override=tuned_params,
                    )
                except Exception as e:
                    LOGGER.warning("[ablation][%s] drop=%s train failed: %s", mk, drop_name, e)
                    continue

                # Predict for test months only
                test_results = {}
                for ta in test:
                    out_tif = str(Path(tmpdir) / f"ablated_{mk}.tif")
                    try:
                        _predict_map_with_model(
                            month_asset=ta,
                            model_bundle=ablated_bundle,
                            dem_file=_asset_dem.get(ta.group_name, args.dem_file),
                            out_tif=out_tif,
                            block_size=int(args.block_size),
                            apply_sar_filter=(not bool(args.disable_sar_filter)),
                            force_cloud_non_snow=(not bool(args.disable_cloud_mask_on_optical_full)),
                        )
                        r = _run_mapping_accuracy(
                            class_tif=out_tif,
                            test_shp=ta.test_shp,
                            out_dir=str(Path(ta.cache_dir) / "accuracy_mapping_ablation"),
                            prefix=f"{mk}_drop_{drop_name}",
                            class_field=args.class_field,
                            class_map=class_map,
                        )
                        test_results[ta.group_name] = r
                    except Exception as e:
                        LOGGER.warning("[ablation][%s] drop=%s predict %s: %s", mk, drop_name, ta.group_name, e)

                if not test_results:
                    continue

            oa = float(np.mean([r.get("overall_accuracy", 0) for r in test_results.values()]))
            kp = float(np.mean([r.get("kappa", 0) or 0 for r in test_results.values()]))
            mf = float(np.mean([r.get("macro_f1", 0) or 0 for r in test_results.values()]))
            doa = base_oa - oa
            dkp = base_kappa - kp
            dmf = base_macro_f1 - mf
            rows.append((drop_name, oa, doa, kp, dkp, mf, dmf))
            os.makedirs(os.path.join(progress_dir, mk), exist_ok=True)
            with open(marker, "w") as _pf:
                _pf.write(f"{oa:.6f}\n")
            LOGGER.info("[ablation][%s] drop=%30s  OA=%.4f (dOA=%+.4f)  Kappa=%.4f (dK=%+.4f)  MacroF1=%.4f (dF1=%+.4f)", mk, drop_name, oa, doa, kp, dkp, mf, dmf)

        # Write report
        rows.sort(key=lambda x: x[2], reverse=True)
        txt_path = os.path.join(out_dir, f"ablation_{mk}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"Ablation Study - {mk.upper()} Model (Full Pipeline)\n")
            f.write("=" * 90 + "\n")
            f.write(f"Features: {n_feat}\n")
            f.write(f"Baseline: OA={base_oa:.6f}  Kappa={base_kappa:.6f}  MacroF1={base_macro_f1:.6f}\n")
            f.write(f"Test months: {[t.group_name for t in test]}\n")
            f.write("-" * 90 + "\n")
            f.write(f"{'Dropped Feature':<30s} {'OA':>10s} {'dOA':>10s} {'Kappa':>10s} {'dKappa':>10s} {'MacroF1':>10s} {'dMF1':>10s}\n")
            f.write("-" * 90 + "\n")
            for dn, oa, doa, kp, dkp, mf, dmf in rows:
                if np.isfinite(oa):
                    f.write(f"{dn:<30s} {oa:10.6f} {doa:+10.6f} {kp:10.6f} {dkp:+10.6f} {mf:10.6f} {dmf:+10.6f}\n")
                else:
                    f.write(f"{dn:<30s} {'SKIPPED':>10s} {'---':>10s} {'SKIPPED':>10s} {'---':>10s} {'SKIPPED':>10s} {'---':>10s}\n")
            f.write("=" * 90 + "\n")
        LOGGER.info("[ablation][%s] report: %s", mk, txt_path)

    LOGGER.info("=== Ablation study done. Reports: %s ===", out_dir)


def _train_ablation_model(model_kind, assets, asset_protocols, args, class_map, keep_idx, keep_names, binary_snow_class_ids, rf_params_override=None):
    """Train a model using only the features at keep_idx indices, with optional tuned params."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier

    X_parts, y_parts = [], []
    for a in assets:
        protocol = dict(asset_protocols.get(a.group_name, {}).get("per_model", {}).get(model_kind, {}))
        if not protocol.get("train"):
            continue
        Xtr, ytr, gtr, rtr, _ = _extract_samples_for_month_model(
            month_asset=a, model_kind=model_kind, roi_shp=a.train_shp,
            class_field=args.class_field, class_map=class_map,
            dem_file=_asset_dem.get(a.group_name, args.dem_file), apply_sar_filter=(not bool(args.disable_sar_filter)),
            max_pixels_per_roi=int(args.max_pixels_per_roi),
            cv_group_mode=str(args.cv_group_mode),
            cv_block_size_m=float(args.cv_block_size_m),
            max_pixels_per_group_class=int(args.max_pixels_per_group_class),
        )
        if Xtr is not None and ytr is not None and Xtr.shape[0] > 0:
            X_parts.append(Xtr[:, keep_idx])
            y_parts.append(ytr)

    if not X_parts:
        raise RuntimeError(f"No training samples for {model_kind}")

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int32)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Oversample only if imbalance ratio > OVERSAMPLE_THRESHOLD
    from collections import Counter
    from imblearn.over_sampling import SMOTE
    OVERSAMPLE_THRESHOLD = 3.0
    _knn = 3
    counter = Counter(y.tolist())
    min_c = min(counter.values())
    max_c = max(counter.values())
    imbalance_ratio = max_c / max(min_c, 1)
    if imbalance_ratio > OVERSAMPLE_THRESHOLD:
        target = min(max_c, min_c * snow_mapping.OVERSAMPLE_RATIO)
        _strat = {}
        for cls_val, cnt in counter.items():
            if cnt > 0 and cnt < target:
                _strat[int(cls_val)] = int(target)
        # SMOTE needs at least k_neighbors+1 minority samples
        _min_cls_samples = min(counter.values())
        _effective_knn = min(3, max(1, _min_cls_samples - 1))
        try:
            sm = SMOTE(sampling_strategy=_strat, k_neighbors=_effective_knn, random_state=42)
            Xf, yf = sm.fit_resample(Xs, y)
            Xf = Xf.astype(np.float32)
            yf = np.asarray(yf, dtype=np.int32)
        except Exception:
            # Fallback to simple random oversampling if SMOTE fails
            X_res, y_res = [], []
            for cls in np.unique(y):
                idxs = np.where(y == cls)[0]
                n = len(idxs)
                if n >= target:
                    X_res.append(Xs[idxs]); y_res.append(y[idxs])
                else:
                    reps = int(np.ceil(target / n))
                    X_res.append(np.tile(Xs[idxs], (reps, 1))[:target])
                    y_res.append(np.tile(y[idxs], reps)[:target])
            Xf = np.vstack(X_res); yf = np.hstack(y_res)
    else:
        Xf, yf = Xs, y

    # Use CV-tuned optimal params, not fixed defaults
    base_params = dict(snow_mapping.get_rf_base_params("full" if model_kind in ("optical", "full") else "sar"))
    if rf_params_override:
        base_params.update({k: v for k, v in rf_params_override.items() if k != "n_jobs"})
    base_params.update({"random_state": 42, "n_jobs": -1})
    rf = RandomForestClassifier(**base_params)
    rf.fit(Xf, yf)

    class_ids = sorted(int(v) for v in np.unique(yf))
    return ModelBundle(
        kind=model_kind,
        feature_names=keep_names,
        class_ids=class_ids,
        scaler=scaler,
        model=rf,
        feature_mask=np.array(keep_idx, dtype=np.intp),
    )
def run_module2(args: argparse.Namespace) -> int:
    with open(args.module1_manifest, "r", encoding="utf-8") as f:
        mod1 = json.load(f)

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    model_dir = out_root / "module2_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    class_map = dict(DEFAULT_CLASS_MAP_4)
    if args.class_map_json:
        with open(args.class_map_json, "r", encoding="utf-8") as f:
            incoming = json.load(f)
        class_map = {str(k): int(v) for k, v in dict(incoming).items()}

    class_ids = sorted({int(v) for v in class_map.values()})
    binary_snow_class_ids = _resolve_binary_snow_class_ids(class_map, args.binary_snow_class_ids)
    binary_class_map = _build_binary_class_map(class_map, binary_snow_class_ids)
    binary_class_ids = [BINARY_NON_SNOW_LABEL, BINARY_SNOW_LABEL]
    LOGGER.info("Module2 class map: %s", class_map)
    LOGGER.info("Module2 class ids: %s", class_ids)
    LOGGER.info("Module2 binary snow ids: %s", binary_snow_class_ids)
    LOGGER.info(
        "Module2 prediction cloud-mask policy (optical/full): %s",
        ("force_non_snow" if (not bool(args.disable_cloud_mask_on_optical_full)) else "disabled"),
    )

    assets = _build_month_assets_from_module1(
        module1_manifest=mod1,
        roi_root=args.roi_root,
        train_shp_name=args.train_shp_name,
        val_shp_name=args.val_shp_name,
        test_shp_name=args.test_shp_name,
        overwrite=bool(args.overwrite),
    )
    for a in assets:
        _enforce_month_roi_binding(a)

    # per-asset DEM resolution (main vs extra test area)
    _extra_dem_m2 = getattr(args, "extra_test_dem_file", None)
    _extra_clip_m2 = getattr(args, "extra_test_clip_shp", None)
    _asset_dem: Dict[str, str] = {}
    for a in assets:
        _asset_dem[a.group_name] = _resolve_dem_for_asset(a, args.dem_file, _extra_dem_m2, _extra_clip_m2)
        if _asset_dem[a.group_name] != args.dem_file:
            LOGGER.info("[%s] using extra test DEM: %s", a.group_name, _asset_dem[a.group_name])

    split_strategy: Dict[str, object]
    holdout_meta: Optional[Dict[str, object]] = None
    has_provided_test = any(_has_file(a.test_shp) for a in assets)
    auto_train_holdout = (
        (not has_provided_test)
        and bool(args.auto_holdout_test_when_no_test_shp)
        and (not bool(args.test_from_train_val_holdout))
    )
    if bool(args.test_from_train_val_holdout) or bool(args.test_from_train_holdout) or auto_train_holdout:
        use_train_val = bool(args.test_from_train_val_holdout) and (not bool(args.test_from_train_holdout))
        selected_holdouts = _select_holdout_test_months(
            assets=assets,
            explicit_groups=args.holdout_test_group,
            require_val=use_train_val,
            class_field=str(args.class_field),
            class_map=class_map,
            min_per_class=int(args.holdout_min_class_samples),
            max_months=int(args.holdout_test_month_count),
        )
        holdout_entries = []
        holdout_test_by_group: Dict[str, str] = {}
        for holdout_asset, holdout_info in selected_holdouts:
            holdout_train_shp = holdout_asset.train_shp
            holdout_val_shp = holdout_asset.val_shp if use_train_val else None
            holdout_test_shp = _build_holdout_test_shp(
                month_asset=holdout_asset,
                out_shp=str(
                    Path(holdout_asset.cache_dir)
                    / ("test_holdout_from_train_val.shp" if use_train_val else "test_holdout_from_train.shp")
                ),
                overwrite=bool(args.overwrite),
                include_val=use_train_val,
            )
            holdout_test_by_group[str(holdout_asset.group_name)] = holdout_test_shp
            holdout_entries.append(
                {
                    "group_name": holdout_asset.group_name,
                    "selection": holdout_info,
                    "source_train_shp": holdout_train_shp,
                    "source_val_shp": holdout_val_shp,
                    "merged_test_shp": holdout_test_shp,
                    "source_mode": ("train_val" if use_train_val else "train_only"),
                }
            )

        for a in assets:
            if a.group_name in holdout_test_by_group:
                a.test_shp = holdout_test_by_group[a.group_name]
                a.train_shp = None
                a.val_shp = None
            else:
                a.test_shp = None
        holdout_meta = {
            "group_names": [str(x["group_name"]) for x in holdout_entries],
            "months": holdout_entries,
            "source_mode": ("train_val" if use_train_val else "train_only"),
            "auto_selected": bool(auto_train_holdout),
        }
        split_strategy = {
            "mode": ("holdout_from_train_val" if use_train_val else "holdout_from_train_only"),
            "summary": (
                "One or two holdout months (optical+SAR) are reserved for test only (test=train+val merged)."
                if use_train_val
                else "One or two holdout months (optical+SAR) are reserved for test only (test=train only)."
            ),
            "holdout_min_class_samples": int((holdout_entries[0].get("selection") or {}).get("min_per_class") or 0) if holdout_entries else 0,
            "holdout_month_count": int(len(holdout_entries)),
            "auto_holdout_test_when_no_test_shp": bool(args.auto_holdout_test_when_no_test_shp),
        }
        LOGGER.info(
            "Module2 holdout months: %s | source=%s | auto=%s",
            ",".join([str(x["group_name"]) for x in holdout_entries]),
            ("train_val" if use_train_val else "train_only"),
            bool(auto_train_holdout),
        )
    else:
        split_strategy = {
            "mode": "provided_train_test",
            "summary": "Use provided train/test shapefiles directly. Validation is generated from train by internal K-fold.",
        }
        LOGGER.info("Module2 split mode: provided train/test + internal K-fold validation.")

    # 非年月文件夹（如 rb）：强制从 train_roi 生成 test shp，不参与训练
    test_area_assets = [a for a in assets if a.group_name.strip().lower() in ALLOWED_TEST_AREA_FOLDER_NAMES]
    test_area_entries = []
    for ta in test_area_assets:
        if not _has_file(ta.train_shp):
            continue
        ta_test_shp = str(Path(ta.cache_dir) / "test_external_from_train.shp")
        if (not os.path.exists(ta_test_shp)) or args.overwrite:
            ta_test_shp = _build_holdout_test_shp(
                month_asset=ta,
                out_shp=ta_test_shp,
                overwrite=bool(args.overwrite),
                include_val=False,
            )
        ta.test_shp = ta_test_shp
        test_area_entries.append({
            "group_name": ta.group_name,
            "source_train_shp": ta.train_shp,
            "test_shp": ta_test_shp,
            "note": "External test area (inference-only, never in training/CV).",
        })
        LOGGER.info("[%s] external test area: test_shp=%s", ta.group_name, ta_test_shp)
    if holdout_meta is None:
        holdout_meta = {}
    holdout_meta["external_test_areas"] = test_area_entries

    asset_protocols = {a.group_name: _build_month_model_protocol(a) for a in assets}
    LOGGER.info("Module2 months from manifest: %d", len(assets))
    for a in assets:
        protocol = asset_protocols.get(a.group_name, {})
        per_model = dict(protocol.get("per_model") or {})
        LOGGER.info(
            "  - %s | optical=%s | sar=%s | train=%s | val=%s | test=%s | use(opt/sar/full)=(%s/%s/%s)",
            a.group_name,
            "Y" if a.optical_stack_tif else "N",
            "Y" if a.sar_collocated_merged_tif else "N",
            "Y" if a.train_shp else "N",
            "Y" if a.val_shp else "N",
            "Y" if a.test_shp else "N",
            "Y" if dict(per_model.get("optical") or {}).get("predict") else "N",
            "Y" if dict(per_model.get("sar") or {}).get("predict") else "N",
            "Y" if dict(per_model.get("full") or {}).get("predict") else "N",
        )

    model_bundles: Dict[str, ModelBundle] = {}
    model_files: Dict[str, str] = {}
    val_metrics: Dict[str, object] = {}
    train_metrics: Dict[str, object] = {}
    model_training: Dict[str, object] = {}
    data_usage: Dict[str, Dict[str, List[str]]] = {
        k: {"train_months": [], "val_months": [], "predict_months": [], "test_eval_months": []}
        for k in MODEL_KINDS
    }

    for model_kind in MODEL_KINDS:
        X_train_parts = []
        y_train_parts = []
        g_train_parts = []
        r_train_parts: List[np.ndarray] = []
        group_key_to_code: Dict[str, int] = {}
        group_code_to_key: Dict[int, str] = {}
        roi_key_to_code: Dict[str, int] = {}
        roi_code_to_key: Dict[int, str] = {}
        group_code_to_month: Dict[int, str] = {}
        val_month_samples: List[Tuple[str, np.ndarray, np.ndarray]] = []

        for a in assets:
            protocol = dict(asset_protocols.get(a.group_name, {}).get("per_model", {}).get(model_kind, {}))

            if protocol.get("train"):
                Xtr, ytr, gtr, rtr, st = _extract_samples_for_month_model(
                    month_asset=a,
                    model_kind=model_kind,
                    roi_shp=a.train_shp,
                    class_field=args.class_field,
                    class_map=class_map,
                    dem_file=_asset_dem.get(a.group_name, args.dem_file),
                    apply_sar_filter=(not bool(args.disable_sar_filter)),
                    max_pixels_per_roi=int(args.max_pixels_per_roi),
                    cv_group_mode=str(args.cv_group_mode),
                    cv_block_size_m=float(args.cv_block_size_m),
                    max_pixels_per_group_class=int(args.max_pixels_per_group_class),
                )
                LOGGER.info("[%s][%s][train] stats=%s", a.group_name, model_kind, st)
                if Xtr is not None and ytr is not None and Xtr.shape[0] > 0:
                    X_train_parts.append(Xtr)
                    y_train_parts.append(ytr)
                    if gtr is None or len(gtr) != int(ytr.shape[0]):
                        gtr = np.full(ytr.shape[0], str(a.group_name), dtype=object)
                    gtr = np.asarray(gtr, dtype=object)
                    g_codes = np.empty(gtr.shape[0], dtype=np.int32)
                    for i, key_obj in enumerate(gtr.tolist()):
                        gk = str(key_obj)
                        if gk not in group_key_to_code:
                            code = int(len(group_key_to_code))
                            group_key_to_code[gk] = code
                            group_code_to_key[code] = gk
                            group_code_to_month[code] = str(a.group_name)
                        g_codes[i] = int(group_key_to_code[gk])
                    g_train_parts.append(g_codes)
                    # ROI-level encoding
                    if rtr is None or len(rtr) != int(ytr.shape[0]):
                        rtr = np.full(ytr.shape[0], f"{a.group_name}|roi|unknown", dtype=object)
                    rtr = np.asarray(rtr, dtype=object)
                    r_codes = np.empty(rtr.shape[0], dtype=np.int32)
                    for i, key_obj in enumerate(rtr.tolist()):
                        rk = str(key_obj)
                        if rk not in roi_key_to_code:
                            roi_key_to_code[rk] = int(len(roi_key_to_code))
                            roi_code_to_key[roi_key_to_code[rk]] = rk
                        r_codes[i] = int(roi_key_to_code[rk])
                    r_train_parts.append(r_codes)
                    data_usage[model_kind]["train_months"].append(a.group_name)

            if protocol.get("val"):
                Xv, yv, gv, rv, st = _extract_samples_for_month_model(
                    month_asset=a,
                    model_kind=model_kind,
                    roi_shp=a.val_shp,
                    class_field=args.class_field,
                    class_map=class_map,
                    dem_file=_asset_dem.get(a.group_name, args.dem_file),
                    apply_sar_filter=(not bool(args.disable_sar_filter)),
                    max_pixels_per_roi=int(args.max_pixels_per_roi),
                    cv_group_mode=str(args.cv_group_mode),
                    cv_block_size_m=float(args.cv_block_size_m),
                    max_pixels_per_group_class=int(args.max_pixels_per_group_class),
                )
                LOGGER.info("[%s][%s][val] stats=%s", a.group_name, model_kind, st)
                if Xv is not None and yv is not None and Xv.shape[0] > 0:
                    val_month_samples.append((a.group_name, Xv.astype(np.float32), yv.astype(np.int32)))
                    data_usage[model_kind]["val_months"].append(a.group_name)

        if not X_train_parts:
            LOGGER.warning("[model=%s] no training samples, skip.", model_kind)
            continue

        X_train = np.vstack(X_train_parts).astype(np.float32)
        y_train = np.concatenate(y_train_parts).astype(np.int32)
        g_train = np.concatenate(g_train_parts).astype(np.int32) if g_train_parts else None
        r_train = np.concatenate(r_train_parts).astype(np.int32) if r_train_parts else None
        LOGGER.info(
            "[model=%s] train samples=%d, class_count=%s",
            model_kind,
            X_train.shape[0],
            dict(Counter(y_train.tolist())),
        )
        missing_cls = [int(cid) for cid in class_ids if int(cid) not in set(np.unique(y_train).tolist())]
        if missing_cls:
            LOGGER.warning("[model=%s] missing classes in train set: %s", model_kind, missing_cls)
        best_params = None
        tune_trials: List[Dict[str, object]] = []
        cv_metrics = None
        if val_month_samples and int(args.rf_search_iter) > 0:
            X_val_tune = np.vstack([v[1] for v in val_month_samples]).astype(np.float32)
            y_val_tune = np.concatenate([v[2] for v in val_month_samples]).astype(np.int32)
            best_params, tune_trials = _tune_rf_params_with_val(
                model_kind=model_kind,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val_tune,
                y_val=y_val_tune,
                class_ids=class_ids,
                n_iter=int(args.rf_search_iter),
                max_train_samples=int(args.rf_search_max_train_samples),
                max_val_samples=int(args.rf_search_max_val_samples),
                binary_snow_class_ids=binary_snow_class_ids,
                random_state=int(args.rf_search_seed),
            )
            if best_params:
                LOGGER.info("[model=%s] tuning selected params: %s", model_kind, best_params)
        elif bool(args.use_train_kfold_val) and int(args.rf_search_iter) > 0:
            best_params, tune_trials, cv_metrics = _tune_rf_params_with_kfold(
                model_kind=model_kind,
                X_train=X_train,
                y_train=y_train,
                groups=g_train,
                class_ids=class_ids,
                n_iter=int(args.rf_search_iter),
                n_splits=int(args.kfold_splits),
                inner_splits=int(args.kfold_inner_splits),
                max_samples=int(args.rf_search_max_train_samples),
                min_fold_class_coverage=float(args.kfold_min_class_coverage),
                binary_snow_class_ids=binary_snow_class_ids,
                random_state=int(args.rf_search_seed),
                roi_groups=r_train,
            )
            if best_params:
                LOGGER.info("[model=%s] kfold tuning selected params: %s", model_kind, best_params)

        bundle = _train_model_bundle(
            model_kind=model_kind,
            X_train=X_train,
            y_train=y_train,
            rf_params_override=best_params,
        )
        model_bundles[model_kind] = bundle

        model_path = str(model_dir / f"{model_kind}_model.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(bundle, f)
        model_files[model_kind] = model_path

        # 输出特征重要性 txt 文件
        importance_txt = str(model_dir / f"{model_kind}_feature_importance.txt")
        _write_feature_importance_txt(
            model_kind=model_kind,
            feature_names=bundle.feature_names,
            importances=bundle.model.feature_importances_,
            out_path=importance_txt,
        )
        LOGGER.info("[model=%s] feature importance saved: %s", model_kind, importance_txt)

        model_training[model_kind] = {
            "rf_params_final": {k: v for k, v in bundle.model.get_params().items() if isinstance(v, (str, int, float, bool, type(None)))},
            "rf_params_tuned": best_params,
            "tuning_trials": tune_trials,
            "validation_source": (
                "explicit_val_shp"
                if val_month_samples
                else ((str(cv_metrics.get("source")) if cv_metrics else None))
            ),
        }

        y_train_pred = bundle.model.predict(bundle.scaler.transform(X_train))
        y_train_b = _to_binary_labels(y_train, binary_snow_class_ids)
        y_train_pred_b = _to_binary_labels(y_train_pred, binary_snow_class_ids)
        train_m = _compute_cls_metrics(y_train_b, y_train_pred_b, binary_class_ids)
        train_metrics[model_kind] = {
            "eval_mode": "binary",
            "note": "Apparent training-set performance from the final fitted model; use only to compare with CV/test for overfitting diagnostics.",
            "n_samples": train_m.get("n_samples"),
            "accuracy": train_m.get("accuracy"),
            "macro_precision": train_m.get("macro_precision"),
            "macro_recall": train_m.get("macro_recall"),
            "macro_f1": train_m.get("macro_f1"),
            "weighted_f1": train_m.get("weighted_f1"),
            "report": train_m.get("report"),
        }
        LOGGER.info(
            "[model=%s] train apparent accuracy=%.4f, macro_f1=%.4f, n=%d",
            model_kind,
            float(train_m.get("accuracy") or 0.0),
            float(train_m.get("macro_f1") or 0.0),
            int(train_m.get("n_samples") or 0),
        )

        if val_month_samples:
            acc = _init_metric_accumulator(binary_class_ids)
            per_month = {}
            for group_name, Xv_m, yv_m in val_month_samples:
                y_pred_m = bundle.model.predict(bundle.scaler.transform(Xv_m))
                yv_b = _to_binary_labels(yv_m, binary_snow_class_ids)
                yp_b = _to_binary_labels(y_pred_m, binary_snow_class_ids)
                m = _compute_cls_metrics(yv_b, yp_b, binary_class_ids)
                per_month[group_name] = {
                    "n_samples": m.get("n_samples"),
                    "accuracy": m.get("accuracy"),
                    "kappa": m.get("kappa"),
                    "macro_precision": m.get("macro_precision"),
                    "macro_recall": m.get("macro_recall"),
                    "macro_f1": m.get("macro_f1"),
                    "weighted_f1": m.get("weighted_f1"),
                    "report": m.get("report"),
                }
                _update_metric_accumulator(acc, yv_b, yp_b)

            overall = _finalize_metric_accumulator(acc)
            val_metrics[model_kind] = {
                "overall": overall,
                "per_month": per_month,
            }
            LOGGER.info(
                "[model=%s] val overall accuracy=%.4f, macro_f1=%.4f, n=%d",
                model_kind,
                float(overall.get("overall_accuracy") or 0.0),
                float(overall.get("macro_f1") or 0.0),
                int(overall.get("n_samples") or 0),
            )
        elif cv_metrics is not None:
            per_month_cv = {}
            per_month_acc = {}
            for kcode, met in dict(cv_metrics.get("per_group_code") or {}).items():
                gname = group_code_to_month.get(int(kcode), str(kcode))
                n = int(met.get("n_samples") or 0)
                rec = per_month_acc.setdefault(
                    gname,
                    {
                        "n_samples": 0,
                        "acc_num": 0.0,
                        "kappa_num": 0.0,
                        "macro_precision_num": 0.0,
                        "macro_recall_num": 0.0,
                        "macro_f1_num": 0.0,
                        "weighted_f1_num": 0.0,
                    },
                )
                rec["n_samples"] += n
                rec["acc_num"] += float(met.get("accuracy") or 0.0) * float(n)
                rec["kappa_num"] += float(met.get("kappa") or 0.0) * float(n)
                rec["macro_precision_num"] += float(met.get("macro_precision") or 0.0) * float(n)
                rec["macro_recall_num"] += float(met.get("macro_recall") or 0.0) * float(n)
                rec["macro_f1_num"] += float(met.get("macro_f1") or 0.0) * float(n)
                rec["weighted_f1_num"] += float(met.get("weighted_f1") or 0.0) * float(n)
                data_usage[model_kind]["val_months"].append(gname)
            for gname, rec in per_month_acc.items():
                n = int(rec.get("n_samples") or 0)
                if n <= 0:
                    continue
                per_month_cv[gname] = {
                    "n_samples": n,
                    "accuracy": float(rec["acc_num"]) / float(n),
                    "kappa": float(rec["kappa_num"]) / float(n),
                    "macro_precision": float(rec["macro_precision_num"]) / float(n),
                    "macro_recall": float(rec["macro_recall_num"]) / float(n),
                    "macro_f1": float(rec["macro_f1_num"]) / float(n),
                    "weighted_f1": float(rec["weighted_f1_num"]) / float(n),
                    "report": None,
                }
            ov = dict(cv_metrics.get("overall") or {})
            val_metrics[model_kind] = {
                "source": str(cv_metrics.get("source") or "kfold_from_train"),
                "split_mode": cv_metrics.get("split_mode"),
                "n_splits": cv_metrics.get("n_splits"),
                "split_detail": cv_metrics.get("split_detail"),
                "outer_fold_metrics": cv_metrics.get("outer_fold_metrics"),
                "final_param_selection": cv_metrics.get("final_param_selection"),
                "overall": {
                    "n_samples": ov.get("n_samples"),
                    "accuracy": ov.get("accuracy"),
                    "kappa": ov.get("kappa"),
                    "macro_precision": ov.get("macro_precision"),
                    "macro_recall": ov.get("macro_recall"),
                    "macro_f1": ov.get("macro_f1"),
                    "weighted_f1": ov.get("weighted_f1"),
                    "report": ov.get("report"),
                },
                "per_month": per_month_cv,
            }
            LOGGER.info(
                "[model=%s] kfold val overall accuracy=%.4f, kappa=%.4f, macro_f1=%.4f, n=%d",
                model_kind,
                float(ov.get("accuracy") or 0.0),
                float(ov.get("kappa") or 0.0),
                float(ov.get("macro_f1") or 0.0),
                int(ov.get("n_samples") or 0),
            )
            gl = cv_metrics.get("group_level") or {}
            gl_oa = gl.get("overall_accuracy")
            if gl_oa is not None:
                LOGGER.info(
                    "[model=%s] kfold ROI-level OA=%.4f, mF1=%.4f, n_rois=%d",
                    model_kind,
                    float(gl_oa),
                    float(gl.get("macro_f1") or 0.0),
                    int(gl.get("n_rois") or 0),
                )
            pms = cv_metrics.get("per_month_stats") or {}
            if pms.get("oa_mean") is not None:
                LOGGER.info(
                    "[model=%s] kfold per-month (equal-weight): OA=%.4f±%.4f, Kappa=%.4f±%.4f, mF1=%.4f±%.4f (n_months=%d)",
                    model_kind,
                    float(pms.get("oa_mean") or 0.0),
                    float(pms.get("oa_std") or 0.0),
                    float(pms.get("kappa_mean") or 0.0),
                    float(pms.get("kappa_std") or 0.0),
                    float(pms.get("mf1_mean") or 0.0),
                    float(pms.get("mf1_std") or 0.0),
                    int(pms.get("n_months") or 0),
                )
        else:
            val_metrics[model_kind] = None
            LOGGER.warning("[model=%s] no validation samples.", model_kind)

    LOGGER.info("=" * 80)
    LOGGER.info("Model Parameter Summary (before inference)")
    LOGGER.info("=" * 80)
    _param_header = f"{'Model':>8s} {'n_est':>6s} {'depth':>5s} {'leaf':>5s} {'split':>5s} {'feat':>6s} {'nodes':>5s} {'samp':>5s} {'CV acc':>8s} {'CV mf1':>8s}"
    LOGGER.info(_param_header)
    LOGGER.info("-" * 80)
    for _mk in MODEL_KINDS:
        _b = model_bundles.get(_mk)
        _vm = val_metrics.get(_mk)
        _bp = dict(_b.model.get_params()) if _b is not None and _b.model is not None else {}
        _cv_acc = "-"
        _cv_mf1 = "-"
        if isinstance(_vm, dict) and _vm.get("overall"):
            _cv_acc = f"{_vm['overall'].get('accuracy', 0):.4f}"
            _cv_mf1 = f"{_vm['overall'].get('macro_f1', 0):.4f}"
        LOGGER.info(
            "%8s %6s %5s %5s %5s %6s %5s %5s %8s %8s",
            _mk,
            str(_bp.get("n_estimators", "-")),
            str(_bp.get("max_depth", "-")),
            str(_bp.get("min_samples_leaf", "-")),
            str(_bp.get("min_samples_split", "-")),
            str(_bp.get("max_features", "-")),
            str(_bp.get("max_leaf_nodes", "-")),
            str(_bp.get("max_samples", "-")),
            _cv_acc,
            _cv_mf1,
        )
    LOGGER.info("=" * 80)

    month_outputs = []
    for a in assets:
        month_protocol = dict(asset_protocols.get(a.group_name) or {})
        per_model_protocol = dict(month_protocol.get("per_model") or {})
        out_rec = {
            "group_name": a.group_name,
            "month_date": a.month_date.isoformat() if a.month_date else None,
            "cache_dir": a.cache_dir,
            "train_shp": a.train_shp,
            "val_shp": a.val_shp,
            "test_shp": a.test_shp,
            "model_stage_eligibility": per_model_protocol,
            "classification_optical_tif": None,
            "classification_optical_binary_tif": None,
            "classification_sar_tif": None,
            "classification_sar_binary_tif": None,
            "classification_full_tif": None,
            "classification_full_binary_tif": None,
            "classification_full_sar_gapfill_tif": None,
            "classification_full_sar_gapfill_binary_tif": None,
            "cloud_mask_tif": a.cloud_mask_tif,
            "shadow_mask_tif": a.shadow_mask_tif,
            "recommended_mapping_tif": None,
            "recommended_model": None,
        }

        if ("optical" in model_bundles) and dict(per_model_protocol.get("optical") or {}).get("predict"):
            out_tif = str(Path(a.cache_dir) / "classification_optical.tif")
            if (not os.path.exists(out_tif)) or args.overwrite:
                _predict_map_with_model(
                    month_asset=a,
                    model_bundle=model_bundles["optical"],
                    dem_file=_asset_dem.get(a.group_name, args.dem_file),
                    out_tif=out_tif,
                    block_size=int(args.block_size),
                    apply_sar_filter=(not bool(args.disable_sar_filter)),
                    force_cloud_non_snow=(not bool(args.disable_cloud_mask_on_optical_full)),
                )
            out_rec["classification_optical_tif"] = out_tif
            out_rec["classification_optical_binary_tif"] = _convert_classification_to_binary_tif(
                src_tif=out_tif,
                out_tif=str(Path(a.cache_dir) / "classification_optical_binary.tif"),
                snow_class_ids=binary_snow_class_ids,
                overwrite=bool(args.overwrite),
            )
            data_usage["optical"]["predict_months"].append(a.group_name)

        if ("sar" in model_bundles) and dict(per_model_protocol.get("sar") or {}).get("predict"):
            out_tif = str(Path(a.cache_dir) / "classification_sar.tif")
            if (not os.path.exists(out_tif)) or args.overwrite:
                _predict_map_with_model(
                    month_asset=a,
                    model_bundle=model_bundles["sar"],
                    dem_file=_asset_dem.get(a.group_name, args.dem_file),
                    out_tif=out_tif,
                    block_size=int(args.block_size),
                    apply_sar_filter=(not bool(args.disable_sar_filter)),
                    force_cloud_non_snow=(not bool(args.disable_cloud_mask_on_optical_full)),
                )
            out_rec["classification_sar_tif"] = out_tif
            out_rec["classification_sar_binary_tif"] = _convert_classification_to_binary_tif(
                src_tif=out_tif,
                out_tif=str(Path(a.cache_dir) / "classification_sar_binary.tif"),
                snow_class_ids=binary_snow_class_ids,
                overwrite=bool(args.overwrite),
            )
            data_usage["sar"]["predict_months"].append(a.group_name)

        if ("full" in model_bundles) and dict(per_model_protocol.get("full") or {}).get("predict"):
            out_tif = str(Path(a.cache_dir) / "classification_full.tif")
            if (not os.path.exists(out_tif)) or args.overwrite:
                _predict_map_with_model(
                    month_asset=a,
                    model_bundle=model_bundles["full"],
                    dem_file=_asset_dem.get(a.group_name, args.dem_file),
                    out_tif=out_tif,
                    block_size=int(args.block_size),
                    apply_sar_filter=(not bool(args.disable_sar_filter)),
                    force_cloud_non_snow=(not bool(args.disable_cloud_mask_on_optical_full)),
                )
            out_rec["classification_full_tif"] = out_tif
            out_rec["classification_full_binary_tif"] = _convert_classification_to_binary_tif(
                src_tif=out_tif,
                out_tif=str(Path(a.cache_dir) / "classification_full_binary.tif"),
                snow_class_ids=binary_snow_class_ids,
                overwrite=bool(args.overwrite),
            )
            data_usage["full"]["predict_months"].append(a.group_name)

        if out_rec["classification_full_tif"] and out_rec["classification_sar_tif"]:
            gapfill_out = str(Path(a.cache_dir) / "classification_full_sar_gapfill.tif")
            gapfill_tif = _run_full_sar_cloud_gapfill(
                month_asset=a,
                full_tif=str(out_rec["classification_full_tif"]),
                sar_tif=str(out_rec["classification_sar_tif"]),
                out_tif=gapfill_out,
                overwrite=bool(args.overwrite),
                include_shadow=(not bool(args.disable_gapfill_shadow)),
            )
            if gapfill_tif and os.path.exists(str(gapfill_tif)):
                out_rec["classification_full_sar_gapfill_tif"] = str(gapfill_tif)
                out_rec["classification_full_sar_gapfill_binary_tif"] = _convert_classification_to_binary_tif(
                    src_tif=str(gapfill_tif),
                    out_tif=str(Path(a.cache_dir) / "classification_full_sar_gapfill_binary.tif"),
                    snow_class_ids=binary_snow_class_ids,
                    overwrite=bool(args.overwrite),
                )

        if out_rec["classification_full_sar_gapfill_binary_tif"]:
            out_rec["recommended_model"] = "full_sar_gapfill_binary"
            out_rec["recommended_mapping_tif"] = out_rec["classification_full_sar_gapfill_binary_tif"]
        elif out_rec["classification_full_binary_tif"]:
            out_rec["recommended_model"] = "full_binary"
            out_rec["recommended_mapping_tif"] = out_rec["classification_full_binary_tif"]
        elif out_rec["classification_optical_binary_tif"]:
            out_rec["recommended_model"] = "optical_binary"
            out_rec["recommended_mapping_tif"] = out_rec["classification_optical_binary_tif"]
        elif out_rec["classification_sar_binary_tif"]:
            out_rec["recommended_model"] = "sar_binary"
            out_rec["recommended_mapping_tif"] = out_rec["classification_sar_binary_tif"]
        elif out_rec["classification_full_sar_gapfill_tif"]:
            out_rec["recommended_model"] = "full_sar_gapfill"
            out_rec["recommended_mapping_tif"] = out_rec["classification_full_sar_gapfill_tif"]
        elif out_rec["classification_full_tif"]:
            out_rec["recommended_model"] = "full"
            out_rec["recommended_mapping_tif"] = out_rec["classification_full_tif"]
        elif out_rec["classification_optical_tif"]:
            out_rec["recommended_model"] = "optical"
            out_rec["recommended_mapping_tif"] = out_rec["classification_optical_tif"]
        elif out_rec["classification_sar_tif"]:
            out_rec["recommended_model"] = "sar"
            out_rec["recommended_mapping_tif"] = out_rec["classification_sar_tif"]

        month_outputs.append(out_rec)

    month_by_group = {str(x.get("group_name")): x for x in month_outputs}
    for model_kind in MODEL_KINDS:
        for a in assets:
            protocol = dict(asset_protocols.get(a.group_name, {}).get("per_model", {}).get(model_kind, {}))
            if not protocol.get("test_eval"):
                continue
            m = month_by_group.get(a.group_name, {})
            tif_key = f"classification_{model_kind}_tif"
            if m.get(tif_key) and _has_file(m.get("test_shp")):
                data_usage[model_kind]["test_eval_months"].append(a.group_name)

    for model_kind in MODEL_KINDS:
        for k in ["train_months", "val_months", "predict_months", "test_eval_months"]:
            data_usage[model_kind][k] = sorted(set(data_usage[model_kind][k]))

    # ==================== 消融实验 ====================
    if bool(getattr(args, "ablation", False)):
        _run_ablation_full(args, model_bundles, model_training, data_usage, asset_protocols, assets, class_map, binary_snow_class_ids)

    manifest = {
        "module": "module2_mapping",
        "module1_manifest": str(Path(args.module1_manifest).resolve()),
        "roi_root": str(Path(args.roi_root).resolve()),
        "dem_file": str(Path(args.dem_file).resolve()),
        "class_field": args.class_field,
        "class_map": class_map,
        "class_map_binary": binary_class_map,
        "binary_eval": {
            "enabled": True,
            "snow_class_ids": [int(x) for x in binary_snow_class_ids],
            "snow_label": int(BINARY_SNOW_LABEL),
            "non_snow_label": int(BINARY_NON_SNOW_LABEL),
        },
        "prediction_cloud_mask_policy": {
            "optical_full_force_non_snow": bool(not bool(args.disable_cloud_mask_on_optical_full)),
            "cloud_mask_source": "module1 cloud_mask.tif",
        },
        "cv_strategy": {
            "mode": "nested_group_kfold",
            "group_mode": "month_roi_block",
            "block_size_m": float(args.cv_block_size_m),
            "outer_kfold_splits": int(args.kfold_splits),
            "inner_kfold_splits": int(args.kfold_inner_splits),
            "kfold_min_class_coverage": float(args.kfold_min_class_coverage),
            "rf_search_random_iter": int(args.rf_search_iter),
            "rf_candidate_count": int(args.rf_search_iter) + 1,
            "rf_search_space": {
                "optical_full": {
                    "max_depth": [5, 12],
                    "min_samples_leaf": "0.5%-3% of N, capped by 0.15x minority",
                    "min_samples_split": "2-5x min_samples_leaf",
                    "max_features": "float [0.30, 0.60]",
                    "max_leaf_nodes": [20, 200],
                    "max_samples": [0.30, 0.80],
                },
                "sar": {
                    "max_depth": [5, 12],
                    "min_samples_leaf": "0.6%-4% of N, capped by 0.15x minority",
                    "min_samples_split": "2-5x min_samples_leaf",
                    "max_features": "float [0.30, 0.60]",
                    "max_leaf_nodes": [20, 200],
                    "max_samples": [0.30, 0.80],
                },
            },
            "max_pixels_per_roi": int(args.max_pixels_per_roi),
            "max_pixels_per_group_class": int(args.max_pixels_per_group_class),
        },
        "split_strategy": split_strategy,
        "holdout_test": holdout_meta,
        "evaluation_protocol": {
            "summary": "Labeled stages use month-matched ROI only. SAR/FULL labeled stages require both optical and SAR in the month. SAR inference can run on SAR-only months. Final outputs/metrics are binary snow vs non-snow.",
            "rules": {
                "optical": {"train_val_test": "optical+roi", "predict": "optical"},
                "sar": {"train_val_test": "optical+sar+roi", "predict": "sar"},
                "full": {"train_val_test": "optical+sar+roi", "predict": "optical+sar"},
            },
        },
        "data_usage": data_usage,
        "model_files": model_files,
        "model_training": model_training,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "months": month_outputs,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    manifest_path = out_root / "module2_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    LOGGER.info("Module-2 done. Manifest: %s", manifest_path)
    return 0


def _select_mapping_tif(month_rec: Dict[str, object], mapping_source: str) -> Optional[str]:
    if mapping_source == "recommended":
        p = month_rec.get("recommended_mapping_tif")
    elif mapping_source == "optical":
        p = month_rec.get("classification_optical_binary_tif") or month_rec.get("classification_optical_tif")
    elif mapping_source == "sar":
        p = month_rec.get("classification_sar_binary_tif") or month_rec.get("classification_sar_tif")
    elif mapping_source == "full":
        p = month_rec.get("classification_full_binary_tif") or month_rec.get("classification_full_tif")
    elif mapping_source == "full_sar_gapfill":
        p = month_rec.get("classification_full_sar_gapfill_binary_tif") or month_rec.get("classification_full_sar_gapfill_tif")
    else:
        raise ValueError(f"Unknown mapping_source: {mapping_source}")

    if p and os.path.exists(str(p)):
        return str(p)
    return None


def _resolve_mapping_source_list(mapping_source: str) -> List[str]:
    text = str(mapping_source or "all").strip().lower()
    if text in {"all", "models", "all_models", "three", "all3", "3"}:
        return ["optical", "sar", "full"]
    if text in {"all_with_gapfill", "models_plus_gapfill", "all4"}:
        return ["optical", "sar", "full", "full_sar_gapfill"]
    valid = {"recommended", "optical", "sar", "full", "full_sar_gapfill"}
    if text not in valid:
        raise ValueError(f"Unknown mapping_source: {mapping_source}")
    return [text]


def run_module3(args: argparse.Namespace) -> int:
    with open(args.module2_manifest, "r", encoding="utf-8") as f:
        mod2 = json.load(f)

    months = list(mod2.get("months", []))
    if not months:
        LOGGER.warning("Module3: no month records in module2 manifest.")

    mapping_sources = _resolve_mapping_source_list(args.mapping_source)
    output_months = []
    for m in months:
        group_name = str(m.get("group_name"))
        # Skip non-YYYYMM folders (e.g. "rb" test area) — snowline extraction not applicable
        if _parse_strict_yyyymm_folder_name(group_name) is None:
            LOGGER.info("[%s] Non-YYYYMM folder, skip snowline extraction.", group_name)
            continue
        cache_dir = str(m.get("cache_dir") or "")
        for mapping_source in mapping_sources:
            mapping_tif = _select_mapping_tif(m, mapping_source)
            out_shp = str(Path(cache_dir) / f"snowline_{mapping_source}.shp")

            rec = {
                "group_name": group_name,
                "mapping_source": mapping_source,
                "input_mapping_tif": mapping_tif,
                "snowline_shp": None,
                "status": "skipped",
                "reason": None,
            }

            if not mapping_tif:
                rec["reason"] = "missing_mapping_tif"
                output_months.append(rec)
                continue

            if (not os.path.exists(out_shp)) or args.overwrite:
                sl_args = argparse.Namespace(
                    input_tif=mapping_tif,
                    clip_shp=args.clip_shp,
                    output_shp=out_shp,
                    preclipped_input=bool(args.preclipped_input),
                    disable_boundary_trim=bool(args.disable_boundary_trim),
                    snow_classes=[int(v) for v in args.snow_classes],
                    pixel_resolution=float(args.pixel_resolution),
                    ray_pixel_length=int(args.ray_pixel_length),
                    angle_step=int(args.angle_step),
                    intersection_threshold=int(args.intersection_threshold),
                    buffer_distance_meters=float(args.buffer_distance_meters),
                    min_component_pixels=int(args.min_component_pixels),
                    min_contour_points=int(args.min_contour_points),
                    min_contour_length=float(args.min_contour_length),
                    min_trim_length=float(args.min_trim_length),
                    n_jobs=int(args.n_jobs),
                    enable_mask_morphology=bool(args.enable_mask_morphology),
                    morphology_kernel_size=int(args.morphology_kernel_size),
                    enable_component_filter=bool(args.enable_component_filter),
                    enable_contour_points_filter=bool(args.enable_contour_points_filter),
                    enable_contour_length_filter=bool(args.enable_contour_length_filter),
                    enable_origin_3x3_filter=bool(args.enable_origin_3x3_filter),
                    origin_neighbor_size=int(args.origin_neighbor_size),
                    enable_ray_topology_filter=bool(args.enable_ray_topology_filter),
                    enable_containment_filter=bool(args.enable_containment_filter),
                    encoding=str(args.encoding),
                )
                LOGGER.info("[%s][%s] run snowline extraction from %s", group_name, mapping_source, mapping_tif)
                snowline_extraction.run_extraction(sl_args)

            rec["snowline_shp"] = out_shp if os.path.exists(out_shp) else None
            rec["status"] = "done" if rec["snowline_shp"] else "failed"
            if rec["status"] == "failed":
                rec["reason"] = "snowline_output_not_found"
            output_months.append(rec)

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "module": "module3_snowline",
        "module2_manifest": str(Path(args.module2_manifest).resolve()),
        "mapping_source": args.mapping_source,
        "mapping_sources": mapping_sources,
        "clip_shp": str(args.clip_shp),
        "months": output_months,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    manifest_path = out_root / "module3_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    LOGGER.info("Module-3 done. Manifest: %s", manifest_path)
    return 0


def _resolve_manual_snowline_path(
    manual_root: str,
    group_name: str,
    expected_name: str,
) -> Optional[str]:
    base = Path(manual_root) / group_name
    if (not base.exists()) or (not base.is_dir()):
        return None

    p = base / expected_name
    if p.exists():
        return str(p)

    shp_candidates = sorted(list(base.glob("*.shp")), key=lambda x: x.name.lower())
    snowline_like = [x for x in shp_candidates if "snowline" in x.name.lower() or "sla" in x.name.lower()]
    if snowline_like:
        return str(snowline_like[0])
    if shp_candidates:
        return str(shp_candidates[0])

    gdb_candidates = sorted(list(base.glob("*.gdb")), key=lambda x: x.name.lower())
    if gdb_candidates:
        return str(gdb_candidates[0])
    return None


def _run_mapping_accuracy(
    class_tif: str,
    test_shp: str,
    out_dir: str,
    prefix: str,
    class_field: str,
    class_map: Dict[str, int],
) -> Dict[str, object]:
    assess_args = argparse.Namespace(
        classification_tif=class_tif,
        test_roi_shp=test_shp,
        class_field=class_field,
        output_dir=out_dir,
        output_prefix=prefix,
        label_map=class_map,
        evaluate_class_ids=sorted({int(v) for v in class_map.values()}),
        ignore_raster_nodata=False,
        report_encoding="utf-8",
    )
    return snow_accuracy_assessment.run_assessment(assess_args)


def _resolve_model_eval_tif(
    month_rec: Dict[str, object],
    model_key: str,
    binary_eval: bool,
    binary_snow_class_ids: Sequence[int],
    overwrite: bool = False,
) -> Optional[str]:
    raw_key_map = {
        "optical": "classification_optical_tif",
        "sar": "classification_sar_tif",
        "full": "classification_full_tif",
    }
    bin_key_map = {
        "optical": "classification_optical_binary_tif",
        "sar": "classification_sar_binary_tif",
        "full": "classification_full_binary_tif",
    }
    raw_key = raw_key_map.get(model_key)
    bin_key = bin_key_map.get(model_key)
    if raw_key is None or bin_key is None:
        return None

    if binary_eval:
        p_bin = month_rec.get(bin_key)
        if p_bin and os.path.exists(str(p_bin)) and (not overwrite):
            return str(p_bin)
        p_raw = month_rec.get(raw_key)
        if p_raw and os.path.exists(str(p_raw)):
            cache_dir = str(month_rec.get("cache_dir") or Path(str(p_raw)).parent)
            out_tif = str(Path(cache_dir) / f"{Path(str(p_raw)).stem}_binary_for_eval.tif")
            out = _convert_classification_to_binary_tif(
                src_tif=str(p_raw),
                out_tif=out_tif,
                snow_class_ids=binary_snow_class_ids,
                overwrite=bool(overwrite),
            )
            if out and os.path.exists(str(out)):
                return str(out)
        return None

    p = month_rec.get(raw_key)
    if p and os.path.exists(str(p)):
        return str(p)
    return None


def _merge_study_areas(shp_paths: List[str]) -> gpd.GeoDataFrame:
    """Merge multiple study area polygon shapefiles into one GeoDataFrame."""
    frames = [gpd.read_file(p) for p in shp_paths]
    union = frames[0].geometry.unary_union
    for f in frames[1:]:
        union = union.union(f.geometry.unary_union)
    return gpd.GeoDataFrame(geometry=[union], crs=frames[0].crs)


def _clip_snowline(snowline_gdf: gpd.GeoDataFrame, clip_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clip snowline GeoDataFrame to study area boundary."""
    if snowline_gdf.crs != clip_gdf.crs:
        clip_gdf = clip_gdf.to_crs(snowline_gdf.crs)
    clip_geom = clip_gdf.geometry.unary_union
    return gpd.clip(snowline_gdf, clip_geom)


def _cloud_mask_snowline(snowline_gdf: gpd.GeoDataFrame, cloud_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Subtract cloud areas from snowlines (only remove the overlapping portion, not the whole segment)."""
    if snowline_gdf.crs != cloud_gdf.crs:
        cloud_gdf = cloud_gdf.to_crs(snowline_gdf.crs)
    cloud_geom = cloud_gdf.geometry.unary_union.buffer(0)
    gdf = snowline_gdf.copy()
    gdf.geometry = gdf.geometry.apply(lambda g: g.difference(cloud_geom))
    gdf = gdf[~gdf.geometry.is_empty].copy()
    return gdf


def _load_vector(path: str, layer: Optional[str] = None) -> gpd.GeoDataFrame:
    """Load a vector file (shp or GDB layer)."""
    if (path.endswith(".gdb") or ".gdb" in path) and layer:
        return gpd.read_file(path, layer=layer)
    return gpd.read_file(path)


def run_module4(args: argparse.Namespace) -> int:
    with open(args.module2_manifest, "r", encoding="utf-8") as f:
        mod2 = json.load(f)
    with open(args.module3_manifest, "r", encoding="utf-8") as f:
        mod3 = json.load(f)

    months2 = {str(m.get("group_name")): m for m in list(mod2.get("months", []))}
    months3_by_source: Dict[str, Dict[str, Dict[str, object]]] = {}
    for m in list(mod3.get("months", [])):
        group_name = str(m.get("group_name"))
        source = str(m.get("mapping_source") or mod3.get("mapping_source") or "recommended")
        months3_by_source.setdefault(group_name, {})[source] = m
    all_groups = sorted(set(months2.keys()) | set(months3_by_source.keys()))

    # 加载逐月雪线评定自定义配置
    snowline_eval_cfg: Dict[str, Dict[str, object]] = {}
    if args.snowline_eval_config and os.path.exists(str(args.snowline_eval_config)):
        with open(str(args.snowline_eval_config), "r", encoding="utf-8") as f:
            snowline_eval_cfg = json.load(f)
        LOGGER.info("Module4 snowline eval config loaded: %d months", len(snowline_eval_cfg))

    class_map_multi = {str(k): int(v) for k, v in dict(mod2.get("class_map") or DEFAULT_CLASS_MAP_4).items()}
    binary_from_manifest = {str(k): int(v) for k, v in dict(mod2.get("class_map_binary") or {}).items()}
    binary_cfg = dict(mod2.get("binary_eval") or {})
    binary_eval = bool(args.binary_eval) and not bool(getattr(args, "multiclass_eval", False))
    if binary_eval:
        snow_ids = args.binary_snow_class_ids
        if not snow_ids:
            snow_ids = list(binary_cfg.get("snow_class_ids") or [])
        binary_snow_class_ids = _resolve_binary_snow_class_ids(class_map_multi, snow_ids)
        class_map = binary_from_manifest or _build_binary_class_map(class_map_multi, binary_snow_class_ids)
        LOGGER.info("Module4 mapping evaluation mode: binary (snow ids=%s)", binary_snow_class_ids)
    else:
        binary_snow_class_ids = [int(x) for x in (args.binary_snow_class_ids or [])]
        class_map = class_map_multi
        LOGGER.info("Module4 mapping evaluation mode: multiclass")
    class_field = str(args.class_field or mod2.get("class_field") or "CLASS_NAME")

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    summary_months = []
    overall_mapping_acc = {k: _init_metric_accumulator(sorted({int(v) for v in class_map.values()})) for k in MODEL_KINDS}
    overall_mapping_months = {k: [] for k in MODEL_KINDS}
    # 收集各模型各月的裁剪后雪线，用于最终合并评估
    _merged_pred_parts: Dict[str, List[str]] = {}
    _merged_ref_parts: Dict[str, List[str]] = {}
    _merged_cloud_masks: Dict[str, Optional[str]] = {}
    _merged_clip_dir = os.path.join(str(out_root), "_merged_snowline_parts")
    os.makedirs(_merged_clip_dir, exist_ok=True)
    for g in all_groups:
        m2 = months2.get(g, {})
        cache_dir = str(m2.get("cache_dir") or "")
        if not cache_dir:
            cache_dir = str(out_root / g / "cache")

        rec = {
            "group_name": g,
            "mapping_accuracy": {},
            "snowline_accuracy": {},
        }

        test_shp = m2.get("test_shp")
        model_stage_eligibility = dict(m2.get("model_stage_eligibility") or {})
        map_eval_dir = str(Path(cache_dir) / "accuracy_mapping")
        Path(map_eval_dir).mkdir(parents=True, exist_ok=True)
        has_protocol = bool(model_stage_eligibility)
        for model_key in ["optical", "sar", "full"]:
            tif = _resolve_model_eval_tif(
                month_rec=m2,
                model_key=model_key,
                binary_eval=binary_eval,
                binary_snow_class_ids=binary_snow_class_ids,
                overwrite=bool(args.overwrite or args.overwrite_binary_eval_tif),
            )
            model_elig = dict(model_stage_eligibility.get(model_key) or {})
            test_eval_eligible = bool(model_elig.get("test_eval"))
            if has_protocol and (not test_eval_eligible):
                rec["mapping_accuracy"][model_key] = {
                    "status": "skipped",
                    "reason": "not_eligible_by_protocol",
                }
                continue

            if tif and os.path.exists(str(tif)) and test_shp and os.path.exists(str(test_shp)):
                try:
                    result = _run_mapping_accuracy(
                        class_tif=str(tif),
                        test_shp=str(test_shp),
                        out_dir=map_eval_dir,
                        prefix=f"{model_key}_mapping_accuracy",
                        class_field=class_field,
                        class_map=class_map,
                    )
                    rec["mapping_accuracy"][model_key] = {
                        "status": "done",
                        "eval_mode": ("binary" if binary_eval else "multiclass"),
                        "n_eval_pixels": result.get("n_eval_pixels"),
                        "overall_accuracy": result.get("overall_accuracy"),
                        "kappa": result.get("kappa"),
                        "macro_precision": result.get("macro_precision"),
                        "macro_recall": result.get("macro_recall"),
                        "macro_f1": result.get("macro_f1"),
                        "weighted_f1": result.get("weighted_f1"),
                        "macro_iou": result.get("macro_iou"),
                        "class_metrics": result.get("class_metrics"),
                        "roi_level_accuracy": result.get("roi_level_accuracy"),
                        "report_txt": (result.get("files") or {}).get("report_txt"),
                    }
                    _update_metric_accumulator_from_assessment(overall_mapping_acc[model_key], result)
                    overall_mapping_months[model_key].append(g)
                    roi_acc = result.get("roi_level_accuracy") or {}
                    roi_oa = roi_acc.get("overall_accuracy")
                    if roi_oa is not None:
                        LOGGER.info("[%s][%s] pixel-OA=%.4f pixel-mF1=%.4f  roi-OA=%.4f roi-mF1=%.4f n_rois=%s",
                                    g, model_key,
                                    float(result.get("overall_accuracy", -1)),
                                    float(result.get("macro_f1", -1)),
                                    float(roi_oa),
                                    float(roi_acc.get("macro_f1", -1)),
                                    roi_acc.get("n_rois"))
                except Exception as exc:
                    rec["mapping_accuracy"][model_key] = {
                        "status": "failed",
                        "reason": str(exc),
                    }
            else:
                miss = []
                if not (tif and os.path.exists(str(tif))):
                    miss.append("classification")
                if not (test_shp and os.path.exists(str(test_shp))):
                    miss.append("test_shp")
                rec["mapping_accuracy"][model_key] = {
                    "status": "skipped",
                    "reason": "missing_" + "_and_".join(miss) if miss else "missing_required_inputs",
                }

        # 检查是否有逐月自定义配置
        month_eval_cfg = snowline_eval_cfg.get(g, {})

        if month_eval_cfg:
            # ----- 自定义模式：使用配置的路径和预处理 -----
            manual_snowline = str(month_eval_cfg.get("manual_snowline", ""))
            manual_layer = month_eval_cfg.get("manual_layer") or None
            clip_shps = month_eval_cfg.get("clip_shps") or []
            cloud_mask_src = month_eval_cfg.get("cloud_mask") or None
            cloud_mask_src_layer = month_eval_cfg.get("cloud_mask_layer") or None

            manual_exists = os.path.exists(manual_snowline) if manual_snowline else False
            LOGGER.info("[%s] custom snowline config: manual=%s layer=%s clip=%s cloud=%s",
                        g, manual_snowline, manual_layer, clip_shps, cloud_mask_src)
        else:
            # ----- 默认模式：原有逻辑 -----
            manual_snowline = _resolve_manual_snowline_path(
                manual_root=args.manual_snowline_root,
                group_name=g,
                expected_name=args.manual_snowline_name,
            )
            manual_layer = args.manual_ref_layer
            clip_shps = []
            cloud_mask_src = None

        cloud_mask = str(Path(cache_dir) / "cloud_mask.tif")
        if not os.path.exists(cloud_mask):
            cloud_mask = None

        # 保存原始路径，循环内每次迭代前恢复（防止被临时文件覆盖）
        _orig_manual_snowline = manual_snowline
        _orig_manual_layer = manual_layer
        _orig_cloud_mask = cloud_mask

        snowline_records = dict(months3_by_source.get(g) or {})
        if not snowline_records:
            rec["snowline_accuracy"]["all"] = {
                "status": "skipped",
                "reason": "missing_module3_month_record",
                "manual_snowline": manual_snowline,
            }
        for snowline_source, m3 in sorted(snowline_records.items()):
            # 每次迭代前恢复原始路径（上一轮可能被改成临时文件并已删除）
            manual_snowline = _orig_manual_snowline
            manual_layer = _orig_manual_layer
            if month_eval_cfg:
                cloud_mask = _orig_cloud_mask
            pred_snowline = m3.get("snowline_shp")
            manual_ok = bool(manual_snowline and (os.path.exists(manual_snowline) or manual_layer))
            if pred_snowline and os.path.exists(str(pred_snowline)) and manual_ok:
                source_safe = _safe_name(str(snowline_source))
                line_out_dir = str(Path(cache_dir) / "accuracy_snowline" / source_safe)
                Path(line_out_dir).mkdir(parents=True, exist_ok=True)

                # 自定义模式：预处理（裁剪 + 云掩膜）
                tmp_dir = None
                if month_eval_cfg and clip_shps:
                    tmp_dir = tempfile.mkdtemp(prefix=f"sl_acc_{g}_")
                    LOGGER.info("[%s][%s] pre-clip snowlines with %s", g, snowline_source, clip_shps)

                    # 加载 + 合并研究区
                    study_gdf = _merge_study_areas([str(p) for p in clip_shps])

                    # 裁剪算法雪线
                    algo_gdf = gpd.read_file(str(pred_snowline))
                    algo_clipped = _clip_snowline(algo_gdf, study_gdf)
                    algo_tmp = os.path.join(tmp_dir, "algo_clipped.shp")
                    algo_clipped.to_file(algo_tmp)

                    # 裁剪手工雪线
                    man_gdf = _load_vector(manual_snowline, manual_layer)
                    man_clipped = _clip_snowline(man_gdf, study_gdf)
                    man_tmp = os.path.join(tmp_dir, "manual_clipped.shp")
                    man_clipped.to_file(man_tmp)

                    # 云掩膜
                    if cloud_mask_src and cloud_mask_src_layer:
                        cloud_gdf = _load_vector(str(cloud_mask_src), str(cloud_mask_src_layer))
                        algo_gdf2 = gpd.read_file(algo_tmp)
                        man_gdf2 = gpd.read_file(man_tmp)
                        algo_masked = _cloud_mask_snowline(algo_gdf2, cloud_gdf)
                        man_masked = _cloud_mask_snowline(man_gdf2, cloud_gdf)
                        algo_masked.to_file(algo_tmp)
                        man_masked.to_file(man_tmp)
                        cloud_mask_path = os.path.join(tmp_dir, "cloud_mask.shp")
                        cloud_gdf.to_file(cloud_mask_path)
                        LOGGER.info("[%s][%s] cloud mask applied: %s", g, snowline_source, cloud_mask_src)

                    pred_snowline = algo_tmp
                    manual_snowline = man_tmp
                    manual_layer = None
                    cloud_mask = os.path.join(tmp_dir, "cloud_mask.shp") if (cloud_mask_src and cloud_mask_src_layer) else None

                parser = snowline_line_accuracy_assessment._build_parser()
                cli = parser.parse_args([])
                cli.method = args.snowline_eval_method
                cli.pred = str(pred_snowline)
                cli.pred_layer = None
                cli.ref = str(manual_snowline)
                cli.ref_layer = manual_layer
                cli.cloud_mask = cloud_mask
                cli.cloud_mask_layer = None if month_eval_cfg else args.cloud_mask_layer
                cli.disable_auto_cloud_mask = True
                cli.disable_auto_generate_cloud_mask = True
                cli.dem = args.dem_file
                cli.sample_step = float(args.sample_step_m)
                cli.max_match_distance_m = float(args.max_match_distance_m)
                cli.match_scope = args.match_scope
                cli.subregion_buffer_m = float(args.subregion_buffer_m) if args.subregion_buffer_m is not None else None
                cli.overlap_buffer_m = float(args.overlap_buffer_m)
                cli.out_dir = line_out_dir
                cli.prefix = args.snowline_prefix
                try:
                    line_result = snowline_line_accuracy_assessment.run_assessment(cli)
                    rec["snowline_accuracy"][snowline_source] = {
                        "status": "done",
                        "pred_snowline": str(pred_snowline),
                        "manual_snowline": str(manual_snowline),
                        "cloud_mask": cloud_mask,
                        "preprocessed": bool(month_eval_cfg and clip_shps),
                        "result": line_result,
                    }
                except Exception as exc:
                    rec["snowline_accuracy"][snowline_source] = {
                        "status": "failed",
                        "reason": str(exc),
                        "pred_snowline": str(pred_snowline),
                        "manual_snowline": str(manual_snowline),
                    }
                finally:
                    if tmp_dir and os.path.isdir(tmp_dir):
                        if month_eval_cfg and clip_shps:
                            # 保存裁剪后雪线用于最终合并评估
                            key = f"{snowline_source}"
                            try:
                                _merged_pred_parts.setdefault(key, []).append(str(algo_tmp))
                                _merged_ref_parts.setdefault(key, []).append(str(man_tmp))
                                if cloud_mask and os.path.exists(str(cloud_mask)):
                                    _merged_cloud_masks[key] = str(cloud_mask)
                            except Exception:
                                pass
                        else:
                            shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                miss = []
                if not (pred_snowline and os.path.exists(str(pred_snowline))):
                    miss.append("pred_snowline")
                if not manual_ok:
                    miss.append("manual_snowline")
                rec["snowline_accuracy"][snowline_source] = {
                    "status": "skipped",
                    "reason": "missing_" + "_and_".join(miss) if miss else "missing_pred_or_manual_snowline",
                    "module3_status": m3.get("status"),
                    "module3_reason": m3.get("reason"),
                    "pred_snowline": pred_snowline,
                    "manual_snowline": manual_snowline,
                }

        summary_months.append(rec)

    # ==================== 合并评估：多个月份雪线拼合后统一评定 ====================
    overall_snowline_accuracy: Dict[str, object] = {}
    if _merged_pred_parts:
        LOGGER.info("Running merged snowline accuracy across %d source(s) ...", len(_merged_pred_parts))
        for source_key in sorted(_merged_pred_parts.keys()):
            pred_parts = _merged_pred_parts.get(source_key, [])
            ref_parts = _merged_ref_parts.get(source_key, [])
            cloud_mask_merged = _merged_cloud_masks.get(source_key)
            if not pred_parts or not ref_parts:
                continue
            try:
                # 合并各月裁剪后雪线
                pred_gdfs = [gpd.read_file(p) for p in pred_parts if os.path.exists(p)]
                ref_gdfs = [gpd.read_file(p) for p in ref_parts if os.path.exists(p)]
                if not pred_gdfs or not ref_gdfs:
                    continue
                pred_merged = gpd.GeoDataFrame(
                    geometry=gpd.GeoSeries(pd.concat(pred_gdfs, ignore_index=True).geometry),
                    crs=pred_gdfs[0].crs,
                )
                ref_merged = gpd.GeoDataFrame(
                    geometry=gpd.GeoSeries(pd.concat(ref_gdfs, ignore_index=True).geometry),
                    crs=ref_gdfs[0].crs,
                )
                # 写出合并文件
                merged_dir = os.path.join(str(out_root), "snowline_merged")
                os.makedirs(merged_dir, exist_ok=True)
                pred_path = os.path.join(merged_dir, f"pred_merged_{source_key}.shp")
                ref_path = os.path.join(merged_dir, f"ref_merged_{source_key}.shp")
                pred_merged.to_file(pred_path)
                ref_merged.to_file(ref_path)
                LOGGER.info("[merged][%s] pred=%d, ref=%d", source_key, len(pred_merged), len(ref_merged))

                # 运行合并精度评定
                source_safe = _safe_name(source_key)
                merged_out_dir = str(Path(merged_dir) / source_safe)
                Path(merged_out_dir).mkdir(parents=True, exist_ok=True)
                parser = snowline_line_accuracy_assessment._build_parser()
                cli = parser.parse_args([])
                cli.method = args.snowline_eval_method
                cli.pred = pred_path
                cli.pred_layer = None
                cli.ref = ref_path
                cli.ref_layer = None
                cli.cloud_mask = cloud_mask_merged
                cli.cloud_mask_layer = None
                cli.disable_auto_cloud_mask = True
                cli.disable_auto_generate_cloud_mask = True
                cli.dem = args.dem_file
                cli.sample_step = float(args.sample_step_m)
                cli.max_match_distance_m = float(args.max_match_distance_m)
                cli.match_scope = args.match_scope
                cli.subregion_buffer_m = float(args.subregion_buffer_m) if args.subregion_buffer_m is not None else None
                cli.overlap_buffer_m = float(args.overlap_buffer_m)
                cli.out_dir = merged_out_dir
                cli.prefix = f"snowline_merged_{source_key}"
                merged_result = snowline_line_accuracy_assessment.run_assessment(cli)
                overall_snowline_accuracy[source_key] = {
                    "status": "done",
                    "months_merged": sorted(set(str(m.get("group_name")) for m in summary_months
                                                if str(source_key) in m.get("snowline_accuracy", {}))),
                    "pred_parts": pred_parts,
                    "ref_parts": ref_parts,
                    "result": merged_result,
                }
                LOGGER.info("[merged][%s] MAE=%.3f, overlap=%.4f, unmatched=%.4f",
                            source_key,
                            float((merged_result.get("distance_m") or {}).get("manual_to_auto", {}).get("mae_m", -1)),
                            float((merged_result.get("overlap") or {}).get("overlap_rate", -1)),
                            float((merged_result.get("counts") or {}).get("unmatched_ref_points", -1)))
            except Exception as exc:
                overall_snowline_accuracy[source_key] = {
                    "status": "failed",
                    "reason": str(exc),
                }
                LOGGER.warning("[merged][%s] failed: %s", source_key, str(exc))

    # 清理裁剪后临时文件
    if _merged_pred_parts:
        for parts in list(_merged_pred_parts.values()) + list(_merged_ref_parts.values()):
            for p in parts:
                try:
                    d = os.path.dirname(str(p))
                    if os.path.isdir(d) and "_sl_acc_" in d:
                        shutil.rmtree(d, ignore_errors=True)
                except Exception:
                    pass

    overall_mapping_accuracy = {}
    for model_key in MODEL_KINDS:
        fin = _finalize_metric_accumulator(overall_mapping_acc[model_key])
        if fin is None:
            overall_mapping_accuracy[model_key] = {
                "status": "skipped",
                "reason": "no_evaluated_months",
                "evaluated_months": [],
            }
        else:
            overall_mapping_accuracy[model_key] = {
                "status": "done",
                "evaluated_months": sorted(set(overall_mapping_months[model_key])),
                "n_eval_pixels": fin.get("n_eval_pixels"),
                "overall_accuracy": fin.get("overall_accuracy"),
                "kappa": fin.get("kappa"),
                "macro_precision": fin.get("macro_precision"),
                "macro_recall": fin.get("macro_recall"),
                "macro_f1": fin.get("macro_f1"),
                "weighted_f1": fin.get("weighted_f1"),
                "macro_iou": fin.get("macro_iou"),
                "class_metrics": fin.get("class_metrics"),
            }

    manifest = {
        "module": "module4_accuracy",
        "module2_manifest": str(Path(args.module2_manifest).resolve()),
        "module3_manifest": str(Path(args.module3_manifest).resolve()),
        "manual_snowline_root": str(Path(args.manual_snowline_root).resolve()),
        "mapping_eval_mode": ("binary" if binary_eval else "multiclass"),
        "binary_snow_class_ids": [int(x) for x in binary_snow_class_ids],
        "snowline_accuracy_sources": sorted({str(m.get("mapping_source") or "recommended") for m in list(mod3.get("months", []))}),
        "months": summary_months,
        "overall_mapping_accuracy": overall_mapping_accuracy,
        "overall_snowline_accuracy": overall_snowline_accuracy,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    manifest_path = out_root / "module4_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    LOGGER.info("Module-4 done. Manifest: %s", manifest_path)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-month snow workflow (new project).",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pall = sub.add_parser("all", help="Run all modules (1→2→3→4) in sequence.")
    pall.add_argument("--overwrite", action="store_true", help="Overwrite model outputs (training, mapping, evaluation).")
    pall.add_argument("--overwrite-preprocess", action="store_true", help="Also overwrite preprocessing cache (optical, SAR, collocation).")
    pall.add_argument("--holdout-test-group", default=None, help="Comma-separated holdout month groups.")
    pall.add_argument("--no-clip", action="store_true", default=False, help="Disable cropping (cropping enabled by default).")
    pall.add_argument("--clip-shp", default=r"D:\seceret\report\yjq\zln_sdp_merged.shp", help="Main study area boundary shapefile.")
    pall.add_argument("--extra-test-clip-shp", default=r"D:\seceret\report\yjq\rb.shp", help="Extra test area boundary shapefile (e.g. Rongbuk Glacier).")

    p1 = sub.add_parser("module1", help="Run module-1 preprocessing.")
    p1.add_argument(
        "--monthly-root",
        default=None,
        help="Single root that contains month subfolders with mixed S1/S2 (legacy mode).",
    )
    p1.add_argument(
        "--s1-root",
        default=r"D:\seceret\report\img\sentinels1",
        help="Sentinel-1 monthly root (dual-root mode).",
    )
    p1.add_argument(
        "--s2-root",
        default=r"D:\seceret\report\img\sentinels2",
        help="Sentinel-2 monthly root (dual-root mode).",
    )
    p1.add_argument(
        "--s1-temp-root",
        default=r"D:\seceret\report\img\sentinels1temp",
        help="Optional temporary root for SAR intermediate files.",
    )
    p1.add_argument(
        "--s2-temp-root",
        default=r"D:\seceret\report\img\sentinels2temp",
        help="Optional temporary root for S2 unzip/cache files.",
    )
    p1.add_argument("--dem-file", default=r"D:\seceret\30mdem\merged_astgtm_from_dem_folder.tif", help="Main DEM file path (SDP/ZLN).")
    p1.add_argument("--extra-test-dem-file", default=r"D:\seceret\report\rbdem\rongbuk_merged_dem.tif", help="Extra test area DEM (e.g. Rongbuk Glacier). Auto-selected for months intersecting --extra-test-clip-shp.")
    p1.add_argument("--out-root", default=r"D:\seceret\report\img\module1_meta", help="Module-1 output root.")
    p1.add_argument("--epsg", default=sarprep.DEFAULT_EPSG, help="Target EPSG for SAR preprocessing.")
    p1.add_argument(
        "--sar-backend",
        default="python",
        choices=["python", "snap"],
        help="SAR preprocess/collocation backend. Default=python (SNAP-free).",
    )
    p1.add_argument(
        "--sar-resolution-m",
        type=float,
        default=DEFAULT_SAR_RESOLUTION_M,
        help="Target resolution (meters) for SAR geocoding in python backend.",
    )
    p1.add_argument(
        "--sar-row-chunk",
        type=int,
        default=DEFAULT_SAR_ROW_CHUNK,
        help="Row chunk size for python SAR preprocess/collocation.",
    )
    p1.add_argument(
        "--gpt-path",
        default=os.environ.get("SNAP_GPT", "gpt"),
        help="SNAP GPT executable path (used only when --sar-backend snap).",
    )
    p1.add_argument(
        "--cache-size",
        default=sarprep.DEFAULT_CACHE_SIZE,
        help="SNAP gpt -c parameter (used only when --sar-backend snap).",
    )
    p1.add_argument(
        "--threads",
        type=int,
        default=sarprep.DEFAULT_THREADS,
        help="SNAP gpt -q parameter (used only when --sar-backend snap).",
    )
    p1.add_argument(
        "--mosaic-gap-m",
        type=float,
        default=sarprep.DEFAULT_MOSAIC_GAP_METERS,
        help="Adjacency gap threshold (meters) for SAR same-date mosaic.",
    )
    p1.add_argument(
        "--cloud-prob-threshold",
        type=float,
        default=float(snow_mapping.CLOUD_PROB_THRESHOLD),
        help="Cloud probability threshold for cloud mask generation.",
    )
    p1.add_argument(
        "--nearest-month-limit",
        type=int,
        default=3,
        help="If no same-month optical for SAR collocation, allow nearest optical within N months (default=3).",
    )
    p1.add_argument("--enable-shadow-correction", action="store_true", help="Enable optical shadow correction (disabled by default).")
    p1.add_argument(
        "--shadow-mode",
        default="legacy",
        choices=["legacy", "conservative"],
        help="Optical shadow-correction mode. legacy follows original project workflow; conservative suppresses overbright artifacts.",
    )
    p1.add_argument("--keep-temp-extract", action="store_true", help="Keep temporary extracted S2 zip files.")
    p1.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    p1.add_argument("--no-clip", action="store_true", default=False, help="Disable cropping preprocessed rasters (cropping enabled by default).")
    p1.add_argument(
        "--clip-shp",
        default=r"D:\seceret\report\yjq\zln_sdp_merged.shp",
        help="Main study area boundary shapefile.",
    )
    p1.add_argument(
        "--extra-test-clip-shp",
        default=r"D:\seceret\report\yjq\rb.shp",
        help="Extra test area boundary shapefile (e.g. Rongbuk Glacier).",
    )

    p1c = sub.add_parser(
        "module1-c-correction",
        aliases=["module1_ccorrection"],
        help="Create C-corrected optical stacks from an existing module-1 manifest.",
    )
    p1c.add_argument("--module1-manifest", required=True, help="Existing module1_manifest.json to post-process.")
    p1c.add_argument("--dem-file", required=True, help="DEM file path used to compute slope/aspect/incidence.")
    p1c.add_argument(
        "--out-root",
        default=None,
        help="Output root for the corrected module1_manifest.json. Default: sibling '<module1_meta>_ccorrection'.",
    )
    p1c.add_argument(
        "--suffix",
        default="_c_corrected",
        help="Suffix appended to corrected optical stack filenames.",
    )
    p1c.add_argument("--row-chunk", type=int, default=512, help="Rows per processing chunk.")
    p1c.add_argument("--max-samples", type=int, default=500000, help="Max valid pixels sampled to estimate C per month.")
    p1c.add_argument("--sample-stride", type=int, default=8, help="Pixel stride used while sampling C parameters.")
    p1c.add_argument("--overwrite", action="store_true", help="Overwrite existing corrected optical stacks.")

    p2 = sub.add_parser("module2", help="Run module-2 mapping (cross-month training).")
    p2.add_argument("--module1-manifest", default=r"D:\seceret\report\img\module1_meta\module1_manifest.json", help="Path to module1_manifest.json")
    p2.add_argument("--roi-root", default=r"D:\seceret\report\img\sentinels2temp", help="Root folder containing month-wise ROI shp.")
    p2.add_argument("--dem-file", default=r"D:\seceret\30mdem\merged_astgtm_from_dem_folder.tif", help="Main DEM file path (SDP/ZLN).")
    p2.add_argument("--extra-test-dem-file", default=r"D:\seceret\report\rbdem\rongbuk_merged_dem.tif", help="Extra test area DEM (e.g. Rongbuk Glacier).")
    p2.add_argument("--extra-test-clip-shp", default=r"D:\seceret\report\yjq\rb.shp", help="Extra test area boundary shapefile.")
    p2.add_argument("--out-root", default=r"D:\seceret\report\img\module2_meta", help="Output root (module2 manifest/model files).")
    p2.add_argument("--class-field", default="CLASS_NAME", help="Class field name in ROI shapefiles.")
    p2.add_argument(
        "--class-map-json",
        default=None,
        help="Optional JSON file for class map. Default uses 5-class map: pure_snow/dirty_snow/debris_ice/rock/vegetation.",
    )
    p2.add_argument(
        "--binary-snow-class-ids",
        nargs="+",
        type=int,
        default=None,
        help="Optional class IDs treated as snow when exporting/evaluating binary (snow/non-snow) maps. Default auto-infers from class_map.",
    )
    p2.add_argument("--train-shp-name", default="train_roi.shp", help="Train split shp filename under each month folder.")
    p2.add_argument("--val-shp-name", default="val.shp", help="Validation split shp filename under each month folder (optional).")
    p2.add_argument("--test-shp-name", default="test.shp", help="Test split shp filename under each month folder.")
    p2.add_argument(
        "--test-from-train-val-holdout",
        type=_str2bool,
        default=False,
        help="If true, rebuild test from one holdout month's train+val (legacy mode). Default=false uses provided test shp directly.",
    )
    p2.add_argument(
        "--test-from-train-holdout",
        type=_str2bool,
        default=False,
        help="If true, rebuild test from one holdout month's train only (recommended when only train_roi is available).",
    )
    p2.add_argument(
        "--holdout-test-group",
        default=None,
        help="Comma-separated holdout month group names.",
    )
    p2.add_argument(
        "--holdout-test-month-count",
        type=int,
        default=2,
        help="Number of auto-selected final test months when rebuilding test from train ROI (1 or 2; default=2).",
    )
    p2.add_argument(
        "--auto-holdout-test-when-no-test-shp",
        type=_str2bool,
        default=False,
        help="When no provided test shp exists, automatically reserve 1-2 optical+SAR train-ROI months as final test.",
    )
    p2.add_argument(
        "--holdout-min-class-samples",
        type=int,
        default=0,
        help="Minimum samples per class required in selected holdout month. 0 means auto-estimate from all candidate months.",
    )
    p2.add_argument(
        "--use-train-kfold-val",
        type=_str2bool,
        default=True,
        help="When val shp is absent, generate validation internally via K-fold on train samples.",
    )
    p2.add_argument("--kfold-splits", type=int, default=11, help="Outer folds for nested internal validation.")
    p2.add_argument("--kfold-inner-splits", type=int, default=5, help="Inner folds for RF parameter search inside nested CV.")
    p2.add_argument(
        "--kfold-min-class-coverage",
        type=float,
        default=1.0,
        help="Minimum required class-coverage ratio in each validation fold (1.0 means no required class missing).",
    )
    p2.add_argument(
        "--max-pixels-per-roi",
        type=int,
        default=0,
        help="Optional cap for sampled pixels per ROI polygon (0 disables cap).",
    )
    p2.add_argument(
        "--cv-group-mode",
        default="month_roi_block",
        help="Deprecated: group mode is fixed to month+ROI+spatial-block composite grouping.",
    )
    p2.add_argument(
        "--cv-block-size-m",
        type=float,
        default=500.0,
        help="Spatial block size in meters for CV grouping (default 500).",
    )
    p2.add_argument(
        "--max-pixels-per-group-class",
        type=int,
        default=0,
        help="Optional cap of sampled pixels for each (group, class) bucket (0 disables cap).",
    )
    p2.add_argument("--block-size", type=int, default=300, help="Prediction block size.")
    p2.add_argument("--disable-sar-filter", action="store_true", help="Disable SAR Lee filter during module2 sample extraction/prediction.")
    p2.add_argument(
        "--disable-cloud-mask-on-optical-full",
        action="store_true",
        help="Disable forcing cloud-mask pixels to non-snow during optical/full map prediction.",
    )
    p2.add_argument("--rf-search-iter", type=int, default=15, help="Random RF hyperparameter candidates; one midpoint candidate is added automatically.")
    p2.add_argument("--rf-search-max-train-samples", type=int, default=200000, help="Max training samples used during RF tuning (and K-fold tuning).")
    p2.add_argument("--rf-search-max-val-samples", type=int, default=150000, help="Max validation samples used during RF tuning.")
    p2.add_argument("--rf-search-seed", type=int, default=42, help="Random seed for RF hyperparameter search.")
    p2.add_argument(
        "--disable-gapfill-shadow",
        action="store_true",
        help="In FULL+SAR gap-fill, use cloud mask only (disable shadow mask fill).",
    )
    p2.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    p2.add_argument("--ablation", action="store_true", help="Run feature ablation: drop each feature and report OA/F1 impact.")
    p2.add_argument("--ablation-skip", action="store_true", help="Skip already-completed ablation features (check dropout/ progress markers).")

    p3 = sub.add_parser("module3", help="Run module-3 snowline extraction.")
    p3.add_argument("--module2-manifest", default=r"D:\seceret\report\img\module2_meta\module2_manifest.json", help="Path to module2_manifest.json")
    p3.add_argument("--out-root", default=r"D:\seceret\report\img\module3_meta", help="Output root for module3_manifest.json")
    p3.add_argument(
        "--mapping-source",
        default="all",
        choices=["all", "all_with_gapfill", "recommended", "optical", "sar", "full", "full_sar_gapfill"],
        help="Which mapping output is used as module3 input. Default all extracts optical, sar, and full snowlines.",
    )
    p3.add_argument("--clip-shp", default=r"D:\seceret\report\yjq\zln_sdp_merged.shp", help="Study area boundary shapefile.")
    p3.add_argument("--preclipped-input", type=_str2bool, default=False, help="Whether mapping raster is already clipped.")
    p3.add_argument("--disable-boundary-trim", type=_str2bool, default=False, help="Disable inward buffer trim at boundary.")
    p3.add_argument("--snow-classes", nargs="+", type=int, default=[1], help="Class IDs treated as snow.")
    p3.add_argument("--pixel-resolution", type=float, default=10.0)
    p3.add_argument("--ray-pixel-length", type=int, default=5000)
    p3.add_argument("--angle-step", type=int, default=15)
    p3.add_argument("--intersection-threshold", type=int, default=2)
    p3.add_argument("--buffer-distance-meters", type=float, default=500.0)
    p3.add_argument("--min-component-pixels", type=int, default=2500)
    p3.add_argument("--min-contour-points", type=int, default=50)
    p3.add_argument("--min-contour-length", type=float, default=200.0)
    p3.add_argument("--min-trim-length", type=float, default=250.0)
    p3.add_argument("--n-jobs", type=int, default=-1)
    p3.add_argument("--enable-mask-morphology", type=_str2bool, default=False)
    p3.add_argument("--morphology-kernel-size", type=int, default=3)
    p3.add_argument("--enable-component-filter", type=_str2bool, default=True)
    p3.add_argument("--enable-contour-points-filter", type=_str2bool, default=True)
    p3.add_argument("--enable-contour-length-filter", type=_str2bool, default=True)
    p3.add_argument("--enable-origin-3x3-filter", type=_str2bool, default=False)
    p3.add_argument("--origin-neighbor-size", type=int, default=3)
    p3.add_argument("--enable-ray-topology-filter", type=_str2bool, default=False)
    p3.add_argument("--enable-containment-filter", type=_str2bool, default=True)
    p3.add_argument("--encoding", default="GBK")
    p3.add_argument("--overwrite", action="store_true")

    p4 = sub.add_parser("module4", help="Run module-4 accuracy assessment.")
    p4.add_argument("--module2-manifest", default=r"D:\seceret\report\img\module2_meta\module2_manifest.json", help="Path to module2_manifest.json")
    p4.add_argument("--module3-manifest", default=r"D:\seceret\report\img\module3_meta\module3_manifest.json", help="Path to module3_manifest.json")
    p4.add_argument("--manual-snowline-root", default=r"D:\seceret\report\img\snowlineas", help="Root folder of month-wise manual snowline vectors.")
    p4.add_argument("--dem-file", default=r"D:\seceret\30mdem\merged_astgtm_from_dem_folder.tif", help="DEM path for snowline elevation metrics.")
    p4.add_argument("--out-root", default=r"D:\seceret\report\img\module4_meta", help="Output root for module4_manifest.json")
    p4.add_argument("--class-field", default=None, help="Override class field for mapping accuracy.")
    p4.add_argument(
        "--binary-eval",
        type=_str2bool,
        default=True,
        help="Evaluate mapping accuracy in binary mode (snow/non-snow). Default=true. Use 'false' for multiclass.",
    )
    p4.add_argument(
        "--multiclass-eval",
        action="store_true",
        default=False,
        help="Shorthand for --binary-eval=false (multiclass evaluation).",
    )
    p4.add_argument(
        "--binary-snow-class-ids",
        nargs="+",
        type=int,
        default=None,
        help="Optional override of snow class IDs for binary mapping accuracy.",
    )
    p4.add_argument(
        "--overwrite-binary-eval-tif",
        action="store_true",
        help="If module2 binary map is missing, regenerate temporary binary eval tif even if it already exists.",
    )
    p4.add_argument("--manual-snowline-name", default="manual_snowline.shp", help="Expected manual snowline filename in each month folder.")
    p4.add_argument("--manual-ref-layer", default=None, help="Manual reference layer name (for GDB/GPKG).")
    p4.add_argument("--cloud-mask-layer", default="cloud", help="Cloud mask layer name when cloud mask is vector GDB/GPKG.")
    p4.add_argument("--snowline-eval-method", choices=["default", "tc2025"], default="tc2025")
    p4.add_argument("--sample-step-m", type=float, default=50.0)
    p4.add_argument("--max-match-distance-m", type=float, default=500.0)
    p4.add_argument("--match-scope", choices=["global", "subregion"], default="subregion")
    p4.add_argument("--subregion-buffer-m", type=float, default=None)
    p4.add_argument("--overlap-buffer-m", type=float, default=50.0)
    p4.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    p4.add_argument("--snowline-prefix", default="snowline_accuracy")
    p4.add_argument(
        "--snowline-eval-config",
        default=r"D:\pythonProject\snow_monthly_pipeline\snowline_eval_config.json",
        help="Optional JSON config for per-month manual snowline overrides + study-area clipping + cloud masking.",
    )

    return p


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if args.command == "all":
        # 分别用各模块默认参数构造 args，只把 --overwrite 和 --log-level 透传
        # module1
        a1 = parser.parse_args(["module1"])
        a1.overwrite = args.overwrite
        a1.overwrite_preprocess = bool(getattr(args, "overwrite_preprocess", False))
        a1.log_level = args.log_level
        a1.no_clip = bool(getattr(args, "no_clip", False))
        a1.clip_shp = getattr(args, "clip_shp", None)
        a1.extra_test_clip_shp = getattr(args, "extra_test_clip_shp", None)
        ret = run_module1(a1)
        if ret != 0:
            return ret
        # module2
        a2 = parser.parse_args(["module2"])
        a2.overwrite = args.overwrite
        a2.log_level = args.log_level
        a2.holdout_test_group = getattr(args, "holdout_test_group", None)
        a2.extra_test_dem_file = getattr(args, "extra_test_dem_file", r"D:\seceret\report\rbdem\rongbuk_merged_dem.tif")
        a2.extra_test_clip_shp = getattr(args, "extra_test_clip_shp", r"D:\seceret\report\yjq\rb.shp")
        ret = run_module2(a2)
        if ret != 0:
            return ret
        # module3
        a3 = parser.parse_args(["module3"])
        a3.overwrite = args.overwrite
        a3.log_level = args.log_level
        ret = run_module3(a3)
        if ret != 0:
            return ret
        # module4
        a4 = parser.parse_args(["module4"])
        a4.overwrite = args.overwrite
        a4.log_level = args.log_level
        return run_module4(a4)
    if args.command == "module1":
        return run_module1(args)
    if args.command in {"module1-c-correction", "module1_ccorrection"}:
        return run_module1_c_correction(args)
    if args.command == "module2":
        return run_module2(args)
    if args.command == "module3":
        return run_module3(args)
    if args.command == "module4":
        return run_module4(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

