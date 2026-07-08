# -*- coding: utf-8 -*-
"""
高山积雪多源随机森林分类 (RF + 光学+SAR+DEM + ROI + GLCM + 云掩膜填补)
修复版本：
  - 修复云区"双重归一化"Bug
  - 云区独立 SAR+DEM+SAR纹理 子模型推理，不再用虚假光学特征填充
  - 晴空区 / 云区分别走不同推理路径，结果合并输出

说明：
- 本文件专注“积雪制图”。
- 入口函数是 `run_mapping(args=None)`。
- `args` 是一个包含属性的对象（例如 SimpleNamespace），字段见 `_default_mapping_args()`。
"""
import os, re, time, warnings
import json
os.environ['CPL_LOG'] = 'NUL'
os.environ['GDAL_DATA'] = ''
import logging
logging.getLogger('rasterio').setLevel(logging.ERROR)
warnings.filterwarnings('ignore')
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from rasterio.io import MemoryFile
import geopandas as gpd
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter
from skimage.transform import resize as sk_resize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, ParameterSampler, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import gc

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:
    StratifiedGroupKFold = None

# ==================== 用户设置 ====================
DEFAULT_CORE_FOLDER   = r"D:\seceret\past\senceshi\all_bands_mosaic_10m"
DEFAULT_SAR_FILE      = r"D:\seceret\past\SARVV\subset_1_of_subset_0_of_mosaic10mresampling.tif"
DEFAULT_DEM_FILE      = r"D:\seceret\30mdem\merged_astgtm.tif"
DEFAULT_ROI_TRAIN_SHP = r"D:\seceret\past\train_sample\train_sample.shp"
DEFAULT_CLIP_SHP      = r"D:\seceret\past\test_area\area_1.shp"
DEFAULT_OUT_DIR       = r"D:\seceret\merged\output_1"
DEFAULT_FALSE_COLOR_DIR = r"D:\seceret\merged\temp_1"
DEFAULT_FALSE_COLOR_NAME = "B8B4B3.tif"
DEFAULT_TRUE_COLOR_NAME = "B4B3B2.tif"
DEFAULT_SHADOW_TRUE_COLOR_NAME = "B4B3B2_shadow_corrected.tif"
DEFAULT_SHADOW_MASK_NAME = "optical_shadow_mask.tif"

CLASS_COLORS = {
    0: (50, 50, 50),      # 非雪（深灰）
    1: (200, 240, 255),    # 积雪（浅蓝）
}

CLASS_NAMES = {
    0: "非雪",
    1: "积雪",
}

bands            = ["B02", "B03", "B04", "B08", "B11"]
ZENITH           = 23.76
AZIMUTH          = 118.35
BLOCK_SIZE       = 300
OVERSAMPLE_RATIO = 3
SAR_TARGETED_OVERSAMPLE_ENABLED = True
SAR_TARGETED_OVERSAMPLE_CLASSES = [4]
SAR_TARGETED_OVERSAMPLE_FRACTION = 0.35
SAR_TARGETED_OVERSAMPLE_MAX_MULTIPLIER = 5.0
DEM_TERRAIN_WINDOW_SIZE = 5

FEATURE_NAMES = [
    "B02",
    "B03",
    "B04",
    "B08",
    "B11",
    "NDSI",
    "NDVI",
    "NDWI",
    "VV",
    "VH",
    "VV-VH",
    "VV_norm",
    "VH_norm",
    "RVI",
    "RFDI",
    "H_entropy",
    "H_alpha",
    "DEM",
    "Slope",
    "Aspect",
    "Incidence",
    "TPI",
    "Roughness",
    "ProfileCurv",
    "GLCM_B02",
    "GLCM_B03",
    "GLCM_B04",
    "GLCM_B08",
    "GLCM_B11",
    "GLCM_VV",
    "GLCM_VH",
    "GLCM_VV_homo",
    "GLCM_VV_diss",
    "GLCM_VH_homo",
    "GLCM_VH_diss",
]
FEATURE_INDEX = {name: idx for idx, name in enumerate(FEATURE_NAMES)}
N_FEATURES = len(FEATURE_NAMES)  # 全特征模型维数（当前 31 维）

# SAR 子模型特征索引：仅保留 SAR+地形+SAR纹理，不包含任何光学输入/光学纹理
SAR_DEM_IDX = [
    FEATURE_INDEX["VV"],
    FEATURE_INDEX["VH"],
    FEATURE_INDEX["VV-VH"],
    FEATURE_INDEX["VV_norm"],
    FEATURE_INDEX["VH_norm"],
    FEATURE_INDEX["RVI"],
    FEATURE_INDEX["RFDI"],
    FEATURE_INDEX["H_entropy"],
    FEATURE_INDEX["H_alpha"],
    FEATURE_INDEX["DEM"],
    FEATURE_INDEX["Slope"],
    FEATURE_INDEX["Aspect"],
    FEATURE_INDEX["Incidence"],
    FEATURE_INDEX["TPI"],
    FEATURE_INDEX["Roughness"],
    FEATURE_INDEX["ProfileCurv"],
    FEATURE_INDEX["GLCM_VV"],
    FEATURE_INDEX["GLCM_VH"],
    FEATURE_INDEX["GLCM_VV_homo"],
    FEATURE_INDEX["GLCM_VV_diss"],
    FEATURE_INDEX["GLCM_VH_homo"],
    FEATURE_INDEX["GLCM_VH_diss"],
]

# ==================== 云掩膜设置 ====================
DEFAULT_CLD_SEARCH_ROOT = r"D:\seceret\report\img\sentinels2\sen22025"
DEFAULT_CLD_PATHS = []
CLOUD_PROB_THRESHOLD = 60      # 可调整：30~60，越大越保守（少掩云）
VALIDATION_SPLIT = 0.2         # 验证集比例
RANDOM_STATE = 42
SAR_SPECKLE_FILTER_ENABLED = True
SAR_SPECKLE_WINDOW_SIZE = 5
SAR_VALUES_ARE_DB = True
SHADOW_MIN_PIXELS = 500
SHADOW_MAX_GAIN = 2.5
SHADOW_DARK_PERCENTILE = 35.0
SHADOW_ILLUMINATION_PERCENTILE = 25.0
CV_GROUP_MODE_DEFAULT = "roi"   # roi | block
CV_BLOCK_SIZE_M_DEFAULT = 500.0

# ==================== 工具函数 ====================
def normalize_path_list(path_values):
    """
    Normalize path list input:
    - supports list/tuple/set,
    - supports a single comma/semicolon separated string.
    """
    if path_values is None:
        return []

    if isinstance(path_values, (str, Path)):
        raw_items = [str(path_values)]
    else:
        raw_items = [str(v) for v in path_values]

    out = []
    for item in raw_items:
        s = str(item).strip().strip('"')
        if not s:
            continue
        for part in s.replace(";", ",").split(","):
            p = part.strip().strip('"')
            if p:
                out.append(os.path.normpath(p))

    uniq = []
    seen = set()
    for p in out:
        k = os.path.normcase(os.path.normpath(p))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(p)
    return uniq


def _is_vsi_zip_path(path):
    return str(path or "").replace("\\", "/").lower().startswith("/vsizip/")


def _make_vsi_zip_path(zip_path, member_name):
    zip_abs = Path(str(zip_path)).resolve().as_posix()
    member = str(member_name).replace("\\", "/").lstrip("/")
    return f"/vsizip/{zip_abs}/{member}"


def _parse_vsi_zip_path(path):
    s = str(path or "").replace("\\", "/")
    prefix = "/vsizip/"
    if not s.lower().startswith(prefix):
        return None, None

    rest = s[len(prefix):]
    marker = ".zip/"
    idx = rest.lower().find(marker)
    if idx < 0:
        return None, None

    zip_part = rest[: idx + 4]
    member = rest[idx + len(marker):]
    return zip_part, member


def _zip_member_exists(zip_path, member_name):
    try:
        with zipfile.ZipFile(str(zip_path), "r") as zf:
            return str(member_name).replace("\\", "/") in set(zf.namelist())
    except Exception:
        return False


def discover_cloud_probability_paths(search_root):
    """
    Recursively discover Sentinel-2 cloud probability files:
    MSK_CLDPRB_20m.jp2
    """
    if not search_root:
        return []
    root = Path(str(search_root))
    if (not root.exists()) or (not root.is_dir()):
        return []

    exact = sorted(
        [str(p) for p in root.rglob("MSK_CLDPRB_20m.jp2")],
        key=lambda x: os.path.normcase(x),
    )
    if exact:
        return exact

    fallback = sorted(
        [
            str(p)
            for p in root.rglob("*.jp2")
            if "msk_cldprb_20m" in p.name.lower()
        ],
        key=lambda x: os.path.normcase(x),
    )
    if fallback:
        return fallback

    zipped = []
    for zip_path in sorted(root.rglob("*.zip"), key=lambda x: os.path.normcase(str(x))):
        try:
            with zipfile.ZipFile(str(zip_path), "r") as zf:
                names = [
                    n
                    for n in zf.namelist()
                    if Path(n).name.lower() == "msk_cldprb_20m.jp2"
                    or "msk_cldprb_20m" in Path(n).name.lower()
                ]
        except Exception:
            continue
        for name in sorted(names, key=lambda x: x.lower()):
            zipped.append(_make_vsi_zip_path(zip_path, name))

    return sorted(zipped, key=lambda x: os.path.normcase(x))



def find_band_file(folder, band_name):
    files = [f for f in os.listdir(folder)
             if band_name.lower() in f.lower() and f.endswith(('.tif', '.tiff'))]
    if not files:
        raise FileNotFoundError(f"找不到波段文件: {band_name} 在 {folder}")
    return files[0]

def align(arr, ref_shape):
    if arr.shape == ref_shape:
        return arr
    return sk_resize(arr, ref_shape, order=1, mode='edge', preserve_range=True,
                     anti_aliasing=False).astype(np.float32)

def _tag_local_name(tag):
    return str(tag).split("}", 1)[-1]

def _safe_float(v):
    try:
        x = float(v)
    except Exception:
        return None
    return x if np.isfinite(x) else None

def _extract_mean_sun_angles_from_xml(xml_path):
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return None

    for elem in root.iter():
        if _tag_local_name(elem.tag) != "Mean_Sun_Angle":
            continue

        zenith = None
        azimuth = None
        for child in list(elem):
            local = _tag_local_name(child.tag)
            if local == "ZENITH_ANGLE":
                zenith = _safe_float(child.text)
            elif local == "AZIMUTH_ANGLE":
                azimuth = _safe_float(child.text)

        if zenith is not None and azimuth is not None:
            return {
                "zenith": float(zenith),
                "azimuth": float(azimuth),
                "source_xml": str(xml_path),
            }
    return None


def _extract_mean_sun_angles_from_xml_text(xml_text, source_name):
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return None

    for elem in root.iter():
        if _tag_local_name(elem.tag) != "Mean_Sun_Angle":
            continue

        zenith = None
        azimuth = None
        for child in list(elem):
            local = _tag_local_name(child.tag)
            if local == "ZENITH_ANGLE":
                zenith = _safe_float(child.text)
            elif local == "AZIMUTH_ANGLE":
                azimuth = _safe_float(child.text)

        if zenith is not None and azimuth is not None:
            return {
                "zenith": float(zenith),
                "azimuth": float(azimuth),
                "source_xml": str(source_name),
            }
    return None


def _collect_sun_angle_xml_candidates(cld_paths):
    candidates = []
    for raw_path in (cld_paths or []):
        if _is_vsi_zip_path(raw_path):
            continue
        try:
            p = Path(str(raw_path))
        except Exception:
            continue

        if p.parent.name.upper() == "QI_DATA":
            candidates.append(str(p.parent.parent / "MTD_TL.xml"))

        for parent in [p] + list(p.parents):
            if parent.name.upper().endswith(".SAFE"):
                candidates.append(str(parent / "MTD_MSIL2A.xml"))
                break

    ordered_unique = []
    seen = set()
    for c in candidates:
        key = os.path.normcase(os.path.normpath(c))
        if key in seen:
            continue
        seen.add(key)
        ordered_unique.append(c)
    return ordered_unique

def resolve_sun_angles(cld_paths, sun_angle_mode="auto", sun_zenith=None, sun_azimuth=None):
    z_manual = _safe_float(sun_zenith)
    a_manual = _safe_float(sun_azimuth)
    if z_manual is not None and a_manual is not None:
        return float(z_manual), float(a_manual), "manual_override", []

    mode = str(sun_angle_mode or "auto").strip().lower()
    used_xmls = []
    parsed = []
    if mode in {"auto", "metadata", "from_metadata"}:
        seen_zip_xmls = set()
        for raw_path in (cld_paths or []):
            zip_path, member_name = _parse_vsi_zip_path(raw_path)
            if not zip_path or not member_name:
                continue
            try:
                with zipfile.ZipFile(str(zip_path), "r") as zf:
                    member_norm = str(member_name).replace("\\", "/")
                    parts = member_norm.split("/")
                    safe_prefix = ""
                    for i, part in enumerate(parts):
                        if part.upper().endswith(".SAFE"):
                            safe_prefix = "/".join(parts[: i + 1])
                            break

                    names = []
                    for name in zf.namelist():
                        upper_name = name.upper()
                        if not upper_name.endswith(("MTD_MSIL2A.XML", "MTD_MSIL1C.XML", "MTD_TL.XML")):
                            continue
                        if safe_prefix and not name.startswith(safe_prefix + "/"):
                            continue
                        names.append(name)

                    for name in sorted(set(names), key=lambda x: x.lower()):
                        key = (os.path.normcase(str(zip_path)), name.lower())
                        if key in seen_zip_xmls:
                            continue
                        seen_zip_xmls.add(key)
                        try:
                            xml_text = zf.read(name).decode("utf-8", errors="ignore")
                        except Exception:
                            continue
                        info = _extract_mean_sun_angles_from_xml_text(xml_text, f"{zip_path}!{name}")
                        if not info:
                            continue
                        used_xmls.append(info["source_xml"])
                        parsed.append((info["zenith"], info["azimuth"]))
            except Exception:
                continue

        for xml_path in _collect_sun_angle_xml_candidates(cld_paths):
            if not os.path.exists(xml_path):
                continue
            info = _extract_mean_sun_angles_from_xml(xml_path)
            if not info:
                continue
            used_xmls.append(info["source_xml"])
            parsed.append((info["zenith"], info["azimuth"]))

    if parsed:
        zenith = float(np.mean([p[0] for p in parsed]))
        azimuth = float(np.mean([p[1] for p in parsed]))
        return zenith, azimuth, f"metadata_mean_{len(parsed)}", used_xmls

    return float(ZENITH), float(AZIMUTH), "default_constant", used_xmls

def _norm_band_text(text):
    if text is None:
        return ""
    s = str(text).strip().lower()
    return "".join(ch for ch in s if ch.isalnum())


def _band_name_score(norm_text, pol):
    if not norm_text:
        return 0
    pol = str(pol).strip().lower()
    # 强匹配：极化名在前，db 在后，中间允许任意字符（如 vv_xx_db）
    if re.search(fr"{re.escape(pol)}.*db", norm_text, flags=re.IGNORECASE):
        return 2
    # 弱匹配：仅出现极化名（如 vv / vh）
    if pol in norm_text:
        return 1
    return 0


def resolve_sar_vh_vv_band_indices(src):
    """
    Resolve SAR VH/VV bands from per-band names/tags.
    Priority:
    1) name matches 'vh...db' / 'vv...db' (case-insensitive),
    2) fallback name contains 'vh' / 'vv',
    3) fallback to default order VH=1, VV=2.
    """
    if src.count < 2:
        raise ValueError(f"SAR raster must have at least 2 bands, got {src.count}")

    recs = []
    for i in range(1, src.count + 1):
        desc = None
        if src.descriptions and len(src.descriptions) >= i:
            desc = src.descriptions[i - 1]
        tags = src.tags(i) or {}
        candidates = []
        if desc:
            candidates.append(str(desc))
        for k, v in tags.items():
            candidates.append(f"{k}:{v}")
        merged = " | ".join(candidates)
        norm = _norm_band_text(merged)
        recs.append(
            {
                "band": int(i),
                "label": merged if merged else f"band{i}",
                "score_vh": _band_name_score(norm, "vh"),
                "score_vv": _band_name_score(norm, "vv"),
            }
        )

    vh_cands = sorted(
        [r for r in recs if r["score_vh"] > 0],
        key=lambda r: (-r["score_vh"], r["band"]),
    )
    vv_cands = sorted(
        [r for r in recs if r["score_vv"] > 0],
        key=lambda r: (-r["score_vv"], r["band"]),
    )

    vh_band = vh_cands[0]["band"] if vh_cands else None
    vv_band = vv_cands[0]["band"] if vv_cands else None

    if vh_band is not None and vv_band is not None and vh_band == vv_band:
        vv_alt = [r for r in vv_cands if r["band"] != vh_band]
        if vv_alt:
            vv_band = vv_alt[0]["band"]
        else:
            vv_band = None

    mode = "name_match"
    if vh_band is None or vv_band is None:
        vh_band, vv_band = 1, 2
        mode = "fallback_order"

    vh_label = next((r["label"] for r in recs if r["band"] == vh_band), f"band{vh_band}")
    vv_label = next((r["label"] for r in recs if r["band"] == vv_band), f"band{vv_band}")

    return {
        "vh_band": int(vh_band),
        "vv_band": int(vv_band),
        "mode": mode,
        "vh_label": vh_label,
        "vv_label": vv_label,
    }


def crop_raster_to_shp(raster_path, clip_area, indexes=None):
    with rasterio.open(raster_path) as src:
        clip_reproj = clip_area.to_crs(src.crs)
        out_image, out_transform = mask(src, clip_reproj['geometry'], crop=True, indexes=indexes)
        out_meta = src.meta.copy()
        out_meta.update({
            "count": out_image.shape[0],
            "height": out_image.shape[1],
            "width": out_image.shape[2],
            "transform": out_transform,
            "crs": src.crs
        })
    return out_image, out_meta

def compute_optical_indices(b03, b04, b08, b11):
    ndsi = (b03 - b11) / (b03 + b11 + 1e-8)
    ndvi = (b08 - b04) / (b08 + b04 + 1e-8)
    ndwi = (b03 - b08) / (b03 + b08 + 1e-8)
    return ndsi, ndvi, ndwi

def compute_dem_features(dem_arr, zenith_deg=ZENITH, azimuth_deg=AZIMUTH):
    dem = np.asarray(dem_arr, dtype=np.float32)
    h, w = dem.shape[:2]
    # 大数组分块处理避免 OOM
    if h * w > 40_000_000:  # >4kw pixels (~880 MB)
        return _compute_dem_features_chunked(dem, zenith_deg, azimuth_deg)
    return _compute_dem_features_impl(dem, zenith_deg, azimuth_deg)


def _compute_dem_features_impl(dem_arr, zenith_deg, azimuth_deg):
    dem_arr = dem_arr.copy()
    dem_arr[dem_arr <= 0] = np.nan
    dem_fill = np.nan_to_num(dem_arr, nan=float(np.nanmedian(dem_arr)) if np.isfinite(np.nanmedian(dem_arr)) else 0.0)
    gy, gx = np.gradient(dem_arr)
    slope = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))
    aspect = np.degrees(np.arctan2(gy, gx))
    z = float(zenith_deg); a = float(azimuth_deg)
    cos_i = (np.cos(np.radians(z)) * np.cos(np.radians(slope)) +
             np.sin(np.radians(z)) * np.sin(np.radians(slope)) *
             np.cos(np.radians(a) - np.radians(aspect)))
    cos_i = np.clip(cos_i, 0.001, 1.0)
    incidence = np.degrees(np.arccos(cos_i))
    win = int(DEM_TERRAIN_WINDOW_SIZE)
    local_mean = uniform_filter(dem_fill, size=win).astype(np.float32)
    tpi = (dem_fill - local_mean).astype(np.float32)
    local_max = maximum_filter(dem_fill, size=win)
    local_min = minimum_filter(dem_fill, size=win)
    roughness = (local_max - local_min).astype(np.float32)
    tpi[~np.isfinite(dem_arr)] = np.nan
    roughness[~np.isfinite(dem_arr)] = np.nan
    return dem_arr, slope, aspect, incidence, tpi, roughness


def _compute_dem_features_chunked(dem_arr, zenith_deg, azimuth_deg):
    h, w = dem_arr.shape[:2]
    chunk_rows = 2048
    win = int(DEM_TERRAIN_WINDOW_SIZE)
    pad = win + 2
    results = {
        'dem': np.zeros((h, w), dtype=np.float32),
        'slope': np.zeros((h, w), dtype=np.float32),
        'aspect': np.zeros((h, w), dtype=np.float32),
        'incidence': np.zeros((h, w), dtype=np.float32),
        'tpi': np.zeros((h, w), dtype=np.float32),
        'roughness': np.zeros((h, w), dtype=np.float32),
    }
    for r0 in range(0, h, chunk_rows):
        r1 = min(h, r0 + chunk_rows)
        # extended window for gradient/filter continuity
        r0e = max(0, r0 - pad)
        r1e = min(h, r1 + pad)
        chunk = dem_arr[r0e:r1e, :].astype(np.float32)
        d, s, a, i, t, r = _compute_dem_features_impl(chunk, zenith_deg, azimuth_deg)
        # crop back to original window
        off_top = r0 - r0e
        off_bot = r1 - r0e
        results['dem'][r0:r1, :] = d[off_top:off_bot, :]
        results['slope'][r0:r1, :] = s[off_top:off_bot, :]
        results['aspect'][r0:r1, :] = a[off_top:off_bot, :]
        results['incidence'][r0:r1, :] = i[off_top:off_bot, :]
        results['tpi'][r0:r1, :] = t[off_top:off_bot, :]
        results['roughness'][r0:r1, :] = r[off_top:off_bot, :]
    return (results['dem'], results['slope'], results['aspect'],
            results['incidence'], results['tpi'], results['roughness'])

def estimate_c_correction_parameter(band_2d, cos_i, max_samples=200000):
    """
    估计 C-correction 的 C 参数（C = b / m）。
    线性拟合：band = m * cos_i + b
    """
    valid = (
        np.isfinite(band_2d)
        & np.isfinite(cos_i)
        & (cos_i > 0.0)
        & (band_2d > 0.0)
    )
    n_valid = int(np.count_nonzero(valid))
    if n_valid < 200:
        return None

    x = cos_i[valid].astype(np.float64).ravel()
    y = band_2d[valid].astype(np.float64).ravel()
    if x.size > max_samples:
        step = int(np.ceil(x.size / max_samples))
        x = x[::step]
        y = y[::step]

    A = np.column_stack((x, np.ones_like(x)))
    try:
        m, b = np.linalg.lstsq(A, y, rcond=None)[0]
    except Exception:
        return None

    if (not np.isfinite(m)) or (not np.isfinite(b)) or (abs(m) < 1e-8):
        return None

    c_param = b / m
    if not np.isfinite(c_param):
        return None
    return float(c_param)

def apply_c_correction_band(band_2d, cos_i, cos_s, c_param):
    """
    对单波段执行 C-correction:
      L_corr = L * (cos_s + C) / (cos_i + C)
    """
    out = band_2d.astype(np.float32, copy=True)
    if c_param is None or (not np.isfinite(c_param)):
        return out

    denom = cos_i + float(c_param)
    valid = (
        np.isfinite(band_2d)
        & np.isfinite(cos_i)
        & np.isfinite(denom)
        & (denom > 1e-6)
    )
    if not valid.any():
        return out

    ratio = (float(cos_s) + float(c_param)) / denom
    corrected = band_2d.astype(np.float32) * ratio.astype(np.float32)
    use = valid & np.isfinite(corrected)
    out[use] = corrected[use]
    out[use] = np.maximum(out[use], 0.0)
    return out

def apply_topographic_correction_optical(
    optical_bands,
    incidence_deg,
    band_order,
    c_params=None,
    zenith_deg=ZENITH,
):
    """
    对光学波段执行地形光照校正（C-correction）。
    - c_params=None: 先估计每个波段的 C，再应用。
    - c_params=dict: 直接使用给定 C 参数（用于训练/推理保持一致）。
    """
    cos_i = np.cos(np.radians(incidence_deg.astype(np.float32)))
    cos_i = np.where(np.isfinite(cos_i), np.clip(cos_i, 1e-3, 1.0), np.nan).astype(np.float32)
    cos_s = float(np.cos(np.radians(float(zenith_deg))))

    corrected = {}
    used_c_params = {}
    for band_name in band_order:
        arr = optical_bands[band_name].astype(np.float32)

        if c_params is None:
            c_val = estimate_c_correction_parameter(arr, cos_i)
        else:
            c_val = c_params.get(band_name)

        corrected_arr = apply_c_correction_band(arr, cos_i, cos_s, c_val)
        corrected[band_name] = corrected_arr
        used_c_params[band_name] = c_val

    return corrected, used_c_params


def _safe_percentile(values_1d, percentile):
    arr = np.asarray(values_1d, dtype=np.float32).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.percentile(arr, float(percentile)))


def detect_shadow_mask_from_incidence(
    b08_band,
    incidence_deg,
    min_shadow_pixels=SHADOW_MIN_PIXELS,
    illumination_percentile=SHADOW_ILLUMINATION_PERCENTILE,
    dark_percentile=SHADOW_DARK_PERCENTILE,
):
    """
    根据地形入射角 + B08 暗像元，构建潜在地形阴影掩膜。
    """
    b08 = b08_band.astype(np.float32, copy=False)
    cos_i = np.cos(np.radians(incidence_deg.astype(np.float32)))
    cos_i = np.where(np.isfinite(cos_i), np.clip(cos_i, 1e-4, 1.0), np.nan).astype(np.float32)

    valid = np.isfinite(b08) & np.isfinite(cos_i) & (b08 > 0.0)
    total_valid = int(np.count_nonzero(valid))

    info = {
        "valid_pixel_count": total_valid,
        "shadow_pixel_count": 0,
        "shadow_pixel_ratio": 0.0,
        "illumination_threshold": None,
        "dark_threshold": None,
        "fallback_used": False,
    }
    if total_valid < max(1000, int(min_shadow_pixels)):
        return np.zeros_like(valid, dtype=np.bool_), info

    illum_th = _safe_percentile(cos_i[valid], illumination_percentile)
    low_illum = valid & np.isfinite(illum_th) & (cos_i <= float(illum_th))

    if int(np.count_nonzero(low_illum)) >= max(300, int(min_shadow_pixels // 2)):
        dark_source = b08[low_illum]
    else:
        dark_source = b08[valid]
    dark_th = _safe_percentile(dark_source, dark_percentile)

    shadow_mask = low_illum & np.isfinite(dark_th) & (b08 <= float(dark_th))
    shadow_count = int(np.count_nonzero(shadow_mask))

    if shadow_count < int(min_shadow_pixels):
        # 兜底：放宽低光照阈值并使用全局更暗分位数，避免阴影像元过少导致校正失效。
        fallback_dark_th = _safe_percentile(b08[valid], 12.0)
        fallback_illum_th = _safe_percentile(cos_i[valid], 40.0)
        shadow_mask = (
            valid
            & np.isfinite(fallback_dark_th)
            & np.isfinite(fallback_illum_th)
            & (b08 <= float(fallback_dark_th))
            & (cos_i <= float(fallback_illum_th))
        )
        shadow_count = int(np.count_nonzero(shadow_mask))
        info["fallback_used"] = True
        if np.isfinite(fallback_dark_th):
            dark_th = float(fallback_dark_th)
        if np.isfinite(fallback_illum_th):
            illum_th = float(fallback_illum_th)

    ratio = float(shadow_count) / float(total_valid) if total_valid > 0 else 0.0
    info.update(
        {
            "shadow_pixel_count": int(shadow_count),
            "shadow_pixel_ratio": ratio,
            "illumination_threshold": None if not np.isfinite(illum_th) else float(illum_th),
            "dark_threshold": None if not np.isfinite(dark_th) else float(dark_th),
        }
    )
    return shadow_mask.astype(np.bool_), info


def apply_shadow_correction_optical(
    optical_bands,
    incidence_deg,
    band_order,
    shadow_mask=None,
    min_shadow_pixels=SHADOW_MIN_PIXELS,
    max_gain=SHADOW_MAX_GAIN,
    dark_percentile=SHADOW_DARK_PERCENTILE,
    illumination_percentile=SHADOW_ILLUMINATION_PERCENTILE,
    clip_percentile=99.5,
):
    """
    对光学波段执行阴影校正（分类前）。
    策略：检测阴影掩膜后，仅对阴影像元按波段增益提亮，并在亮区高分位上限处截断。
    """
    if "B08" not in optical_bands:
        raise KeyError("optical_bands 缺少 B08，无法进行阴影检测。")

    if shadow_mask is None:
        used_shadow_mask, mask_info = detect_shadow_mask_from_incidence(
            optical_bands["B08"],
            incidence_deg,
            min_shadow_pixels=min_shadow_pixels,
            illumination_percentile=illumination_percentile,
            dark_percentile=dark_percentile,
        )
    else:
        used_shadow_mask = np.asarray(shadow_mask, dtype=np.bool_)
        mask_info = {
            "valid_pixel_count": int(used_shadow_mask.size),
            "shadow_pixel_count": int(np.count_nonzero(used_shadow_mask)),
            "shadow_pixel_ratio": float(np.mean(used_shadow_mask.astype(np.float32))),
            "illumination_threshold": None,
            "dark_threshold": None,
            "fallback_used": False,
        }

    corrected = {}
    band_gains = {}

    shadow_count = int(mask_info.get("shadow_pixel_count", 0))
    if shadow_count < int(min_shadow_pixels):
        for band_name in band_order:
            corrected[band_name] = optical_bands[band_name].astype(np.float32, copy=True)
            band_gains[band_name] = 1.0
        info = dict(mask_info)
        info.update({"applied": False, "band_gains": band_gains})
        return corrected, used_shadow_mask, info

    max_gain = float(max(max_gain, 1.0))
    for band_name in band_order:
        arr = optical_bands[band_name].astype(np.float32, copy=True)
        valid = np.isfinite(arr) & (arr >= 0.0)
        shadow_valid = used_shadow_mask & valid
        lit_valid = (~used_shadow_mask) & valid

        if int(np.count_nonzero(shadow_valid)) < 32 or int(np.count_nonzero(lit_valid)) < 128:
            corrected[band_name] = arr
            band_gains[band_name] = 1.0
            continue

        med_shadow = _safe_percentile(arr[shadow_valid], 50.0)
        med_lit = _safe_percentile(arr[lit_valid], 50.0)
        if (not np.isfinite(med_shadow)) or (not np.isfinite(med_lit)) or med_shadow <= 1e-6:
            gain = 1.0
        else:
            gain = float(np.clip(med_lit / med_shadow, 1.0, max_gain))

        clip_hi = _safe_percentile(arr[lit_valid], clip_percentile)
        corrected_vals = arr[shadow_valid] * np.float32(gain)
        if np.isfinite(clip_hi):
            corrected_vals = np.minimum(corrected_vals, np.float32(clip_hi))

        arr[shadow_valid] = corrected_vals
        arr[shadow_valid] = np.maximum(arr[shadow_valid], 0.0)
        corrected[band_name] = arr.astype(np.float32)
        band_gains[band_name] = float(gain)

    info = dict(mask_info)
    info.update({"applied": True, "band_gains": band_gains})
    return corrected, used_shadow_mask, info

def export_false_color_b8b4b3(optical_bands, meta_ref, out_dir, out_name):
    """输出 B8/B4/B3 假彩色影像。"""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_name)

    profile = meta_ref.copy()
    profile.update(count=3, dtype=rasterio.float32, compress='lzw')

    stack = np.stack(
        [
            optical_bands["B08"].astype(np.float32),
            optical_bands["B04"].astype(np.float32),
            optical_bands["B03"].astype(np.float32),
        ],
        axis=0,
    )
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(stack)
    return out_path

def export_true_color_b4b3b2(optical_bands, meta_ref, out_dir, out_name):
    """输出 B4/B3/B2 真彩色影像。"""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_name)

    profile = meta_ref.copy()
    profile.update(count=3, dtype=rasterio.float32, compress='lzw')

    stack = np.stack(
        [
            optical_bands["B04"].astype(np.float32),
            optical_bands["B03"].astype(np.float32),
            optical_bands["B02"].astype(np.float32),
        ],
        axis=0,
    )
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(stack)
    return out_path


def export_shadow_mask_tif(shadow_mask_2d, meta_ref, out_dir, out_name):
    """输出阴影掩膜图层（0/1）。"""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_name)

    profile = meta_ref.copy()
    profile.update(count=1, dtype=rasterio.uint8, nodata=0, compress='lzw')
    mask_u8 = np.asarray(shadow_mask_2d, dtype=np.uint8)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mask_u8[np.newaxis, :, :])
    return out_path

def normalize_window_size(window_size, default_size=5):
    try:
        win = int(window_size)
    except Exception:
        win = int(default_size)
    if win < 3:
        win = 3
    if win % 2 == 0:
        win += 1
    return win

def lee_filter_2d(arr_2d, window_size=5):
    """
    基础 Lee 滤波（单波段二维数组）。
    保留 NaN 掩膜，不改变 nodata 位置。
    """
    arr = arr_2d.astype(np.float32, copy=False)
    valid = np.isfinite(arr)
    if not valid.any():
        return np.full_like(arr, np.nan, dtype=np.float32)

    fill_value = float(np.nanmedian(arr[valid]))
    safe = np.where(valid, arr, fill_value).astype(np.float32)

    local_mean = uniform_filter(safe, size=window_size, mode="nearest")
    local_sq_mean = uniform_filter(safe * safe, size=window_size, mode="nearest")
    local_var = np.maximum(local_sq_mean - (local_mean * local_mean), 0.0)

    noise_var = float(np.mean(local_var[valid])) if valid.any() else 0.0
    weight = local_var / (local_var + noise_var + 1e-8)
    filtered = local_mean + weight * (safe - local_mean)
    filtered = filtered.astype(np.float32)
    filtered[~valid] = np.nan
    return filtered

def maybe_filter_sar_pair(vh, vv, enabled=True, window_size=5, values_are_db=True, context="", log=True):
    """
    可选 SAR 斑点滤波（Lee）。
    - values_are_db=True: 先转线性功率滤波，再转回 dB。
    - values_are_db=False: 直接在线性域滤波。
    """
    vh = vh.astype(np.float32)
    vv = vv.astype(np.float32)
    if not enabled:
        return vh, vv

    win = normalize_window_size(window_size, default_size=5)

    def _filter_one(arr):
        if values_are_db:
            lin = np.power(10.0, arr / 10.0).astype(np.float32)
            lin_f = lee_filter_2d(lin, window_size=win)
            min_positive = np.finfo(np.float32).tiny
            return (10.0 * np.log10(np.maximum(lin_f, min_positive))).astype(np.float32)
        return lee_filter_2d(arr, window_size=win)

    vh_f = _filter_one(vh)
    vv_f = _filter_one(vv)

    if log:
        domain_txt = "dB->线性滤波->dB" if values_are_db else "线性域滤波"
        ctx = f"，{context}" if context else ""
        print(f"  SAR 斑点滤波已启用（Lee，窗口={win}，{domain_txt}{ctx}）")
    return vh_f, vv_f

def compute_glcm_textures_fast(band_2d, window_size=3, levels=32):
    """Return (contrast, homogeneity, dissimilarity) in one pass."""
    if np.isnan(band_2d).all():
        z = np.zeros_like(band_2d, dtype=np.float32)
        return z, z, z

    fill_value = np.nanmedian(band_2d)
    if not np.isfinite(fill_value):
        fill_value = 0.0
    band_safe = np.nan_to_num(band_2d, nan=fill_value).astype(np.float32)

    b_min = float(np.min(band_safe))
    b_max = float(np.max(band_safe))
    if (b_max - b_min) < 1e-8:
        z = np.zeros_like(band_2d, dtype=np.float32)
        return z, z, z

    scaled = ((band_safe - b_min) / (b_max - b_min + 1e-8) * (levels - 1)).astype(np.float32)

    diff_h_abs = np.zeros_like(scaled)
    if scaled.shape[1] > 1:
        diff_h_abs[:, :-1] = np.abs(scaled[:, :-1] - scaled[:, 1:])
        diff_h_abs[:, -1] = diff_h_abs[:, -2]
    diff_v_abs = np.zeros_like(scaled)
    if scaled.shape[0] > 1:
        diff_v_abs[:-1, :] = np.abs(scaled[:-1, :] - scaled[1:, :])
        diff_v_abs[-1, :] = diff_v_abs[-2, :]

    diff_h_sq = diff_h_abs ** 2
    diff_v_sq = diff_v_abs ** 2

    contrast = (uniform_filter(diff_h_sq, size=window_size) +
                uniform_filter(diff_v_sq, size=window_size)) * 0.5
    homogeneity = (uniform_filter(1.0 / (1.0 + diff_h_sq), size=window_size) +
                   uniform_filter(1.0 / (1.0 + diff_v_sq), size=window_size)) * 0.5
    dissimilarity = (uniform_filter(diff_h_abs, size=window_size) +
                     uniform_filter(diff_v_abs, size=window_size)) * 0.5

    return contrast.astype(np.float32), homogeneity.astype(np.float32), dissimilarity.astype(np.float32)


def compute_glcm_contrast_fast(band_2d, window_size=3, levels=32):
    """Keep backward-compatible wrapper."""
    c, _, _ = compute_glcm_textures_fast(band_2d, window_size, levels)
    return c


def compute_profile_curvature(dem_arr):
    """Profile curvature: rate of slope change along the aspect direction."""
    dem = np.asarray(dem_arr, dtype=np.float32).copy()
    dem[dem <= 0] = np.nan
    h, w = dem.shape[:2]
    pad_h = max(0, 3 - int(h))
    pad_w = max(0, 3 - int(w))
    if pad_h > 0 or pad_w > 0:
        dem_pad = np.pad(dem, ((0, pad_h), (0, pad_w)), mode="edge")
        prof_pad = _compute_profile_curvature_impl(dem_pad)
        return prof_pad[:h, :w].astype(np.float32)
    return _compute_profile_curvature_impl(dem)


def _compute_profile_curvature_impl(dem):
    gy, gx = np.gradient(dem)
    gyy, gyx = np.gradient(gy)
    _, gxx = np.gradient(gx)
    gx_sq = gx ** 2
    gy_sq = gy ** 2
    denom = (gx_sq + gy_sq) ** 1.5 + 1e-9
    prof = -(gxx * gx_sq + 2.0 * gyx * gx * gy + gyy * gy_sq) / denom
    prof[~np.isfinite(dem)] = np.nan
    return prof.astype(np.float32)

SAR_INCIDENCE_REF_DEG = 39.0


def compute_dualpol_h_alpha(vv, vh, window_size=5):
    """
    Dual-polarimetric H-Alpha decomposition (Cloude & Pottier, 1997).
    Adapted for Sentinel-1 GRD (real-valued intensity).
    Returns (entropy, alpha_deg).

    H (entropy): 0=pure surface scatter, 1=random
    Alpha: 0=surface, 45=volume, 90=double-bounce
    """
    vv = np.asarray(vv, dtype=np.float32)
    vh = np.asarray(vh, dtype=np.float32)
    # Pauli basis: k1 = (VV + VH)/sqrt(2), k2 = (VV - VH)/sqrt(2)
    k1 = (vv + vh) * 0.70710678  # 1/sqrt(2)
    k2 = (vv - vh) * 0.70710678
    # Covariance matrix elements (spatial averaging)
    c11 = uniform_filter(k1 * k1, size=window_size)
    c22 = uniform_filter(k2 * k2, size=window_size)
    c12 = uniform_filter(k1 * k2, size=window_size)
    # Eigenvalues for 2x2 real symmetric matrix [c11, c12; c12, c22]
    trace = c11 + c22
    det = c11 * c22 - c12 * c12
    disc = np.sqrt(np.maximum(trace * trace - 4.0 * det, 0.0))
    lam1 = (trace + disc) * 0.5
    lam2 = (trace - disc) * 0.5
    lam_sum = lam1 + lam2 + 1e-9
    p1 = lam1 / lam_sum
    p2 = lam2 / lam_sum
    # Entropy: clip p to avoid log2(0)
    eps = 1e-9
    p1 = np.clip(p1, eps, 1.0 - eps)
    p2 = np.clip(p2, eps, 1.0 - eps)
    entropy = -(p1 * np.log2(p1) + p2 * np.log2(p2))
    # Alpha angle from dominant eigenvector
    alpha_rad = 0.5 * np.arctan2(2.0 * np.abs(c12), np.abs(c11 - c22) + 1e-9)
    alpha_deg = np.degrees(alpha_rad)
    # Mask NaN areas
    valid = np.isfinite(vv) & np.isfinite(vh)
    entropy[~valid] = np.nan
    alpha_deg[~valid] = np.nan
    return entropy.astype(np.float32), alpha_deg.astype(np.float32)


def stack_features(b02, b03, b04, b08, b11,
                   ndsi, ndvi, ndwi,
                   vv, vh, vv_vh_diff,
                   vv_norm, vh_norm,
                   rvi, rfdi, h_entropy, h_alpha,
                   dem, slope, aspect, incidence, tpi, roughness,
                   profile_curv,
                   glcm_b02, glcm_b03, glcm_b04, glcm_b08, glcm_b11,
                   glcm_vv, glcm_vh,
                   glcm_vv_homo, glcm_vv_diss, glcm_vh_homo, glcm_vh_diss):
    ref = b02.shape
    arrays = [
        b02, b03, b04, b08, b11,
        ndsi, ndvi, ndwi,
        vv, vh, vv_vh_diff,
        vv_norm, vh_norm,
        rvi, rfdi, h_entropy, h_alpha,
        dem, slope, aspect, incidence, tpi, roughness,
        profile_curv,
        glcm_b02, glcm_b03, glcm_b04, glcm_b08, glcm_b11,
        glcm_vv, glcm_vh,
        glcm_vv_homo, glcm_vv_diss, glcm_vh_homo, glcm_vh_diss,
    ]
    return np.stack([align(a, ref) for a in arrays], axis=-1)

def oversample(X_scaled, y, target_count):
    """对每个类别做过采样到 target_count"""
    X_resampled, y_resampled = [], []
    for cls in np.unique(y):
        idxs = np.where(y == cls)[0]
        n = len(idxs)
        if n >= target_count:
            X_resampled.append(X_scaled[idxs])
            y_resampled.append(y[idxs])
        else:
            reps = int(np.ceil(target_count / n))
            chosen = np.tile(idxs, reps)[:target_count]
            X_resampled.append(X_scaled[chosen])
            y_resampled.append(y[chosen])
    return np.vstack(X_resampled), np.hstack(y_resampled)

def build_targeted_class_targets(
    y,
    target_classes,
    target_fraction=0.35,
    max_multiplier=5.0,
):
    """
    基于当前标签分布构建“定向过采样目标”。
    只对 target_classes 中存在的类别生效，且受 max_multiplier 限制，
    避免极端复制导致过拟合。
    """
    counter = Counter(y)
    if not counter:
        return {}

    max_count = int(max(counter.values()))
    out = {}
    for cls in target_classes:
        cls_id = int(cls)
        n = int(counter.get(cls_id, 0))
        if n <= 0:
            continue

        target_by_fraction = int(np.ceil(max_count * float(target_fraction)))
        target_by_cap = int(np.ceil(n * float(max_multiplier)))
        target = max(n, min(target_by_fraction, target_by_cap))
        if target > n:
            out[cls_id] = int(target)
    return out

def oversample_with_targets(X_scaled, y, default_target_count, class_target_counts):
    """
    支持“默认目标 + 类别定向目标”的过采样。
    - default_target_count: 其他类别使用的目标样本数
    - class_target_counts: 指定类别覆盖默认目标
    """
    targets = dict(class_target_counts or {})
    X_resampled, y_resampled = [], []
    for cls in np.unique(y):
        idxs = np.where(y == cls)[0]
        n = len(idxs)
        cls_id = int(cls)
        target_count = int(targets.get(cls_id, default_target_count))
        if target_count < n:
            target_count = n

        if n >= target_count:
            X_resampled.append(X_scaled[idxs])
            y_resampled.append(y[idxs])
        else:
            reps = int(np.ceil(target_count / n))
            chosen = np.tile(idxs, reps)[:target_count]
            X_resampled.append(X_scaled[chosen])
            y_resampled.append(y[chosen])

    return np.vstack(X_resampled), np.hstack(y_resampled)

def get_rf_base_params(kind):
    """返回各模型的默认 RF 参数（不含 random_state）。"""
    if kind == "full":
        return {
            "n_estimators": 300,
            "max_depth": 15,
            "min_samples_leaf": 8,
            "min_samples_split": 16,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "n_jobs": -1,
        }
    if kind == "sar":
        return {
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 16,
            "min_samples_split": 32,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "n_jobs": -1,
        }
    raise ValueError(f"未知模型类型: {kind}")

def _rf_class_count_stats(y_values):
    y_arr = np.asarray(y_values).reshape(-1)
    counts = Counter(int(v) for v in y_arr.tolist())
    n_samples = int(y_arr.shape[0])
    min_class_count = int(min(counts.values())) if counts else 0
    return n_samples, min_class_count, counts

def get_rf_search_space(kind, y_values=None):
    """
    返回样本量自适应 RF 搜索空间。

    min_samples_leaf 同时受总样本数 N 和最小类别样本数约束，避免类别不均衡时
    叶节点过大压掉少数类，也避免像元级空间相关样本让树过深。
    """
    n_samples, min_class_count, counts = _rf_class_count_stats(y_values if y_values is not None else [])
    n_eff = max(1, n_samples)
    min_cls_eff = max(1, min_class_count if min_class_count > 0 else n_eff)

    if kind == "full":
        leaf_min = max(3, int(np.floor(0.00005 * n_eff)))
        leaf_max = min(
            80,
            int(np.floor(0.0004 * n_eff)),
            int(np.floor(0.02 * min_cls_eff)),
        )
        leaf_max = max(leaf_min, leaf_max)
        return {
            "kind": "full",
            "n_samples": n_samples,
            "class_counts": {str(int(k)): int(v) for k, v in counts.items()},
            "min_class_count": min_class_count,
            "n_estimators_range": [200, 500],
            "max_depth_range": [10, 22],
            "min_samples_leaf_range": [int(leaf_min), int(leaf_max)],
            "min_samples_split_factor_range": [2.0, 4.0],
            "max_features_choices": ["sqrt", "log2"],
            "max_features_float_range": [0.25, 0.5],
        }
    if kind == "sar":
        leaf_min = max(5, int(np.floor(0.0001 * n_eff)))
        leaf_max = min(
            120,
            int(np.floor(0.0006 * n_eff)),
            int(np.floor(0.03 * min_cls_eff)),
        )
        leaf_max = max(leaf_min, leaf_max)
        return {
            "kind": "sar",
            "n_samples": n_samples,
            "class_counts": {str(int(k)): int(v) for k, v in counts.items()},
            "min_class_count": min_class_count,
            "n_estimators_range": [200, 500],
            "max_depth_range": [8, 18],
            "min_samples_leaf_range": [int(leaf_min), int(leaf_max)],
            "min_samples_split_factor_range": [2.0, 4.0],
            "max_features_choices": ["sqrt", "log2"],
            "max_features_float_range": [0.35, 0.7],
        }
    raise ValueError(f"未知模型类型: {kind}")

def _rf_midpoint_candidate(kind, search_space):
    params = get_rf_base_params(kind)
    n0, n1 = search_space["n_estimators_range"]
    d0, d1 = search_space["max_depth_range"]
    l0, l1 = search_space["min_samples_leaf_range"]
    leaf = int(round((int(l0) + int(l1)) / 2.0))
    params.update(
        {
            "n_estimators": int(round((int(n0) + int(n1)) / 2.0 / 10.0) * 10),
            "max_depth": int(round((int(d0) + int(d1)) / 2.0)),
            "min_samples_leaf": int(leaf),
            "min_samples_split": int(max(2 * leaf, 2)),
            "max_features": "sqrt",
        }
    )
    return params

def _sample_rf_params_from_space(kind, search_space, rng):
    params = get_rf_base_params(kind)
    n0, n1 = [int(v) for v in search_space["n_estimators_range"]]
    d0, d1 = [int(v) for v in search_space["max_depth_range"]]
    l0, l1 = [int(v) for v in search_space["min_samples_leaf_range"]]
    f0, f1 = [float(v) for v in search_space["min_samples_split_factor_range"]]
    mf0, mf1 = [float(v) for v in search_space["max_features_float_range"]]

    leaf = int(rng.randint(l0, l1 + 1))
    split_factor = float(rng.uniform(f0, f1))
    if int(rng.randint(0, 3)) == 0:
        max_features = str(rng.choice(search_space["max_features_choices"]))
    else:
        max_features = float(np.round(rng.uniform(mf0, mf1), 3))

    params.update(
        {
            "n_estimators": int(rng.randint(int(np.ceil(n0 / 10)), int(np.floor(n1 / 10)) + 1) * 10),
            "max_depth": int(rng.randint(d0, d1 + 1)),
            "min_samples_leaf": int(leaf),
            "min_samples_split": int(max(2 * leaf, np.ceil(leaf * split_factor))),
            "max_features": max_features,
        }
    )
    return params

def build_rf_model(kind, random_state, rf_params=None):
    """
    统一构建随机森林模型，避免参数散落在多个位置。
    该函数只负责“参数集中管理”，不会改变训练数据或推理逻辑。
    """
    params = get_rf_base_params(kind)
    if rf_params:
        params.update(dict(rf_params))
    params["random_state"] = random_state
    return RandomForestClassifier(**params)

def print_class_stats(title, arr, cls_names):
    """按类别打印像素统计，避免重复 for 循环。"""
    print(f"\n分类统计（{title}）：")
    for cls_id, name in cls_names.items():
        cnt = int((arr == cls_id).sum())
        print(f"  {name}（{cls_id}）: {cnt} 像素")

def _write_class_colormap(dst, colors=None):
    """Write a GDAL color table to a single-band classification raster."""
    color_map = colors or CLASS_COLORS
    try:
        dst.write_colormap(
            1,
            {
                int(cls_id): (int(rgb[0]), int(rgb[1]), int(rgb[2]), 255)
                for cls_id, rgb in color_map.items()
            },
        )
    except Exception:
        pass

def _open_raster_writer_with_fallback(path, profile):
    """Open a raster for writing; if the target is locked, write a timestamped fallback file."""
    try:
        return rasterio.open(path, "w", **profile), path
    except Exception as exc:
        root, ext = os.path.splitext(str(path))
        fallback = f"{root}_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
        print(f"  输出文件被占用，改写备用文件: {fallback}（原因：{exc}）")
        return rasterio.open(fallback, "w", **profile), fallback

def _classification_to_rgb_array(classification, colors=None):
    color_map = colors or CLASS_COLORS
    arr = np.asarray(classification)
    rgb = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    for val, color in color_map.items():
        rgb[arr == int(val)] = np.asarray(color, dtype=np.uint8)
    return rgb

def export_classification_rgb_tif(classification_tif, out_rgb_tif=None, colors=None):
    """Convert a single-band class-ID GeoTIFF to a 3-band RGB GeoTIFF."""
    color_map = colors or CLASS_COLORS
    if out_rgb_tif is None:
        root, _ = os.path.splitext(str(classification_tif))
        out_rgb_tif = f"{root}_RGB.tif"

    with rasterio.open(classification_tif) as src:
        arr = src.read(1)
        rgb = _classification_to_rgb_array(arr, color_map)
        profile = src.profile.copy()
        profile.update(count=3, dtype=rasterio.uint8, compress="lzw", nodata=None)
        dst, out_rgb_tif = _open_raster_writer_with_fallback(out_rgb_tif, profile)
        with dst:
            dst.write(rgb.transpose(2, 0, 1))
    return out_rgb_tif

def export_classification_legend(out_dir, colors=None, names=None, prefix="classification_legend"):
    """Write a class legend. PNG is preferred; SVG/CSV are fallback outputs."""
    color_map = colors or CLASS_COLORS
    class_names = names or CLASS_NAMES
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, f"{prefix}.png")
    csv_path = os.path.join(out_dir, f"{prefix}.csv")

    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("class_id,class_name,r,g,b\n")
        for cls_id in sorted(color_map):
            r, g, b = color_map[cls_id]
            f.write(f"{int(cls_id)},{class_names.get(cls_id, str(cls_id))},{int(r)},{int(g)},{int(b)}\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        handles = [
            Patch(
                facecolor=np.asarray(color_map[cls_id], dtype=np.float32) / 255.0,
                edgecolor="black",
                label=f"{int(cls_id)}  {class_names.get(cls_id, str(cls_id))}",
            )
            for cls_id in sorted(color_map)
        ]
        fig_h = max(2.2, 0.36 * len(handles) + 0.6)
        fig, ax = plt.subplots(figsize=(3.8, fig_h), dpi=200)
        ax.axis("off")
        ax.legend(handles=handles, loc="center left", frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(png_path, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        return {"png": png_path, "csv": csv_path}
    except Exception:
        svg_path = os.path.join(out_dir, f"{prefix}.svg")
        row_h = 24
        width = 360
        height = row_h * len(color_map) + 20
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
            '<rect width="100%" height="100%" fill="white"/>',
        ]
        y = 16
        for cls_id in sorted(color_map):
            r, g, b = color_map[cls_id]
            label = f"{int(cls_id)}  {class_names.get(cls_id, str(cls_id))}"
            lines.append(f'<rect x="12" y="{y - 10}" width="18" height="14" fill="rgb({r},{g},{b})" stroke="black"/>')
            lines.append(f'<text x="40" y="{y + 2}" font-size="14" font-family="Arial">{label}</text>')
            y += row_h
        lines.append("</svg>")
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return {"svg": svg_path, "csv": csv_path}

def _default_mapping_args():
    """
    返回积雪制图的默认参数对象。
    当 `run_mapping()` 不传参时，就会使用这组默认值。
    """
    return SimpleNamespace(
        core_folder=DEFAULT_CORE_FOLDER,
        sar_file=DEFAULT_SAR_FILE,
        dem_file=DEFAULT_DEM_FILE,
        roi_train_shp=DEFAULT_ROI_TRAIN_SHP,
        clip_shp=DEFAULT_CLIP_SHP,
        out_dir=DEFAULT_OUT_DIR,
        cld_paths=None,
        cld_search_root=DEFAULT_CLD_SEARCH_ROOT,
        cloud_prob_threshold=CLOUD_PROB_THRESHOLD,
        block_size=BLOCK_SIZE,
        val_size=VALIDATION_SPLIT,
        random_state=RANDOM_STATE,
        enable_internal_validation=True,
        internal_validation_folds=5,
        internal_validation_print_fold_report=False,
        enable_rf_hyperparam_search=True,
        rf_search_n_iter=30,
        rf_search_cv_folds=3,
        sar_speckle_filter_enabled=SAR_SPECKLE_FILTER_ENABLED,
        sar_speckle_window_size=SAR_SPECKLE_WINDOW_SIZE,
        sar_values_are_db=SAR_VALUES_ARE_DB,
        sar_targeted_oversample_enabled=SAR_TARGETED_OVERSAMPLE_ENABLED,
        sar_targeted_oversample_classes=SAR_TARGETED_OVERSAMPLE_CLASSES,
        sar_targeted_oversample_fraction=SAR_TARGETED_OVERSAMPLE_FRACTION,
        sar_targeted_oversample_max_multiplier=SAR_TARGETED_OVERSAMPLE_MAX_MULTIPLIER,
        enable_shadow_correction=True,
        shadow_min_pixels=SHADOW_MIN_PIXELS,
        shadow_max_gain=SHADOW_MAX_GAIN,
        shadow_dark_percentile=SHADOW_DARK_PERCENTILE,
        shadow_illumination_percentile=SHADOW_ILLUMINATION_PERCENTILE,
        shadow_true_color_name=DEFAULT_SHADOW_TRUE_COLOR_NAME,
        shadow_mask_output_name=DEFAULT_SHADOW_MASK_NAME,
        enable_topographic_correction=True,
        sun_angle_mode="auto",
        sun_zenith=None,
        sun_azimuth=None,
        cv_group_mode=CV_GROUP_MODE_DEFAULT,
        cv_block_size_m=CV_BLOCK_SIZE_M_DEFAULT,
    )

def ensure_paths_exist(core_folder, sar_file, dem_file, roi_train_shp, clip_shp, cld_paths):
    """统一检查输入路径是否存在，避免运行到中途才报错。"""
    missing = []
    if not os.path.isdir(core_folder):
        missing.append(f"目录不存在: {core_folder}")
    for path in [sar_file, dem_file, roi_train_shp, clip_shp]:
        if not os.path.exists(path):
            missing.append(f"文件不存在: {path}")
    for path in cld_paths:
        if _is_vsi_zip_path(path):
            zip_path, member_name = _parse_vsi_zip_path(path)
            if (not zip_path) or (not member_name):
                missing.append(f"zip 内部路径格式无效: {path}")
            elif not os.path.exists(zip_path):
                missing.append(f"zip 文件不存在: {zip_path}")
            elif not _zip_member_exists(zip_path, member_name):
                missing.append(f"zip 内部文件不存在: {path}")
            continue
        if not os.path.exists(path):
            missing.append(f"文件不存在: {path}")
    if missing:
        raise FileNotFoundError("输入路径检查失败：\n  - " + "\n  - ".join(missing))

def run_mapping(args=None):
    """
    执行积雪制图主流程。

    参数：
    - args: 一个对象，至少包含以下属性
      core_folder, sar_file, dem_file, roi_train_shp, clip_shp, out_dir,
      cld_paths, cld_search_root, cloud_prob_threshold, block_size, val_size, random_state,
      enable_internal_validation, internal_validation_folds,
      internal_validation_print_fold_report,
      enable_rf_hyperparam_search, rf_search_n_iter,
      sar_speckle_filter_enabled,
      sar_speckle_window_size, sar_values_are_db,
      enable_shadow_correction, shadow_min_pixels, shadow_max_gain,
      shadow_dark_percentile, shadow_illumination_percentile,
      shadow_true_color_name, shadow_mask_output_name,
      enable_topographic_correction, sun_angle_mode, sun_zenith, sun_azimuth

    返回：
    - dict，包含：
      classification_tif: 单波段分类图路径
      rgb_tif: 彩色可视化图路径
      false_color_b8b4b3_tif: B8B4B3 假彩色影像路径
      true_color_b4b3b2_tif: B4B3B2 真彩色影像路径
      shadow_corrected_true_color_b4b3b2_tif: 阴影校正后真彩色影像路径
      shadow_mask_tif: 阴影掩膜图层路径
      out_dir: 输出目录
      clip_shp: 本次使用的研究区边界
    """
    if args is None:
        args = _default_mapping_args()

    core_folder = args.core_folder
    sar_file = args.sar_file
    dem_file = args.dem_file
    roi_train_shp = args.roi_train_shp
    clip_shp = args.clip_shp
    out_dir = args.out_dir
    cld_search_root = getattr(args, "cld_search_root", DEFAULT_CLD_SEARCH_ROOT)
    cld_paths = normalize_path_list(getattr(args, "cld_paths", None))
    if not cld_paths:
        cld_paths = discover_cloud_probability_paths(cld_search_root)
        print(
            "  云概率图自动搜索："
            f"root={cld_search_root}, count={len(cld_paths)}"
        )
    if not cld_paths:
        raise FileNotFoundError(
            "未找到云概率图（MSK_CLDPRB_20m.jp2）。"
            f"请检查目录：{cld_search_root}，"
            "或通过 cld_paths 传入路径列表。"
        )
    CLOUD_PROB_THRESHOLD = args.cloud_prob_threshold
    BLOCK_SIZE = args.block_size
    VAL_SIZE = args.val_size
    RANDOM_STATE = args.random_state
    ENABLE_INTERNAL_VALIDATION = getattr(args, "enable_internal_validation", True)
    INTERNAL_VAL_FOLDS = int(getattr(args, "internal_validation_folds", 5))
    PRINT_INTERNAL_FOLD_REPORT = bool(
        getattr(args, "internal_validation_print_fold_report", False)
    )
    ENABLE_RF_HYPERPARAM_SEARCH = bool(
        getattr(args, "enable_rf_hyperparam_search", True)
    )
    RF_SEARCH_N_ITER = int(getattr(args, "rf_search_n_iter", 30))
    RF_SEARCH_CV_FOLDS = int(getattr(args, "rf_search_cv_folds", 3))
    SAR_SPECKLE_ON = bool(getattr(args, "sar_speckle_filter_enabled", SAR_SPECKLE_FILTER_ENABLED))
    SAR_SPECKLE_WIN = getattr(args, "sar_speckle_window_size", SAR_SPECKLE_WINDOW_SIZE)
    SAR_IS_DB = bool(getattr(args, "sar_values_are_db", SAR_VALUES_ARE_DB))
    SAR_TARGETED_OS_ENABLED = bool(
        getattr(args, "sar_targeted_oversample_enabled", SAR_TARGETED_OVERSAMPLE_ENABLED)
    )
    SAR_TARGETED_OS_CLASSES_RAW = getattr(
        args, "sar_targeted_oversample_classes", SAR_TARGETED_OVERSAMPLE_CLASSES
    )
    SAR_TARGETED_OS_FRACTION = float(
        getattr(args, "sar_targeted_oversample_fraction", SAR_TARGETED_OVERSAMPLE_FRACTION)
    )
    SAR_TARGETED_OS_MAX_MULT = float(
        getattr(
            args,
            "sar_targeted_oversample_max_multiplier",
            SAR_TARGETED_OVERSAMPLE_MAX_MULTIPLIER,
        )
    )
    ENABLE_SHADOW_CORRECTION = bool(
        getattr(args, "enable_shadow_correction", True)
    )
    SHADOW_MIN_PIXELS_CFG = int(getattr(args, "shadow_min_pixels", SHADOW_MIN_PIXELS))
    SHADOW_MAX_GAIN_CFG = float(getattr(args, "shadow_max_gain", SHADOW_MAX_GAIN))
    SHADOW_DARK_PERCENTILE_CFG = float(
        getattr(args, "shadow_dark_percentile", SHADOW_DARK_PERCENTILE)
    )
    SHADOW_ILLUM_PERCENTILE_CFG = float(
        getattr(
            args,
            "shadow_illumination_percentile",
            SHADOW_ILLUMINATION_PERCENTILE,
        )
    )
    SHADOW_TRUE_COLOR_NAME_CFG = str(
        getattr(args, "shadow_true_color_name", DEFAULT_SHADOW_TRUE_COLOR_NAME)
    )
    SHADOW_MASK_NAME_CFG = str(
        getattr(args, "shadow_mask_output_name", DEFAULT_SHADOW_MASK_NAME)
    )
    ENABLE_TOPO_CORRECTION = bool(
        getattr(args, "enable_topographic_correction", True)
    )
    SUN_ANGLE_MODE = getattr(args, "sun_angle_mode", "auto")
    SUN_ZENITH = getattr(args, "sun_zenith", None)
    SUN_AZIMUTH = getattr(args, "sun_azimuth", None)
    CV_GROUP_MODE = str(getattr(args, "cv_group_mode", CV_GROUP_MODE_DEFAULT)).strip().lower()
    CV_BLOCK_SIZE_M = float(getattr(args, "cv_block_size_m", CV_BLOCK_SIZE_M_DEFAULT))

    if BLOCK_SIZE <= 0:
        raise ValueError(f"BLOCK_SIZE 必须为正整数，当前值: {BLOCK_SIZE}")
    if not (0.0 < VAL_SIZE < 1.0):
        raise ValueError(f"val_size 必须在 (0, 1) 之间，当前值: {VAL_SIZE}")
    if ENABLE_INTERNAL_VALIDATION and INTERNAL_VAL_FOLDS < 2:
        raise ValueError(
            f"internal_validation_folds 必须 >= 2，当前值: {INTERNAL_VAL_FOLDS}"
        )
    if ENABLE_INTERNAL_VALIDATION and ENABLE_RF_HYPERPARAM_SEARCH and RF_SEARCH_N_ITER < 1:
        raise ValueError(f"rf_search_n_iter 必须 >= 1，当前值: {RF_SEARCH_N_ITER}")
    if ENABLE_INTERNAL_VALIDATION and ENABLE_RF_HYPERPARAM_SEARCH and RF_SEARCH_CV_FOLDS < 2:
        raise ValueError(f"rf_search_cv_folds 必须 >= 2，当前值: {RF_SEARCH_CV_FOLDS}")
    if SAR_TARGETED_OS_FRACTION <= 0:
        raise ValueError(
            f"sar_targeted_oversample_fraction 必须 > 0，当前值: {SAR_TARGETED_OS_FRACTION}"
        )
    if SAR_TARGETED_OS_MAX_MULT <= 1:
        raise ValueError(
            "sar_targeted_oversample_max_multiplier 必须 > 1，"
            f"当前值: {SAR_TARGETED_OS_MAX_MULT}"
        )
    if SHADOW_MIN_PIXELS_CFG < 1:
        raise ValueError(f"shadow_min_pixels 必须 >= 1，当前值: {SHADOW_MIN_PIXELS_CFG}")
    if SHADOW_MAX_GAIN_CFG < 1.0:
        raise ValueError(f"shadow_max_gain 必须 >= 1.0，当前值: {SHADOW_MAX_GAIN_CFG}")
    if not (0.0 < SHADOW_DARK_PERCENTILE_CFG < 100.0):
        raise ValueError(
            "shadow_dark_percentile 必须在 (0, 100) 之间，"
            f"当前值: {SHADOW_DARK_PERCENTILE_CFG}"
        )
    if not (0.0 < SHADOW_ILLUM_PERCENTILE_CFG < 100.0):
        raise ValueError(
            "shadow_illumination_percentile 必须在 (0, 100) 之间，"
            f"当前值: {SHADOW_ILLUM_PERCENTILE_CFG}"
        )
    if CV_GROUP_MODE not in {"roi", "block"}:
        raise ValueError(
            "cv_group_mode 仅支持 'roi' 或 'block'，"
            f"当前值: {CV_GROUP_MODE}"
        )
    if CV_GROUP_MODE == "block" and CV_BLOCK_SIZE_M <= 0:
        raise ValueError(
            "cv_block_size_m 必须 > 0（当 cv_group_mode=block 时），"
            f"当前值: {CV_BLOCK_SIZE_M}"
        )

    if SAR_TARGETED_OS_CLASSES_RAW is None:
        SAR_TARGETED_OS_CLASSES = []
    else:
        try:
            SAR_TARGETED_OS_CLASSES = sorted(
                {int(v) for v in list(SAR_TARGETED_OS_CLASSES_RAW)}
            )
        except Exception as exc:
            raise ValueError(
                "sar_targeted_oversample_classes 必须是可迭代整数列表"
            ) from exc

    ensure_paths_exist(core_folder, sar_file, dem_file, roi_train_shp, clip_shp, cld_paths)
    os.makedirs(out_dir, exist_ok=True)

    with rasterio.open(sar_file) as sar_src_probe:
        sar_band_map = resolve_sar_vh_vv_band_indices(sar_src_probe)
    sar_vh_band = int(sar_band_map["vh_band"])
    sar_vv_band = int(sar_band_map["vv_band"])
    if sar_band_map["mode"] == "name_match":
        print(
            "  SAR波段识别（名称匹配）: "
            f"VH=band{sar_vh_band} [{sar_band_map['vh_label']}], "
            f"VV=band{sar_vv_band} [{sar_band_map['vv_label']}]"
        )
    else:
        print(
            "  SAR波段识别（回退顺序）: "
            f"VH=band{sar_vh_band}, VV=band{sar_vv_band} "
            "(未在名称中匹配到 vhdb/vvdb 或 vh/vv)"
        )

    band_paths = {b: os.path.join(core_folder, find_band_file(core_folder, b)) for b in bands}
    sun_zenith_deg, sun_azimuth_deg, sun_angle_source, sun_angle_xmls = resolve_sun_angles(
        cld_paths=cld_paths,
        sun_angle_mode=SUN_ANGLE_MODE,
        sun_zenith=SUN_ZENITH,
        sun_azimuth=SUN_AZIMUTH,
    )
    sun_elevation_deg = 90.0 - float(sun_zenith_deg)
    print("=" * 50)
    print("太阳角参数：")
    print(
        f"  来源={sun_angle_source}, 太阳天顶角={sun_zenith_deg:.6f}°, "
        f"太阳方位角={sun_azimuth_deg:.6f}°, 太阳高度角={sun_elevation_deg:.6f}°"
    )
    if sun_angle_xmls:
        print(f"  元数据文件数量={len(sun_angle_xmls)}，示例={sun_angle_xmls[0]}")

    # ==================== 第一步：裁剪影像到研究区 ====================
    print("=" * 50)
    print("第一步：裁剪影像到研究区 ...")
    clip_area = gpd.read_file(clip_shp)

    cropped_bands = {}
    meta_b02 = None
    for b in bands:
        img, meta = crop_raster_to_shp(band_paths[b], clip_area)
        cropped_bands[b] = img[0].astype(np.float32)
        if b == "B02":
            meta_b02 = meta

    b02 = cropped_bands["B02"]
    height, width = b02.shape
    print(f"  光学影像裁剪完成，尺寸：{height} x {width}")

    dem_img, _ = crop_raster_to_shp(dem_file, clip_area)
    dem_aligned = align(dem_img[0].astype(np.float32), b02.shape)
    dem, slope, aspect, incidence, tpi, roughness = compute_dem_features(
        dem_aligned, zenith_deg=sun_zenith_deg, azimuth_deg=sun_azimuth_deg
    )
    print("  DEM 裁剪完成")

    shadow_corrected_true_color_path = None
    shadow_mask_path = None
    shadow_info = {
        "applied": False,
        "shadow_pixel_count": 0,
        "shadow_pixel_ratio": 0.0,
        "band_gains": {},
    }
    if ENABLE_SHADOW_CORRECTION:
        print("  对光学波段执行阴影校正（分类前）...")
        cropped_bands, shadow_mask_optical, shadow_info = apply_shadow_correction_optical(
            cropped_bands,
            incidence,
            band_order=bands,
            shadow_mask=None,
            min_shadow_pixels=SHADOW_MIN_PIXELS_CFG,
            max_gain=SHADOW_MAX_GAIN_CFG,
            dark_percentile=SHADOW_DARK_PERCENTILE_CFG,
            illumination_percentile=SHADOW_ILLUM_PERCENTILE_CFG,
        )

        shadow_ratio_pct = 100.0 * float(shadow_info.get("shadow_pixel_ratio", 0.0))
        gain_txt = ", ".join(
            [
                f"{bn}:{float(shadow_info.get('band_gains', {}).get(bn, 1.0)):.3f}"
                for bn in bands
            ]
        )
        print(
            "  阴影校正完成："
            f"applied={bool(shadow_info.get('applied', False))}, "
            f"shadow_pixels={int(shadow_info.get('shadow_pixel_count', 0))}, "
            f"ratio={shadow_ratio_pct:.2f}%"
        )
        print(f"  阴影校正增益: {gain_txt}")

        shadow_corrected_true_color_path = export_true_color_b4b3b2(
            cropped_bands,
            meta_b02,
            DEFAULT_FALSE_COLOR_DIR,
            SHADOW_TRUE_COLOR_NAME_CFG,
        )
        shadow_mask_path = export_shadow_mask_tif(
            shadow_mask_optical,
            meta_b02,
            DEFAULT_FALSE_COLOR_DIR,
            SHADOW_MASK_NAME_CFG,
        )
        print(f"  阴影校正真彩色（B4/B3/B2）已输出: {shadow_corrected_true_color_path}")
        print(f"  阴影掩膜图层已输出: {shadow_mask_path}")
    else:
        print("  已关闭阴影校正（enable_shadow_correction=False）。")

    if ENABLE_TOPO_CORRECTION:
        print("  对光学波段执行地形光照校正（C-correction）...")
        cropped_bands, global_c_params = apply_topographic_correction_optical(
            cropped_bands,
            incidence,
            band_order=bands,
            c_params=None,
            zenith_deg=sun_zenith_deg,
        )
        c_param_txt = ", ".join(
            [
                f"{bn}:{'None' if global_c_params.get(bn) is None else f'{global_c_params[bn]:.4f}'}"
                for bn in bands
            ]
        )
        print(f"  C 参数（全景估计）: {c_param_txt}")
    else:
        global_c_params = {bn: None for bn in bands}
        print("  已关闭地形光照校正（enable_topographic_correction=False）。")

    b02 = cropped_bands["B02"]

    false_color_path = export_false_color_b8b4b3(
        cropped_bands,
        meta_b02,
        DEFAULT_FALSE_COLOR_DIR,
        DEFAULT_FALSE_COLOR_NAME,
    )
    true_color_path = export_true_color_b4b3b2(
        cropped_bands,
        meta_b02,
        DEFAULT_FALSE_COLOR_DIR,
        DEFAULT_TRUE_COLOR_NAME,
    )
    print(f"  假彩色影像（B8/B4/B3）已输出: {false_color_path}")
    print(f"  真彩色影像（B4/B3/B2）已输出: {true_color_path}")

    sar_img, _ = crop_raster_to_shp(
        sar_file,
        clip_area,
        indexes=[sar_vh_band, sar_vv_band],
    )
    vh = align(sar_img[0].astype(np.float32), b02.shape)
    vv = align(sar_img[1].astype(np.float32), b02.shape)
    vh, vv = maybe_filter_sar_pair(
        vh,
        vv,
        enabled=SAR_SPECKLE_ON,
        window_size=SAR_SPECKLE_WIN,
        values_are_db=SAR_IS_DB,
        context="整景裁剪后",
        log=True,
    )
    print("  SAR 裁剪完成")

    # ==================== 云概率掩膜处理 ====================
    print("=" * 50)
    print("处理 Sentinel-2 L2A 20m 云概率掩膜 ...")

    with ExitStack() as stack:
        datasets = [stack.enter_context(rasterio.open(p)) for p in cld_paths]
        merged_cld_20m, out_trans = merge(datasets, method='first')
        cld_crs = datasets[0].crs

    with MemoryFile() as memfile:
        with memfile.open(
            driver='GTiff',
            height=merged_cld_20m.shape[1],
            width=merged_cld_20m.shape[2],
            count=1,
            dtype=merged_cld_20m.dtype,
            crs=cld_crs,
            transform=out_trans,
            nodata=0
        ) as mem_ds:
            mem_ds.write(merged_cld_20m)
            clip_reproj = clip_area.to_crs(cld_crs)
            cld_clipped_20m, cld_transform_20m = mask(
                mem_ds, clip_reproj['geometry'], crop=True, all_touched=True)

    cloud_prob_10m = np.zeros((height, width), dtype=np.float32)
    reproject(
        source=cld_clipped_20m[0].astype(np.float32),
        destination=cloud_prob_10m,
        src_transform=cld_transform_20m,
        src_crs=cld_crs,
        dst_transform=meta_b02['transform'],
        dst_crs=meta_b02['crs'],
        resampling=Resampling.bilinear
    )

    cloud_mask = cloud_prob_10m > CLOUD_PROB_THRESHOLD
    cloud_ratio = cloud_mask.mean() * 100
    print(f"  云掩膜生成完成，云像素占比: {cloud_ratio:.2f}%")

    # ==================== 第二步：加载训练 ROI ====================
    print("=" * 50)
    print("第二步：加载训练样本 ROI ...")
    roi_train = gpd.read_file(roi_train_shp)

    with rasterio.open(band_paths["B02"]) as src:
        raster_crs = src.crs
    if roi_train.crs != raster_crs:
        roi_train = roi_train.to_crs(raster_crs)
    if "CLASS_NAME" not in roi_train.columns:
        raise KeyError("训练样本缺少 CLASS_NAME 字段，无法映射类别标签。")

    label_map = {
        'pure_snow': 1,
        'dirty_snow': 2,
        'shadow_snow': 1,
        'snow_shadow': 1,
        'shaded_snow': 1,
        '阴影雪': 1,
        'debris_ice': 6,
        'vegetation': 3,
        'rock\\soil': 4,
        'rock_soil': 4,
        'water': 5,
    }

    # ==================== 第三步：样本特征提取 ====================
    print("=" * 50)
    print("第三步：收集训练样本特征 ...")
    X_list = []
    y_list = []
    group_list = []
    group_labels_by_id = {}
    roi_id_to_group_id = {}

    if CV_GROUP_MODE == "block":
        roi_metric = roi_train
        try:
            if (roi_metric.crs is None) or (not bool(getattr(roi_metric.crs, "is_projected", False))):
                roi_metric = roi_metric.to_crs("EPSG:3857")
        except Exception:
            roi_metric = roi_metric.to_crs("EPSG:3857")
        cent = roi_metric.geometry.centroid
        roi_train = roi_train.copy()
        roi_train["__cv_cx"] = cent.x.values
        roi_train["__cv_cy"] = cent.y.values
        print(
            "  [验证分组] 使用空间块分组："
            f"mode={CV_GROUP_MODE}, block_size_m={CV_BLOCK_SIZE_M}"
        )
    else:
        print("  [验证分组] 使用 ROI 分组：mode=roi")

    with ExitStack() as stack:
        band_srcs = {b: stack.enter_context(rasterio.open(band_paths[b])) for b in bands}
        dem_src = stack.enter_context(rasterio.open(dem_file))
        sar_src = stack.enter_context(rasterio.open(sar_file))

        for idx, row in roi_train.iterrows():
            geom = [row['geometry']]
            cls_name = str(row['CLASS_NAME']).lower().replace(' ', '_')
            label = label_map.get(cls_name, 0)
            if label == 0:
                continue

            if CV_GROUP_MODE == "block":
                cx = float(row["__cv_cx"])
                cy = float(row["__cv_cy"])
                bx = int(np.floor(cx / CV_BLOCK_SIZE_M))
                by = int(np.floor(cy / CV_BLOCK_SIZE_M))
                roi_key = f"blk|{bx}|{by}"
            else:
                roi_key = str(idx)
            if roi_key not in roi_id_to_group_id:
                roi_id_to_group_id[roi_key] = len(roi_id_to_group_id)
            group_id = int(roi_id_to_group_id[roi_key])
            if group_id not in group_labels_by_id:
                group_labels_by_id[group_id] = set()
            group_labels_by_id[group_id].add(int(label))

            try:
                masked_bands = {}
                for b in bands:
                    arr, _ = mask(band_srcs[b], geom, crop=True)
                    masked_bands[b] = arr[0].astype(np.float32)

                ref_shape = masked_bands["B02"].shape
                for b in bands:
                    masked_bands[b] = align(masked_bands[b], ref_shape)

                dem_arr, _ = mask(dem_src, geom, crop=True)
                dem_roi, slope_roi, aspect_roi, incidence_roi, tpi_roi, roughness_roi = compute_dem_features(
                    align(dem_arr[0].astype(np.float32), ref_shape),
                    zenith_deg=sun_zenith_deg,
                    azimuth_deg=sun_azimuth_deg,
                )

                if ENABLE_TOPO_CORRECTION:
                    masked_bands, _ = apply_topographic_correction_optical(
                        masked_bands,
                        incidence_roi,
                        band_order=bands,
                        c_params=global_c_params,
                        zenith_deg=sun_zenith_deg,
                    )

                ndsi_roi, ndvi_roi, ndwi_roi = compute_optical_indices(
                    masked_bands["B03"], masked_bands["B04"], masked_bands["B08"], masked_bands["B11"])

                sar_arr, _ = mask(
                    sar_src,
                    geom,
                    crop=True,
                    indexes=[sar_vh_band, sar_vv_band],
                )
                roi_vh = align(sar_arr[0].astype(np.float32), ref_shape)
                roi_vv = align(sar_arr[1].astype(np.float32), ref_shape)
                roi_vh, roi_vv = maybe_filter_sar_pair(
                    roi_vh,
                    roi_vv,
                    enabled=SAR_SPECKLE_ON,
                    window_size=SAR_SPECKLE_WIN,
                    values_are_db=SAR_IS_DB,
                    context="ROI样本",
                    log=False,
                )
                roi_diff = roi_vv - roi_vh

                glcm_b02_roi = align(compute_glcm_contrast_fast(masked_bands["B02"]), ref_shape)
                glcm_b03_roi = align(compute_glcm_contrast_fast(masked_bands["B03"]), ref_shape)
                glcm_b04_roi = align(compute_glcm_contrast_fast(masked_bands["B04"]), ref_shape)
                glcm_b08_roi = align(compute_glcm_contrast_fast(masked_bands["B08"]), ref_shape)
                glcm_b11_roi = align(compute_glcm_contrast_fast(masked_bands["B11"]), ref_shape)
                glcm_vv_roi = align(compute_glcm_contrast_fast(roi_vv), ref_shape)
                glcm_vh_roi = align(compute_glcm_contrast_fast(roi_vh), ref_shape)

                feat = stack_features(
                    masked_bands["B02"], masked_bands["B03"], masked_bands["B04"],
                    masked_bands["B08"], masked_bands["B11"],
                    ndsi_roi, ndvi_roi, ndwi_roi,
                    roi_vv, roi_vh, roi_diff,
                    dem_roi, slope_roi, aspect_roi, incidence_roi, tpi_roi, roughness_roi,
                    glcm_b02_roi, glcm_b03_roi, glcm_b04_roi, glcm_b08_roi, glcm_b11_roi,
                    glcm_vv_roi, glcm_vh_roi,
                )

                feat_flat = feat.reshape(-1, N_FEATURES)
                valid = ~np.any(np.isnan(feat_flat), axis=1)
                if valid.any():
                    X_list.append(feat_flat[valid])
                    y_list.extend([label] * int(valid.sum()))
                    group_list.append(
                        np.full(int(valid.sum()), group_id, dtype=np.int32)
                    )

            except Exception as e:
                print(f"  ROI #{idx} 跳过: {e}")
                continue

    total_samples = sum(len(x) for x in X_list)
    print(f"  样本收集完成，共 {total_samples} 个有效像素")
    class_counts = Counter(y_list)
    print("  各类样本数：", dict(class_counts))
    if total_samples == 0:
        raise RuntimeError("未提取到任何有效训练样本，请检查 ROI 与栅格是否重叠，以及 CLASS_NAME 标签映射是否正确。")
    if len(class_counts) < 2:
        raise RuntimeError(f"有效类别数不足 2（当前: {len(class_counts)}），无法训练分类模型。")

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list)
    groups = np.concatenate(group_list).astype(np.int32)
    if groups.shape[0] != y.shape[0]:
        raise RuntimeError(
            f"样本组长度与标签长度不一致: groups={groups.shape[0]}, y={y.shape[0]}"
        )
    group_class_counts = Counter()
    for _, cls_set in group_labels_by_id.items():
        for cls in cls_set:
            group_class_counts[int(cls)] += 1
    print(f"  样本CV组数：{len(group_labels_by_id)}")
    print("  各类CV组数：", dict(group_class_counts))

    del X_list, y_list, group_list
    gc.collect()

    # ==================== 第四步：训练全特征模型（晴空区用） ====================
    print("=" * 50)
    print("第四步：训练全特征 RF 模型（晴空区）...")

    counter = Counter(y)
    min_count = min(counter.values())
    max_count = max(counter.values())
    target_count = min(max_count, min_count * OVERSAMPLE_RATIO)
    best_full_params = get_rf_base_params("full")
    best_sar_params = get_rf_base_params("sar")
    if SAR_TARGETED_OS_ENABLED and SAR_TARGETED_OS_CLASSES:
        print(
            "  [SAR定向过采样] 已启用："
            f"classes={SAR_TARGETED_OS_CLASSES}, "
            f"fraction={SAR_TARGETED_OS_FRACTION}, "
            f"max_multiplier={SAR_TARGETED_OS_MAX_MULT}"
        )
    else:
        print("  [SAR定向过采样] 已关闭")

    label_ids_for_metrics = sorted(int(v) for v in np.unique(y))
    validation_metrics = {}
    train_metrics = {}
    rf_search_space_summary = {}

    def _metric_payload(y_true, y_pred, include_report=True):
        y_true_i = np.asarray(y_true, dtype=np.int32)
        y_pred_i = np.asarray(y_pred, dtype=np.int32)
        payload = {
            "n_samples": int(y_true_i.shape[0]),
            "accuracy": float(accuracy_score(y_true_i, y_pred_i)),
            "macro_precision": float(
                precision_score(
                    y_true_i,
                    y_pred_i,
                    labels=label_ids_for_metrics,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_recall": float(
                recall_score(
                    y_true_i,
                    y_pred_i,
                    labels=label_ids_for_metrics,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_true_i,
                    y_pred_i,
                    labels=label_ids_for_metrics,
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y_true_i,
                    y_pred_i,
                    labels=label_ids_for_metrics,
                    average="weighted",
                    zero_division=0,
                )
            ),
        }
        if include_report:
            payload["report"] = classification_report(
                y_true_i,
                y_pred_i,
                labels=label_ids_for_metrics,
                digits=4,
                zero_division=0,
                output_dict=True,
            )
        return payload

    def _oof_metric_payload(metrics_list, y_true_all, y_pred_all):
        if not metrics_list:
            return None
        y_true_merge = np.concatenate(y_true_all)
        y_pred_merge = np.concatenate(y_pred_all)
        oa_arr = np.array([m["oa"] for m in metrics_list], dtype=np.float64)
        f1_arr = np.array([m["macro_f1"] for m in metrics_list], dtype=np.float64)
        return {
            "source": "nested_kfold_from_train",
            "overall": _metric_payload(y_true_merge, y_pred_merge, include_report=True),
            "outer_fold_summary": {
                "n_folds": int(len(metrics_list)),
                "accuracy_mean": float(oa_arr.mean()),
                "accuracy_std": float(oa_arr.std(ddof=0)),
                "macro_f1_mean": float(f1_arr.mean()),
                "macro_f1_std": float(f1_arr.std(ddof=0)),
            },
            "outer_fold_metrics": [
                {
                    "outer_fold": int(i),
                    "accuracy": float(m["oa"]),
                    "macro_precision": float(m["macro_precision"]),
                    "macro_recall": float(m["macro_recall"]),
                    "macro_f1": float(m["macro_f1"]),
                }
                for i, m in enumerate(metrics_list, start=1)
            ],
        }

    if ENABLE_INTERNAL_VALIDATION:
        print("  [验证说明] 当前报告属于“嵌套交叉验证”内部验证，不是独立外部测试集。")
        if len(counter) >= 2 and min_count >= 2:
            try:
                label_ids = sorted(int(v) for v in np.unique(y))

                def _metric_pack(y_true, y_pred):
                    return {
                        "oa": float(accuracy_score(y_true, y_pred)),
                        "macro_precision": float(
                            precision_score(
                                y_true, y_pred, labels=label_ids, average="macro", zero_division=0
                            )
                        ),
                        "macro_recall": float(
                            recall_score(
                                y_true, y_pred, labels=label_ids, average="macro", zero_division=0
                            )
                        ),
                        "macro_f1": float(
                            f1_score(
                                y_true, y_pred, labels=label_ids, average="macro", zero_division=0
                            )
                        ),
                    }

                def _build_cv_splits(y_src, groups_src, requested_folds, seed, label):
                    y_arr = np.asarray(y_src, dtype=np.int32)
                    cls_vals, cls_counts = np.unique(y_arr, return_counts=True)
                    if cls_vals.size < 2 or int(np.min(cls_counts)) < 2:
                        raise ValueError(f"{label}: 类别不足或最小类别样本数不足。")

                    if groups_src is not None:
                        g_arr = np.asarray(groups_src)
                        uniq_groups = np.unique(g_arr)
                        if uniq_groups.size >= 2:
                            group_cls_count = Counter()
                            for gv in uniq_groups:
                                present = set(int(v) for v in np.unique(y_arr[g_arr == gv]).tolist())
                                for cls in present:
                                    group_cls_count[int(cls)] += 1
                            min_group_cls = min(group_cls_count.values()) if group_cls_count else 0

                            if StratifiedGroupKFold is not None and min_group_cls >= 2:
                                n_s = min(int(requested_folds), int(uniq_groups.size), int(min_group_cls))
                                if n_s >= 2:
                                    try:
                                        splitter = StratifiedGroupKFold(
                                            n_splits=n_s,
                                            shuffle=True,
                                            random_state=int(seed),
                                        )
                                        splits = list(splitter.split(X=np.zeros_like(y_arr), y=y_arr, groups=g_arr))
                                        if len(splits) >= 2:
                                            return splits, f"StratifiedGroupKFold(按ROI分组,k={n_s})"
                                    except Exception:
                                        pass

                            n_s = min(int(requested_folds), int(uniq_groups.size))
                            if n_s >= 2:
                                try:
                                    splitter = GroupKFold(n_splits=n_s)
                                    splits = list(splitter.split(X=np.zeros_like(y_arr), y=y_arr, groups=g_arr))
                                    if len(splits) >= 2:
                                        return splits, f"GroupKFold(按ROI分组,k={n_s})"
                                except Exception:
                                    pass

                    n_s = min(int(requested_folds), int(np.min(cls_counts)))
                    if n_s >= 2:
                        splitter = StratifiedKFold(
                            n_splits=n_s,
                            shuffle=True,
                            random_state=int(seed),
                        )
                        splits = list(splitter.split(np.zeros_like(y_arr), y_arr))
                        if len(splits) >= 2:
                            return splits, f"StratifiedKFold(像元级兜底,k={n_s})"
                    raise ValueError(f"{label}: 无法构建有效 CV 分折。")

                def _fit_predict_split(model_name, X_src, y_src, train_idx, val_idx, rf_params, seed):
                    X_train, X_val = X_src[train_idx], X_src[val_idx]
                    y_train = y_src[train_idx]
                    train_counter = Counter(y_train)
                    fold_target_count = min(
                        max(train_counter.values()),
                        min(train_counter.values()) * OVERSAMPLE_RATIO,
                    )

                    scaler_eval = StandardScaler()
                    X_train_scaled = scaler_eval.fit_transform(X_train)
                    if (
                        model_name == "sar"
                        and SAR_TARGETED_OS_ENABLED
                        and SAR_TARGETED_OS_CLASSES
                    ):
                        fold_sar_targets = build_targeted_class_targets(
                            y_train,
                            target_classes=SAR_TARGETED_OS_CLASSES,
                            target_fraction=SAR_TARGETED_OS_FRACTION,
                            max_multiplier=SAR_TARGETED_OS_MAX_MULT,
                        )
                        X_train_bal, y_train_bal = oversample_with_targets(
                            X_train_scaled,
                            y_train,
                            default_target_count=fold_target_count,
                            class_target_counts=fold_sar_targets,
                        )
                    else:
                        X_train_bal, y_train_bal = oversample(
                            X_train_scaled, y_train, fold_target_count
                        )
                    rf_eval = build_rf_model(model_name, int(seed), rf_params=rf_params)
                    rf_eval.fit(X_train_bal, y_train_bal)
                    return rf_eval.predict(scaler_eval.transform(X_val))

                def _candidate_params(model_name, y_src, seed):
                    base_params = get_rf_base_params(model_name)
                    if not ENABLE_RF_HYPERPARAM_SEARCH:
                        return [dict(base_params)], None

                    search_space = get_rf_search_space(model_name, y_src)
                    rng = np.random.RandomState(int(seed))
                    candidates = [_rf_midpoint_candidate(model_name, search_space)]
                    seen = {tuple(sorted((k, str(v)) for k, v in candidates[0].items()))}
                    attempts = 0
                    max_attempts = max(100, int(RF_SEARCH_N_ITER) * 20)
                    while len(candidates) < max(1, int(RF_SEARCH_N_ITER)) + 1 and attempts < max_attempts:
                        attempts += 1
                        cand_params = _sample_rf_params_from_space(model_name, search_space, rng)
                        key = tuple(sorted((k, str(v)) for k, v in cand_params.items()))
                        if key in seen:
                            continue
                        seen.add(key)
                        candidates.append(cand_params)
                    return candidates, search_space

                def _search_params_cv(model_name, X_src, y_src, groups_src, seed, label):
                    base_params = get_rf_base_params(model_name)
                    if not ENABLE_RF_HYPERPARAM_SEARCH:
                        print(f"  [调参][{model_name.upper()}][{label}] 关闭，使用默认 RF 参数。")
                        return dict(base_params), []

                    try:
                        splits, split_name = _build_cv_splits(
                            y_src,
                            groups_src,
                            RF_SEARCH_CV_FOLDS,
                            seed,
                            label,
                        )
                    except ValueError as exc:
                        print(f"  [调参][{model_name.upper()}][{label}] 跳过，使用默认参数：{exc}")
                        return dict(base_params), []

                    candidates, search_space = _candidate_params(model_name, y_src, seed)
                    if search_space:
                        rf_search_space_summary.setdefault(model_name, {})[label] = search_space
                        print(
                            f"  [调参][{model_name.upper()}][{label}] "
                            f"adaptive_space: N={search_space['n_samples']}, "
                            f"min_class={search_space['min_class_count']}, "
                            f"max_depth={search_space['max_depth_range']}, "
                            f"leaf={search_space['min_samples_leaf_range']}, "
                            f"split_factor={search_space['min_samples_split_factor_range']}, "
                            f"max_features={search_space['max_features_choices']}+"
                            f"{search_space['max_features_float_range']}"
                        )
                    print(
                        f"  [调参][{model_name.upper()}][{label}] "
                        f"splitter={split_name}, candidates={len(candidates)}"
                    )
                    results = []
                    for cand_i, cand_params in enumerate(candidates, start=1):
                        fold_metrics = []
                        for inner_i, (tr_idx, va_idx) in enumerate(splits, start=1):
                            y_pred = _fit_predict_split(
                                model_name,
                                X_src,
                                y_src,
                                tr_idx,
                                va_idx,
                                cand_params,
                                seed + cand_i * 1000 + inner_i,
                            )
                            fold_metrics.append(_metric_pack(y_src[va_idx], y_pred))
                        mean_oa = float(np.mean([m["oa"] for m in fold_metrics]))
                        mean_f1 = float(np.mean([m["macro_f1"] for m in fold_metrics]))
                        results.append(
                            {
                                "params": dict(cand_params),
                                "mean_oa": mean_oa,
                                "mean_macro_f1": mean_f1,
                            }
                        )
                        print(
                            f"  [调参][{model_name.upper()}][{label}] "
                            f"{cand_i}/{len(candidates)} -> MacroF1={mean_f1:.4f}, OA={mean_oa:.4f}"
                        )

                    results.sort(key=lambda r: (r["mean_macro_f1"], r["mean_oa"]), reverse=True)
                    best = results[0]
                    print(
                        f"  [调参][{model_name.upper()}][{label}] 最优参数："
                        f"MacroF1={best['mean_macro_f1']:.4f}, OA={best['mean_oa']:.4f}, "
                        f"params={best['params']}"
                    )
                    return best["params"], results

                def _print_metric_summary(name, metrics_list, y_true_all, y_pred_all):
                    if not metrics_list:
                        return
                    oa_arr = np.array([m["oa"] for m in metrics_list], dtype=np.float64)
                    f1_arr = np.array([m["macro_f1"] for m in metrics_list], dtype=np.float64)
                    y_true_merge = np.concatenate(y_true_all)
                    y_pred_merge = np.concatenate(y_pred_all)
                    overall = _metric_pack(y_true_merge, y_pred_merge)
                    print(f"  [嵌套CV][汇总] {name}:")
                    print(f"    外层折 OA      mean={oa_arr.mean():.4f}, std={oa_arr.std(ddof=0):.4f}")
                    print(f"    外层折 MacroF1 mean={f1_arr.mean():.4f}, std={f1_arr.std(ddof=0):.4f}")
                    print(
                        "    合并OOF        "
                        f"OA={overall['oa']:.4f}, MacroF1={overall['macro_f1']:.4f}, "
                        f"MacroPrecision={overall['macro_precision']:.4f}, "
                        f"MacroRecall={overall['macro_recall']:.4f}"
                    )

                def _nested_eval_model(model_name, X_src, y_src, groups_src):
                    outer_splits, outer_name = _build_cv_splits(
                        y_src,
                        groups_src,
                        INTERNAL_VAL_FOLDS,
                        RANDOM_STATE,
                        f"{model_name}_outer",
                    )
                    n_outer = len(outer_splits)
                    print(
                        f"  [嵌套CV][{model_name.upper()}] 外层验证："
                        f"splitter={outer_name}, n_splits={n_outer}"
                    )
                    metrics = []
                    y_true_all, y_pred_all = [], []
                    for outer_i, (outer_train_idx, outer_val_idx) in enumerate(outer_splits, start=1):
                        X_outer_train = X_src[outer_train_idx]
                        y_outer_train = y_src[outer_train_idx]
                        g_outer_train = (
                            np.asarray(groups_src)[outer_train_idx]
                            if groups_src is not None
                            else None
                        )
                        best_outer_params, _ = _search_params_cv(
                            model_name,
                            X_outer_train,
                            y_outer_train,
                            g_outer_train,
                            RANDOM_STATE + outer_i * 101,
                            f"内层/Outer{outer_i}",
                        )
                        y_pred = _fit_predict_split(
                            model_name,
                            X_src,
                            y_src,
                            outer_train_idx,
                            outer_val_idx,
                            best_outer_params,
                            RANDOM_STATE + outer_i,
                        )
                        metric = _metric_pack(y_src[outer_val_idx], y_pred)
                        metrics.append(metric)
                        y_true_all.append(y_src[outer_val_idx].astype(np.int32))
                        y_pred_all.append(y_pred.astype(np.int32))
                        print(
                            f"  [嵌套CV][{model_name.upper()}][Outer {outer_i}/{n_outer}] "
                            f"OA={metric['oa']:.4f}, MacroF1={metric['macro_f1']:.4f}, "
                            f"best_params={best_outer_params}"
                        )
                        if PRINT_INTERNAL_FOLD_REPORT:
                            print(
                                classification_report(
                                    y_src[outer_val_idx],
                                    y_pred,
                                    digits=4,
                                    zero_division=0,
                                )
                            )
                    return metrics, y_true_all, y_pred_all

                print(
                    "  [嵌套CV] 启用：外层CV评估泛化，内层CV选择RF参数；"
                    f"outer_folds={INTERNAL_VAL_FOLDS}, "
                    f"inner_search_folds={RF_SEARCH_CV_FOLDS}, "
                    f"random_state={RANDOM_STATE}"
                )
                if ENABLE_RF_HYPERPARAM_SEARCH:
                    print(
                        f"  [嵌套CV] 内层随机搜索 n_iter={RF_SEARCH_N_ITER}, "
                        f"cv_folds={RF_SEARCH_CV_FOLDS}"
                    )
                else:
                    print("  [嵌套CV] 关闭超参数搜索，内外层均使用默认 RF 参数。")

                full_metrics, full_y_true_all, full_y_pred_all = _nested_eval_model(
                    "full", X, y, groups
                )
                sar_metrics, sar_y_true_all, sar_y_pred_all = _nested_eval_model(
                    "sar", X[:, SAR_DEM_IDX], y, groups
                )

                _print_metric_summary("全特征 RF", full_metrics, full_y_true_all, full_y_pred_all)
                _print_metric_summary("SAR 子模型", sar_metrics, sar_y_true_all, sar_y_pred_all)
                validation_metrics["full"] = _oof_metric_payload(
                    full_metrics,
                    full_y_true_all,
                    full_y_pred_all,
                )
                validation_metrics["sar"] = _oof_metric_payload(
                    sar_metrics,
                    sar_y_true_all,
                    sar_y_pred_all,
                )

                print("  [嵌套CV][汇总] 全特征 RF（合并全部外层OOF验证折）分类报告：")
                print(
                    classification_report(
                        np.concatenate(full_y_true_all),
                        np.concatenate(full_y_pred_all),
                        digits=4,
                        zero_division=0,
                    )
                )
                print("  [嵌套CV][汇总] SAR 子模型（合并全部外层OOF验证折）分类报告：")
                print(
                    classification_report(
                        np.concatenate(sar_y_true_all),
                        np.concatenate(sar_y_pred_all),
                        digits=4,
                        zero_division=0,
                    )
                )

                if ENABLE_RF_HYPERPARAM_SEARCH:
                    best_full_params, _ = _search_params_cv(
                        "full",
                        X,
                        y,
                        groups,
                        RANDOM_STATE + 1313,
                        "最终全样本",
                    )
                    best_sar_params, _ = _search_params_cv(
                        "sar",
                        X[:, SAR_DEM_IDX],
                        y,
                        groups,
                        RANDOM_STATE + 1414,
                        "最终全样本",
                    )
            except ValueError as e:
                print(f"  [嵌套CV] 跳过: {e}")
        else:
            print("  [嵌套CV] 跳过：类别不足或单类样本过少（每类至少2个样本）。")
    else:
        print("  [验证] 已关闭内部验证：本次仅训练模型并推理，不输出验证报告。")

    scaler_full = StandardScaler()
    X_scaled_full = scaler_full.fit_transform(X)
    X_final_full, y_final_full = oversample(X_scaled_full, y, target_count)

    rf_full = build_rf_model("full", RANDOM_STATE, rf_params=best_full_params)
    rf_full.fit(X_final_full, y_final_full)
    print(f"  全特征 RF 训练完成，训练样本数: {len(y_final_full)}")
    print(f"  全特征 RF 最终参数: {best_full_params}")
    y_train_pred_full = rf_full.predict(X_scaled_full)
    train_metrics["full"] = {
        "eval_mode": "multiclass",
        "note": "Apparent training-set performance from the final fitted full model.",
        **_metric_payload(y, y_train_pred_full, include_report=True),
    }
    print(
        "  [训练精度][全特征 RF] "
        f"OA={train_metrics['full']['accuracy']:.4f}, "
        f"MacroF1={train_metrics['full']['macro_f1']:.4f}"
    )

    del X_final_full, y_final_full
    gc.collect()

    # ==================== 第五步：训练 SAR 子模型（云区专用） ====================
    print("=" * 50)
    print("第五步：训练 SAR+DEM+SAR纹理 子模型（云区专用）...")
    # 注意：此处从原始 X 中提取 SAR 子模型特征列，再单独归一化
    # 这样云区推理时传入原始特征值 → scaler_sar.transform() → rf_sar.predict()，无双重归一化

    X_sar_raw = X[:, SAR_DEM_IDX]   # 仅取 SAR 子模型维度（原始值，未归一化）

    scaler_sar = StandardScaler()
    X_sar_scaled = scaler_sar.fit_transform(X_sar_raw)

    if SAR_TARGETED_OS_ENABLED and SAR_TARGETED_OS_CLASSES:
        sar_targets_full = build_targeted_class_targets(
            y,
            target_classes=SAR_TARGETED_OS_CLASSES,
            target_fraction=SAR_TARGETED_OS_FRACTION,
            max_multiplier=SAR_TARGETED_OS_MAX_MULT,
        )
        X_final_sar, y_final_sar = oversample_with_targets(
            X_sar_scaled,
            y,
            default_target_count=target_count,
            class_target_counts=sar_targets_full,
        )
        print(f"  SAR 定向过采样目标: {sar_targets_full}")
    else:
        X_final_sar, y_final_sar = oversample(X_sar_scaled, y, target_count)

    rf_sar = build_rf_model("sar", RANDOM_STATE, rf_params=best_sar_params)
    rf_sar.fit(X_final_sar, y_final_sar)
    print(f"  SAR 子模型训练完成，训练样本数: {len(y_final_sar)}")
    print(f"  SAR 子模型最终参数: {best_sar_params}")
    print(f"  （注意：SAR 子模型精度低于全特征模型，云区结果仅供参考）")
    y_train_pred_sar = rf_sar.predict(X_sar_scaled)
    train_metrics["sar"] = {
        "eval_mode": "multiclass",
        "note": "Apparent training-set performance from the final fitted SAR submodel.",
        **_metric_payload(y, y_train_pred_sar, include_report=True),
    }
    print(
        "  [训练精度][SAR 子模型] "
        f"OA={train_metrics['sar']['accuracy']:.4f}, "
        f"MacroF1={train_metrics['sar']['macro_f1']:.4f}"
    )

    metrics_json = os.path.join(out_dir, "mapping_model_metrics.json")
    metrics_payload = {
        "schema": "legacy_mapping_model_metrics_v1",
        "description": (
            "Training metrics are apparent resubstitution metrics from final fitted models; "
            "validation metrics are nested-CV outer out-of-fold metrics."
        ),
        "class_ids": label_ids_for_metrics,
        "training_sample_count": int(y.shape[0]),
        "class_counts": {str(int(k)): int(v) for k, v in Counter(y).items()},
        "rf_params_final": {
            "full": best_full_params,
            "sar": best_sar_params,
        },
        "train_metrics": train_metrics,
        "val_metrics": validation_metrics,
        "settings": {
            "enable_internal_validation": bool(ENABLE_INTERNAL_VALIDATION),
            "internal_validation_folds": int(INTERNAL_VAL_FOLDS),
            "enable_rf_hyperparam_search": bool(ENABLE_RF_HYPERPARAM_SEARCH),
            "rf_search_n_iter": int(RF_SEARCH_N_ITER),
            "rf_search_cv_folds": int(RF_SEARCH_CV_FOLDS),
            "rf_search_space_mode": "adaptive_by_sample_count_and_min_class_count",
            "rf_search_space_summary": rf_search_space_summary,
            "cv_group_mode": CV_GROUP_MODE,
            "cv_block_size_m": float(CV_BLOCK_SIZE_M),
            "random_state": int(RANDOM_STATE),
        },
    }
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(
            metrics_payload,
            f,
            ensure_ascii=False,
            indent=2,
            default=lambda o: int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else str(o),
        )
    print(f"  模型训练/CV精度 JSON → {metrics_json}")

    del X_scaled_full, X_sar_raw, X_sar_scaled
    del X_final_sar, y_final_sar, X, y, groups
    gc.collect()

    # ==================== 第六步：分块推理（双路径：晴空/云区分离） ====================
    print("=" * 50)
    print(f"第六步：分块推理（双路径），共 {int(np.ceil(height / BLOCK_SIZE))} 块 ...")
    print(f"  晴空区 → 全特征 RF（{N_FEATURES}维）")
    print(f"  云区   → SAR+DEM+SAR纹理 子模型（{len(SAR_DEM_IDX)}维），不使用任何光学特征")
    print("  同时输出 FULL-only 与 SAR-only 分类图，用于独立测试集模型对比。")

    classification = np.zeros((height, width), dtype=np.uint8)
    classification_full = np.zeros((height, width), dtype=np.uint8)
    classification_sar = np.zeros((height, width), dtype=np.uint8)

    for blk_idx, start in enumerate(range(0, height, BLOCK_SIZE)):
        end = min(start + BLOCK_SIZE, height)
        h_blk = end - start
        print(f"  [{blk_idx + 1}/{int(np.ceil(height / BLOCK_SIZE))}] 行 {start} ~ {end}")

        # ---------- 提取当前块全特征 ----------
        b02_blk = b02[start:end, :]
        b03_blk = cropped_bands["B03"][start:end, :]
        b04_blk = cropped_bands["B04"][start:end, :]
        b08_blk = cropped_bands["B08"][start:end, :]
        b11_blk = cropped_bands["B11"][start:end, :]

        ndsi_blk, ndvi_blk, ndwi_blk = compute_optical_indices(b03_blk, b04_blk, b08_blk, b11_blk)

        vv_blk = vv[start:end, :]
        vh_blk = vh[start:end, :]
        diff_blk = vv_blk - vh_blk

        dem_blk      = dem[start:end, :]
        slope_blk    = slope[start:end, :]
        aspect_blk   = aspect[start:end, :]
        incidence_blk= incidence[start:end, :]
        tpi_blk      = tpi[start:end, :]
        roughness_blk= roughness[start:end, :]

        g_s = max(0, start - 1)
        g_e = min(height, end + 1)
        g_off = start - g_s

        def _block_glcm(src_2d):
            ext = compute_glcm_contrast_fast(src_2d[g_s:g_e, :])
            return align(ext[g_off:g_off + h_blk, :], (h_blk, width))

        glcm_b02_blk = _block_glcm(b02)
        glcm_b03_blk = _block_glcm(cropped_bands["B03"])
        glcm_b04_blk = _block_glcm(cropped_bands["B04"])
        glcm_b08_blk = _block_glcm(cropped_bands["B08"])
        glcm_b11_blk = _block_glcm(cropped_bands["B11"])
        glcm_vv_blk = _block_glcm(vv)
        glcm_vh_blk = _block_glcm(vh)

        # 全特征矩阵（原始值，未归一化）
        feat = stack_features(b02_blk, b03_blk, b04_blk, b08_blk, b11_blk,
                              ndsi_blk, ndvi_blk, ndwi_blk,
                              vv_blk, vh_blk, diff_blk,
                              dem_blk, slope_blk, aspect_blk, incidence_blk, tpi_blk, roughness_blk,
                              glcm_b02_blk, glcm_b03_blk, glcm_b04_blk, glcm_b08_blk, glcm_b11_blk,
                              glcm_vv_blk, glcm_vh_blk)
        X_block = feat.reshape(-1, N_FEATURES)   # 原始值，NOT yet normalized

        # ---------- 获取当前块的云/晴空掩膜 ----------
        blk_cloud_2d = cloud_mask[start:end, :]          # bool [h_blk, width]
        blk_cloud    = blk_cloud_2d.ravel()              # bool [N_pixels]
        clear_pos    = np.where(~blk_cloud)[0]           # 晴空像素索引
        cloud_pos    = np.where(blk_cloud)[0]            # 云区像素索引

        preds_full = np.zeros(X_block.shape[0], dtype=np.uint8)
        preds_sar = np.zeros(X_block.shape[0], dtype=np.uint8)

        # ========== 单模型图一：全区 → 全特征 RF ==========
        valid_full = ~np.any(np.isnan(X_block), axis=1)
        if valid_full.any():
            X_full_scaled = scaler_full.transform(X_block[valid_full])
            preds_full[np.flatnonzero(valid_full)] = rf_full.predict(X_full_scaled).astype(np.uint8)

        # ========== 单模型图二：全区 → SAR+DEM+SAR纹理 子模型 ==========
        X_sar_block = X_block[:, SAR_DEM_IDX]
        valid_sar = ~np.any(np.isnan(X_sar_block), axis=1)
        if valid_sar.any():
            X_sar_scaled_blk = scaler_sar.transform(X_sar_block[valid_sar])
            preds_sar[np.flatnonzero(valid_sar)] = rf_sar.predict(X_sar_scaled_blk).astype(np.uint8)

        # ========== 最终混合图：晴空区 FULL，云区 SAR ==========
        preds = preds_full.copy()
        preds[cloud_pos] = preds_sar[cloud_pos]

        classification[start:end, :] = preds.reshape(h_blk, width)
        classification_full[start:end, :] = preds_full.reshape(h_blk, width)
        classification_sar[start:end, :] = preds_sar.reshape(h_blk, width)

        del feat, X_block, X_sar_block, preds, preds_full, preds_sar
        gc.collect()

    print("  分块推理完成。")

    # ==================== 第七步：输出结果 ====================
    print("=" * 50)
    print("第七步：写出分类结果 ...")

    # ----- 单波段分类图 -----
    cls_profile = meta_b02.copy()
    cls_profile.update(count=1, dtype=rasterio.uint8, compress='lzw')
    out_cls = os.path.join(out_dir, "RF_classification.tif")
    dst, out_cls = _open_raster_writer_with_fallback(out_cls, cls_profile)
    with dst:
        dst.write(classification[np.newaxis, :, :])
        _write_class_colormap(dst)
    out_cls_full = os.path.join(out_dir, "RF_classification_full.tif")
    dst, out_cls_full = _open_raster_writer_with_fallback(out_cls_full, cls_profile)
    with dst:
        dst.write(classification_full[np.newaxis, :, :])
        _write_class_colormap(dst)
    out_cls_sar = os.path.join(out_dir, "RF_classification_sar.tif")
    dst, out_cls_sar = _open_raster_writer_with_fallback(out_cls_sar, cls_profile)
    with dst:
        dst.write(classification_sar[np.newaxis, :, :])
        _write_class_colormap(dst)

    # ----- 可选：输出云掩膜图层（便于评估云区分类质量） -----
    cloud_profile = meta_b02.copy()
    cloud_profile.update(count=1, dtype=rasterio.uint8, compress='lzw')
    out_cld = os.path.join(out_dir, "cloud_mask.tif")
    dst, out_cld = _open_raster_writer_with_fallback(out_cld, cloud_profile)
    with dst:
        dst.write(cloud_mask.astype(np.uint8)[np.newaxis, :, :])

    # ----- 彩色 RGB 可视化和图例 -----
    out_rgb = export_classification_rgb_tif(
        out_cls,
        os.path.join(out_dir, "RF_classification_RGB.tif"),
    )
    out_rgb_full = export_classification_rgb_tif(
        out_cls_full,
        os.path.join(out_dir, "RF_classification_full_RGB.tif"),
    )
    out_rgb_sar = export_classification_rgb_tif(
        out_cls_sar,
        os.path.join(out_dir, "RF_classification_sar_RGB.tif"),
    )
    legend_files = export_classification_legend(out_dir)

    print(f"  单波段分类图（Hybrid） → {out_cls}")
    print(f"  单波段分类图（FULL）   → {out_cls_full}")
    print(f"  单波段分类图（SAR）    → {out_cls_sar}")
    print(f"  彩色可视化图（Hybrid） → {out_rgb}")
    print(f"  彩色可视化图（FULL）   → {out_rgb_full}")
    print(f"  彩色可视化图（SAR）    → {out_rgb_sar}")
    print(f"  分类图例         → {legend_files}")

    print(f"  云掩膜图层       → {out_cld}")

    # ==================== 统计 ====================
    cls_names = CLASS_NAMES
    print_class_stats("全区", classification, cls_names)
    clear_cls = classification[~cloud_mask]
    print_class_stats("晴空区", clear_cls, cls_names)
    cloud_cls = classification[cloud_mask]
    print_class_stats("云区", cloud_cls, cls_names)
    print_class_stats("FULL-only 全区", classification_full, cls_names)
    print_class_stats("SAR-only 全区", classification_sar, cls_names)

    print("\n全部完成！")
    print("=" * 50)
    print("提示：云区分类仅依赖 SAR+DEM+SAR纹理，精度低于晴空区。")
    print("      建议在结果报告中将云区单独标注，不与晴空区混合精度评定。")

    return {
        "classification_tif": out_cls,
        "classification_hybrid_tif": out_cls,
        "classification_full_tif": out_cls_full,
        "classification_sar_tif": out_cls_sar,
        "cloud_mask_tif": out_cld,
        "rgb_tif": out_rgb,
        "classification_rgb_tif": out_rgb,
        "classification_full_rgb_tif": out_rgb_full,
        "classification_sar_rgb_tif": out_rgb_sar,
        "classification_legend": legend_files,
        "false_color_b8b4b3_tif": false_color_path,
        "true_color_b4b3b2_tif": true_color_path,
        "shadow_corrected_true_color_b4b3b2_tif": shadow_corrected_true_color_path,
        "shadow_mask_tif": shadow_mask_path,
        "sun_zenith_deg": float(sun_zenith_deg),
        "sun_azimuth_deg": float(sun_azimuth_deg),
        "sun_elevation_deg": float(sun_elevation_deg),
        "sun_angle_source": sun_angle_source,
        "sun_angle_xmls": sun_angle_xmls,
        "enable_shadow_correction": bool(ENABLE_SHADOW_CORRECTION),
        "shadow_correction_applied": bool(shadow_info.get("applied", False)),
        "shadow_pixel_ratio": float(shadow_info.get("shadow_pixel_ratio", 0.0)),
        "enable_topographic_correction": bool(ENABLE_TOPO_CORRECTION),
        "out_dir": out_dir,
        "clip_shp": clip_shp,
    }
