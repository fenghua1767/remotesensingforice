# -*- coding: utf-8 -*-
"""
计算 FULL 模型与 SAR 子模型的类别可分度（基于训练 ROI 样本）。

输出：
1) pairwise_separability_full.csv   （类间两两可分度：Bhattacharyya / JM）
2) pairwise_separability_sar.csv    （类间两两可分度：Bhattacharyya / JM）
3) class_separability_summary.csv   （每类的平均/最小 JM 及最难区分类）
4) separability_report.txt          （文本摘要）

说明：
- FULL 特征：与 snow_mapping.py 一致的 16 维特征。
- SAR  特征：使用 snow_mapping.SAR_DEM_IDX（由 snow_mapping.py 统一定义）。
- 阴影雪已并入纯雪（label=1），与当前主流程保持一致。
"""

import argparse
import csv
import os
from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.mask import mask

import snow_mapping as sm


BANDS = ["B02", "B03", "B04", "B08", "B11"]
FULL_FEATURE_NAMES = [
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
    "DEM",
    "Slope",
    "Aspect",
    "Incidence",
    "GLCM_B02",
    "GLCM_B03",
    "GLCM_B04",
    "GLCM_B08",
    "GLCM_B11",
    "GLCM_VV",
    "GLCM_VH",
]
SAR_FEATURE_NAMES = [FULL_FEATURE_NAMES[i] for i in sm.SAR_DEM_IDX]

# 与当前 snow_mapping.py 训练标签保持一致：阴影雪并入纯雪(1)
DEFAULT_LABEL_MAP = {
    "pure_snow": 1,
    "dirty_snow": 2,
    "shadow_snow": 1,
    "snow_shadow": 1,
    "shaded_snow": 1,
    "阴影雪": 1,
    "debris_ice": 6,
    "vegetation": 3,
    "rock\\soil": 4,
    "rock_soil": 4,
    "water": 5,
}

CLASS_NAME_BY_ID = {
    0: "background",
    1: "pure_snow",
    2: "dirty_snow",
    3: "vegetation",
    4: "rock_soil",
    5: "water",
    6: "debris_ice",
}


def str2bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"无法解析布尔值: {value}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="计算 FULL 与 SAR 模型的类别可分度（Bhattacharyya / JM）"
    )
    parser.add_argument("--core-folder", default=sm.DEFAULT_CORE_FOLDER)
    parser.add_argument("--sar-file", default=sm.DEFAULT_SAR_FILE)
    parser.add_argument("--dem-file", default=sm.DEFAULT_DEM_FILE)
    parser.add_argument("--roi-train-shp", default=sm.DEFAULT_ROI_TRAIN_SHP)
    parser.add_argument("--class-field", default="CLASS_NAME")
    parser.add_argument(
        "--out-dir",
        default=None,
    )
    parser.add_argument(
        "--save-files",
        type=str2bool,
        default=False,
        help="是否同时写出 CSV/TXT 文件（默认 False，仅终端输出）",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-samples-per-class", type=int, default=30000)
    parser.add_argument(
        "--enable-topographic-correction",
        type=str2bool,
        default=False,
        help="是否对光学波段做 C-correction（建议与实际制图流程一致）",
    )
    parser.add_argument("--sun-angle-mode", default="auto")
    parser.add_argument("--sun-zenith", type=float, default=None)
    parser.add_argument("--sun-azimuth", type=float, default=None)
    parser.add_argument(
        "--sar-speckle-filter-enabled",
        type=str2bool,
        default=sm.SAR_SPECKLE_FILTER_ENABLED,
    )
    parser.add_argument(
        "--sar-speckle-window-size",
        type=int,
        default=sm.SAR_SPECKLE_WINDOW_SIZE,
    )
    parser.add_argument(
        "--sar-values-are-db",
        type=str2bool,
        default=sm.SAR_VALUES_ARE_DB,
    )
    parser.add_argument(
        "--cld-paths",
        nargs="*",
        default=None,
        help="仅用于自动解析太阳角（可不传）",
    )
    return parser.parse_args()


def normalize_class_name(value):
    return str(value).strip().lower().replace(" ", "_")


def validate_inputs(args):
    missing = []
    if not os.path.isdir(args.core_folder):
        missing.append(f"目录不存在: {args.core_folder}")
    for path in [args.sar_file, args.dem_file, args.roi_train_shp]:
        if not os.path.exists(path):
            missing.append(f"文件不存在: {path}")
    if missing:
        raise FileNotFoundError("输入检查失败：\n  - " + "\n  - ".join(missing))
    if args.max_samples_per_class < 50:
        raise ValueError("max-samples-per-class 建议 >= 50")
    if bool(args.save_files):
        if not args.out_dir:
            raise ValueError("save-files=True 时必须提供 --out-dir")


def sample_cap_by_class(X, y, cap, random_state):
    rng = np.random.default_rng(int(random_state))
    keep_parts = []
    for cls in sorted(np.unique(y)):
        idxs = np.where(y == cls)[0]
        if idxs.size > cap:
            idxs = rng.choice(idxs, size=cap, replace=False)
        keep_parts.append(np.asarray(idxs, dtype=np.int64))
    keep = np.concatenate(keep_parts)
    keep.sort()
    return X[keep], y[keep]


def ensure_covariance(x, eps=1e-6):
    x = np.asarray(x, dtype=np.float64)
    d = x.shape[1]
    if x.shape[0] < 2:
        # 样本太少时给一个极小对角协方差，避免奇异矩阵
        return np.eye(d, dtype=np.float64) * eps
    cov = np.cov(x, rowvar=False)
    cov = np.atleast_2d(cov).astype(np.float64)
    trace = float(np.trace(cov))
    reg = eps * ((trace / d) if trace > 0 else 1.0)
    cov += np.eye(d, dtype=np.float64) * reg
    return cov


def bhattacharyya_distance(xi, xj):
    mui = np.mean(xi, axis=0).astype(np.float64)
    muj = np.mean(xj, axis=0).astype(np.float64)
    cov_i = ensure_covariance(xi)
    cov_j = ensure_covariance(xj)
    cov = 0.5 * (cov_i + cov_j)

    diff = (mui - muj).reshape(-1, 1)
    inv_cov = np.linalg.pinv(cov)
    term1 = 0.125 * float(diff.T @ inv_cov @ diff)

    sign_c, logdet_c = np.linalg.slogdet(cov)
    sign_i, logdet_i = np.linalg.slogdet(cov_i)
    sign_j, logdet_j = np.linalg.slogdet(cov_j)
    if sign_c <= 0 or sign_i <= 0 or sign_j <= 0:
        term2 = 0.0
    else:
        term2 = 0.5 * (logdet_c - 0.5 * (logdet_i + logdet_j))

    b = float(term1 + term2)
    if not np.isfinite(b):
        b = 0.0
    if b < 0.0:
        b = 0.0
    return b


def jm_distance_from_bhatt(b):
    jm = 2.0 * (1.0 - np.exp(-float(b)))
    return float(np.clip(jm, 0.0, 2.0))


def compute_pairwise_separability(X_model, y, class_ids):
    rows = []
    for i, ci in enumerate(class_ids):
        xi = X_model[y == ci]
        if xi.shape[0] < 2:
            continue
        for cj in class_ids[i + 1 :]:
            xj = X_model[y == cj]
            if xj.shape[0] < 2:
                continue
            b = bhattacharyya_distance(xi, xj)
            jm = jm_distance_from_bhatt(b)
            rows.append(
                {
                    "class_i": int(ci),
                    "class_j": int(cj),
                    "n_i": int(xi.shape[0]),
                    "n_j": int(xj.shape[0]),
                    "bhattacharyya": float(b),
                    "jm": float(jm),
                }
            )
    return rows


def summarize_by_class(pair_rows, class_ids):
    by_class = {int(c): [] for c in class_ids}
    for rec in pair_rows:
        ci = int(rec["class_i"])
        cj = int(rec["class_j"])
        jm = float(rec["jm"])
        by_class[ci].append((cj, jm))
        by_class[cj].append((ci, jm))

    out = []
    for cls in class_ids:
        arr = by_class[int(cls)]
        if not arr:
            out.append(
                {
                    "class_id": int(cls),
                    "mean_jm": np.nan,
                    "min_jm": np.nan,
                    "hardest_with_class_id": "",
                }
            )
            continue
        jms = np.array([v for _, v in arr], dtype=np.float64)
        hardest_idx = int(np.argmin(jms))
        out.append(
            {
                "class_id": int(cls),
                "mean_jm": float(np.mean(jms)),
                "min_jm": float(np.min(jms)),
                "hardest_with_class_id": int(arr[hardest_idx][0]),
            }
        )
    return out


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in rows:
            writer.writerow(rec)


def extract_training_features(args, label_map):
    band_paths = {b: os.path.join(args.core_folder, sm.find_band_file(args.core_folder, b)) for b in BANDS}

    cld_paths = args.cld_paths if args.cld_paths else sm.DEFAULT_CLD_PATHS
    sun_zenith_deg, sun_azimuth_deg, sun_source, _ = sm.resolve_sun_angles(
        cld_paths=cld_paths,
        sun_angle_mode=args.sun_angle_mode,
        sun_zenith=args.sun_zenith,
        sun_azimuth=args.sun_azimuth,
    )
    print(
        "[太阳角] "
        f"source={sun_source}, zenith={sun_zenith_deg:.4f}, azimuth={sun_azimuth_deg:.4f}"
    )

    roi_train = gpd.read_file(args.roi_train_shp)
    with rasterio.open(band_paths["B02"]) as src:
        raster_crs = src.crs
    if roi_train.crs != raster_crs:
        roi_train = roi_train.to_crs(raster_crs)
    if args.class_field not in roi_train.columns:
        raise KeyError(f"ROI 缺少类别字段: {args.class_field}")

    X_list = []
    y_list = []

    with ExitStack() as stack:
        band_srcs = {b: stack.enter_context(rasterio.open(band_paths[b])) for b in BANDS}
        dem_src = stack.enter_context(rasterio.open(args.dem_file))
        sar_src = stack.enter_context(rasterio.open(args.sar_file))

        for idx, row in roi_train.iterrows():
            cls_name = normalize_class_name(row[args.class_field])
            label = label_map.get(cls_name, 0)
            if label == 0:
                continue

            geom = [row.geometry]
            if geom[0] is None or geom[0].is_empty:
                continue

            try:
                masked_bands = {}
                for b in BANDS:
                    arr, _ = mask(band_srcs[b], geom, crop=True)
                    masked_bands[b] = arr[0].astype(np.float32)

                ref_shape = masked_bands["B02"].shape
                for b in BANDS:
                    masked_bands[b] = sm.align(masked_bands[b], ref_shape)

                dem_arr, _ = mask(dem_src, geom, crop=True)
                dem_roi, slope_roi, aspect_roi, incidence_roi = sm.compute_dem_features(
                    sm.align(dem_arr[0].astype(np.float32), ref_shape),
                    zenith_deg=sun_zenith_deg,
                    azimuth_deg=sun_azimuth_deg,
                )

                if args.enable_topographic_correction:
                    # 这里采用 ROI 内估计 C 参数，用于可分度分析（不影响主流程训练代码）
                    masked_bands, _ = sm.apply_topographic_correction_optical(
                        masked_bands,
                        incidence_roi,
                        band_order=BANDS,
                        c_params=None,
                        zenith_deg=sun_zenith_deg,
                    )

                ndsi_roi, ndvi_roi, ndwi_roi = sm.compute_optical_indices(
                    masked_bands["B03"],
                    masked_bands["B04"],
                    masked_bands["B08"],
                    masked_bands["B11"],
                )

                sar_arr, _ = mask(sar_src, geom, crop=True)
                roi_vh = sm.align(sar_arr[0].astype(np.float32), ref_shape)
                roi_vv = sm.align(sar_arr[1].astype(np.float32), ref_shape)
                roi_vh, roi_vv = sm.maybe_filter_sar_pair(
                    roi_vh,
                    roi_vv,
                    enabled=args.sar_speckle_filter_enabled,
                    window_size=args.sar_speckle_window_size,
                    values_are_db=args.sar_values_are_db,
                    context="separability_roi",
                    log=False,
                )
                roi_diff = roi_vv - roi_vh

                glcm_b02_roi = sm.align(
                    sm.compute_glcm_contrast_fast(masked_bands["B02"]), ref_shape
                )
                glcm_b03_roi = sm.align(
                    sm.compute_glcm_contrast_fast(masked_bands["B03"]), ref_shape
                )
                glcm_b04_roi = sm.align(
                    sm.compute_glcm_contrast_fast(masked_bands["B04"]), ref_shape
                )
                glcm_b08_roi = sm.align(
                    sm.compute_glcm_contrast_fast(masked_bands["B08"]), ref_shape
                )
                glcm_b11_roi = sm.align(
                    sm.compute_glcm_contrast_fast(masked_bands["B11"]), ref_shape
                )
                glcm_vv_roi = sm.align(sm.compute_glcm_contrast_fast(roi_vv), ref_shape)
                glcm_vh_roi = sm.align(sm.compute_glcm_contrast_fast(roi_vh), ref_shape)

                feat = sm.stack_features(
                    masked_bands["B02"],
                    masked_bands["B03"],
                    masked_bands["B04"],
                    masked_bands["B08"],
                    masked_bands["B11"],
                    ndsi_roi,
                    ndvi_roi,
                    ndwi_roi,
                    roi_vv,
                    roi_vh,
                    roi_diff,
                    dem_roi,
                    slope_roi,
                    aspect_roi,
                    incidence_roi,
                    glcm_b02_roi,
                    glcm_b03_roi,
                    glcm_b04_roi,
                    glcm_b08_roi,
                    glcm_b11_roi,
                    glcm_vv_roi,
                    glcm_vh_roi,
                )

                feat_flat = feat.reshape(-1, len(FULL_FEATURE_NAMES))
                valid = ~np.any(np.isnan(feat_flat), axis=1)
                if valid.any():
                    X_list.append(feat_flat[valid].astype(np.float32))
                    y_list.extend([int(label)] * int(valid.sum()))
            except Exception as exc:
                print(f"[ROI跳过] idx={idx}, reason={exc}")

    if not X_list:
        raise RuntimeError("未提取到有效样本，无法计算可分度。")

    X = np.vstack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int32)
    return X, y, float(sun_zenith_deg), float(sun_azimuth_deg)


def main():
    args = parse_args()
    validate_inputs(args)
    if bool(args.save_files):
        os.makedirs(args.out_dir, exist_ok=True)

    label_map = {normalize_class_name(k): int(v) for k, v in DEFAULT_LABEL_MAP.items()}

    print("=" * 72)
    print("[1/4] 提取训练样本特征 ...")
    X, y, sun_zen, sun_azi = extract_training_features(args, label_map)
    print(f"  样本总数: {X.shape[0]}, 特征维数: {X.shape[1]}")
    print(f"  原始类别像元数: {dict(Counter(y.tolist()))}")

    print("[2/4] 分层截断采样（防止超大类主导） ...")
    X_cap, y_cap = sample_cap_by_class(
        X, y, cap=int(args.max_samples_per_class), random_state=int(args.random_state)
    )
    class_counts = Counter(y_cap.tolist())
    class_ids = sorted(class_counts.keys())
    print(f"  截断后样本总数: {X_cap.shape[0]}")
    print(f"  截断后类别像元数: {dict(class_counts)}")

    print("[3/4] 计算 FULL / SAR 可分度 ...")
    X_full = X_cap
    X_sar = X_cap[:, sm.SAR_DEM_IDX]

    pair_full = compute_pairwise_separability(X_full, y_cap, class_ids)
    pair_sar = compute_pairwise_separability(X_sar, y_cap, class_ids)
    sum_full = summarize_by_class(pair_full, class_ids)
    sum_sar = summarize_by_class(pair_sar, class_ids)

    print("[4/4] 输出结果到终端 ...")

    summary_rows = []
    for rec in sum_full:
        cid = int(rec["class_id"])
        hid = rec["hardest_with_class_id"]
        summary_rows.append(
            {
                "model": "FULL",
                "class_id": cid,
                "class_name": CLASS_NAME_BY_ID.get(cid, str(cid)),
                "support": int(class_counts.get(cid, 0)),
                "mean_jm": rec["mean_jm"],
                "min_jm": rec["min_jm"],
                "hardest_with_class_id": hid,
                "hardest_with_class_name": CLASS_NAME_BY_ID.get(int(hid), str(hid))
                if str(hid) != ""
                else "",
            }
        )
    for rec in sum_sar:
        cid = int(rec["class_id"])
        hid = rec["hardest_with_class_id"]
        summary_rows.append(
            {
                "model": "SAR",
                "class_id": cid,
                "class_name": CLASS_NAME_BY_ID.get(cid, str(cid)),
                "support": int(class_counts.get(cid, 0)),
                "mean_jm": rec["mean_jm"],
                "min_jm": rec["min_jm"],
                "hardest_with_class_id": hid,
                "hardest_with_class_name": CLASS_NAME_BY_ID.get(int(hid), str(hid))
                if str(hid) != ""
                else "",
            }
        )
    # 文本摘要
    def _hardest_pairs(pair_rows, topk=8):
        if not pair_rows:
            return []
        arr = sorted(pair_rows, key=lambda r: float(r["jm"]))
        return arr[: min(topk, len(arr))]

    hardest_full = _hardest_pairs(pair_full, topk=8)
    hardest_sar = _hardest_pairs(pair_sar, topk=8)

    print("=" * 72)
    print("Class Separability Report (FULL vs SAR)")
    print(f"samples_total={X.shape[0]}, samples_capped={X_cap.shape[0]}")
    print(f"class_counts_capped={dict(class_counts)}")
    print(f"sun_zenith_deg={sun_zen:.6f}, sun_azimuth_deg={sun_azi:.6f}")
    print(f"enable_topographic_correction={bool(args.enable_topographic_correction)}")

    print("\n[Per-class summary]")
    for rec in summary_rows:
        print(
            f"  model={rec['model']}, class={rec['class_id']}({rec['class_name']}), "
            f"support={rec['support']}, mean_jm={rec['mean_jm']:.6f}, "
            f"min_jm={rec['min_jm']:.6f}, hardest_with={rec['hardest_with_class_id']}"
            f"({rec['hardest_with_class_name']})"
        )

    print("\n[Hardest pairs by JM - FULL]")
    for rec in hardest_full:
        print(
            f"  ({rec['class_i']},{rec['class_j']}): "
            f"JM={rec['jm']:.6f}, B={rec['bhattacharyya']:.6f}"
        )

    print("\n[Hardest pairs by JM - SAR]")
    for rec in hardest_sar:
        print(
            f"  ({rec['class_i']},{rec['class_j']}): "
            f"JM={rec['jm']:.6f}, B={rec['bhattacharyya']:.6f}"
        )

    if bool(args.save_files):
        path_pair_full = os.path.join(args.out_dir, "pairwise_separability_full.csv")
        path_pair_sar = os.path.join(args.out_dir, "pairwise_separability_sar.csv")
        path_summary = os.path.join(args.out_dir, "class_separability_summary.csv")
        path_report = os.path.join(args.out_dir, "separability_report.txt")

        write_csv(
            path_pair_full,
            pair_full,
            fieldnames=["class_i", "class_j", "n_i", "n_j", "bhattacharyya", "jm"],
        )
        write_csv(
            path_pair_sar,
            pair_sar,
            fieldnames=["class_i", "class_j", "n_i", "n_j", "bhattacharyya", "jm"],
        )
        write_csv(
            path_summary,
            summary_rows,
            fieldnames=[
                "model",
                "class_id",
                "class_name",
                "support",
                "mean_jm",
                "min_jm",
                "hardest_with_class_id",
                "hardest_with_class_name",
            ],
        )
        with open(path_report, "w", encoding="utf-8") as f:
            f.write("Class Separability Report (FULL vs SAR)\n")
            f.write("=" * 72 + "\n")
            f.write(f"samples_total={X.shape[0]}\n")
            f.write(f"samples_capped={X_cap.shape[0]}\n")
            f.write(f"class_counts_capped={dict(class_counts)}\n")
            f.write(
                f"sun_zenith_deg={sun_zen:.6f}, sun_azimuth_deg={sun_azi:.6f}\n"
            )
            f.write(
                "enable_topographic_correction="
                f"{bool(args.enable_topographic_correction)}\n"
            )
            f.write("\n[Hardest pairs by JM - FULL]\n")
            for rec in hardest_full:
                f.write(
                    f"  ({rec['class_i']},{rec['class_j']}): "
                    f"JM={rec['jm']:.6f}, B={rec['bhattacharyya']:.6f}\n"
                )
            f.write("\n[Hardest pairs by JM - SAR]\n")
            for rec in hardest_sar:
                f.write(
                    f"  ({rec['class_i']},{rec['class_j']}): "
                    f"JM={rec['jm']:.6f}, B={rec['bhattacharyya']:.6f}\n"
                )

        print("\n[文件已写出]")
        print(f"  {path_pair_full}")
        print(f"  {path_pair_sar}")
        print(f"  {path_summary}")
        print(f"  {path_report}")


if __name__ == "__main__":
    main()
