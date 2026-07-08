# -*- coding: utf-8 -*-
"""
积雪制图精度评定模块（独立模块，可由 main.py 串联调用）

核心思路：
1. 读取独立测试集 ROI（test_sample.shp）
2. 在每个 ROI 内提取分类结果像元
3. 以 ROI 的 CLASS_NAME 作为真值类别，构建误差矩阵（混淆矩阵）
4. 输出常用精度指标：OA、Kappa、PA、UA、F1、IoU、宏平均等
"""

import os
from collections import Counter
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.mask import mask
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

# ==================== 默认配置 ====================
DEFAULT_TEST_ROI_SHP = r"D:\seceret\past\test_sample\test_sample.shp"
DEFAULT_OUTPUT_DIR = r"D:\seceret\merged\output_accuracy"
DEFAULT_CLASS_FIELD = "CLASS_NAME"
DEFAULT_OUTPUT_PREFIX = "mapping_accuracy"

# 与 snow_mapping.py 训练标签保持一致
DEFAULT_LABEL_MAP = {
    "pure_snow": 1,
    "dirty_snow": 1,
    "shadow_snow": 1,
    "snow_shadow": 1,
    "shaded_snow": 1,
    "阴影雪": 1,
    "debris_ice": 0,
    "vegetation": 0,
    "rock\\soil": 0,
    "rock_soil": 0,
    "water": 0,
}

DEFAULT_CLASS_NAME_BY_ID = {
    0: "non_snow",
    1: "snow",
}


def _default_assessment_args():
    """默认参数对象。classification_tif 通常由 main.py 传入。"""
    return SimpleNamespace(
        classification_tif=None,
        test_roi_shp=DEFAULT_TEST_ROI_SHP,
        class_field=DEFAULT_CLASS_FIELD,
        output_dir=DEFAULT_OUTPUT_DIR,
        output_prefix=DEFAULT_OUTPUT_PREFIX,
        label_map=DEFAULT_LABEL_MAP,
        evaluate_class_ids=[0, 1],
        ignore_raster_nodata=False,
        report_encoding="utf-8",
    )


def _normalize_class_name(value):
    return str(value).strip().lower().replace(" ", "_")


def _inverse_label_map(label_map):
    out = {}
    for name, class_id in label_map.items():
        if class_id not in out:
            out[class_id] = name
    return out


def _safe_div(num, den):
    if den == 0:
        return np.nan
    return float(num) / float(den)


def _to_float_or_none(value):
    if value is None:
        return None
    if isinstance(value, float) and (not np.isfinite(value)):
        return None
    return float(value)


def check_inputs(args):
    if not args.classification_tif or (not os.path.exists(args.classification_tif)):
        raise FileNotFoundError(f"找不到分类图: {args.classification_tif}")
    if not os.path.exists(args.test_roi_shp):
        raise FileNotFoundError(f"找不到测试集 ROI: {args.test_roi_shp}")
    if not args.class_field:
        raise ValueError("class_field 不能为空")
    if not args.label_map:
        raise ValueError("label_map 不能为空")
    if not args.evaluate_class_ids:
        raise ValueError("evaluate_class_ids 不能为空")


def run_assessment(args=None):
    """
    执行积雪制图精度评定。

    常用 args 字段：
    classification_tif, test_roi_shp, class_field,
    output_dir, output_prefix,
    label_map, evaluate_class_ids,
    ignore_raster_nodata,
    report_encoding
    """
    if args is None:
        args = _default_assessment_args()

    check_inputs(args)
    os.makedirs(args.output_dir, exist_ok=True)

    eval_class_ids = [int(x) for x in args.evaluate_class_ids]
    label_map = {str(k): int(v) for k, v in dict(args.label_map).items()}
    id_to_name = _inverse_label_map(label_map)
    for cid, cname in DEFAULT_CLASS_NAME_BY_ID.items():
        if cid not in id_to_name:
            id_to_name[cid] = cname

    print("=" * 72)
    print("[精度评定] 读取测试集 ROI ...")
    roi_gdf = gpd.read_file(args.test_roi_shp)
    if args.class_field not in roi_gdf.columns:
        raise KeyError(f"测试集缺少字段: {args.class_field}")
    if roi_gdf.empty:
        raise RuntimeError("测试集 ROI 为空。")

    y_true_list = []
    y_pred_list = []
    roi_gt_ids: List[int] = []        # ground truth label per ROI (1 per valid ROI)
    roi_majority_preds: List[int] = []  # majority-vote predicted label per ROI
    skipped_unmapped = 0
    skipped_empty_geom = 0
    skipped_no_pixel = 0

    print("[精度评定] 提取测试像元并构建样本对 ...")
    with rasterio.open(args.classification_tif) as src:
        if roi_gdf.crs != src.crs:
            roi_gdf = roi_gdf.to_crs(src.crs)

        nodata_val = src.nodata

        for idx, row in roi_gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                skipped_empty_geom += 1
                continue

            class_name_raw = row[args.class_field]
            class_name = _normalize_class_name(class_name_raw)
            gt_id = label_map.get(class_name)
            if gt_id is None:
                skipped_unmapped += 1
                continue

            arr_masked, _ = mask(
                src,
                [geom],
                crop=True,
                filled=False,
            )
            band = arr_masked[0]
            valid = ~np.asarray(band.mask)
            if not np.any(valid):
                skipped_no_pixel += 1
                continue

            pred_vals = np.asarray(band.data[valid], dtype=np.int32)
            if args.ignore_raster_nodata and nodata_val is not None:
                pred_vals = pred_vals[pred_vals != int(nodata_val)]

            if pred_vals.size == 0:
                skipped_no_pixel += 1
                continue

            y_true_list.append(np.full(pred_vals.shape[0], int(gt_id), dtype=np.int32))
            y_pred_list.append(pred_vals.astype(np.int32))

            # ROI-level: majority vote
            roi_gt_ids.append(int(gt_id))
            uniq, counts = np.unique(pred_vals, return_counts=True)
            roi_majority_preds.append(int(uniq[int(np.argmax(counts))]))


    if not y_true_list:
        raise RuntimeError("未提取到任何有效测试像元，无法评定精度。")

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)

    pred_extra = sorted([int(v) for v in np.unique(y_pred) if int(v) not in eval_class_ids])
    pred_labels = list(eval_class_ids) + pred_extra
    gt_labels = list(eval_class_ids)

    gt_index = {cid: i for i, cid in enumerate(gt_labels)}
    pred_index = {cid: j for j, cid in enumerate(pred_labels)}
    confusion = np.zeros((len(gt_labels), len(pred_labels)), dtype=np.int64)

    for gt, pred in zip(y_true.tolist(), y_pred.tolist()):
        if gt not in gt_index:
            continue
        confusion[gt_index[int(gt)], pred_index[int(pred)]] += 1

    # 全局指标
    total = int(confusion.sum())
    correct = int(
        sum(
            confusion[gt_index[cid], pred_index[cid]]
            for cid in gt_labels
            if cid in pred_index
        )
    )
    oa = _safe_div(correct, total)

    kappa_labels = sorted(set(gt_labels) | set(pred_labels))
    kappa = cohen_kappa_score(
        y_true.astype(np.int32),
        y_pred.astype(np.int32),
        labels=kappa_labels,
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        labels=gt_labels,
        average="macro",
        zero_division=0,
    )
    macro_recall = recall_score(
        y_true,
        y_pred,
        labels=gt_labels,
        average="macro",
        zero_division=0,
    )
    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=gt_labels,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=gt_labels,
        average="weighted",
        zero_division=0,
    )

    # 分类别指标（基于混淆矩阵）
    class_metrics = []
    iou_vals = []
    for cid in gt_labels:
        i = gt_index[cid]
        j = pred_index[cid]
        tp = int(confusion[i, j])
        row_sum = int(confusion[i, :].sum())
        col_sum = int(confusion[:, j].sum())
        fn = row_sum - tp
        fp = col_sum - tp
        pa = _safe_div(tp, tp + fn)   # recall / producer accuracy
        ua = _safe_div(tp, tp + fp)   # precision / user accuracy
        oe = None if (not np.isfinite(pa)) else float(1.0 - pa)  # omission error
        ce = None if (not np.isfinite(ua)) else float(1.0 - ua)  # commission error
        f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
        iou = _safe_div(tp, tp + fp + fn)
        if np.isfinite(iou):
            iou_vals.append(float(iou))

        class_metrics.append(
            {
                "class_id": int(cid),
                "class_name": id_to_name.get(int(cid), str(cid)),
                "support_pixels": int(row_sum),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "pa_recall": _to_float_or_none(pa),
                "ua_precision": _to_float_or_none(ua),
                "oe_omission_error": _to_float_or_none(oe),
                "ce_commission_error": _to_float_or_none(ce),
                "f1": _to_float_or_none(f1),
                "iou": _to_float_or_none(iou),
            }
        )

    macro_iou = float(np.mean(iou_vals)) if iou_vals else None

    # ---------- ROI 级精度评定（每个 ROI 一次投票，避免大 ROI 主导 OA） ----------
    n_roi = len(roi_gt_ids)
    roi_oa = None
    roi_macro_f1 = None
    roi_kappa = None
    roi_class_metrics = []
    if n_roi >= 2:
        roi_gt_arr = np.array(roi_gt_ids, dtype=np.int32)
        roi_pred_arr = np.array(roi_majority_preds, dtype=np.int32)
        # ROI-level confusion matrix
        roi_eval_ids = sorted(set(roi_gt_arr.tolist()))
        roi_pred_ids_all = sorted(set(roi_eval_ids) | set(roi_pred_arr.tolist()))
        roi_conf = np.zeros((len(roi_eval_ids), len(roi_pred_ids_all)), dtype=np.int64)
        roi_gi = {cid: i for i, cid in enumerate(roi_eval_ids)}
        roi_pi = {cid: j for j, cid in enumerate(roi_pred_ids_all)}
        for gt, pr in zip(roi_gt_arr.tolist(), roi_pred_arr.tolist()):
            if gt in roi_gi and pr in roi_pi:
                roi_conf[roi_gi[gt], roi_pi[pr]] += 1
        roi_total = int(roi_conf.sum())
        roi_correct = sum(roi_conf[roi_gi[c], roi_pi[c]] for c in roi_eval_ids if c in roi_pi)
        roi_oa = _safe_div(roi_correct, roi_total)
        roi_kappa = cohen_kappa_score(roi_gt_arr, roi_pred_arr, labels=roi_eval_ids)
        roi_mp = precision_score(roi_gt_arr, roi_pred_arr, labels=roi_eval_ids, average="macro", zero_division=0)
        roi_mr = recall_score(roi_gt_arr, roi_pred_arr, labels=roi_eval_ids, average="macro", zero_division=0)
        roi_macro_f1 = f1_score(roi_gt_arr, roi_pred_arr, labels=roi_eval_ids, average="macro", zero_division=0)
        for cid in roi_eval_ids:
            i_row = roi_gi[cid]
            j_col = roi_pi[cid]
            tp_r = int(roi_conf[i_row, j_col])
            row_s = int(roi_conf[i_row, :].sum())
            col_s = int(roi_conf[:, j_col].sum())
            fn_r = row_s - tp_r
            fp_r = col_s - tp_r
            roi_class_metrics.append({
                "class_id": int(cid),
                "class_name": id_to_name.get(cid, str(cid)),
                "n_rois": int(row_s),
                "tp_rois": int(tp_r),
                "fp_rois": int(fp_r),
                "fn_rois": int(fn_r),
                "roi_pa_recall": _to_float_or_none(_safe_div(tp_r, tp_r + fn_r)),
                "roi_ua_precision": _to_float_or_none(_safe_div(tp_r, tp_r + fp_r)),
                "roi_f1": _to_float_or_none(_safe_div(2 * tp_r, 2 * tp_r + fp_r + fn_r)),
            })
        print(f"[精度评定] ROI 级精度（n_rois={n_roi}）：OA={roi_oa:.6f}" if roi_oa is not None else f"[精度评定] ROI 级精度（n_rois={n_roi}）")

    # ---------- 输出文件 ----------
    prefix = args.output_prefix
    out_dir = args.output_dir

    report_txt = os.path.join(out_dir, f"{prefix}_report.txt")

    summary_payload = {
        "classification_tif": args.classification_tif,
        "test_roi_shp": args.test_roi_shp,
        "class_field": args.class_field,
        "evaluate_class_ids": gt_labels,
        "predicted_labels_observed": pred_labels,
        "n_eval_pixels": int(total),
        "overall_accuracy": _to_float_or_none(oa),
        "kappa": _to_float_or_none(kappa),
        "macro_precision": _to_float_or_none(float(macro_precision)),
        "macro_recall": _to_float_or_none(float(macro_recall)),
        "macro_f1": _to_float_or_none(float(macro_f1)),
        "weighted_f1": _to_float_or_none(float(weighted_f1)),
        "macro_iou": _to_float_or_none(macro_iou),
        "skipped_unmapped_rois": int(skipped_unmapped),
        "skipped_empty_geom_rois": int(skipped_empty_geom),
        "skipped_no_pixel_rois": int(skipped_no_pixel),
        "class_metrics": class_metrics,
        "roi_level_accuracy": {
            "n_rois": int(n_roi),
            "overall_accuracy": _to_float_or_none(roi_oa),
            "kappa": _to_float_or_none(roi_kappa),
            "macro_f1": _to_float_or_none(roi_macro_f1),
            "class_metrics": roi_class_metrics,
            "note": "Each ROI contributes 1 majority-vote decision, mitigating inflated precision from pixel spatial autocorrelation within large ROIs.",
        },
        "files": {"report_txt": report_txt},
    }

    with open(report_txt, "w", encoding=args.report_encoding) as f:
        f.write("积雪制图精度评定报告\n")
        f.write("=" * 60 + "\n")
        f.write(f"分类图: {args.classification_tif}\n")
        f.write(f"测试集: {args.test_roi_shp}\n")
        f.write(f"评定类别: {gt_labels}\n")
        f.write(f"有效评定像元数: {total}\n")
        f.write("\n全局指标:\n")
        f.write(f"  OA (Overall Accuracy): {oa:.6f}\n" if oa is not None else "  OA: None\n")
        f.write(f"  Kappa: {kappa:.6f}\n" if np.isfinite(kappa) else "  Kappa: None\n")
        f.write(f"  Macro Precision: {float(macro_precision):.6f}\n")
        f.write(f"  Macro Recall: {float(macro_recall):.6f}\n")
        f.write(f"  Macro F1: {float(macro_f1):.6f}\n")
        f.write(f"  Weighted F1: {float(weighted_f1):.6f}\n")
        f.write(
            f"  Macro IoU: {macro_iou:.6f}\n" if macro_iou is not None else "  Macro IoU: None\n"
        )
        f.write("\n分类型指标（PA=Recall, UA=Precision）:\n")
        for rec in class_metrics:
            f.write(
                "  "
                f"{rec['class_name']}({rec['class_id']}): "
                f"support={rec['support_pixels']}, "
                f"PA={rec['pa_recall']}, UA={rec['ua_precision']}, "
                f"OE={rec['oe_omission_error']}, CE={rec['ce_commission_error']}, "
                f"F1={rec['f1']}, IoU={rec['iou']}\n"
            )
        # ROI-level section
        f.write(f"\n--- ROI 级精度评定（每个 ROI 多数投票，共 {n_roi} 个有效 ROI）---\n")
        if roi_oa is not None:
            f.write(f"  ROI-OA: {roi_oa:.6f}\n")
            f.write(f"  ROI-Kappa: {roi_kappa:.6f}\n" if np.isfinite(roi_kappa) else "  ROI-Kappa: None\n")
            f.write(f"  ROI-MacroF1: {roi_macro_f1:.6f}\n" if roi_macro_f1 is not None else "  ROI-MacroF1: None\n")
            for rec in roi_class_metrics:
                f.write(
                    f"  {rec['class_name']}({rec['class_id']}): "
                    f"n_rois={rec['n_rois']}, "
                    f"PA={rec['roi_pa_recall']}, UA={rec['roi_ua_precision']}, "
                    f"F1={rec['roi_f1']}\n"
                )
        else:
            f.write("  ROI 级精度：有效 ROI 不足，无法计算。\n")

        f.write("\nROI 跳过统计（仅统计，不单独输出ROI文件）:\n")
        f.write(f"  未映射类别 ROI: {skipped_unmapped}\n")
        f.write(f"  空几何 ROI: {skipped_empty_geom}\n")
        f.write(f"  无像元 ROI: {skipped_no_pixel}\n")

        f.write("\n混淆矩阵（行=GT，列=Pred）:\n")
        pred_headers = [f"{cid}:{id_to_name.get(cid, str(cid))}" for cid in pred_labels]
        f.write("GT\\Pred\t" + "\t".join(pred_headers) + "\trow_total\n")
        for cid in gt_labels:
            i = gt_index[cid]
            row_vals = confusion[i, :].astype(int).tolist()
            row_total = int(sum(row_vals))
            f.write(
                f"{cid}:{id_to_name.get(cid, str(cid))}\t"
                + "\t".join(map(str, row_vals))
                + f"\t{row_total}\n"
            )
        col_total = confusion.sum(axis=0).astype(int).tolist()
        f.write("col_total\t" + "\t".join(map(str, col_total)) + f"\t{int(total)}\n")

        f.write("\n分类型详细指标:\n")
        f.write(
            "class_id\tclass_name\tsupport\ttp\tfp\tfn\tPA\tUA\tOE\tCE\tF1\tIoU\n"
        )
        for rec in class_metrics:
            f.write(
                f"{rec['class_id']}\t"
                f"{rec['class_name']}\t"
                f"{rec['support_pixels']}\t"
                f"{rec['tp']}\t"
                f"{rec['fp']}\t"
                f"{rec['fn']}\t"
                f"{rec['pa_recall']}\t"
                f"{rec['ua_precision']}\t"
                f"{rec['oe_omission_error']}\t"
                f"{rec['ce_commission_error']}\t"
                f"{rec['f1']}\t"
                f"{rec['iou']}\n"
            )
        f.write("=" * 60 + "\n")

    print("[精度评定] 完成")
    print(f"  OA={oa:.4f}, Kappa={kappa:.4f}, Macro-F1={float(macro_f1):.4f}")
    print(f"  报告TXT : {report_txt}")

    return summary_payload

