# -*- coding: utf-8 -*-
"""
雪线提取模块（可与 snow_mapping.py 串联）

主流程：
1. （可选）按研究区边界裁剪分类图
2. 按 snow_classes 生成雪掩膜
3. 连通域过滤 + 轮廓提取 + 线矢量化（支持规则开关）
4. 对闭合轮廓做筛选（支持起点邻域投票、射线交点法、包含关系过滤）
5. （可选）按边界向内缓冲后再裁剪雪线
6. 输出 Shapefile
"""

import gc
import os
import warnings
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import rasterio
from joblib import Parallel, delayed
from rasterio.mask import mask
from scipy.ndimage import binary_closing, binary_opening, label
from shapely.geometry import LineString, Polygon
from shapely.ops import polylabel, unary_union
from skimage.measure import find_contours

warnings.filterwarnings("ignore")


# ==================== 默认路径配置（仅 run_extraction 独立调用时使用） ====================
DEFAULT_S2_OUTPUT_DIR = r"D:\seceret\merged\output_1"
DEFAULT_OUTPUT_DIR = r"D:\seceret\merged\output_2"
DEFAULT_CLIP_SHP_PATH = None

DEFAULT_INPUT_TIF = os.path.join(DEFAULT_S2_OUTPUT_DIR, "RF_classification.tif")
DEFAULT_OUTPUT_SHP = os.path.join(DEFAULT_OUTPUT_DIR, "finalslas.shp")


def _default_extraction_args():
    """返回雪线提取默认参数对象。"""
    return SimpleNamespace(
        input_tif=DEFAULT_INPUT_TIF,
        clip_shp=DEFAULT_CLIP_SHP_PATH,
        output_shp=DEFAULT_OUTPUT_SHP,
        preclipped_input=False,
        disable_boundary_trim=False,
        snow_classes=[1, 2],
        pixel_resolution=10,
        ray_pixel_length=10000,
        angle_step=45,
        intersection_threshold=2,
        buffer_distance_meters=500,
        # 0.25 km² @ 10m -> 2500 pixels
        min_component_pixels=2500,
        min_contour_points=50,
        min_contour_length=200,
        min_trim_length=250,
        n_jobs=-1,
        enable_mask_morphology=False,
        morphology_kernel_size=3,
        enable_component_filter=True,
        enable_contour_points_filter=True,
        enable_contour_length_filter=True,
        enable_origin_3x3_filter=True,
        origin_neighbor_size=3,
        enable_ray_topology_filter=True,
        enable_containment_filter=False,
        encoding="GBK",
    )


def check_inputs(args):
    """基础输入检查（路径与关键参数）。"""
    if not os.path.exists(args.input_tif):
        raise FileNotFoundError(f"找不到分类图: {args.input_tif}")

    needs_clip_shp = (not args.preclipped_input) or (not args.disable_boundary_trim)
    if needs_clip_shp and (not args.clip_shp or not os.path.exists(args.clip_shp)):
        raise FileNotFoundError(
            f"当前参数需要 clip shp，但文件不存在: {args.clip_shp}"
        )

    if args.angle_step <= 0:
        raise ValueError("angle_step 必须大于 0")
    if args.min_component_pixels <= 0:
        raise ValueError("min_component_pixels 必须大于 0")
    if args.min_trim_length <= 0:
        raise ValueError("min_trim_length 必须大于 0")
    if not args.snow_classes:
        raise ValueError("snow_classes 不能为空")
    if int(getattr(args, "origin_neighbor_size", 3)) <= 0:
        raise ValueError("origin_neighbor_size 必须大于 0")
    if int(getattr(args, "morphology_kernel_size", 3)) <= 0:
        raise ValueError("morphology_kernel_size 必须大于 0")


def run_extraction(args=None):
    """
    执行雪线提取流程。

    args 常用字段：
    input_tif, clip_shp, output_shp,
    preclipped_input, disable_boundary_trim,
    snow_classes, pixel_resolution, ray_pixel_length,
    angle_step, intersection_threshold, buffer_distance_meters,
    min_component_pixels, min_contour_points, min_contour_length,
    min_trim_length, n_jobs,
    enable_mask_morphology, morphology_kernel_size,
    enable_component_filter, enable_contour_points_filter,
    enable_contour_length_filter, enable_origin_3x3_filter,
    origin_neighbor_size, enable_ray_topology_filter,
    enable_containment_filter,
    encoding
    """
    if args is None:
        args = _default_extraction_args()

    os.makedirs(os.path.dirname(args.output_shp) or ".", exist_ok=True)
    check_inputs(args)

    ray_meter_length = args.ray_pixel_length * args.pixel_resolution
    snow_class_set = set(args.snow_classes)
    # 规则5开关（兼容旧字段 enable_rule3_ray_filter）
    use_ray_topology_filter = bool(
        getattr(args, "enable_ray_topology_filter", getattr(args, "enable_rule3_ray_filter", True))
    )
    use_containment_filter = bool(getattr(args, "enable_containment_filter", False))

    print(
        "规则开关："
        f"形态学预处理={bool(getattr(args, 'enable_mask_morphology', False))}, "
        f"连通域={bool(getattr(args, 'enable_component_filter', True))}, "
        f"点数={bool(getattr(args, 'enable_contour_points_filter', True))}, "
        f"长度={bool(getattr(args, 'enable_contour_length_filter', True))}, "
        f"起点邻域3x3={bool(getattr(args, 'enable_origin_3x3_filter', True))}, "
        f"规则5射线拓扑={use_ray_topology_filter}, "
        f"规则6包含关系={use_containment_filter}, "
        f"边界裁剪={not bool(args.disable_boundary_trim)}"
    )

    clip_gdf = None
    if args.preclipped_input:
        print("输入分类图已声明为预裁剪结果，跳过重复裁剪。")
        with rasterio.open(args.input_tif) as src:
            class_img = src.read(1).astype(np.uint8)
            transform = src.transform
            crs = src.crs
            height, width = class_img.shape
        print(f"输入图尺寸：{width} x {height} 像素")
    else:
        print("读取裁剪范围...")
        clip_gdf = gpd.read_file(args.clip_shp)
        with rasterio.open(args.input_tif) as src:
            clip_gdf = clip_gdf.to_crs(src.crs)
            clip_geoms = [geom for geom in clip_gdf.geometry if geom.is_valid]

        if not clip_geoms:
            raise RuntimeError("裁剪 shp 中没有有效几何。")

        print("裁剪分类图...")
        with rasterio.open(args.input_tif) as src:
            out_image, out_transform = mask(src, clip_geoms, crop=True, nodata=0)
            class_img = out_image[0].astype(np.uint8)
            transform = out_transform
            crs = src.crs
            height, width = class_img.shape
        print(f"裁剪后尺寸：{width} x {height} 像素")

    print(f"雪类编码：{sorted(list(snow_class_set))}")

    print("生成雪掩膜...")
    snow_mask = np.isin(class_img, list(snow_class_set))
    if bool(getattr(args, "enable_mask_morphology", False)):
        kernel_size = int(getattr(args, "morphology_kernel_size", 3))
        if kernel_size <= 0:
            kernel_size = 3
        if kernel_size % 2 == 0:
            kernel_size += 1
        structure = np.ones((kernel_size, kernel_size), dtype=np.bool_)

        before_cnt = int(np.count_nonzero(snow_mask))
        snow_mask = binary_opening(snow_mask, structure=structure)
        snow_mask = binary_closing(snow_mask, structure=structure)
        after_cnt = int(np.count_nonzero(snow_mask))
        print(
            f"形态学预处理已启用（开+闭，核={kernel_size}x{kernel_size}）："
            f"雪像元 {before_cnt} -> {after_cnt}"
        )

    labeled, num_features = label(snow_mask)

    if num_features == 0:
        raise RuntimeError("无雪像素，无法提取雪线。")

    component_sizes = np.bincount(labeled.ravel())

    # 规则1：连通域最小面积过滤（可开关）
    if bool(getattr(args, "enable_component_filter", True)):
        # 性能优化：
        # 使用“标签查表”替代 np.isin(labeled, main_labels)，在标签较多时更稳定。
        main_labels = np.where(component_sizes >= args.min_component_pixels)[0]
        main_labels = main_labels[main_labels != 0]  # 0 是背景标签，不参与
        if main_labels.size == 0:
            raise RuntimeError(
                f"连通域过滤后无有效雪区（min_component_pixels={args.min_component_pixels}）。"
            )
    else:
        # 关闭过滤时，保留全部非背景雪连通域
        main_labels = np.arange(1, component_sizes.shape[0], dtype=np.int64)
        if main_labels.size == 0:
            raise RuntimeError("无有效雪连通域，无法提取雪线。")

    keep_label = np.zeros(component_sizes.shape[0], dtype=np.bool_)
    keep_label[main_labels] = True
    snow_clean = keep_label[labeled]

    print("提取雪线轮廓...")
    contours = find_contours(snow_clean.astype(np.uint8), level=0.5, fully_connected="high")

    def contour_to_line_raw(contour):
        # Raw contour->line conversion (no Rule2/Rule3 filtering).
        if len(contour) < 2:
            return None

        coords = [(transform * (float(col), float(row))) for row, col in contour]
        line = LineString(coords)

        if line.is_empty:
            return None
        if not line.is_valid:
            line = line.buffer(0)
            if line.geom_type != "LineString" or line.is_empty:
                return None

        return {
            "geometry": line,
            "len_m": round(line.length, 2),
            "n_pts": int(len(contour)),
            "is_closed": 1 if line.is_closed else 0,
            "cent_x": line.centroid.x if line.is_closed else 0,
            "cent_y": line.centroid.y if line.is_closed else 0,
            "is_valid": 1,
            "inter_cnt": "",
        }

    results = Parallel(n_jobs=args.n_jobs, backend="threading", verbose=1)(
        delayed(contour_to_line_raw)(c) for c in contours
    )
    raw_lines = [r for r in results if r is not None]

    if not raw_lines:
        raise RuntimeError("No valid snowline contour extracted.")
    print(f"Raw vectorization done: {len(raw_lines)} lines")

    # ==================== Rule2: min contour points (global stage) ====================
    lines_after_rule2 = raw_lines
    if bool(getattr(args, "enable_contour_points_filter", True)):
        before = len(lines_after_rule2)
        lines_after_rule2 = [
            rec for rec in lines_after_rule2 if int(rec.get("n_pts", 0)) >= args.min_contour_points
        ]
        removed = before - len(lines_after_rule2)
        print(
            f"Rule2 done: in={before}, keep={len(lines_after_rule2)}, drop={removed}"
        )
    else:
        print("Rule2 disabled: skip filtering.")

    if not lines_after_rule2:
        raise RuntimeError("No valid snowline after Rule2.")

    # ==================== Rule3: min contour length (global stage) ====================
    lines_after_rule3 = lines_after_rule2
    if bool(getattr(args, "enable_contour_length_filter", True)):
        before = len(lines_after_rule3)
        lines_after_rule3 = [
            rec for rec in lines_after_rule3 if float(rec.get("len_m", 0.0)) >= args.min_contour_length
        ]
        removed = before - len(lines_after_rule3)
        print(
            f"Rule3 done: in={before}, keep={len(lines_after_rule3)}, drop={removed}"
        )
    else:
        print("Rule3 disabled: skip filtering.")

    lines = lines_after_rule3
    if not lines:
        raise RuntimeError("No valid snowline after Rule3.")

    gdf = gpd.GeoDataFrame(lines, crs=crs)
    print(f"Valid lines after Rule1-3: {len(lines)}")

    def _line_to_polygon_for_origin(closed_line):
        """
        Convert closed line to usable Polygon for stable ray origin.
        If MultiPolygon, use the largest area polygon.
        """
        try:
            poly = Polygon(closed_line)
        except Exception:
            return None

        if poly.is_empty:
            return None
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return None

        if poly.geom_type == "Polygon":
            return poly
        if poly.geom_type == "MultiPolygon":
            polys = [p for p in poly.geoms if (not p.is_empty) and p.area > 0]
            if not polys:
                return None
            return max(polys, key=lambda p: p.area)
        return None

    def _select_ray_origin_point(closed_line):
        """
        Ray-origin selection (3-step fallback):
        1) centroid if inside polygon
        2) polylabel (largest inscribed circle center)
        3) representative_point fallback
        """
        poly = _line_to_polygon_for_origin(closed_line)
        if poly is None:
            return closed_line.centroid

        c = poly.centroid
        if poly.covers(c):
            return c

        try:
            p = polylabel(poly, tolerance=max(float(args.pixel_resolution) * 0.5, 0.1))
            if p is not None and poly.covers(p):
                return p
        except Exception:
            pass

        try:
            rp = poly.representative_point()
            if rp is not None and poly.covers(rp):
                return rp
        except Exception:
            pass

        return c

    def _check_rule4_origin_vote(closed_line):
        """
        Rule4: origin-neighborhood majority vote only.
        Returns: (keep_or_drop, info_text)
        """
        centroid = _select_ray_origin_point(closed_line)
        win = int(getattr(args, "origin_neighbor_size", 3))
        if win <= 0:
            win = 3
        if win % 2 == 0:
            win += 1
        radius = win // 2

        col_f, row_f = ~transform * (float(centroid.x), float(centroid.y))
        row_c = int(round(row_f))
        col_c = int(round(col_f))

        row0 = max(0, row_c - radius)
        row1 = min(height, row_c + radius + 1)
        col0 = max(0, col_c - radius)
        col1 = min(width, col_c + radius + 1)

        if not (row0 < row1 and col0 < col1):
            return True, f"origin{win}x{win}=edge"

        neighborhood = snow_clean[row0:row1, col0:col1]
        total_n = int(neighborhood.size)
        snow_n = int(np.count_nonzero(neighborhood))
        if total_n <= 0:
            return True, f"origin{win}x{win}=empty"

        keep = (snow_n * 2) > total_n
        return keep, f"origin{win}x{win}={snow_n}/{total_n}"

    def _check_rule5_ray_topology(contour_info, all_lines_union_obj, angle_step):
        """
        Rule5: ray-topology filtering only.
        """
        contour_geom = contour_info["geometry"]
        centroid = _select_ray_origin_point(contour_geom)

        valid_intersections = []
        for angle in range(0, 360, angle_step):
            rad = np.radians(angle)
            end_x = centroid.x + ray_meter_length * np.cos(rad)
            end_y = centroid.y + ray_meter_length * np.sin(rad)
            ray = LineString([(centroid.x, centroid.y), (end_x, end_y)])

            intersection_count = 0
            if all_lines_union_obj is not None and (not all_lines_union_obj.is_empty):
                if ray.intersects(all_lines_union_obj):
                    intersection = ray.intersection(all_lines_union_obj)
                    if intersection.geom_type == "Point":
                        intersection_count = 1
                    elif intersection.geom_type == "MultiPoint":
                        intersection_count = len(intersection.geoms)
                    elif intersection.geom_type in ["LineString", "MultiLineString"]:
                        intersection_count = 1

            valid_intersections.append(intersection_count)
            # Keep immediately when any direction has intersections < threshold.
            if intersection_count < args.intersection_threshold:
                contour_info["is_valid"] = 1
                contour_info["inter_cnt"] = ",".join(map(str, valid_intersections))
                return contour_info

        # Drop if all directions have intersections >= threshold.
        contour_info["is_valid"] = 0
        contour_info["inter_cnt"] = ",".join(map(str, valid_intersections))
        return contour_info

    # Shared helpers for border-truncated open lines (Rule5/Rule6).
    border_tol_px = 1.5
    max_row = float(height - 1)
    max_col = float(width - 1)
    perimeter = 2.0 * (max_col + max_row)
    corner_params = [0.0, max_col, max_col + max_row, 2.0 * max_col + max_row, perimeter]

    def _clamp(value, lo, hi):
        return max(lo, min(hi, value))

    def _is_near_border(row, col, tol=border_tol_px):
        return (
            row <= tol
            or row >= (max_row - tol)
            or col <= tol
            or col >= (max_col - tol)
        )

    def _project_to_border(row, col):
        candidates = [
            (0.0, _clamp(col, 0.0, max_col)),
            (max_row, _clamp(col, 0.0, max_col)),
            (_clamp(row, 0.0, max_row), 0.0),
            (_clamp(row, 0.0, max_row), max_col),
        ]
        return min(candidates, key=lambda rc: (rc[0] - row) ** 2 + (rc[1] - col) ** 2)

    def _rc_to_param(row, col):
        eps = 1e-6
        if row <= eps:
            return col
        if col >= (max_col - eps):
            return max_col + row
        if row >= (max_row - eps):
            return max_col + max_row + (max_col - col)
        return max_col + max_row + max_col + (max_row - row)

    def _param_to_rc(param):
        s = param % perimeter
        if s <= max_col:
            return 0.0, s
        if s <= (max_col + max_row):
            return s - max_col, max_col
        if s <= (2.0 * max_col + max_row):
            return max_row, max_col - (s - (max_col + max_row))
        return max_row - (s - (2.0 * max_col + max_row)), 0.0

    def _clockwise_params(s_start, s_end):
        s2 = s_end if s_end >= s_start else s_end + perimeter
        params = [s_start]
        for cp in corner_params[1:-1]:
            cp2 = cp if cp > s_start else cp + perimeter
            if s_start < cp2 < s2:
                params.append(cp2)
        params.append(s2)
        return params

    def _shortest_boundary_params(s_from, s_to):
        cw_len = (s_to - s_from) % perimeter
        ccw_len = perimeter - cw_len
        if cw_len <= ccw_len:
            return _clockwise_params(s_from, s_to)
        reverse_path = _clockwise_params(s_to, s_from)
        return list(reversed(reverse_path))

    def _build_virtual_connector(open_line):
        if perimeter <= 0:
            return None

        start_x, start_y = open_line.coords[0]
        end_x, end_y = open_line.coords[-1]
        start_col, start_row = ~transform * (start_x, start_y)
        end_col, end_row = ~transform * (end_x, end_y)

        if not (_is_near_border(start_row, start_col) and _is_near_border(end_row, end_col)):
            return None

        start_row_b, start_col_b = _project_to_border(start_row, start_col)
        end_row_b, end_col_b = _project_to_border(end_row, end_col)

        s_start = _rc_to_param(start_row_b, start_col_b)
        s_end = _rc_to_param(end_row_b, end_col_b)
        params = _shortest_boundary_params(s_end, s_start)
        rc_path = [_param_to_rc(p) for p in params]
        xy_path = [transform * (float(col), float(row)) for row, col in rc_path]

        dedup_xy = []
        for xy in xy_path:
            if (not dedup_xy) or (xy[0] != dedup_xy[-1][0] or xy[1] != dedup_xy[-1][1]):
                dedup_xy.append(xy)

        if len(dedup_xy) < 2:
            return None
        connector = LineString(dedup_xy)
        if connector.is_empty or (connector.length < args.pixel_resolution):
            return None
        return connector

    def _open_line_to_virtual_polygon(open_line, connector):
        if connector is None:
            return None
        open_coords = list(open_line.coords)
        connector_coords = list(connector.coords)
        if len(open_coords) < 2 or len(connector_coords) < 2:
            return None

        ring = list(open_coords)
        if ring[-1] != connector_coords[0]:
            ring.append(connector_coords[0])
        ring.extend(connector_coords[1:])

        if len(ring) < 3:
            return None
        if ring[-1] != ring[0]:
            ring.append(ring[0])

        try:
            poly = Polygon(ring)
        except Exception:
            return None
        if poly.is_empty:
            return None
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return None
        if poly.geom_type == "Polygon":
            return poly if poly.area > 0 else None
        if poly.geom_type == "MultiPolygon":
            polys = [p for p in poly.geoms if (not p.is_empty) and p.area > 0]
            if not polys:
                return None
            return max(polys, key=lambda p: p.area)
        return None

    closed_contours = gdf[gdf["is_closed"] == 1].to_dict("records")
    open_contours = gdf[gdf["is_closed"] == 0].to_dict("records")
    for rec in open_contours:
        rec["is_valid"] = 1
        rec["inter_cnt"] = "open"
    print(f"Closed lines: {len(closed_contours)}, open lines: {len(open_contours)}")

    need_virtual_helpers = use_ray_topology_filter or use_containment_filter
    virtual_connectors = []
    virtual_open_polygons = []
    if need_virtual_helpers:
        for rec in open_contours:
            connector = _build_virtual_connector(rec["geometry"])
            if connector is None:
                continue
            virtual_connectors.append(connector)
            if use_containment_filter:
                vpoly = _open_line_to_virtual_polygon(rec["geometry"], connector)
                if vpoly is not None:
                    virtual_open_polygons.append(vpoly)
        print(
            f"  Virtual helper: open={len(open_contours)}, "
            f"connectors={len(virtual_connectors)}, "
            f"virtual_polygons={len(virtual_open_polygons)}"
        )

    # ==================== Rule4: origin-neighborhood vote (global stage) ====================
    if bool(getattr(args, "enable_origin_3x3_filter", True)):
        closed_after_rule4 = []
        removed_rule4 = 0
        for rec in closed_contours:
            keep, note = _check_rule4_origin_vote(rec["geometry"])
            if keep:
                kept = rec.copy()
                kept["is_valid"] = 1
                kept["inter_cnt"] = note
                closed_after_rule4.append(kept)
            else:
                removed_rule4 += 1
        print(
            f"Rule4 done: in={len(closed_contours)}, "
            f"keep={len(closed_after_rule4)}, drop={removed_rule4}"
        )
    else:
        closed_after_rule4 = [rec.copy() for rec in closed_contours]
        for rec in closed_after_rule4:
            rec["is_valid"] = 1
            if not rec.get("inter_cnt"):
                rec["inter_cnt"] = "skip_rule4"
        print("Rule4 disabled: skip filtering.")

    # ==================== Rule5: ray-topology (global stage) ====================
    if use_ray_topology_filter:
        print(
            f"  Rule5 helper: open={len(open_contours)}, "
            f"virtual_connectors={len(virtual_connectors)}"
        )

        sorted_closed = sorted(
            closed_after_rule4, key=lambda rec: float(rec.get("len_m", 0.0))
        )
        total_closed = len(sorted_closed)
        open_geoms = [rec["geometry"] for rec in open_contours]
        base_ref_geoms = open_geoms + virtual_connectors

        closed_lengths = [float(rec.get("len_m", 0.0)) for rec in sorted_closed]
        median_closed_len = float(np.median(closed_lengths)) if closed_lengths else 0.0
        short_len_angle_step = 45
        long_len_angle_step = 15
        print(
            "Rule5 angle policy: "
            f"median_len={median_closed_len:.2f}m, "
            f"<median uses {short_len_angle_step} deg, "
            f">median uses {long_len_angle_step} deg, "
            f"=median uses {long_len_angle_step} deg"
        )

        closed_geoms = [rec["geometry"] for rec in sorted_closed]
        closed_alive = np.ones(total_closed, dtype=np.bool_)
        closed_after_rule5 = []

        for i, contour in enumerate(sorted_closed, start=1):
            closed_alive[i - 1] = False
            ref_geoms = base_ref_geoms + [g for j, g in enumerate(closed_geoms) if closed_alive[j]]
            reference_union = unary_union(ref_geoms) if ref_geoms else None

            contour_len = float(contour.get("len_m", 0.0))
            if contour_len < median_closed_len:
                current_angle_step = short_len_angle_step
            elif contour_len > median_closed_len:
                current_angle_step = long_len_angle_step
            else:
                current_angle_step = long_len_angle_step

            checked = _check_rule5_ray_topology(
                contour.copy(), reference_union, int(current_angle_step)
            )
            if checked["is_valid"] == 1:
                closed_alive[i - 1] = True
                closed_after_rule5.append(checked)

            if i % 500 == 0 or i == total_closed:
                print(f"  Rule5 progress: {i}/{total_closed}")

        removed_rule5 = len(closed_after_rule4) - len(closed_after_rule5)
        print(
            f"Rule5 done: in={len(closed_after_rule4)}, "
            f"keep={len(closed_after_rule5)}, drop={removed_rule5}"
        )
    else:
        closed_after_rule5 = [rec.copy() for rec in closed_after_rule4]
        for rec in closed_after_rule5:
            rec["is_valid"] = 1
            if not rec.get("inter_cnt"):
                rec["inter_cnt"] = "skip_rule5"
        print("Rule5 disabled: skip filtering.")

    # ==================== Rule6: containment filter (global stage) ====================
    if use_containment_filter:
        closed_polys = []
        for rec in closed_after_rule5:
            poly = _line_to_polygon_for_origin(rec["geometry"])
            if poly is None or poly.area <= 0:
                closed_polys.append(None)
            else:
                closed_polys.append(poly)

        container_entries = []
        for idx, poly in enumerate(closed_polys):
            if poly is None:
                continue
            minx, miny, maxx, maxy = poly.bounds
            container_entries.append(
                {
                    "kind": "closed",
                    "idx": idx,
                    "poly": poly,
                    "area": float(poly.area),
                    "bounds": (float(minx), float(miny), float(maxx), float(maxy)),
                }
            )

        for poly in virtual_open_polygons:
            minx, miny, maxx, maxy = poly.bounds
            container_entries.append(
                {
                    "kind": "virtual_open",
                    "idx": -1,
                    "poly": poly,
                    "area": float(poly.area),
                    "bounds": (float(minx), float(miny), float(maxx), float(maxy)),
                }
            )

        closed_after_rule6 = []
        removed_rule6 = 0
        for idx, rec in enumerate(closed_after_rule5):
            poly_i = closed_polys[idx]
            if poly_i is None:
                kept = rec.copy()
                kept["is_valid"] = 1
                if not kept.get("inter_cnt"):
                    kept["inter_cnt"] = "skip_rule6_no_poly"
                closed_after_rule6.append(kept)
                continue

            origin = _select_ray_origin_point(rec["geometry"])
            x0 = float(origin.x)
            y0 = float(origin.y)
            area_i = float(poly_i.area)
            contained = False

            for entry in container_entries:
                if entry["kind"] == "closed" and entry["idx"] == idx:
                    continue
                if entry["area"] <= area_i * 1.000000001:
                    continue
                minx, miny, maxx, maxy = entry["bounds"]
                if x0 < minx or x0 > maxx or y0 < miny or y0 > maxy:
                    continue
                try:
                    if entry["poly"].covers(origin):
                        contained = True
                        break
                except Exception:
                    continue

            if contained:
                removed_rule6 += 1
            else:
                kept = rec.copy()
                kept["is_valid"] = 1
                if not kept.get("inter_cnt"):
                    kept["inter_cnt"] = "rule6_keep"
                closed_after_rule6.append(kept)

        print(
            f"Rule6 done: in={len(closed_after_rule5)}, "
            f"keep={len(closed_after_rule6)}, drop={removed_rule6}"
        )
    else:
        closed_after_rule6 = [rec.copy() for rec in closed_after_rule5]
        for rec in closed_after_rule6:
            rec["is_valid"] = 1
            if not rec.get("inter_cnt"):
                rec["inter_cnt"] = "skip_rule6"
        print("Rule6 disabled: skip filtering.")

    final_contours = closed_after_rule6 + open_contours
    print(
        f"Closed filtering done: keep_closed={len(closed_after_rule6)}, open={len(open_contours)}"
    )

    removed_by_boundary = 0

    if args.disable_boundary_trim:
        print("已禁用边界缓冲裁剪，直接输出闭合筛选后的雪线。")
    else:
        print("按边界向内缓冲后裁剪雪线（用于去除边界噪声）...")
        if clip_gdf is None:
            clip_gdf = gpd.read_file(args.clip_shp).to_crs(crs)

        clip_polygon = clip_gdf.unary_union
        # 负缓冲 = 向内收缩边界（例如 500m）
        inner_buffer = clip_polygon.buffer(-args.buffer_distance_meters)
        if inner_buffer.is_empty:
            print("警告：向内缓冲后为空，回退到原始边界。")
            inner_buffer = clip_polygon

        processed_contours = []
        removed_count = 0
        trimmed_count = 0

        for contour_info in final_contours:
            line = contour_info["geometry"]
            try:
                trimmed_geom = line.intersection(inner_buffer)

                if trimmed_geom.is_empty or trimmed_geom.length < args.min_trim_length:
                    removed_count += 1
                    continue

                if trimmed_geom.geom_type == "LineString":
                    new_info = contour_info.copy()
                    new_info["geometry"] = trimmed_geom
                    new_info["len_m"] = round(trimmed_geom.length, 2)
                    if new_info["is_closed"] == 1 and not trimmed_geom.is_closed:
                        new_info["is_closed"] = 0
                        new_info["cent_x"] = 0
                        new_info["cent_y"] = 0
                    processed_contours.append(new_info)
                    trimmed_count += 1

                elif trimmed_geom.geom_type == "MultiLineString":
                    kept_any = False
                    for part in trimmed_geom.geoms:
                        if part.length >= args.min_trim_length:
                            new_info = contour_info.copy()
                            new_info["geometry"] = part
                            new_info["len_m"] = round(part.length, 2)
                            new_info["is_closed"] = 1 if part.is_closed else 0
                            new_info["cent_x"] = part.centroid.x if part.is_closed else 0
                            new_info["cent_y"] = part.centroid.y if part.is_closed else 0
                            processed_contours.append(new_info)
                            kept_any = True
                    if kept_any:
                        trimmed_count += 1
                    else:
                        removed_count += 1
                else:
                    removed_count += 1

            except Exception as exc:
                print(f"边界裁剪异常（保留原线）：{exc}")
                processed_contours.append(contour_info)

        print(
            f"边界裁剪完成：处理 {trimmed_count} 条，删除 {removed_count} 条，最终保留 {len(processed_contours)} 条"
        )

        final_contours = processed_contours
        removed_by_boundary = removed_count

        if not final_contours:
            raise RuntimeError("边界裁剪后无有效雪线，无法输出 shp。")

    if not final_contours:
        raise RuntimeError("闭合筛选后无有效雪线，无法输出 shp。")

    final_gdf = gpd.GeoDataFrame(final_contours, crs=crs)
    final_gdf = final_gdf[["geometry", "len_m", "is_closed", "is_valid", "inter_cnt"]]
    final_gdf.to_file(args.output_shp, encoding=args.encoding, driver="ESRI Shapefile")

    total_original = len(lines)
    total_after_closed = len(closed_after_rule6) + len(open_contours)
    total_final = len(final_gdf)
    removed_by_closed = len(closed_contours) - len(closed_after_rule6)

    total_original_length = sum(line["len_m"] for line in lines) / 1000
    total_final_length = final_gdf["len_m"].sum() / 1000

    print("=" * 70)
    if args.disable_boundary_trim:
        print("雪线提取完成（闭合筛选模式）")
    else:
        print("雪线提取完成（闭合筛选 + 边界向内缓冲裁剪）")

    print(f"最终文件：{args.output_shp}")
    print(f"原始雪线：{total_original} 条")
    print(f"闭合筛选排除：{removed_by_closed} 条")
    print(f"边界裁剪排除：{removed_by_boundary} 条")
    print(f"最终保留：{total_final} 条")
    print(f"原始总长：{total_original_length:.2f} km")
    print(f"最终总长：{total_final_length:.2f} km")

    if args.disable_boundary_trim:
        print("边界缓冲裁剪：已关闭")
    else:
        print(f"边界缓冲距离：{args.buffer_distance_meters} m（向内收缩）")
    print("=" * 70)

    del class_img, snow_mask, snow_clean, labeled, contours, results, gdf, final_gdf
    gc.collect()
    print("内存清理完成")
