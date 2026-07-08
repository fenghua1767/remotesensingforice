# -*- coding: utf-8 -*-
"""
使用 SNAP GPT 批量预处理 Sentinel-1 SAR，并与同月份 Sentinel-2 L2A 做 Collocation。

流程对应用户需求：
1) Apply Orbit File（默认参数）
2) Remove-GRD-Border-Noise（默认参数）
3) ThermalNoiseRemoval（默认参数）
4) Calibration（输出 Beta0，后续用于 Terrain Flattening）
5) Radiometric Terrain Flattening（外部 DEM）
6) Range-Doppler Terrain Correction（外部 DEM + EPSG）
7) BandMaths（Gamma0_VV/VH -> dB）
8) 同月份且相邻影像自动 mosaic（VV_db / VH_db 一并拼接）
9) Collocation（Rename 全部关闭；Include secondary metadata 默认开启）
10) 输出 GeoTIFF

说明：
- 本脚本通过调用 SNAP 的 gpt 命令执行图处理（Graph XML）。
- 需要本机已安装 SNAP，并可从命令行访问 gpt（或通过 --gpt-path 指定）。
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import math
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

import rasterio
from rasterio.merge import merge as rio_merge


DEFAULT_DEM = r"D:\seceret\30mdem\merged_astgtm_from_dem_folder.tif"
DEFAULT_EPSG = "EPSG:32646"
DEFAULT_CACHE_SIZE = "8G"
DEFAULT_THREADS = 8
DEFAULT_MOSAIC_GAP_METERS = 300.0


SAR_FILE_SUFFIXES = {".zip", ".dim", ".n1"}
S2_FILE_SUFFIXES = {".zip", ".dim", ".tif", ".tiff", ".jp2"}


@dataclass
class SarPreprocessRecord:
    source_path: str
    acquisition_date: Optional[dt.date]
    source_group: str
    preprocessed_tif: str


@dataclass
class MergedSarRecord:
    acquisition_date: Optional[dt.date]
    source_group: str
    merged_tif: str
    source_preprocessed: List[str]


@dataclass
class SarInputItem:
    source_path: str
    source_group: str
    group_date: Optional[dt.date]


def _safe_name(text: str, max_len: int = 120) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    clean = clean.strip("._")
    if not clean:
        clean = "unnamed"
    return clean[:max_len]


def _path_for_xml(path: str) -> str:
    return xml_escape(str(Path(path).resolve()).replace("\\", "/"))


def _extract_date_from_name(path: str) -> Optional[dt.date]:
    """
    尝试从文件名提取日期，优先匹配 YYYYMMDD。
    示例：S1A_IW_GRDH_1SDV_20250117T... -> 2025-01-17
    """
    name = Path(path).name

    # 1) Sentinel 常见格式 YYYYMMDDTHHMMSS
    m = re.search(r"(?<!\d)(\d{8})T\d{6}(?!\d)", name)
    if m:
        return _parse_yyyymmdd(m.group(1))

    # 2) 直接 YYYYMMDD
    m = re.search(r"(?<!\d)(\d{8})(?!\d)", name)
    if m:
        return _parse_yyyymmdd(m.group(1))

    # 3) YYYY-MM-DD 或 YYYY_MM_DD
    m = re.search(r"(?<!\d)(\d{4})[-_](\d{2})[-_](\d{2})(?!\d)", name)
    if m:
        return _parse_ymd_parts(m.group(1), m.group(2), m.group(3))

    return None


def _parse_yyyymmdd(text: str) -> Optional[dt.date]:
    if len(text) != 8 or (not text.isdigit()):
        return None
    return _parse_ymd_parts(text[:4], text[4:6], text[6:8])


def _parse_ymd_parts(y: str, m: str, d: str) -> Optional[dt.date]:
    try:
        return dt.date(int(y), int(m), int(d))
    except Exception:
        return None


def _extract_year_month_from_name(text: str) -> Optional[Tuple[int, int]]:
    """
    从文本中提取年月（支持 YYYYMM / YYYY_MM / YYYY-MM）。
    """
    name = str(text)
    m = re.search(r"(?<!\d)(\d{4})[-_]?(\d{2})(?!\d)", name)
    if not m:
        d = _extract_date_from_name(name)
        if d is None:
            return None
        return d.year, d.month

    year = int(m.group(1))
    month = int(m.group(2))
    if month < 1 or month > 12:
        return None
    return year, month


def _month_anchor_date_from_name(text: str) -> Optional[dt.date]:
    ym = _extract_year_month_from_name(text)
    if ym is None:
        return None
    return dt.date(int(ym[0]), int(ym[1]), 1)


def _format_month_tag(date_obj: Optional[dt.date]) -> str:
    if date_obj is None:
        return "unknown_month"
    return f"{date_obj.year:04d}{date_obj.month:02d}"


def _discover_products(
    inputs: Sequence[str],
    allowed_suffixes: Sequence[str],
    include_safe_dir: bool,
) -> List[str]:
    allowed = {s.lower() for s in allowed_suffixes}
    out: List[str] = []
    seen = set()

    def _push(path_obj: Path) -> None:
        p = str(path_obj.resolve())
        key = os.path.normcase(os.path.normpath(p))
        if key in seen:
            return
        seen.add(key)
        out.append(p)

    for raw in inputs:
        p = Path(str(raw).strip().strip('"'))
        if not p.exists():
            logging.warning("输入路径不存在，跳过: %s", p)
            continue

        # 直接传入 SAFE 目录
        if p.is_dir() and include_safe_dir and p.name.upper().endswith(".SAFE"):
            _push(p)
            continue

        # 直接传入文件
        if p.is_file():
            if p.suffix.lower() in allowed:
                _push(p)
            else:
                logging.warning("文件后缀不在支持列表，跳过: %s", p)
            continue

        # 目录递归扫描
        for root, dirs, files in os.walk(p):
            root_path = Path(root)

            if include_safe_dir:
                safe_dirs = [d for d in dirs if d.upper().endswith(".SAFE")]
                for sd in safe_dirs:
                    _push(root_path / sd)
                # SAFE 已作为产品，不再深入
                dirs[:] = [d for d in dirs if not d.upper().endswith(".SAFE")]

            for fn in files:
                fp = root_path / fn
                if fp.suffix.lower() in allowed:
                    _push(fp)

    out.sort(key=lambda x: os.path.normcase(x))
    return out


def _discover_sar_from_dated_root(
    root_dir: str,
) -> Tuple[List[SarInputItem], List[str], List[str]]:
    """
    扫描根目录下一级子文件夹（如 YYYYMM / YYYY_MM / YYYY-MM），并读取每个子文件夹中的 SAR 产品。
    返回:
    - SarInputItem 列表（包含源路径 + 分组名 + 分组日期）
    - 有效分组名列表（用于输出目录镜像创建）
    - 空分组名列表（用于终端提示）
    """
    root = Path(str(root_dir).strip().strip('"'))
    if (not root.exists()) or (not root.is_dir()):
        raise FileNotFoundError(f"--sar-dated-root 不存在或不是目录: {root_dir}")

    child_dirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)
    if not child_dirs:
        raise RuntimeError(f"--sar-dated-root 下没有子文件夹: {root_dir}")

    items: List[SarInputItem] = []
    group_names: List[str] = []
    empty_groups: List[str] = []
    for sub in child_dirs:
        group_name = sub.name
        group_date = _month_anchor_date_from_name(group_name)
        if group_date is None:
            logging.warning("子文件夹名未匹配年月格式，分组月份将尝试从文件名推断: %s", sub)

        sar_products = _discover_products(
            inputs=[str(sub)],
            allowed_suffixes=SAR_FILE_SUFFIXES,
            include_safe_dir=True,
        )
        if not sar_products:
            empty_groups.append(group_name)
            logging.warning("月份分组缺失数据，已跳过: %s", group_name)
            continue

        group_names.append(group_name)
        for sar_path in sar_products:
            items.append(
                SarInputItem(
                    source_path=sar_path,
                    source_group=group_name,
                    group_date=group_date,
                )
            )

    if not items:
        raise RuntimeError(f"--sar-dated-root 下未发现任何可用 SAR 产品: {root_dir}")
    return items, group_names, empty_groups


def _run_gpt_graph(
    graph_xml: str,
    gpt_path: str,
    cache_size: str,
    threads: int,
) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".xml",
        encoding="utf-8",
        delete=False,
    ) as tf:
        tf.write(graph_xml)
        graph_path = tf.name

    cmd = [gpt_path, graph_path, "-c", cache_size, "-q", str(max(1, int(threads)))]
    logging.debug("执行命令: %s", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    finally:
        try:
            os.remove(graph_path)
        except Exception:
            pass

    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        out = (proc.stdout or "").strip()
        msg = (
            f"SNAP GPT 执行失败，returncode={proc.returncode}\n"
            f"[STDERR]\n{err}\n"
            f"[STDOUT]\n{out}"
        )
        raise RuntimeError(msg)

    if proc.stdout:
        logging.debug(proc.stdout.strip())
    if proc.stderr:
        logging.debug(proc.stderr.strip())


def _build_preprocess_graph_xml(
    sar_input: str,
    dem_file: str,
    epsg: str,
    output_tif: str,
) -> str:
    """
    SNAP 图：Orbit -> BorderNoise -> ThermalNoise -> Calibration(Beta0) ->
    Terrain-Flattening -> Terrain-Correction -> BandMaths(VV/VH dB) -> GeoTIFF
    """
    src = _path_for_xml(sar_input)
    dem = _path_for_xml(dem_file)
    dst = _path_for_xml(output_tif)
    epsg_text = xml_escape(str(epsg))

    return f"""<graph id="SAR_Preprocess_Batch">
  <version>1.0</version>

  <node id="Read">
    <operator>Read</operator>
    <sources/>
    <parameters>
      <file>{src}</file>
    </parameters>
  </node>

  <node id="Apply_Orbit_File">
    <operator>Apply-Orbit-File</operator>
    <sources>
      <sourceProduct refid="Read"/>
    </sources>
    <parameters/>
  </node>

  <node id="Remove_GRD_Border_Noise">
    <operator>Remove-GRD-Border-Noise</operator>
    <sources>
      <sourceProduct refid="Apply_Orbit_File"/>
    </sources>
    <parameters/>
  </node>

  <node id="Thermal_Noise_Removal">
    <operator>ThermalNoiseRemoval</operator>
    <sources>
      <sourceProduct refid="Remove_GRD_Border_Noise"/>
    </sources>
    <parameters/>
  </node>

  <node id="Calibration">
    <operator>Calibration</operator>
    <sources>
      <sourceProduct refid="Thermal_Noise_Removal"/>
    </sources>
    <parameters>
      <outputBetaBand>true</outputBetaBand>
      <outputSigmaBand>false</outputSigmaBand>
      <outputGammaBand>false</outputGammaBand>
    </parameters>
  </node>

  <node id="Terrain_Flattening">
    <operator>Terrain-Flattening</operator>
    <sources>
      <sourceProduct refid="Calibration"/>
    </sources>
    <parameters>
      <demName>External DEM</demName>
      <externalDEMFile>{dem}</externalDEMFile>
      <externalDEMNoDataValue>-32768.0</externalDEMNoDataValue>
      <outputSigma0>false</outputSigma0>
      <outputGamma0>true</outputGamma0>
    </parameters>
  </node>

  <node id="Terrain_Correction">
    <operator>Terrain-Correction</operator>
    <sources>
      <sourceProduct refid="Terrain_Flattening"/>
    </sources>
    <parameters>
      <demName>External DEM</demName>
      <externalDEMFile>{dem}</externalDEMFile>
      <externalDEMNoDataValue>-32768.0</externalDEMNoDataValue>
      <mapProjection>{epsg_text}</mapProjection>
      <saveSelectedSourceBand>true</saveSelectedSourceBand>
    </parameters>
  </node>

  <node id="BandMaths">
    <operator>BandMaths</operator>
    <sources>
      <sourceProduct refid="Terrain_Correction"/>
    </sources>
    <parameters>
      <targetBands>
        <targetBand>
          <name>VV_db</name>
          <type>float32</type>
          <expression>10*log10(max(1.0E-10, Gamma0_VV))</expression>
          <unit>dB</unit>
        </targetBand>
        <targetBand>
          <name>VH_db</name>
          <type>float32</type>
          <expression>10*log10(max(1.0E-10, Gamma0_VH))</expression>
          <unit>dB</unit>
        </targetBand>
      </targetBands>
      <noDataValueUsed>true</noDataValueUsed>
    </parameters>
  </node>

  <node id="Write">
    <operator>Write</operator>
    <sources>
      <sourceProduct refid="BandMaths"/>
    </sources>
    <parameters>
      <file>{dst}</file>
      <formatName>GeoTIFF</formatName>
    </parameters>
  </node>
</graph>
"""


def _bbox_gap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """
    计算两个 bbox 的最短间隔（相交/相接则为 0）。
    输入: (left, bottom, right, top)
    """
    a_l, a_b, a_r, a_t = a
    b_l, b_b, b_r, b_t = b
    dx = max(0.0, max(a_l - b_r, b_l - a_r))
    dy = max(0.0, max(a_b - b_t, b_b - a_t))
    if dx == 0.0:
        return dy
    if dy == 0.0:
        return dx
    return math.hypot(dx, dy)


def _connected_components(indices: List[int], edges: Dict[int, List[int]]) -> List[List[int]]:
    out: List[List[int]] = []
    seen = set()
    for i in indices:
        if i in seen:
            continue
        stack = [i]
        comp = []
        seen.add(i)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in edges.get(cur, []):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        out.append(sorted(comp))
    return out


def _mosaic_tifs(input_tifs: Sequence[str], out_tif: str) -> None:
    if os.path.exists(out_tif):
        try:
            with rasterio.open(out_tif) as test:
                if test.count >= 1 and test.width > 0 and test.height > 0:
                    return
        except Exception:
            pass
    datasets = [rasterio.open(p) for p in input_tifs]
    try:
        mosaic_arr, mosaic_transform = rio_merge(datasets, method="first", mem_limit=256)
        profile = datasets[0].profile.copy()
        profile.update(
            driver="GTiff",
            height=mosaic_arr.shape[1],
            width=mosaic_arr.shape[2],
            transform=mosaic_transform,
            count=mosaic_arr.shape[0],
            compress="lzw",
        )
        os.makedirs(os.path.dirname(out_tif) or ".", exist_ok=True)
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(mosaic_arr)
            # 保留目标波段名
            try:
                dst.set_band_description(1, "VV_db")
                if mosaic_arr.shape[0] >= 2:
                    dst.set_band_description(2, "VH_db")
            except Exception:
                pass
    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass


def _group_and_mosaic_same_date_adjacent(
    records: Sequence[SarPreprocessRecord],
    out_dir: str,
    mosaic_gap_meters: float,
) -> List[MergedSarRecord]:
    os.makedirs(out_dir, exist_ok=True)

    by_key: Dict[Tuple[str, Optional[dt.date]], List[SarPreprocessRecord]] = defaultdict(list)
    for rec in records:
        by_key[(rec.source_group, rec.acquisition_date)].append(rec)

    merged: List[MergedSarRecord] = []

    # 按“来源分组 + 日期”处理，避免跨子文件夹错误拼接
    for source_group, acq_date in sorted(by_key.keys(), key=lambda x: (x[0], str(x[1]))):
        group = by_key[(source_group, acq_date)]
        if len(group) == 1:
            merged.append(
                MergedSarRecord(
                    acquisition_date=acq_date,
                    source_group=source_group,
                    merged_tif=group[0].preprocessed_tif,
                    source_preprocessed=[group[0].preprocessed_tif],
                )
            )
            continue

        bboxes = []
        crs_list = []
        for rec in group:
            with rasterio.open(rec.preprocessed_tif) as ds:
                b = ds.bounds
                bboxes.append((b.left, b.bottom, b.right, b.top))
                crs_list.append(str(ds.crs) if ds.crs else "")

        # 仅在同一 CRS 下做“米”距离判断
        same_crs = len(set(crs_list)) == 1
        if not same_crs:
            period_tag = _format_month_tag(acq_date)
            logging.warning(
                "分组 %s 月份 %s 的影像 CRS 不一致，跳过自动邻接判定，按单景处理。",
                source_group,
                period_tag,
            )
            for rec in group:
                merged.append(
                    MergedSarRecord(
                        acquisition_date=acq_date,
                        source_group=source_group,
                        merged_tif=rec.preprocessed_tif,
                        source_preprocessed=[rec.preprocessed_tif],
                    )
                )
            continue

        idxs = list(range(len(group)))
        edges: Dict[int, List[int]] = {i: [] for i in idxs}
        for i in idxs:
            for j in idxs:
                if j <= i:
                    continue
                gap = _bbox_gap(bboxes[i], bboxes[j])
                if gap <= mosaic_gap_meters:
                    edges[i].append(j)
                    edges[j].append(i)

        comps = _connected_components(idxs, edges)
        for part_idx, comp in enumerate(comps, start=1):
            comp_paths = [group[i].preprocessed_tif for i in comp]
            if len(comp_paths) == 1:
                merged.append(
                    MergedSarRecord(
                        acquisition_date=acq_date,
                        source_group=source_group,
                        merged_tif=comp_paths[0],
                        source_preprocessed=comp_paths,
                    )
                )
                continue

            group_dir = os.path.join(out_dir, source_group)
            os.makedirs(group_dir, exist_ok=True)

            period_tag = _format_month_tag(acq_date)
            out_name = f"SAR_{period_tag}_mosaic_part{part_idx:02d}.tif"
            out_path = os.path.join(group_dir, out_name)
            logging.info(
                "分组 %s 月份 %s: 发现 %d 景相邻影像，执行 mosaic -> %s",
                source_group,
                period_tag,
                len(comp_paths),
                out_path,
            )
            _mosaic_tifs(comp_paths, out_path)
            merged.append(
                MergedSarRecord(
                    acquisition_date=acq_date,
                    source_group=source_group,
                    merged_tif=out_path,
                    source_preprocessed=comp_paths,
                )
            )

    return merged


def _build_collocate_graph_xml(
    master_optical: str,
    secondary_sar: str,
    out_tif: str,
    source_tag: str,
    rename_secondary_param: str,
    include_secondary_metadata_param: str,
    operator_name: str = "Collocate",
) -> str:
    master = _path_for_xml(master_optical)
    secondary = _path_for_xml(secondary_sar)
    out = _path_for_xml(out_tif)
    return f"""<graph id="Collocate_Batch">
  <version>1.0</version>

  <node id="Read_Master">
    <operator>Read</operator>
    <sources/>
    <parameters>
      <file>{master}</file>
    </parameters>
  </node>

  <node id="Read_Secondary">
    <operator>Read</operator>
    <sources/>
    <parameters>
      <file>{secondary}</file>
    </parameters>
  </node>

  <node id="Collocate_Node">
    <operator>{xml_escape(operator_name)}</operator>
    <sources>
      <masterProduct refid="Read_Master"/>
      <{source_tag} refid="Read_Secondary"/>
    </sources>
    <parameters>
      <renameMasterComponents>false</renameMasterComponents>
      <{rename_secondary_param}>false</{rename_secondary_param}>
      <{include_secondary_metadata_param}>true</{include_secondary_metadata_param}>
    </parameters>
  </node>

  <node id="Write">
    <operator>Write</operator>
    <sources>
      <sourceProduct refid="Collocate_Node"/>
    </sources>
    <parameters>
      <file>{out}</file>
      <formatName>GeoTIFF</formatName>
    </parameters>
  </node>
</graph>
"""


def _run_collocation_with_fallback(
    gpt_path: str,
    cache_size: str,
    threads: int,
    master_optical: str,
    secondary_sar: str,
    out_tif: str,
) -> None:
    """
    Collocate 参数在不同 SNAP 版本里命名略有差异，按多模板兜底尝试。
    """
    variants = [
        # 常见：slave
        {
            "source_tag": "slaveProduct",
            "rename_secondary_param": "renameSlaveComponents",
            "include_secondary_metadata_param": "includeSecondaryMetadata",
            "operator_name": "Collocate",
        },
        # 常见：secondary
        {
            "source_tag": "secondaryProduct",
            "rename_secondary_param": "renameSecondaryComponents",
            "include_secondary_metadata_param": "includeSecondaryMetadata",
            "operator_name": "Collocate",
        },
        # 少数版本：includeSlaveMetadata
        {
            "source_tag": "slaveProduct",
            "rename_secondary_param": "renameSlaveComponents",
            "include_secondary_metadata_param": "includeSlaveMetadata",
            "operator_name": "Collocate",
        },
        # 操作符名称差异：Collocation
        {
            "source_tag": "slaveProduct",
            "rename_secondary_param": "renameSlaveComponents",
            "include_secondary_metadata_param": "includeSecondaryMetadata",
            "operator_name": "Collocation",
        },
    ]

    last_error: Optional[Exception] = None
    for idx, v in enumerate(variants, start=1):
        graph_xml = _build_collocate_graph_xml(
            master_optical=master_optical,
            secondary_sar=secondary_sar,
            out_tif=out_tif,
            source_tag=v["source_tag"],
            rename_secondary_param=v["rename_secondary_param"],
            include_secondary_metadata_param=v["include_secondary_metadata_param"],
            operator_name=v["operator_name"],
        )
        try:
            logging.debug("Collocation 尝试模板 %d: %s", idx, v)
            _run_gpt_graph(graph_xml, gpt_path=gpt_path, cache_size=cache_size, threads=threads)
            return
        except Exception as exc:
            last_error = exc
            logging.debug("Collocation 模板 %d 失败：%s", idx, exc)

    raise RuntimeError(f"Collocation 全部模板失败: {last_error}")


def _index_s2_by_month(s2_products: Sequence[str]) -> Dict[Tuple[int, int], List[Tuple[dt.date, str]]]:
    by_month: Dict[Tuple[int, int], List[Tuple[dt.date, str]]] = defaultdict(list)
    for p in s2_products:
        d = _extract_date_from_name(p)
        if d is None:
            continue
        by_month[(d.year, d.month)].append((d, p))
    for k in by_month:
        by_month[k].sort(key=lambda t: t[0])
    return by_month


def _pick_s2_for_same_month(
    sar_date: Optional[dt.date],
    s2_by_month: Dict[Tuple[int, int], List[Tuple[dt.date, str]]],
    fallback_s2: Sequence[str],
) -> Optional[str]:
    if sar_date is None:
        return fallback_s2[0] if fallback_s2 else None
    key = (sar_date.year, sar_date.month)
    cands = s2_by_month.get(key, [])
    if not cands:
        return None
    # 同月份内选择与 SAR 日期最接近的光学影像
    cands = sorted(cands, key=lambda t: abs((t[0] - sar_date).days))
    return cands[0][1]


def run_pipeline(args: argparse.Namespace) -> None:
    logging.info("===== SNAP SAR 批处理开始 =====")
    logging.info("gpt 路径: %s", args.gpt_path)
    logging.info("DEM: %s", args.dem_file)
    logging.info("EPSG: %s", args.epsg)

    out_root = Path(args.out_dir).resolve()
    if args.sar_dated_root:
        mirror_mode = True
        sar_items, mirror_group_names, empty_group_names = _discover_sar_from_dated_root(
            args.sar_dated_root
        )
        logging.info("SAR 输入模式: 月份子文件夹模式 (--sar-dated-root)")
        if empty_group_names:
            logging.warning(
                "以下月份分组为空，已自动跳过: %s",
                ", ".join(empty_group_names),
            )
    else:
        mirror_mode = False
        empty_group_names = []
        sar_products = _discover_products(
            inputs=args.sar_input,
            allowed_suffixes=SAR_FILE_SUFFIXES,
            include_safe_dir=True,
        )
        if not sar_products:
            raise RuntimeError("未找到可用 SAR 输入产品。")
        sar_items = []
        for p in sar_products:
            d = _extract_date_from_name(p)
            grp = d.strftime("%Y_%m_%d") if d else "ungrouped"
            sar_items.append(
                SarInputItem(source_path=p, source_group=grp, group_date=d)
            )
        mirror_group_names = sorted({it.source_group for it in sar_items})
        logging.info("SAR 输入模式: 常规路径模式 (--sar-input)")

    if mirror_mode:
        pre_dir = out_root / "_intermediate" / "01_preprocessed_db"
        mosaic_dir = out_root / "_intermediate" / "02_mosaic_db"
        colloc_root = out_root
        for gn in mirror_group_names:
            (colloc_root / gn).mkdir(parents=True, exist_ok=True)
    else:
        pre_dir = out_root / "01_preprocessed_db"
        mosaic_dir = out_root / "02_mosaic_db"
        colloc_root = out_root / "03_collocated_tif"
        colloc_root.mkdir(parents=True, exist_ok=True)

    pre_dir.mkdir(parents=True, exist_ok=True)
    mosaic_dir.mkdir(parents=True, exist_ok=True)
    logging.info("SAR 输入产品数: %d", len(sar_items))

    s2_products = _discover_products(
        inputs=args.s2_input,
        allowed_suffixes=S2_FILE_SUFFIXES,
        include_safe_dir=True,
    )
    if not s2_products:
        raise RuntimeError("未找到可用 Sentinel-2 输入产品。")
    logging.info("S2 输入产品数: %d", len(s2_products))

    # Step1~7: SNAP 预处理 + dB 输出
    preprocess_records: List[SarPreprocessRecord] = []
    for idx, sar_item in enumerate(sar_items, start=1):
        sar_path = sar_item.source_path
        sar_name = _safe_name(Path(sar_path).stem)
        if mirror_mode:
            # 月份子文件夹模式：统一按子文件夹月份分组，不再按单景日期拆分。
            sar_date = sar_item.group_date
            if sar_date is None:
                d = _extract_date_from_name(sar_path)
                sar_date = dt.date(d.year, d.month, 1) if d else None
        else:
            sar_date = _extract_date_from_name(sar_path) or sar_item.group_date
        period_tag = _format_month_tag(sar_date)
        pre_group_dir = pre_dir / sar_item.source_group
        pre_group_dir.mkdir(parents=True, exist_ok=True)
        out_tif = str(pre_group_dir / f"{idx:03d}_{period_tag}_{sar_name}_vhvv_db.tif")
        if os.path.exists(out_tif) and (not args.overwrite):
            logging.info("[Step1-7] 已存在，跳过: %s", out_tif)
        else:
            logging.info(
                "[Step1-7] (%d/%d) 处理 SAR: %s | group=%s | month=%s",
                idx,
                len(sar_items),
                sar_path,
                sar_item.source_group,
                period_tag,
            )
            graph_xml = _build_preprocess_graph_xml(
                sar_input=sar_path,
                dem_file=args.dem_file,
                epsg=args.epsg,
                output_tif=out_tif,
            )
            _run_gpt_graph(
                graph_xml,
                gpt_path=args.gpt_path,
                cache_size=args.cache_size,
                threads=args.threads,
            )
        preprocess_records.append(
            SarPreprocessRecord(
                source_path=sar_path,
                acquisition_date=sar_date,
                source_group=sar_item.source_group,
                preprocessed_tif=out_tif,
            )
        )

    logging.info("[Step1-7] 完成，输出数: %d", len(preprocess_records))

    # Step8: 同月份相邻影像 mosaic
    merged_records = _group_and_mosaic_same_date_adjacent(
        preprocess_records,
        out_dir=str(mosaic_dir),
        mosaic_gap_meters=float(args.mosaic_gap_m),
    )
    logging.info("[Step8] 完成，mosaic/单景结果数: %d", len(merged_records))

    # Step9~10: Collocation + GeoTIFF 输出
    s2_by_month = _index_s2_by_month(s2_products)
    final_outputs: List[str] = []
    skipped_no_s2 = 0
    for idx, rec in enumerate(merged_records, start=1):
        picked_s2 = _pick_s2_for_same_month(rec.acquisition_date, s2_by_month, s2_products)
        if picked_s2 is None:
            skipped_no_s2 += 1
            logging.warning(
                "[Step9] 找不到同月份 S2，跳过: SAR=%s, month=%s, group=%s",
                rec.merged_tif,
                _format_month_tag(rec.acquisition_date),
                rec.source_group,
            )
            continue

        if mirror_mode:
            target_dir = colloc_root / rec.source_group
            target_dir.mkdir(parents=True, exist_ok=True)
        else:
            target_dir = colloc_root

        sar_stem = _safe_name(Path(rec.merged_tif).stem, max_len=80)
        s2_stem = _safe_name(Path(picked_s2).stem, max_len=60)
        period_tag = _format_month_tag(rec.acquisition_date)
        out_tif = str(target_dir / f"{idx:03d}_{period_tag}_{sar_stem}__to__{s2_stem}_collocated.tif")

        if os.path.exists(out_tif) and (not args.overwrite):
            logging.info("[Step9-10] 已存在，跳过: %s", out_tif)
            final_outputs.append(out_tif)
            continue

        logging.info(
            "[Step9-10] Collocation (%d/%d): SAR=%s | S2=%s",
            idx,
            len(merged_records),
            rec.merged_tif,
            picked_s2,
        )
        _run_collocation_with_fallback(
            gpt_path=args.gpt_path,
            cache_size=args.cache_size,
            threads=args.threads,
            master_optical=picked_s2,
            secondary_sar=rec.merged_tif,
            out_tif=out_tif,
        )
        final_outputs.append(out_tif)

    logging.info("===== 处理完成 =====")
    logging.info("Step1-7 输出目录: %s", pre_dir)
    logging.info("Step8 输出目录: %s", mosaic_dir)
    if mirror_mode:
        logging.info("Step9-10 输出目录(镜像子文件夹): %s", colloc_root)
    else:
        logging.info("Step9-10 输出目录: %s", colloc_root)
    logging.info("最终 GeoTIFF 数量: %d", len(final_outputs))
    if skipped_no_s2 > 0:
        logging.warning("有 %d 景因找不到同月份 S2 而跳过 Collocation。", skipped_no_s2)

    if final_outputs:
        logging.info("示例输出: %s", final_outputs[0])
    if empty_group_names:
        logging.info("本次跳过的空月份分组数: %d", len(empty_group_names))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="用 SNAP GPT 批量预处理 SAR，并与同月份 S2 做 Collocation。"
    )
    p.add_argument(
        "--sar-input",
        nargs="+",
        default=None,
        help="SAR 输入（文件/目录，支持 .zip/.SAFE/.dim 等）。可传多个。",
    )
    p.add_argument(
        "--sar-dated-root",
        default=None,
        help=(
            "月份子文件夹根目录模式：根目录下每个子文件夹（如 YYYYMM/xxxxxx）存放 SAR 产品。"
            "启用该模式后，输出目录会创建同名子文件夹并写入最终 tif。"
        ),
    )
    p.add_argument(
        "--s2-input",
        nargs="+",
        required=True,
        help="S2 输入（文件/目录，支持 .SAFE/.zip/.dim/.tif 等）。可传多个。",
    )
    p.add_argument(
        "--out-dir",
        required=True,
        help="输出根目录。",
    )
    p.add_argument(
        "--dem-file",
        default=DEFAULT_DEM,
        help=f"外部 DEM 路径（默认: {DEFAULT_DEM}）。",
    )
    p.add_argument(
        "--epsg",
        default=DEFAULT_EPSG,
        help=f"投影 EPSG（默认: {DEFAULT_EPSG}）。",
    )
    p.add_argument(
        "--gpt-path",
        default=os.environ.get("SNAP_GPT", "gpt"),
        help="SNAP gpt 可执行文件路径（默认: 环境变量 SNAP_GPT 或 gpt）。",
    )
    p.add_argument(
        "--cache-size",
        default=DEFAULT_CACHE_SIZE,
        help=f"gpt -c 参数（默认: {DEFAULT_CACHE_SIZE}）。",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help=f"gpt -q 参数（默认: {DEFAULT_THREADS}）。",
    )
    p.add_argument(
        "--mosaic-gap-m",
        type=float,
        default=DEFAULT_MOSAIC_GAP_METERS,
        help=(
            "同日影像判定“相邻”的最大间隔（米）。"
            f"bbox 间距 <= 该值则归为同一 mosaic（默认: {DEFAULT_MOSAIC_GAP_METERS}）"
        ),
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="若输出已存在，是否覆盖重跑。",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别（默认 INFO）。",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if not os.path.exists(args.dem_file):
        raise FileNotFoundError(f"DEM 不存在: {args.dem_file}")

    if (not args.sar_dated_root) and (not args.sar_input):
        raise ValueError("必须提供 --sar-input 或 --sar-dated-root 其中之一。")
    if args.sar_dated_root and args.sar_input:
        logging.warning(
            "同时提供了 --sar-input 与 --sar-dated-root，优先使用 --sar-dated-root。"
        )

    run_pipeline(args)


if __name__ == "__main__":
    main()
