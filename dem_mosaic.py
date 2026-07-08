# -*- coding: utf-8 -*-
"""
DEM 拼接工具（GeoTIFF / IMG）。

功能：
1) 从目录批量查找 DEM 栅格；
2) 使用 rasterio.merge 进行拼接；
3) 输出单个 GeoTIFF。

示例：
python dem_mosaic.py ^
  --input-dir "D:\\seceret\\30mdem" ^
  --output "D:\\seceret\\30mdem\\merged_astgtm.tif" ^
  --recursive
"""

import argparse
import os
from pathlib import Path
from typing import List, Sequence

import rasterio
from rasterio.merge import merge


DEFAULT_EXTENSIONS = [".tif", ".tiff", ".img", ".vrt"]


def _norm_ext_list(exts: Sequence[str]) -> List[str]:
    out = []
    for e in exts:
        s = str(e).strip().lower()
        if not s:
            continue
        if not s.startswith("."):
            s = "." + s
        out.append(s)
    return sorted(set(out))


def _discover_rasters(input_dir: str, recursive: bool, extensions: Sequence[str]) -> List[str]:
    root = Path(input_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    exts = _norm_ext_list(extensions)
    if recursive:
        it = root.rglob("*")
    else:
        it = root.glob("*")

    paths = []
    for p in it:
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf not in exts:
            continue
        # 排除常见金字塔副文件
        if p.name.lower().endswith(".rrd"):
            continue
        paths.append(str(p))

    paths.sort(key=lambda x: x.lower())
    return paths


def _mosaic(paths: Sequence[str], output_path: str, nodata_override=None) -> None:
    if not paths:
        raise RuntimeError("未找到可拼接的栅格文件。")

    datasets = []
    try:
        print(f"[info] 待拼接文件数: {len(paths)}")
        for p in paths:
            ds = rasterio.open(p)
            datasets.append(ds)

        ref = datasets[0]
        for ds in datasets[1:]:
            if ds.crs != ref.crs:
                raise ValueError(
                    "检测到 CRS 不一致，当前脚本不做自动重投影。\n"
                    f"参考: {paths[0]} -> {ref.crs}\n"
                    f"异常: {ds.name} -> {ds.crs}"
                )
            if ds.count != ref.count:
                raise ValueError(
                    "检测到波段数不一致，无法直接拼接。\n"
                    f"参考: {paths[0]} -> count={ref.count}\n"
                    f"异常: {ds.name} -> count={ds.count}"
                )

        nodata = nodata_override if nodata_override is not None else ref.nodata
        mosaic_arr, mosaic_transform = merge(datasets, nodata=nodata)

        profile = ref.profile.copy()
        profile.update(
            {
                "driver": "GTiff",
                "height": mosaic_arr.shape[1],
                "width": mosaic_arr.shape[2],
                "transform": mosaic_transform,
                "count": mosaic_arr.shape[0],
                "nodata": nodata,
                "compress": "lzw",
            }
        )

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(mosaic_arr)

        print("[done] DEM 拼接完成")
        print(f"       输出文件: {out_path}")
        print(f"       尺寸: {mosaic_arr.shape[2]} x {mosaic_arr.shape[1]}")
        print(f"       波段数: {mosaic_arr.shape[0]}")
        print(f"       CRS: {profile.get('crs')}")
        print(f"       NODATA: {profile.get('nodata')}")
    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="拼接目录中的 DEM 栅格文件。")
    p.add_argument("--input-dir", required=True, help="DEM 所在目录。")
    p.add_argument("--output", required=True, help="输出拼接后的 GeoTIFF 路径。")
    p.add_argument(
        "--recursive",
        action="store_true",
        help="递归搜索子目录（建议开启）。",
    )
    p.add_argument(
        "--extensions",
        nargs="+",
        default=DEFAULT_EXTENSIONS,
        help="要搜索的扩展名（默认: .tif .tiff .img .vrt）。",
    )
    p.add_argument(
        "--nodata",
        type=float,
        default=None,
        help="可选：覆盖输出 nodata 值（默认沿用首个输入文件）。",
    )
    return p


def main():
    args = build_parser().parse_args()
    rasters = _discover_rasters(
        input_dir=args.input_dir,
        recursive=bool(args.recursive),
        extensions=args.extensions,
    )
    if not rasters:
        raise RuntimeError(
            f"在目录中未找到符合扩展名的栅格: {args.input_dir}\n"
            f"extensions={args.extensions}"
        )
    _mosaic(rasters, args.output, nodata_override=args.nodata)


if __name__ == "__main__":
    main()

