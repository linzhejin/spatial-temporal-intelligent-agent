# -*- coding: utf-8 -*-
"""对主线路网的每条有向边采样绿量与坡度，输出覆盖统计与增强属性文件。

绿量：Sentinel-2 NDVI，边两侧 15 m 缓冲取中位数，按全图五分位映射 1–5 级。
坡度：DEM 端点高程差与边长之比，按项目现有阈值分级（<2%、<5%、<8%、<15%、≥15%）。

用法：
  python scripts/network/derive_greenery_from_ndvi.py
  python scripts/network/derive_greenery_from_ndvi.py --dry-run
  python scripts/network/derive_greenery_from_ndvi.py --ndvi input.ndvi.tif --dem input.dem.tif
"""
import argparse
import hashlib
import io
import json
import warnings
import math
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.mask import mask as rio_mask
from shapely import wkt
from shapely.geometry import LineString
from shapely.ops import transform as shp_transform

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
GRAPH = ROOT / "data" / "whu_road_network.graphml"
NDVI = ROOT / "非项目材料" / "OGE东方航天港杯" / "local" / "track1-runs" / \
       "20261017-sentinel-autumn-v3-20251114" / "whu_s2_autumn_20251114_ndvi.tif"
DEM = ROOT / "非项目材料" / "OGE东方航天港杯" / "local" / "track1-runs" / \
      "20261015-platform-v4" / "exports" / "whu_terrain_20261015_v4_dem.tif"
OUT_STATS = ROOT / "实验补充" / "属性覆盖_20261119.json"
OUT_ATTR = ROOT / "data" / "edge_environment_attributes_20261119.json"

BUFFER_M = 15.0
SLOPE_BINS = [(0.02, 1), (0.05, 2), (0.08, 3), (0.15, 4), (math.inf, 5)]


def slope_level(g):
    for th, lv in SLOPE_BINS:
        if g < th:
            return lv
    return 5


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_line_key(line):
    points = tuple((round(float(x), 3), round(float(y), 3)) for x, y in line.coords)
    reverse = tuple(reversed(points))
    return min(points, reverse)


def _sample_ndvi(ndvi, geometry):
    try:
        arr, _ = rio_mask(ndvi, [geometry], crop=True, filled=True, nodata=np.nan)
    except Exception:
        return None
    values = np.asarray(arr[0], dtype="float64").ravel()
    values = values[np.isfinite(values)]
    if ndvi.nodata is not None and not np.isnan(ndvi.nodata):
        values = values[values != ndvi.nodata]
    value = float(np.median(values)) if values.size else None
    return value if value is not None and -1.0 <= value <= 1.0 else None


def _sample_endpoint_elevation(dem, x, y):
    row, col = dem.index(x, y)
    if not (0 <= row < dem.height and 0 <= col < dem.width):
        return None
    value = float(dem.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])
    if not math.isfinite(value) or (dem.nodata is not None and value == dem.nodata):
        return None
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=GRAPH, help="输入路网 GraphML")
    parser.add_argument("--ndvi", type=Path, default=NDVI, help="输入 NDVI 栅格")
    parser.add_argument("--dem", type=Path, default=DEM, help="输入 DEM 栅格")
    parser.add_argument("--stats-output", type=Path, default=OUT_STATS,
                        help="覆盖统计 JSON 输出路径")
    parser.add_argument("--attributes-output", type=Path, default=OUT_ATTR,
                        help="边属性 JSON 输出路径")
    parser.add_argument("--dry-run", action="store_true", help="只打印统计，不写输出文件")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    for label, path in (("路网", args.graph), ("NDVI", args.ndvi), ("DEM", args.dem)):
        if not path.is_file():
            parser.error(f"{label}输入文件不存在：{path}")

    warnings.filterwarnings('ignore')
    g = nx.read_graphml(str(args.graph))
    from scripts.network.build_edge_attribute_master import graph_fingerprint

    network_version = graph_fingerprint(g)

    ndvi = rasterio.open(args.ndvi)
    dem = rasterio.open(args.dem)
    if ndvi.crs is None or dem.crs is None:
        parser.error("NDVI 与 DEM 栅格必须声明坐标系")
    raster_crs = {
        "NDVI": CRS.from_user_input(ndvi.crs),
        "DEM": CRS.from_user_input(dem.crs),
    }
    for label, crs in raster_crs.items():
        if not crs.is_projected or not crs.axis_info \
                or abs(crs.axis_info[0].unit_conversion_factor - 1.0) > 1e-6:
            parser.error(f"{label} 栅格必须使用米为单位的投影坐标系")
    tr_ndvi = Transformer.from_crs("EPSG:4326", raster_crs["NDVI"], always_xy=True)
    tr_dem = Transformer.from_crs("EPSG:4326", raster_crs["DEM"], always_xy=True)

    rows = []
    skipped = 0
    sampled = {}
    for u, v, key, d in g.edges(keys=True, data=True):
        geom = d.get("geometry")
        if geom:
            line = wkt.loads(geom)
        else:
            nu, nv = g.nodes[u], g.nodes[v]
            line = LineString([(nu["x"], nu["y"]), (nv["x"], nv["y"])])
            skipped += 1
        line_ndvi = shp_transform(tr_ndvi.transform, line)
        line_dem = shp_transform(tr_dem.transform, line)
        length = float(d.get("length") or line_ndvi.length)
        geometry_key = _canonical_line_key(line_ndvi)
        if geometry_key not in sampled:
            greenery_ndvi = _sample_ndvi(ndvi, line_ndvi.buffer(BUFFER_M))
            start_h = _sample_endpoint_elevation(dem, *line_dem.coords[0])
            end_h = _sample_endpoint_elevation(dem, *line_dem.coords[-1])
            elevation_delta = (
                abs(start_h - end_h)
                if start_h is not None and end_h is not None else None
            )
            sampled[geometry_key] = (greenery_ndvi, elevation_delta)
        nd, elevation_delta = sampled[geometry_key]
        grade = elevation_delta / length if elevation_delta is not None and length > 0 else None

        rows.append({
            "edge_id": [str(u), str(v), int(key)],
            "length_m": round(length, 2),
            "greenery_ndvi": None if nd is None else round(nd, 4),
            "slope_grade_abs_pct": None if grade is None else round(grade * 100, 3),
        })

    # 五分位分级
    nds = sorted(r["greenery_ndvi"] for r in rows if r["greenery_ndvi"] is not None)
    cuts = [np.percentile(nds, p) for p in (20, 40, 60, 80)] if nds else []
    for r in rows:
        nd = r["greenery_ndvi"]
        r["greenery_level"] = None if nd is None else int(1 + sum(nd >= c for c in cuts))
        gr = r["slope_grade_abs_pct"]
        r["slope_level"] = None if gr is None else int(slope_level(gr / 100.0))

    stats = {
        "graph_edges_directed": g.number_of_edges(),
        "directed_edges_with_records": len(rows),
        "unique_geometries_sampled": len(sampled),
        "fallback_no_geometry": skipped,
        "buffer_m": BUFFER_M,
        "ndvi_source": args.ndvi.name,
        "ndvi_sha256": _file_sha256(args.ndvi),
        "ndvi_crs": str(ndvi.crs),
        "dem_source": args.dem.name,
        "dem_sha256": _file_sha256(args.dem),
        "dem_crs": str(dem.crs),
        "network_version": network_version,
        "greenery_covered": sum(1 for r in rows if r["greenery_level"] is not None),
        "slope_covered": sum(1 for r in rows if r["slope_level"] is not None),
        "greenery_hist": {str(k): int(v) for k, v in sorted(Counter(r["greenery_level"] for r in rows).items(), key=lambda x: str(x[0]))},
        "slope_hist": {str(k): int(v) for k, v in sorted(Counter(r["slope_level"] for r in rows).items(), key=lambda x: str(x[0]))},
        "ndvi_quantile_cuts": [round(float(c), 4) for c in cuts],
        "ndvi_median": round(float(np.median(nds)), 4) if nds else None,
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    args.stats_output.parent.mkdir(parents=True, exist_ok=True)
    args.attributes_output.parent.mkdir(parents=True, exist_ok=True)
    args.stats_output.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    attributes = {
        "schema_version": 1,
        "network_version": network_version,
        "method": {
            "greenery": "Sentinel-2 NDVI median in a 15 m buffer on both sides of the road",
            "greenery_level": "five global NDVI quantile classes; 1=low, 5=high",
            "slope": "absolute DEM endpoint elevation difference divided by edge length",
            "buffer_m": BUFFER_M,
            "quantile_cuts": [round(float(c), 4) for c in cuts],
        },
        "sources": {
            "ndvi": {"file": args.ndvi.name, "sha256": stats["ndvi_sha256"],
                     "crs": str(ndvi.crs)},
            "dem": {"file": args.dem.name, "sha256": stats["dem_sha256"],
                    "crs": str(dem.crs)},
        },
        "records": rows,
    }
    args.attributes_output.write_text(
        json.dumps(attributes, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print("written:", args.stats_output, args.attributes_output)


if __name__ == "__main__":
    main()
