"""
从 DEM（open-elevation 免费 API）自动计算路段坡度，更新 road_annotations.json 的 slope_level。

背景：
  - 现有 road_annotations.json 中 97% 的边 slope_level=3 是占位值（note 标注「坡度占位，非实测」），
    导致「避开陡坡」硬约束（过滤 slope=5 / 惩罚 slope=4）几乎无数据支撑。
  - 本脚本用 open-elevation 的 SRTM/ASTER 高程计算真实坡度。

关键约束与对策：
  - DEM 分辨率约 30m，而 OSM 步行网中位边长仅 24m，node-to-node 直接算会在陡崖处产生假「悬崖」
    （如樱顶南坡相邻单元格 101m→40m，41m 边算出 149% 坡度）。
  - 对策①：只对长度 ≥ MIN_LEN_M 的主干道计算（短段坡度在 30m DEM 下不可靠，保持默认 3）。
  - 对策②：先对节点高程做半径内中位数平滑，抑制单个 DEM 单元格的跳变。

用法：
  python scripts/compute_slope_from_dem.py            # 计算并写回（自动备份）
  python scripts/compute_slope_from_dem.py --dry-run  # 只打印分布，不写文件
"""

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
import networkx as nx

try:
    from scripts.network.edge_attribute_paths import GRAPH_PATH, LEGACY_ANNOTATIONS_PATH
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.network.edge_attribute_paths import GRAPH_PATH, LEGACY_ANNOTATIONS_PATH

MIN_LEN_M = 50.0        # 只更新长度 ≥ 50m 的主干道
SMOOTH_RADIUS_M = 60.0  # 节点高程中位数平滑半径（米）
BATCH_SIZE = 200        # open-elevation 单次批量点数
REQUEST_DELAY = 0.3     # 请求间隔（秒），避免限流

# 坡度分级阈值（gradient = rise / run，即 |Δelev| / length）
SLOPE_BINS = [
    (0.02, 1),      # < 2%   平坦
    (0.05, 2),      # 2-5%   缓坡
    (0.08, 3),      # 5-8%   中等
    (0.15, 4),      # 8-15%  较陡
    (math.inf, 5),  # ≥15%   很陡
]

GRAPHML = str(GRAPH_PATH)
ANN_PATH = str(LEGACY_ANNOTATIONS_PATH)
ELEV_API = "https://api.open-elevation.com/api/v1/lookup"


def slope_level(gradient: float) -> int:
    for threshold, level in SLOPE_BINS:
        if gradient < threshold:
            return level
    return 5


def fetch_elevations(points):
    """points: [(lat, lng), ...] -> {index: elevation}，失败点自动重试。"""
    out = {}
    pending = list(range(len(points)))
    for attempt in range(3):
        if not pending:
            break
        still = []
        for start in range(0, len(pending), BATCH_SIZE):
            chunk = pending[start:start + BATCH_SIZE]
            locs = [
                {"latitude": points[i][0], "longitude": points[i][1]}
                for i in chunk
            ]
            try:
                r = httpx.post(ELEV_API, json={"locations": locs}, timeout=60)
                r.raise_for_status()
                results = r.json().get("results", [])
                for i, item in zip(chunk, results):
                    if item and item.get("elevation") is not None:
                        out[i] = float(item["elevation"])
                    else:
                        still.append(i)
            except Exception as e:
                print(f"    批量请求异常（第 {attempt + 1} 轮）: {e}")
                still.extend(chunk)
            time.sleep(REQUEST_DELAY)
        pending = still
        if pending:
            print(f"    {len(pending)} 个点待重试...")
    return out


def smooth_elevations(node_ids, points, elev, radius_m=SMOOTH_RADIUS_M):
    """
    用半径内节点的中位数高程做空间平滑，抑制 DEM 单元格跳变。

    返回 {node_id: 平滑后的高程}。
    """
    import numpy as np

    lats = np.array([p[0] for p in points])
    lngs = np.array([p[1] for p in points])
    lat0 = float(lats.mean())
    lng0 = float(lngs.mean())
    # 局部等距圆柱投影到米
    y = (lats - lat0) * 111000.0
    x = (lngs - lng0) * 111000.0 * math.cos(math.radians(lat0))
    coords = np.column_stack([x, y])

    h = np.array([elev.get(n, np.nan) for n in node_ids], dtype=float)

    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(coords)
        neighbors = tree.query_ball_point(coords, r=radius_m)
    except ImportError:
        # 无 scipy 时退化为暴力距离（n 较小）
        dist2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
        neighbors = [np.where(d <= radius_m ** 2)[0] for d in dist2]

    out = {}
    for i, n in enumerate(node_ids):
        vals = h[neighbors[i]]
        vals = vals[~np.isnan(vals)]
        if len(vals):
            out[n] = float(np.median(vals))
        elif n in elev:
            out[n] = elev[n]
    return out


def legacy_audit():
    print("加载路网节点坐标（WGS-84）...")
    G = nx.read_graphml(GRAPHML, node_type=int)
    node_coords = {
        n: (float(d["y"]), float(d["x"]))
        for n, d in G.nodes(data=True)
    }

    print("加载标注...")
    with open(ANN_PATH, encoding="utf-8") as f:
        ann = json.load(f)
    edges = ann.get("edges", [])
    print(f"总边数 {len(edges)}")

    # 目标边：长度 ≥ MIN_LEN_M
    targets = [e for e in edges if (e.get("length_m") or 0) >= MIN_LEN_M]
    print(f"长度 ≥ {MIN_LEN_M}m 的目标边 {len(targets)}")

    # 需要高程的节点
    node_ids = sorted({
        nid
        for e in targets
        for nid in (e.get("u"), e.get("v"))
        if nid in node_coords
    })
    points = [node_coords[n] for n in node_ids]
    print(f"需高程节点 {len(node_ids)}，开始请求 open-elevation...")

    raw = fetch_elevations(points)
    node_raw = {node_ids[i]: h for i, h in raw.items()}
    print(f"获得高程 {len(node_raw)}/{len(node_ids)}")

    print(f"空间平滑（半径 {SMOOTH_RADIUS_M}m，中位数）...")
    node_elev = smooth_elevations(node_ids, points, node_raw)

    dist = Counter()
    updated = 0
    max_grad = 0.0
    for e in edges:
        u, v = e.get("u"), e.get("v")
        length = e.get("length_m") or 0
        if length < MIN_LEN_M:
            dist["<50m(保留默认)"] += 1
            continue
        if u not in node_elev or v not in node_elev:
            dist["无高程(保留默认)"] += 1
            continue

        de = abs(node_elev[v] - node_elev[u])
        grad = de / length if length > 0 else 0.0
        max_grad = max(max_grad, grad)
        lvl = slope_level(grad)

        e["slope_level"] = lvl
        # 保留 note 中「; 临近 XX」这类人工信息，只替换坡度占位部分
        orig_note = e.get("note") or ""
        tail = orig_note.split(";", 1)[1].strip() if ";" in orig_note else ""
        # ≥60% 的梯度在 ≥50m 的边上物理上只可能是台阶或 DEM 30m 单元格跳变噪声，标注出来便于人工核查
        flag = "，≥60%疑为台阶/DEM跳变，按最陡处理" if grad > 0.60 else ""
        new_note = f"DEM实测 坡度{grad * 100:.1f}%（Δelev={de:.0f}m{flag}）"
        if tail:
            new_note += f"; {tail}"
        e["note"] = new_note

        updated += 1
        dist[f"level {lvl}"] += 1

    print("slope_level 分布:", dict(sorted(dist.items(), key=lambda x: str(x[0]))))
    print(f"更新条数: {updated}，最大坡度: {max_grad * 100:.1f}%")

    print("[audit] 仅报告旧在线 DEM 推导结果，未写入任何文件")
    return 0


def main(audit=False):
    if not audit:
        print(
            "该旧命令已停止写入 road_annotations.json。请使用 "
            "build_edge_attribute_master.py、derive_terrain_attributes.py 和 "
            "publish_edge_attributes.py。若只审计旧方法，请加 --audit。"
        )
        return 2
    return legacy_audit()


if __name__ == "__main__":
    raise SystemExit(main(audit="--audit" in sys.argv))
