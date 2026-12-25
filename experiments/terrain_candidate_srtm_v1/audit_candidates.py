"""Audit coarse-DEM terrain candidates without changing product road data."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import networkx as nx  # noqa: E402

from scripts.network.derive_terrain_attributes import (  # noqa: E402
    _resolution_m,
    derive,
)


def _quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 3)
    weight = position - lower
    return round(ordered[lower] * (1.0 - weight) + ordered[upper] * weight, 3)


def summarize_candidates(records: list[dict], *, resolution_m: float) -> dict:
    """Summarize coverage and resolution risks from derived master records."""
    if not isinstance(records, list):
        raise ValueError("records must be a list")
    if not math.isfinite(float(resolution_m)) or resolution_m <= 0:
        raise ValueError("resolution_m must be finite and positive")

    confidence_counts: Counter[str] = Counter()
    verification_counts: Counter[str] = Counter()
    length_scale_counts = {
        "under_one_resolution": 0,
        "one_to_three_resolutions": 0,
        "at_least_three_resolutions": 0,
        "unknown_length": 0,
    }
    grade_abs_values = []
    grade_p90_values = []
    high_local_low_confidence = 0
    local_slope_threshold_counts = {
        "p90_at_least_25_pct": 0,
        "p90_at_least_60_pct": 0,
        "p90_at_least_100_pct": 0,
    }

    for record in records:
        terrain = record.get("terrain") if isinstance(record, dict) else None
        if not isinstance(terrain, dict):
            terrain = {}
        confidence = terrain.get("confidence", "unknown")
        verification = terrain.get("verification_status", "unknown")
        confidence_counts[str(confidence)] += 1
        verification_counts[str(verification)] += 1

        length = record.get("length_m") if isinstance(record, dict) else None
        try:
            length = float(length)
        except (TypeError, ValueError):
            length = None
        if length is None or not math.isfinite(length) or length < 0:
            length_scale_counts["unknown_length"] += 1
        elif length < resolution_m:
            length_scale_counts["under_one_resolution"] += 1
        elif length < 3.0 * resolution_m:
            length_scale_counts["one_to_three_resolutions"] += 1
        else:
            length_scale_counts["at_least_three_resolutions"] += 1

        for field, values in (("grade_abs_pct", grade_abs_values),
                              ("grade_p90_pct", grade_p90_values)):
            value = terrain.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                value = float(value)
                if math.isfinite(value) and value >= 0:
                    values.append(value)

        p90 = terrain.get("grade_p90_pct")
        if not isinstance(p90, (int, float)) or isinstance(p90, bool):
            continue
        p90 = float(p90)
        if not math.isfinite(p90) or p90 < 0:
            continue
        for threshold, key in ((25.0, "p90_at_least_25_pct"),
                               (60.0, "p90_at_least_60_pct"),
                               (100.0, "p90_at_least_100_pct")):
            if p90 >= threshold:
                local_slope_threshold_counts[key] += 1
        if p90 >= 25.0 and confidence == "low":
            high_local_low_confidence += 1

    return {
        "edge_count": len(records),
        "numeric_grade_count": len(grade_abs_values),
        "confidence_counts": dict(sorted(confidence_counts.items())),
        "verification_status_counts": dict(sorted(verification_counts.items())),
        "length_scale_counts": length_scale_counts,
        "grade_abs_pct_quantiles": {
            label: _quantile(grade_abs_values, fraction)
            for label, fraction in (("min", 0.0), ("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("max", 1.0))
        },
        "grade_p90_pct_quantiles": {
            label: _quantile(grade_p90_values, fraction)
            for label, fraction in (("min", 0.0), ("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("max", 1.0))
        },
        "local_slope_threshold_counts": local_slope_threshold_counts,
        "high_local_slope_low_confidence_count": high_local_low_confidence,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_report(dem_path: Path, graph_path: Path, master_path: Path) -> dict:
    try:
        import rasterio
    except ImportError as exc:
        raise RuntimeError("This audit requires rasterio from the project development environment") from exc

    graph = nx.read_graphml(graph_path, node_type=int)
    master = json.loads(master_path.read_text(encoding="utf-8"))
    candidate = deepcopy(master)
    source_id = "nasa-usgs-srtmgl1-n30e114"
    with rasterio.open(dem_path) as dataset:
        resolution_m = _resolution_m(dataset)
        stats = derive(graph, candidate, dataset, source_id, resolution_m)
        source_grid = {
            "crs": dataset.crs.to_string() if dataset.crs else None,
            "height": int(dataset.height),
            "width": int(dataset.width),
            "resolution_m": round(resolution_m, 3),
            "nodata": dataset.nodata,
        }

    report = {
        "schema_version": 1,
        "experiment_id": "terrain-candidate-srtm-v1",
        "evidence_class": "local SRTM terrain candidates; derived and unverified",
        "method": "scripts.network.derive_terrain_attributes.derive",
        "method_version": "terrain_profile_v1",
        "source": {
            "product": "NASA/USGS SRTMGL1 Version 3.0, 1 arc-second Global",
            "distribution": "public distribution; downloaded from the ESA SNAP auxiliary mirror",
            "mission_period": "February 2000; exact tile acquisition date not established",
            "file_name": dem_path.name,
            "local_path_included": False,
            "sha256": _sha256(dem_path),
            **source_grid,
        },
        "inputs": {
            "graph_path": graph_path.relative_to(ROOT).as_posix(),
            "graph_sha256": _sha256(graph_path),
            "network_version": master.get("network_version"),
            "master_path": master_path.relative_to(ROOT).as_posix(),
            "master_sha256": _sha256(master_path),
        },
        "processing_stats": stats,
        "analysis": summarize_candidates(candidate.get("records", []), resolution_m=resolution_m),
        "application": {
            "product_master_written": False,
            "road_annotations_written": False,
            "production_route_graph_changed": False,
            "terrain_status": "derived_unverified",
            "scenery_status": "source_only",
        },
        "limitations": [
            "The approximately 30.8 m posting is too coarse to resolve many short campus edges or steps.",
            "Large local grade estimates can be raster-cell aliasing and require review; they are not accepted as measured road grades.",
            "No independent field grade labels were available to estimate error or calibrate the confidence classes.",
            "The route network contains mixed-source geometry whose redistribution status is not established; this is a local audit only.",
            "No derived value in this report clears production road-annotation or field-verification gates.",
        ],
    }
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="审计 SRTM 坡度候选的覆盖率和分辨率风险")
    parser.add_argument("--dem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graph", type=Path, default=ROOT / "data/whu_road_network.graphml")
    parser.add_argument("--master", type=Path, default=ROOT / "data/edge_attribute_master.json")
    args = parser.parse_args(argv)

    for path in (args.dem, args.graph, args.master):
        if not path.is_file():
            parser.error(f"input file does not exist: {path}")
    report = build_report(args.dem, args.graph, args.master)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({
        "output": str(output),
        "edge_count": report["analysis"]["edge_count"],
        "confidence_counts": report["analysis"]["confidence_counts"],
        "high_local_slope_candidates": report["processing_stats"]["high_risk"],
        "product_master_written": report["application"]["product_master_written"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
