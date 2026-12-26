"""Verify the reproducible data and single-file viewer for the unified case."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent.parent
DATA_PATH = ROOT / "case_result.json"
HTML_PATH = ROOT / "校园多源约束演示.html"
PUBLIC_HTML_PATH = PROJECT_ROOT / "static" / "research" / "multisource_unified_case_v1" / "校园多源约束演示.html"
PHOTO_PATH = PROJECT_ROOT / "output" / "experiments" / "scene_sources_audit" / "field_day4_images" / "image1.jpeg"
GRAPH_PATH = PROJECT_ROOT / "data" / "whu_road_network.graphml"
PHOTO_INVENTORY_PATH = ROOT / "image_candidate_inventory.json"


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    html = HTML_PATH.read_text(encoding="utf-8")
    public_html = PUBLIC_HTML_PATH.read_text(encoding="utf-8")
    assert public_html == html
    assert data["version"] == "multisource-unified-case-v1"
    assert hashlib.sha256(PHOTO_PATH.read_bytes()).hexdigest() == data["photo"]["sha256"]
    assert hashlib.sha256(GRAPH_PATH.read_bytes()).hexdigest() == data["graph"]["sha256"]
    assert data["checks"] and all(data["checks"].values()), data["checks"]
    assert set(data["event"]["source_kinds"].values()) == {"vision", "management_registry"}
    assert data["photo"]["candidate"]["review_required"] is True
    assert data["photo"]["candidate"]["auto_publish"] is False
    notice = data["official_notice"]
    assert notice["source_url"] == "https://www.whu.edu.cn/info/5231/280604.htm"
    assert notice["publisher"] == "武汉大学保卫部"
    assert notice["road_name"] == "松园中路"
    assert len(notice["valid_windows_local"]) == 2
    assert notice["segment_status"] == "路段范围待确认"
    assert data["real_provider_probe"]["fetched_at"] != data["scenario_time_local"]
    assert "__CASE_DATA__" not in html and "__PHOTO_BASE64__" not in html
    assert "data:image/jpeg;base64," in html
    if PHOTO_INVENTORY_PATH.is_file():
        inventory = json.loads(PHOTO_INVENTORY_PATH.read_text(encoding="utf-8"))
        assert inventory["schema_version"] == "local-photo-candidate-inventory-v1"
        assert inventory["model_sha256"] == data["photo"]["model_sha256"]
        assert inventory["score_semantics"] == "uncalibrated_detection_score"
        assert len(inventory["images"]) == 4
        for row in inventory["images"]:
            image_path = (PROJECT_ROOT / "output" / "experiments" / "scene_sources_audit"
                          / "field_day4_images" / row["image"])
            assert hashlib.sha256(image_path.read_bytes()).hexdigest() == row["image_sha256"]
            assert row["candidate_count"] == len(row["candidates"])
            assert all(item["review_required"] is True and item["auto_publish"] is False
                       for item in row["candidates"])
    for name in ("baseline", "construction", "traffic", "combined"):
        case = data["cases"][name]
        assert case["path"].startswith("M ")
    expected = {
        "baseline": (2077.4, 5.0),
        "construction": (2152.4, 5.2),
        "traffic": (2077.4, 5.5),
        "combined": (2152.4, 5.7),
    }
    for name, values in expected.items():
        assert (data["cases"][name]["distance_m"], data["cases"][name]["duration_min"]) == values
    print("artifact checks passed")
    print("sources: historical campus image/model + official notice record + simulated registry and traffic inputs")
    print("route cases: " + ", ".join(
        f"{name} {row['distance_m']:.1f} m/{row['duration_min']:.1f} min"
        for name, row in data["cases"].items()
    ))
    print(f"viewer: {HTML_PATH}")


if __name__ == "__main__":
    main()
