import time

import pytest

from spatial import road_clues, temporal_routing, whu_public_notices as notices
from spatial.road_clues import ClueSourceUnavailable


def test_fetch_notice_candidates_keeps_only_official_road_notice_and_provenance(monkeypatch):
    listing = """
    <a href="../info/5231/100.htm">珞珈讲坛预告</a>
    <a href="../info/5231/101.htm">校园道路施工交通管控通知</a>
    """
    article = """
    <html><head>
      <META Name="ArticleTitle" Content="校园道路施工交通管控通知" />
      <META Name="PubDate" Content="2026-12-17 18:32" />
      <META Name="ContentSource" Content="保卫部" />
    </head><body><p>发布单位：保卫部</p>
      <div class="v_news_content"><p>自强大道因施工临时管控。</p>
      <p>请按现场指引通行。</p></div></body></html>
    """
    fetched = []

    article_html = article

    def fake_fetch(url, *, article):
        fetched.append((url, article))
        return listing if not article else article_html
    monkeypatch.setattr(notices, "_fetch_public_html", fake_fetch)

    candidates = notices.fetch_notice_candidates()

    assert [is_article for _, is_article in fetched] == [False, True]
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate["kind"] == "official_notice"
    assert candidate["source_url"] == "https://www.whu.edu.cn/info/5231/101.htm"
    assert candidate["source_label"] == "武汉大学公开通知公告 / 保卫部"
    assert "发布日期：2026-12-17 18:32" in candidate["raw_text"]
    assert "自强大道因施工临时管控。" in candidate["raw_text"]
    assert candidate["reported_at"] == "2026-12-17T10:32:00Z"
    assert candidate["status"] == "reviewing"
    assert candidate["need_human"] is True
    assert candidate["confidence"] == 0.0
    assert candidate["edge_candidates"] == []


def test_query_keyword_filters_public_notice_candidates(monkeypatch):
    listing = '<a href="/info/5231/101.htm">校园道路施工通知</a>'
    article = """
      <meta name="ArticleTitle" content="校园道路施工通知" />
      <meta name="ContentSource" content="保卫部" />
      <div class="v_news_content"><p>自强大道因施工临时管控，请绕行。</p></div>
    """
    article_html = article
    monkeypatch.setattr(
        notices, "_fetch_public_html",
        lambda _url, *, article: listing if not article else article_html,
    )

    matched = notices.fetch_notice_candidates(query_keyword="自强大道")
    unmatched = notices.fetch_notice_candidates(query_keyword="珞珈山南路")

    assert len(matched) == 1
    assert matched[0]["status"] == "reviewing"
    assert unmatched == []


def test_direct_official_article_url_extracts_explicit_closure_fields(monkeypatch):
    article_url = "https://www.whu.edu.cn/info/5231/256514.htm"
    article_html = """
      <meta name="ArticleTitle" content="关于弘毅大道、樱园北路施工期间交通组织管理通知" />
      <meta name="PubDate" content="2025-07-17 16:32" />
      <meta name="ContentSource" content="保卫部" />
      <div class="v_news_content">
        <p>封闭路段：弘毅大道、樱园北路</p>
        <p>封闭时间：2025年7月19日至8月30日</p>
        <p>全封闭施工期间，禁止所有机动车辆、非机动车辆及行人通行。</p>
      </div>
    """
    fetched = []

    def fake_fetch(url, *, article, deadline_monotonic=None):
        fetched.append((url, article, deadline_monotonic))
        return article_html

    monkeypatch.setattr(notices, "_fetch_public_html", fake_fetch)

    candidates = notices.fetch_notice_candidates(source_url=article_url)

    assert fetched == [(article_url, True, None)]
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate["source_url"] == article_url
    assert candidate["reported_at"] == "2025-07-17T08:32:00Z"
    assert candidate["draft"]["road_hint"] == "弘毅大道、樱园北路"
    assert candidate["draft"]["action"] == "closure"
    assert candidate["draft"]["blocked_modes"] == ["drive", "bike", "walk"]
    assert candidate["valid_from"] == "2025-07-18T16:00:00Z"
    assert candidate["valid_to"] == "2025-08-30T15:59:59Z"
    assert candidate["edge_candidates"] == []
    assert candidate["status"] == "reviewing"
    assert candidate["need_human"] is True


def test_direct_official_article_extracts_numbered_narrative_control_clauses(monkeypatch):
    article_url = "https://www.whu.edu.cn/info/5231/280604.htm"
    article_html = """
      <meta name="ArticleTitle" content="校园考试期间交通临时管控通知" />
      <meta name="PubDate" content="2026-12-17 18:32" />
      <meta name="ContentSource" content="保卫部" />
      <div class="v_news_content">
        <p>1.12月19至20日7:00-18:00，工学部松园中路路段（四教路口—高压大厅路口）实行交通临时管控，除考务工作专用车辆外，禁止其他机动车辆停放及通行。</p>
        <p>2.12月19至20日7:00-18:00，信息学部1号楼北侧星湖南路路段实行交通临时管控，除考务工作专用车辆外，禁止其他机动车辆停放及通行。</p>
        <p>3.考试期间禁止行人进入考点楼宇。</p>
      </div>
    """
    monkeypatch.setattr(
        notices, "_fetch_public_html",
        lambda _url, *, article, deadline_monotonic=None: article_html,
    )

    candidates = notices.fetch_notice_candidates(source_url=article_url)

    assert len(candidates) == 2
    assert [candidate["draft"]["valid_from"] for candidate in candidates] == [
        "2026-12-18T23:00:00Z", "2026-12-19T23:00:00Z",
    ]
    assert [candidate["draft"]["valid_to"] for candidate in candidates] == [
        "2026-12-19T10:00:00Z", "2026-12-20T10:00:00Z",
    ]
    for candidate in candidates:
        draft = candidate["draft"]
        assert "工学部松园中路路段" in draft["road_hint"]
        assert "信息学部1号楼北侧星湖南路路段" in draft["road_hint"]
        assert draft["road_segments"] == [
            {
                "road_hint": "工学部松园中路路段（四教路口—高压大厅路口）",
                "start_location_hint": "四教路口",
                "end_location_hint": "高压大厅路口",
            },
            {
                "road_hint": "信息学部1号楼北侧星湖南路路段",
                "start_location_hint": "",
                "end_location_hint": "",
            },
        ]
        assert draft["action"] == "closure"
        assert draft["event_type"] == "closure"
        assert draft["blocked_modes"] == ["drive"]
        assert "除考务工作专用车辆外" in draft["description"]
        assert "禁止行人进入考点楼宇" not in draft["description"]
        assert candidate["status"] == "reviewing"
        assert candidate["need_human"] is True
        assert candidate["edge_candidates"] == []


def test_direct_notice_url_is_rejected_before_fetch_when_outside_whu_scope(monkeypatch):
    def unexpected_fetch(*_args, **_kwargs):
        raise AssertionError("out-of-scope URL must not be fetched")

    monkeypatch.setattr(notices, "_fetch_public_html", unexpected_fetch)
    with pytest.raises(ClueSourceUnavailable, match="允许的公开来源范围"):
        notices.fetch_notice_candidates(source_url="https://example.org/notice.htm")


def test_notice_draft_does_not_treat_nonmotor_restriction_as_motor_restriction():
    draft = notices._notice_draft(
        "校园道路限行通知",
        "封闭路段：自强大道\n封闭时间：2026年12月27日至28日\n"
        "封闭施工期间，禁止非机动车通行。",
        {"valid_from": None, "valid_to": None},
    )

    assert draft["action"] == "closure"
    assert draft["blocked_modes"] == ["bike"]


def test_public_notice_request_does_not_start_after_route_deadline(monkeypatch):
    def unexpected_open(*_args, **_kwargs):
        raise AssertionError("expired notice request must not open a connection")

    monkeypatch.setattr(notices, "_open_public_url", unexpected_open)
    with pytest.raises(ClueSourceUnavailable, match="路线查证时限"):
        notices._fetch_public_html(
            notices.LIST_URL, article=False,
            deadline_monotonic=time.monotonic() - 1,
        )


def test_fetch_scans_the_first_three_pages_for_road_titles(monkeypatch):
    pages = {
        notices.LIST_URL: """
          <a href="/tzgg/260.htm">2</a><a href="/tzgg/259.htm">3</a>
          <a href="../info/5231/98.htm">校园文化活动通知</a>
        """,
        "https://www.whu.edu.cn/tzgg/260.htm": """
          <a href="../info/5231/97.htm">校园道路临时管控通知</a>
        """,
        "https://www.whu.edu.cn/tzgg/259.htm": "<a>无相关通知</a>",
        "https://www.whu.edu.cn/info/5231/97.htm": """
          <META Name="ArticleTitle" Content="校园道路临时管控通知" />
          <META Name="PubDate" Content="2026-12-17" />
          <div class="v_news_content"><p>校园道路临时管控，请按现场指引通行。</p></div>
        """,
    }
    fetched = []

    def fake_fetch(url, *, article):
        fetched.append((url, article))
        return pages[url]

    monkeypatch.setattr(notices, "_fetch_public_html", fake_fetch)
    candidates = notices.fetch_notice_candidates()

    assert [url for url, _ in fetched] == [
        notices.LIST_URL,
        "https://www.whu.edu.cn/tzgg/260.htm",
        "https://www.whu.edu.cn/tzgg/259.htm",
        "https://www.whu.edu.cn/info/5231/97.htm",
    ]
    assert len(candidates) == 1
    assert candidates[0]["source_url"] == "https://www.whu.edu.cn/info/5231/97.htm"


@pytest.mark.parametrize("url,article", [
    ("https://example.org/tzgg.htm", False),
    ("https://www.whu.edu.cn.evil.example/tzgg.htm", False),
    ("http://www.whu.edu.cn/tzgg.htm", False),
    ("https://www.whu.edu.cn/info/5231/1.htm?redirect=https://example.org", True),
    ("https://www.whu.edu.cn/info/5231/../secret.htm", True),
])
def test_public_url_is_limited_to_exact_whu_pages(url, article):
    with pytest.raises(ClueSourceUnavailable):
        notices._validated_public_url(url, article=article)


def test_published_date_is_interpreted_as_china_local_time():
    parsed = notices._parse_published_at("2026-12-17 18:32")
    assert parsed == "2026-12-17T10:32:00Z"
    assert notices._parse_published_at("not a date") is None


def test_notice_validity_window_parses_explicit_multiday_restriction():
    parsed = notices._notice_validity_window(
        "12月19至20日（周六、周日）7:00-18:00，实行交通临时管控。",
        "2026-12-17",
    )

    assert parsed["validity_windows"] == [
        {"valid_from": "2026-12-18T23:00:00Z", "valid_to": "2026-12-19T10:00:00Z"},
        {"valid_from": "2026-12-19T23:00:00Z", "valid_to": "2026-12-20T10:00:00Z"},
    ]
    assert parsed["valid_from"] is None
    assert parsed["valid_to"] is None


def test_notice_validity_window_accepts_repeated_dates_with_different_notation():
    parsed = notices._notice_validity_window(
        "12月19至20日7:00-18:00；12月19日—20日7:00-18:00。",
        "2026-12-17",
    )

    assert parsed["validity_windows"] == [
        {"valid_from": "2026-12-18T23:00:00Z", "valid_to": "2026-12-19T10:00:00Z"},
        {"valid_from": "2026-12-19T23:00:00Z", "valid_to": "2026-12-20T10:00:00Z"},
    ]


def test_notice_validity_window_leaves_ambiguous_or_distinct_windows_unset():
    assert notices._notice_validity_window(
        "12月19至20日7:00-18:00，12月21至22日8:00-17:00。", "2026-12-17",
    ) == {"valid_from": None, "valid_to": None, "validity_windows": []}
    assert notices._notice_validity_window(
        "12月19至20日7:00-18:00。", None,
    ) == {"valid_from": None, "valid_to": None, "validity_windows": []}
    assert notices._notice_validity_window(
        "2026年12月19日至20日23:00-02:00。", "2026-12-17",
    ) == {"valid_from": None, "valid_to": None, "validity_windows": []}


def test_notice_validity_without_time_keeps_one_full_day_range():
    parsed = notices._notice_validity_window(
        "12月19日至20日校园道路临时管控。", "2026-12-17",
    )

    assert parsed["validity_windows"] == [
        {"valid_from": "2026-12-18T16:00:00Z", "valid_to": "2026-12-20T15:59:59Z"},
    ]
    assert parsed["valid_from"] == parsed["validity_windows"][0]["valid_from"]
    assert parsed["valid_to"] == parsed["validity_windows"][0]["valid_to"]


def test_fetch_notice_candidates_expands_daily_windows_into_standard_clues(
        monkeypatch, tmp_path):
    pages = {
        notices.LIST_URL: '<a href="/info/5231/101.htm">校园道路临时管控</a>',
        "https://www.whu.edu.cn/info/5231/101.htm": """
            <meta name="ArticleTitle" content="校园道路临时管控通知" />
            <meta name="PubDate" content="2026-12-17" />
            <div class="v_news_content"><p>12月19至20日7:00-18:00，校园道路临时管控。</p></div>
        """,
    }
    monkeypatch.setattr(
        notices, "_fetch_public_html", lambda url, *, article: pages[url],
    )

    candidates = notices.fetch_notice_candidates()

    assert len(candidates) == 2
    assert [candidate["valid_from"] for candidate in candidates] == [
        "2026-12-18T23:00:00Z", "2026-12-19T23:00:00Z",
    ]
    assert [candidate["valid_to"] for candidate in candidates] == [
        "2026-12-19T10:00:00Z", "2026-12-20T10:00:00Z",
    ]
    assert len({candidate["source_url"] for candidate in candidates}) == 1
    monkeypatch.setattr(road_clues, "_CLUES_FILE", str(tmp_path / "clues.json"))
    stored = [road_clues.create_clue(candidate, actor="test") for candidate in candidates]
    assert len({row["source_lineage_id"] for row in stored}) == 1
    assert [row["valid_from"] for row in stored] == [
        "2026-12-18T23:00:00Z", "2026-12-19T23:00:00Z",
    ]
    assert [row["valid_to"] for row in stored] == [
        "2026-12-19T10:00:00Z", "2026-12-20T10:00:00Z",
    ]
    relationship = road_clues.source_relationships(stored)
    assert len(relationship) == 1
    assert relationship[0]["status"] == "known_same_source"
    with pytest.raises(ValueError, match="时间窗没有重叠"):
        road_clues._merge_window(stored)


def test_daily_notice_windows_flow_to_route_time_matching_without_night_constraint():
    from datetime import datetime, timezone

    import networkx as nx

    parsed = notices._notice_validity_window(
        "2026年12月19日至20日 07:00至18:00，实行交通临时管控。",
        "2026-12-17",
    )
    graph = nx.MultiDiGraph()
    graph.add_edge(1, 2, key=0, length=100, highway="footway", name="Test Road")
    events = [{
        "id": f"window-{index}", "type": "closure", "name": "simulated notice window",
        "start_time": datetime.fromisoformat(row["valid_from"].replace("Z", "+00:00")).timestamp(),
        "end_time": datetime.fromisoformat(row["valid_to"].replace("Z", "+00:00")).timestamp(),
        "edge": {"u": 1, "v": 2, "key": 0, "edges": [[1, 2, 0]], "road_name": "Test Road"},
        "direction": "both", "blocked_modes": ["walk"],
    } for index, row in enumerate(parsed["validity_windows"])]
    first_start = datetime.fromisoformat(
        parsed["validity_windows"][0]["valid_from"].replace("Z", "+00:00"),
    ).timestamp()
    first_end = datetime.fromisoformat(
        parsed["validity_windows"][0]["valid_to"].replace("Z", "+00:00"),
    ).timestamp()
    nighttime_gap = datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc).timestamp()

    daytime = temporal_routing.conditions_for_route_paths(
        graph, events, mode="walk", departure_epoch=first_start,
        edge_paths=[[(1, 2, 0)]],
    )
    at_first_end = temporal_routing.conditions_for_route_paths(
        graph, events, mode="walk", departure_epoch=first_end,
        edge_paths=[[(1, 2, 0)]],
    )
    nighttime = temporal_routing.conditions_for_route_paths(
        graph, events, mode="walk", departure_epoch=nighttime_gap,
        edge_paths=[[(1, 2, 0)]],
    )

    assert [condition["id"] for condition in daytime] == ["window-0"]
    assert at_first_end == []
    assert nighttime == []


def test_public_fetch_rejects_non_html_and_redirect_outside_whitelist(monkeypatch):
    class Response:
        headers = {"Content-Type": "application/json"}

        def geturl(self):
            return "https://www.whu.edu.cn/tzgg.htm"

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _size):
            return b"{}"

    monkeypatch.setattr(notices, "_open_public_url", lambda *_args, **_kwargs: Response())
    with pytest.raises(ClueSourceUnavailable, match="不是 HTML"):
        notices._fetch_public_html(notices.LIST_URL, article=False)

    Response.headers = {"Content-Type": "text/html"}
    Response.geturl = lambda self: "https://example.org/tzgg.htm"
    with pytest.raises(ClueSourceUnavailable, match="允许的公开来源范围"):
        notices._fetch_public_html(notices.LIST_URL, article=False)


def test_public_fetch_does_not_follow_redirects():
    handler = notices._NoRedirectHandler()
    assert handler.redirect_request(
        None, None, 302, "Found", {}, "https://example.org/tzgg.htm",
    ) is None
