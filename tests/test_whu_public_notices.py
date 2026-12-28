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


def test_visible_publish_date_anchors_yearless_control_windows(monkeypatch):
    article_url = "https://www.whu.edu.cn/info/5231/262184.htm"
    article_html = """
      <meta name="ArticleTitle" content="研究生考试期间校园交通临时管控通知" />
      <meta name="ContentSource" content="保卫部" />
      <div class="v_news_content">
        <p>2.12月20-21日7:00-18:00，松园中路路段（教四路口-高压大厅路口）实行交通临时管控，禁止其他机动车辆通行。</p>
      </div>
      <p>发布时间：2025-12-16</p>
    """
    monkeypatch.setattr(
        notices, "_fetch_public_html",
        lambda _url, *, article, deadline_monotonic=None: article_html,
    )

    candidates = notices.fetch_notice_candidates(source_url=article_url)

    assert len(candidates) == 2
    assert [candidate["reported_at"] for candidate in candidates] == [
        "2025-12-15T16:00:00Z", "2025-12-15T16:00:00Z",
    ]
    assert [candidate["valid_from"] for candidate in candidates] == [
        "2025-12-19T23:00:00Z", "2025-12-20T23:00:00Z",
    ]
    assert [candidate["valid_to"] for candidate in candidates] == [
        "2025-12-20T10:00:00Z", "2025-12-21T10:00:00Z",
    ]


def test_notice_page_controls_keep_clause_road_mode_and_time_together(monkeypatch):
    article_url = "https://www.whu.edu.cn/info/5231/259724.htm"
    article_html = """
      <meta name="ArticleTitle" content="珞珈MINI马拉松期间校园交通管控" />
      <meta name="PubDate" content="2025-10-31" />
      <div class="v_news_content">
        <p>11月1日8:00起至比赛结束，校园交通临时管控如下：</p>
        <p>1.樱花大道、文体路全线封闭，禁止机动车和非机动车通行；</p>
        <p>2.禁止机动车辆从桂园路驶入樱花大道；</p>
        <p>3.禁止机动车辆从自强大道（落英湖路口至行政楼）上行至行政楼。</p>
        <p>4.自强大道（文理学部教五至落英湖路口）实施道路管制，西侧道路单边通行。</p>
      </div>
    """
    monkeypatch.setattr(
        notices, "_fetch_public_html",
        lambda _url, *, article, deadline_monotonic=None: article_html,
    )

    candidates = notices.fetch_notice_candidates(source_url=article_url)

    assert len(candidates) == 4
    drafts = [item["draft"] for item in candidates]
    closure = next(item for item in drafts if item["road_hint"] == "樱花大道、文体路")
    assert closure["road_hint"] == "樱花大道、文体路"
    assert closure["blocked_modes"] == ["drive", "bike"]
    assert closure["binding_scope"] == "road_segment"
    assert closure["valid_from"] is None
    assert closure["valid_to"] is None

    turn_ban = next(item for item in drafts if item["binding_scope"] == "maneuver")
    assert turn_ban["road_hint"] == "桂园路→樱花大道"
    assert turn_ban["blocked_modes"] == ["drive"]
    assert turn_ban["binding_scope"] == "maneuver"

    directional_ban = next(
        item for item in drafts if "自强大道" in item["road_hint"] and item["direction_hint"]
    )
    assert directional_ban["road_segments"] == [{
        "road_hint": "自强大道（落英湖路口至行政楼）",
        "start_location_hint": "落英湖路口",
        "end_location_hint": "行政楼",
    }]
    assert directional_ban["direction"] == ""
    assert directional_ban["blocked_modes"] == ["drive"]

    one_side = next(
        item for item in drafts
        if item["action"] == "notice" and "单边通行" in item["direction_hint"]
    )
    assert one_side["blocked_modes"] == []
    assert one_side["binding_scope"] == "road_segment"
    assert "单边通行" in one_side["description"]


def test_multiple_explicit_date_time_pairs_remain_separate_control_windows():
    parsed = notices._notice_clause_validity(
        "1.11月26日10:00-12:00，11月28日13:30-18:30，11月29日13:30-18:30，"
        "对文体路西侧路口-樱园四舍路口实行车辆限行管控。",
        "2023-11-24",
    )

    assert parsed["validity_windows"] == [
        {"valid_from": "2023-11-26T02:00:00Z", "valid_to": "2023-11-26T04:00:00Z"},
        {"valid_from": "2023-11-28T05:30:00Z", "valid_to": "2023-11-28T10:30:00Z"},
        {"valid_from": "2023-11-29T05:30:00Z", "valid_to": "2023-11-29T10:30:00Z"},
    ]


def test_official_gate_closure_is_kept_separate_from_road_segment_constraints(monkeypatch):
    article_url = "https://www.whu.edu.cn/info/5231/251264.htm"
    article_html = """
      <meta name="ArticleTitle" content="\u5173\u4e8e\u4e34\u65f6\u5173\u95ed\u4e1c\u6e56\u5357\u8def\u6cbf\u7ebf\u6821\u95e8\u7684\u901a\u77e5" />
      <meta name="ContentSource" content="\u4fdd\u536b\u90e8" />
      <div class="v_news_content">
        <p>2025\u5e743\u670823\u65e5\u6bd4\u8d5b\u671f\u95f4\uff0c\u6211\u6821\u6cbf\u4e1c\u6e56\u5357\u8def\u7684\u6240\u6709\u6821\u95e8\uff08\u6587\u6f9c\u95e8\u3001\u6d2a\u6ce2\u95e8\u3001\u51cc\u6ce2\u95e8\u3001\u626c\u6ce2\u95e8\uff09\u5c06\u5b9e\u884c\u4e34\u65f6\u5173\u95ed\uff0c\u7981\u6b62\u673a\u52a8\u8f66\u3001\u975e\u673a\u52a8\u8f66\u548c\u884c\u4eba\u901a\u884c\u3002</p>
        <p>\u5177\u4f53\u5173\u95ed\u7684\u65f6\u95f4\u4e3a\uff1a2025\u5e743\u670823\u65e57\uff1a30\u81f312:00\u3002</p>
      </div>
      <p>\u53d1\u5e03\u65f6\u95f4\uff1a2025-03-21</p>
    """
    monkeypatch.setattr(
        notices, "_fetch_public_html",
        lambda _url, *, article, deadline_monotonic=None: article_html,
    )

    candidates = notices.fetch_notice_candidates(source_url=article_url)

    assert len(candidates) == 1
    draft = candidates[0]["draft"]
    assert draft["binding_scope"] == "gate_access"
    assert "\u4e1c\u6e56\u5357\u8def" in draft["road_hint"]
    assert all(name in draft["road_hint"] for name in ("\u6587\u6f9c\u95e8", "\u6d2a\u6ce2\u95e8", "\u51cc\u6ce2\u95e8", "\u626c\u6ce2\u95e8"))
    assert draft["action"] == "closure"
    assert draft["blocked_modes"] == ["drive", "bike", "walk"]
    assert candidates[0]["valid_from"] == "2025-03-22T23:30:00Z"
    assert candidates[0]["valid_to"] == "2025-03-23T04:00:00Z"
    assert candidates[0]["edge_candidates"] == []


def test_notice_preamble_without_a_named_affected_road_is_not_a_constraint():
    clauses = notices._notice_control_clauses(
        "\u4e3a\u786e\u4fdd\u6821\u56ed\u9053\u8def\u4ea4\u901a\u5b89\u5168\uff0c\u5b66\u6821\u51b3\u5b9a\u4e8e\u6821\u5e86\u671f\u95f4\u5b9e\u884c\u4e34\u65f6\u4ea4\u901a\u7ba1\u63a7\uff0c\u5177\u4f53\u4e8b\u9879\u5982\u4e0b\uff1a",
        "2023-11-24",
    )

    assert clauses == []


def test_multiple_one_way_roads_keep_their_own_direction_hint():
    clauses = notices._notice_control_clauses(
        "\u6c42\u662f\u4e00\u8def\u7531\u5357\u5411\u5317\u3001\u6c42\u662f\u4e8c\u8def\u7531\u5317\u5411\u5357\u3001\u661f\u6e56\u4e09\u8def\u7531\u5317\u5411\u5357\u3001"
        "\u661f\u6e56\u8def\u7531\u897f\u5411\u4e1c\u3001\u661f\u6e56\u5357\u8def\u7531\u897f\u5411\u4e1c\u5747\u5b9e\u884c\u5355\u5411\u901a\u884c\u3002",
        "2025-08-27",
    )

    assert [row["road_hint"] for row in clauses] == [
        "\u6c42\u662f\u4e00\u8def", "\u6c42\u662f\u4e8c\u8def", "\u661f\u6e56\u4e09\u8def", "\u661f\u6e56\u8def", "\u661f\u6e56\u5357\u8def",
    ]
    assert [row["direction_hint"] for row in clauses] == [
        "\u7531\u5357\u5411\u5317", "\u7531\u5317\u5411\u5357", "\u7531\u5317\u5411\u5357", "\u7531\u897f\u5411\u4e1c", "\u7531\u897f\u5411\u4e1c",
    ]
    assert all(row["action"] == "notice" for row in clauses)

def test_notice_constraints_in_one_paragraph_keep_separate_roads_and_inherited_windows(monkeypatch):
    article_url = "https://www.whu.edu.cn/info/5231/243654.htm"
    article_html = """
      <meta name="ArticleTitle" content="\u5173\u4e8e\u52a0\u5f3a\u6821\u5e86\u671f\u95f4\u6821\u56ed\u4ea4\u901a\u79e9\u5e8f\u7ba1\u7406\u7684\u901a\u77e5" />
      <meta name="PubDate" content="2023-11-24" />
      <div class="v_news_content">
        <p>1.11\u670826\u65e510:00-12:00\uff0c11\u670828\u65e513:30-18:30\uff0c11\u670829\u65e513:30-18:30\uff0c\u5bf9\u6587\u4f53\u8def\u897f\u4fa7\u8def\u53e3\uff0d\u6a31\u56ed\u56db\u820d\u8def\u53e3\uff0d\u6a31\u56ed\u897f\u8def\uff0d\u6821\u53f2\u9986\u5b9e\u884c\u8f66\u8f86\u9650\u884c\u7ba1\u63a7\uff0c\u8c22\u7edd\u65e0\u5173\u8f66\u8f86\uff08\u542b\u7535\u52a8\u81ea\u884c\u8f66\uff09\u8fdb\u5165\uff0c\u6a31\u82b1\u5927\u9053\u7535\u52a8\u81ea\u884c\u8f66\u4ece\u65b0\u95fb\u4f20\u64ad\u5b66\u9662\u65b9\u5411\u5355\u5411\u8fdb\u51fa\u3002</p>
      </div>
    """
    monkeypatch.setattr(
        notices, "_fetch_public_html",
        lambda _url, *, article, deadline_monotonic=None: article_html,
    )

    candidates = notices.fetch_notice_candidates(source_url=article_url)
    closure = [row for row in candidates if row["draft"]["action"] == "closure"]
    directional = [
        row for row in candidates if row["draft"]["road_hint"] == "\u6a31\u82b1\u5927\u9053"
    ]

    assert len(closure) == 3
    assert len(directional) == 3
    assert all("\u6587\u4f53\u8def" in row["draft"]["road_hint"] for row in closure)
    assert all(row["draft"]["blocked_modes"] == ["drive", "bike"] for row in closure)
    assert all(row["draft"]["action"] == "notice" for row in directional)
    assert all(row["draft"]["affected_modes"] == ["bike"] for row in directional)
    assert all(
        row["draft"]["direction_hint"] == "\u4ece\u65b0\u95fb\u4f20\u64ad\u5b66\u9662\u65b9\u5411\u5355\u5411\u8fdb\u51fa"
        for row in directional
    )
    assert [row["valid_from"] for row in directional] == [
        "2023-11-26T02:00:00Z",
        "2023-11-28T05:30:00Z",
        "2023-11-29T05:30:00Z",
    ]


def test_named_gate_access_rule_is_not_bound_as_a_road_segment():
    clauses = notices._notice_control_clauses(
        "11\u670829\u65e57:30\u201422:00\uff0c\u5f18\u6bc5\u95e8\u4f5c\u4e3a\u6821\u5e86\u5de5\u4f5c\u8f66\u8f86\u4e13\u7528\u901a\u9053\uff0c\u7981\u6b62\u5176\u4ed6\u8f66\u8f86\u901a\u884c\u3002",
        "2023-11-24",
    )

    assert len(clauses) == 1
    assert clauses[0]["binding_scope"] == "gate_access"
    assert clauses[0]["road_hint"] == "\u5f18\u6bc5\u95e8"
    assert clauses[0]["action"] == "closure"
    assert clauses[0]["blocked_modes"] == ["drive"]


def test_notice_parser_keeps_single_cycle_access_and_ignores_parking_only_text():
    clauses = notices._notice_control_clauses(
        "\u6885\u56ed\u5b66\u751f\u5bbf\u820d\u533a\u5b9e\u884c\u5355\u5faa\u73af\u901a\u884c\uff0c"
        "\u6885\u56ed\u4e00\u820d\u8def\u53e3\u8fdb\uff0c\u6885\u56ed\u4e8c\u8def\u65b9\u5411\u51fa\u3002",
        "2025-08-27",
    )
    parking = notices._notice_control_clauses(
        "\u4e34\u65f6\u505c\u8f66\u5730\u70b9\uff1a\u81ea\u5f3a\u5927\u9053\u4e24\u4fa7\u5355\u8fb9"
        "\uff08\u724c\u574a\u81f3\u843d\u82f1\u6e56\uff09\u3001\u79d1\u6280\u8def\u5355\u8fb9\uff1b"
        "\u4e25\u683c\u6309\u7167\u901a\u77e5\u8981\u6c42\u7684\u5355\u5411\u5faa\u73af\u8def\u7ebf\u884c\u9a76\u3002",
        "2025-08-27",
    )

    assert len(clauses) == 1
    assert clauses[0]["binding_scope"] == "maneuver"
    assert clauses[0]["road_hint"] == "\u6885\u56ed\u4e00\u820d\u8def\u53e3\u2192\u6885\u56ed\u4e8c\u8def\u65b9\u5411"
    assert clauses[0]["direction_hint"] == (
        "\u5355\u5faa\u73af\u901a\u884c\uff08\u6885\u56ed\u4e00\u820d\u8def\u53e3\u8fdb\uff0c"
        "\u6885\u56ed\u4e8c\u8def\u65b9\u5411\u51fa\uff09"
    )
    assert parking == []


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


def test_direct_service_center_notice_url_is_an_allowed_official_source():
    url = "https://service.whu.edu.cn/info/1009/3797.htm"

    assert notices._validated_public_url(url, article=True) == url


@pytest.mark.parametrize("url", [
    "https://service.whu.edu.cn/info/5231/3797.htm",
    "https://news.whu.edu.cn/info/1009/3797.htm",
])
def test_other_whu_hosts_or_service_paths_remain_outside_allowlist(url):
    with pytest.raises(ClueSourceUnavailable):
        notices._validated_public_url(url, article=True)


def test_event_relative_graduation_day_uses_explicit_event_date():
    event = "2024\u5e74\u6bd5\u4e1a\u5178\u793c\u5c06\u4e8e6\u670820\u65e5\u4e0a\u5348\u4e3e\u884c"
    body = "\n".join((
        event,
        "\u6bd5\u4e1a\u5178\u793c\u5f53\u5929\u4e34\u65f6\u5173\u95ed\u73de\u73c8\u95e8",
        "\u6bd5\u4e1a\u5178\u793c\u671f\u95f4\u81ea\u5f3a\u5927\u9053\u884c\u653f\u697c\u8def\u6bb5\u7981\u6b62\u8f66\u8f86\u901a\u884c",
        "\u5178\u793c\u7ed3\u675f\u540e(9:50-10:30)\u7981\u6b62\u673a\u52a8\u8f66\u4ece\u73de\u73c8\u95e8\u9a76\u5165\u4e2d\u5fc3\u533a\u57df",
    ))
    clauses = notices._notice_control_clauses(body, "2024-06-18T02:00:00Z")
    gate = next(row for row in clauses if row["binding_scope"] == "gate_access")
    road = next(row for row in clauses if row["binding_scope"] == "road_segment")
    timed = next(row for row in clauses if "\u7ed3\u675f\u540e" in row["description"])

    assert gate["validity"]["valid_from"] == "2024-06-19T16:00:00Z"
    assert gate["validity"]["valid_to"] == "2024-06-20T15:59:59Z"
    assert road["validity"]["valid_from"] == "2024-06-19T16:00:00Z"
    assert road["validity"]["valid_to"] == "2024-06-20T15:59:59Z"
    assert timed["validity"]["valid_from"] == "2024-06-20T01:50:00Z"
    assert timed["validity"]["valid_to"] == "2024-06-20T02:30:00Z"


def test_single_side_parking_instruction_is_not_a_road_closure():
    text = "\u975e\u673a\u52a8\u8f66\u6709\u5e8f\u505c\u653e\u5728\u6a31\u82b1\u5927\u9053\uff08\u5355\u8fb9\u505c\u653e\uff09"

    assert notices._notice_control_clauses(text, "2024-06-18T02:00:00Z") == []


def test_permitted_exit_gates_are_not_mixed_into_entry_restriction():
    notice = (
        "\u5178\u793c\u7ed3\u675f\u540e(9:50-10:30)\uff0c"
        "\u6240\u6709\u673a\u52a8\u8f66\u7981\u6b62\u4ece\u8fb9\u6d77\u9662\u8def\u53e3\u3001"
        "\u73de\u73c8\u5c71\u5e84\u8def\u53e3\u3001\u843d\u82f1\u6e56\u8def\u53e3\u9a76\u5165\u4e2d\u5fc3\u533a\u57df\uff0c"
        "\u786e\u4fdd\u5e08\u751f\u5b89\u5168\uff0c"
        "\u6240\u6709\u8f66\u8f86\u53ef\u5c31\u8fd1\u4ece\u51cc\u6ce2\u95e8\u3001"
        "\u626c\u6ce2\u95e8\u79bb\u6821\u3002"
    )
    clauses = notices._notice_control_clauses(notice, "2024-06-18T02:00:00Z")

    assert clauses
    assert all("\u51cc\u6ce2\u95e8" not in row["road_hint"] for row in clauses)


def test_closed_road_channels_are_kept_as_reviewable_road_scope():
    text = "\u6bd5\u4e1a\u5178\u793c\u5f53\u5929\uff0c\u4e34\u65f6\u5173\u95ed\u516b\u4e00\u8def\u4e24\u4fa7\u901a\u9053"
    clauses = notices._notice_control_clauses(text, "2024-06-18T02:00:00Z")

    assert len(clauses) == 1
    assert clauses[0]["binding_scope"] == "road_segment"
    assert clauses[0]["road_hint"] == "\u516b\u4e00\u8def"
