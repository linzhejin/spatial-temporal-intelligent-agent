"""Regression cases based on publicly documented campus traffic notices."""
import pytest

from spatial import whu_public_notices as notices
from spatial.whu_public_notices import _notice_validity_window


@pytest.mark.parametrize(
    ("text", "published", "expected"),
    [
        ("2025年3月23日7：30至12:00", "2025-03-21", [
            {"valid_from": "2025-03-22T23:30:00Z", "valid_to": "2025-03-23T04:00:00Z"},
        ]),
        ("2019年4月18日（7：00—10：00）", "2019-04-17", [
            {"valid_from": "2019-04-17T23:00:00Z", "valid_to": "2019-04-18T02:00:00Z"},
        ]),
        ("2026年12月19日、21日每天7:00至18:00", "2026-12-17", [
            {"valid_from": "2026-12-18T23:00:00Z", "valid_to": "2026-12-19T10:00:00Z"},
            {"valid_from": "2026-12-20T23:00:00Z", "valid_to": "2026-12-21T10:00:00Z"},
        ]),
        ("2025年3月23日有活动。关闭时间为：2025年3月23日7：30至12:00。", "2025-03-21", [
            {"valid_from": "2025-03-22T23:30:00Z", "valid_to": "2025-03-23T04:00:00Z"},
        ]),
    ],
)
def test_notice_time_fields_for_single_or_separately_named_days(text, published, expected):
    assert _notice_validity_window(text, published)["validity_windows"] == expected


@pytest.mark.parametrize("text", [
    "发布日期2025年3月21日，2025年3月23日7:30至12:00封闭。",
    "2025年3月23日施工，时间另行通知。",
    "2025年3月23日23:00至02:00封闭。",
    "2025年3月23日7:30至12:00，3月24日8:00至17:00封闭。",
    "2025年3月23日道路施工，食堂7:30至12:00开放。",
])
def test_single_date_parsing_stays_unset_for_ambiguous_time_information(text):
    assert _notice_validity_window(text, "2025-03-21")["validity_windows"] == []


def test_single_day_notice_produces_a_review_only_candidate(monkeypatch):
    url = "https://www.whu.edu.cn/info/5231/251264.htm"
    pages = {
        notices.LIST_URL: '<a href="/info/5231/251264.htm">临时关闭校门交通通知</a>',
        url: ('<meta name="ArticleTitle" content="临时关闭校门交通通知" />'
              '<meta name="PubDate" content="2025-03-21" />'
              '<div class="v_news_content"><p>2025年3月23日7：30至12:00，'
              '东湖南路沿线校门临时关闭。</p></div>'),
    }
    monkeypatch.setattr(notices, "_fetch_public_html", lambda url, *, article: pages[url])

    candidate = notices.fetch_notice_candidates()[0]
    assert candidate["source_url"] == url
    assert candidate["valid_from"] == "2025-03-22T23:30:00Z"
    assert candidate["valid_to"] == "2025-03-23T04:00:00Z"
    assert candidate["status"] == "reviewing"
    assert candidate["edge_candidates"] == []
