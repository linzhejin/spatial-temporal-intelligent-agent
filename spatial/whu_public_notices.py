"""On-demand intake from Wuhan University's public notice list.

The adapter is deliberately narrow: it reads the public notice list and
same-site article pages, returns road-related source documents as review-only
official-notice clues, and never infers a road event or publishes a condition.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from html.parser import HTMLParser
import re
import time as monotonic_time
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from spatial.road_clues import ClueSourceUnavailable, MAX_RAW_TEXT_CHARS


LIST_URL = "https://www.whu.edu.cn/tzgg.htm"
_NOTICE_HOST_PATHS = {
    "www.whu.edu.cn": re.compile(r"^/info/5231/\d+\.htm$"),
    "service.whu.edu.cn": re.compile(r"^/info/1009/\d+\.htm$"),
}
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_NOTICE_PAGES = 5
_MAX_LIST_ROWS_TO_SCAN = 30
_MAX_DAILY_WINDOWS = 31
_LIST_PAGE_PATH = re.compile(r"^/tzgg/\d+\.htm$")
_NOTICE_PATH = re.compile(r"^/info/5231/\d+\.htm$")
_ROAD_TERMS = (
    "交通", "道路", "施工", "管控", "封闭", "限行", "禁行", "通行",
    "绕行", "拥堵", "维修", "车行", "机动车", "关闭", "校门",
)
_DATE_RANGE_RE = re.compile(
    r"(?:(?P<year>20\d{2})年)?(?P<month>\d{1,2})月(?P<start_day>\d{1,2})日?"
    r"\s*(?:至|到|[-—~～])\s*"
    r"(?:(?P<end_year>20\d{2})年)?"
    r"(?:(?P<end_month>\d{1,2})月)?(?P<end_day>\d{1,2})日?"
)
_TIME_RANGE_RE = re.compile(
    r"(?P<start_hour>\d{1,2})[:：](?P<start_minute>\d{2})\s*"
    r"(?:至|到|[-—~～])\s*"
    r"(?P<end_hour>\d{1,2})[:：](?P<end_minute>\d{2})"
)
_SINGLE_OR_LIST_DATE_RE = re.compile(
    r"(?:(?P<year>20\d{2})年)?(?P<month>\d{1,2})月"
    r"(?P<days>\d{1,2}日(?:\s*[、,，]\s*\d{1,2}日)*)"
)
_DATE_TIME_PAIR_RE = re.compile(
    r"(?:(?P<year>20\d{2})年)?(?P<month>\d{1,2})月(?P<day>\d{1,2})日?\s*"
    r"(?P<start_hour>\d{1,2})[:：](?P<start_minute>\d{2})\s*"
    r"(?:至|到|[-—~～])\s*"
    r"(?P<end_hour>\d{1,2})[:：](?P<end_minute>\d{2})"
)
_CHINA_TZ = timezone(timedelta(hours=8))


class _NoRedirectHandler(HTTPRedirectHandler):
    """Do not follow an unvalidated redirect from the fixed public host."""

    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        return None


def _open_public_url(request, *, timeout: int):
    return build_opener(_NoRedirectHandler()).open(request, timeout=timeout)


class _NoticeListParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a":
            return
        attrs = dict(attrs)
        self._href = attrs.get("href")
        self._text = []

    def handle_data(self, data):
        if self._href:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self._href:
            title = " ".join("".join(self._text).split())
            if title:
                self.links.append((title, self._href))
            self._href = None
            self._text = []


class _NoticeArticleParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.content: list[str] = []
        self.page_text: list[str] = []
        self._content_depth = 0
        self._inside_content = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        tag = tag.lower()
        if tag == "meta":
            key = str(attrs.get("name") or "").strip().lower()
            value = str(attrs.get("content") or "").strip()
            if key and value:
                self.meta[key] = value
        if tag in {"br", "p", "li"}:
            self.page_text.append("\n")
        if tag == "div":
            classes = str(attrs.get("class") or "").split()
            if not self._inside_content and "v_news_content" in classes:
                self._inside_content = True
                self._content_depth = 1
            elif self._inside_content:
                self._content_depth += 1
        if self._inside_content and tag in {"br", "p", "li"}:
            self.content.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"p", "li"}:
            self.page_text.append("\n")
        if self._inside_content and tag in {"p", "li"}:
            self.content.append("\n")
        elif self._inside_content and tag == "div":
            self._content_depth -= 1
            if self._content_depth <= 0:
                self._inside_content = False

    def handle_data(self, data):
        self.page_text.append(data)
        if self._inside_content:
            self.content.append(data)


def _validated_public_url(url: str, *, article: bool) -> str:
    parts = urlsplit(str(url or ""))
    try:
        port = parts.port
    except ValueError as exc:
        raise ClueSourceUnavailable("校方通知链接端口无效") from exc
    allowed_path = _NOTICE_HOST_PATHS.get(parts.hostname or "")
    if (parts.scheme != "https" or allowed_path is None or parts.username
            or parts.password or port not in (None, 443) or parts.query or parts.fragment):
        raise ClueSourceUnavailable("校方通知链接不在允许的公开来源范围内")
    if not article and parts.path not in {"/tzgg.htm"} and not _LIST_PAGE_PATH.fullmatch(parts.path):
        raise ClueSourceUnavailable("校方通知列表地址无效")
    if article and not allowed_path.fullmatch(parts.path):
        raise ClueSourceUnavailable("校方通知正文地址无效")
    return url


def _fetch_public_html(url: str, *, article: bool,
                       deadline_monotonic: float | None = None) -> str:
    url = _validated_public_url(url, article=article)
    request = Request(
        url,
        headers={"User-Agent": "CampusTravelAgent-NoticeReview/1.0", "Accept": "text/html"},
    )
    try:
        timeout = 8.0
        if deadline_monotonic is not None:
            timeout = min(timeout, deadline_monotonic - monotonic_time.monotonic())
            if timeout <= 0:
                raise ClueSourceUnavailable("校内通知查询超过路线查证时限")
        with _open_public_url(request, timeout=timeout) as response:
            final_url = response.geturl()
            _validated_public_url(final_url, article=article)
            content_type = str(response.headers.get("Content-Type") or "").lower()
            if "text/html" not in content_type:
                raise ClueSourceUnavailable("校方公开页面返回的内容不是 HTML")
            payload = response.read(_MAX_RESPONSE_BYTES + 1)
    except ClueSourceUnavailable:
        raise
    except Exception as exc:
        raise ClueSourceUnavailable("暂时无法读取武汉大学公开通知") from exc
    if len(payload) > _MAX_RESPONSE_BYTES:
        raise ClueSourceUnavailable("校方公开页面超过读取大小限制")
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ClueSourceUnavailable("校方公开页面编码无法识别") from exc


def _is_road_related(title: str) -> bool:
    return any(term in title for term in _ROAD_TERMS)


def _parse_published_at(value: str) -> str | None:
    text = str(value or "").strip()
    for pattern in (
        "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M",
        "%Y-%m-%d", "%Y/%m/%d", "%Y年%m月%d日",
    ):
        try:
            local = datetime.strptime(text, pattern).replace(
                tzinfo=timezone(timedelta(hours=8)))
            return local.astimezone(timezone.utc).isoformat(timespec="seconds").replace(
                "+00:00", "Z")
        except ValueError:
            continue
    return None


def _published_at_source_text(page_text: str, meta: dict[str, str]) -> str:
    """Prefer page publication metadata, then its visible date label."""
    for key in ("pubdate", "publishdate", "publish_time", "date"):
        value = str(meta.get(key) or "").strip()
        if _parse_published_at(value):
            return value
    visible = re.search(
        r"(?:发布时间|发布日期|发布日)\s*[:：]\s*"
        r"(20\d{2}(?:[-/年]\d{1,2}(?:[-/月]\d{1,2}日?)?|年\d{1,2}月\d{1,2}日?)"
        r"(?:[ T]\d{1,2}[:：]\d{2})?)",
        str(page_text or ""),
    )
    return visible.group(1).strip() if visible else ""


def _notice_validity_window(text: str, published_at: str | None) -> dict:
    """Extract explicit Chinese date/time windows without filling daily gaps.

    The parser returns a list because the clue schema stores only one interval.
    The fetch adapter expands multiple windows into standard single-window clues.
    Missing or ambiguous dates, multiple distinct time ranges, overnight times,
    and unusually long daily schedules remain unset for human review.
    """
    empty = {"valid_from": None, "valid_to": None, "validity_windows": []}
    date_matches = list(_DATE_RANGE_RE.finditer(str(text or "")))
    if not date_matches:
        return _single_date_validity_windows(text, published_at)
    anchor = _parse_published_at(published_at or "")
    anchor_date = (
        datetime.fromisoformat(anchor.replace("Z", "+00:00")).astimezone(_CHINA_TZ).date()
        if anchor else None
    )
    date_ranges = []
    for match in date_matches:
        if not match.group("year") and not anchor_date:
            return empty
        start_year = int(match.group("year") or anchor_date.year)
        start_month = int(match.group("month"))
        start_day = int(match.group("start_day"))
        try:
            start_date = date(start_year, start_month, start_day)
        except ValueError:
            return empty
        if (not match.group("year") and anchor_date
                and start_date < anchor_date - timedelta(days=180)):
            start_year += 1
            try:
                start_date = date(start_year, start_month, start_day)
            except ValueError:
                return empty

        end_year = int(match.group("end_year") or start_year)
        end_month = int(match.group("end_month") or start_month)
        end_day = int(match.group("end_day"))
        if not match.group("end_month") and end_day < start_day:
            end_month += 1
            if end_month > 12:
                end_month = 1
                end_year += 1
        try:
            end_date = date(end_year, end_month, end_day)
        except ValueError:
            return empty
        if end_date < start_date:
            return empty
        date_ranges.append((start_date, end_date))
    if len(set(date_ranges)) != 1:
        return empty
    start_date, end_date = date_ranges[0]

    times = {
        (int(item.group("start_hour")), int(item.group("start_minute")),
         int(item.group("end_hour")), int(item.group("end_minute")))
        for item in _TIME_RANGE_RE.finditer(str(text or ""))
    }
    if len(times) > 1:
        return empty
    try:
        if times:
            start_hour, start_minute, end_hour, end_minute = next(iter(times))
            start_clock = time(start_hour, start_minute)
            end_clock = time(end_hour, end_minute)
            # A lower/equal end clock could mean an overnight window or a
            # malformed period. The notice text does not reliably disambiguate.
            if end_clock <= start_clock:
                return empty
            day_count = (end_date - start_date).days + 1
            if day_count > _MAX_DAILY_WINDOWS:
                return empty
            local_windows = []
            for day_offset in range(day_count):
                current_date = start_date + timedelta(days=day_offset)
                local_windows.append((
                    datetime.combine(current_date, start_clock, tzinfo=_CHINA_TZ),
                    datetime.combine(current_date, end_clock, tzinfo=_CHINA_TZ),
                ))
        else:
            start_local = datetime.combine(start_date, time.min, tzinfo=_CHINA_TZ)
            end_local = datetime.combine(end_date, time(23, 59, 59), tzinfo=_CHINA_TZ)
            local_windows = [(start_local, end_local)]
    except ValueError:
        return empty
    windows = [{
        "valid_from": start.astimezone(timezone.utc).isoformat(
            timespec="seconds").replace("+00:00", "Z"),
        "valid_to": end.astimezone(timezone.utc).isoformat(
            timespec="seconds").replace("+00:00", "Z"),
    } for start, end in local_windows]
    return {
        "valid_from": windows[0]["valid_from"] if len(windows) == 1 else None,
        "valid_to": windows[0]["valid_to"] if len(windows) == 1 else None,
        "validity_windows": windows,
    }


def _single_date_validity_windows(text: str, published_at: str | None) -> dict:
    """Parse one explicit day or a list of days only with one clear time range.

    Multiple separate date expressions, missing time, and overnight hours are
    ambiguous and stay unset. A list is kept as separate daily intervals.
    """
    empty = {"valid_from": None, "valid_to": None, "validity_windows": []}
    source = str(text or "")
    if len(list(_TIME_RANGE_RE.finditer(source))) != 1:
        return empty
    segments = re.split(r"[。；;！？!?\n]+", source)
    timed = [segment for segment in segments if _TIME_RANGE_RE.search(segment)]
    if len(timed) != 1:
        return empty
    matches = list(_SINGLE_OR_LIST_DATE_RE.finditer(timed[0]))
    if len(matches) != 1:
        return empty
    match = matches[0]
    clocks = _TIME_RANGE_RE.search(timed[0])
    if clocks is None or match.end() > clocks.start():
        return empty
    gap = timed[0][match.end():clocks.start()]
    if not re.fullmatch(
        r"(?:\s|[（(）)]|每天|每日|当日|当天|上午|下午|中午|凌晨|的|"
        r"星期[一二三四五六日天]|周[一二三四五六日天])*", gap,
    ):
        return empty
    anchor = _parse_published_at(published_at or "")
    anchor_date = (
        datetime.fromisoformat(anchor.replace("Z", "+00:00")).astimezone(_CHINA_TZ).date()
        if anchor else None
    )
    if not match.group("year") and not anchor_date:
        return empty
    year = int(match.group("year") or anchor_date.year)
    month = int(match.group("month"))
    days = [int(day) for day in re.findall(r"(\d{1,2})日", match.group("days"))]
    if not days or len(days) > _MAX_DAILY_WINDOWS or days != sorted(set(days)):
        return empty
    try:
        dates = [date(year, month, day) for day in days]
        if not match.group("year") and anchor_date and dates[0] < anchor_date - timedelta(days=180):
            dates = [date(year + 1, month, day) for day in days]
        start = time(int(clocks.group("start_hour")), int(clocks.group("start_minute")))
        end = time(int(clocks.group("end_hour")), int(clocks.group("end_minute")))
        if end <= start:
            return empty
    except ValueError:
        return empty
    windows = [{
        "valid_from": datetime.combine(day, start, tzinfo=_CHINA_TZ).astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "valid_to": datetime.combine(day, end, tzinfo=_CHINA_TZ).astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    } for day in dates]
    return {"valid_from": windows[0]["valid_from"] if len(windows) == 1 else None,
            "valid_to": windows[0]["valid_to"] if len(windows) == 1 else None,
            "validity_windows": windows}


def _notice_clause_validity(text: str, published_at: str | None) -> dict:
    """Parse dates paired with their own time ranges inside one notice clause."""
    empty = {"valid_from": None, "valid_to": None, "validity_windows": []}
    source = str(text or "")
    if _DATE_RANGE_RE.search(source):
        ranged = _notice_validity_window(source, published_at)
        if ranged["validity_windows"]:
            return ranged
    pairs = list(_DATE_TIME_PAIR_RE.finditer(source))
    if not pairs or len(pairs) > _MAX_DAILY_WINDOWS:
        return empty
    anchor = _parse_published_at(published_at or "")
    anchor_date = (
        datetime.fromisoformat(anchor.replace("Z", "+00:00")).astimezone(_CHINA_TZ).date()
        if anchor else None
    )
    windows = []
    try:
        for pair in pairs:
            if not pair.group("year") and not anchor_date:
                return empty
            year = int(pair.group("year") or anchor_date.year)
            day = date(year, int(pair.group("month")), int(pair.group("day")))
            if not pair.group("year") and day < anchor_date - timedelta(days=180):
                day = date(year + 1, day.month, day.day)
            start_clock = time(
                int(pair.group("start_hour")), int(pair.group("start_minute")),
            )
            end_clock = time(
                int(pair.group("end_hour")), int(pair.group("end_minute")),
            )
            if end_clock <= start_clock:
                return empty
            start = datetime.combine(day, start_clock, tzinfo=_CHINA_TZ)
            end = datetime.combine(day, end_clock, tzinfo=_CHINA_TZ)
            windows.append({
                "valid_from": start.astimezone(timezone.utc).isoformat(
                    timespec="seconds").replace("+00:00", "Z"),
                "valid_to": end.astimezone(timezone.utc).isoformat(
                    timespec="seconds").replace("+00:00", "Z"),
            })
    except ValueError:
        return empty
    if len({(row["valid_from"], row["valid_to"]) for row in windows}) != len(windows):
        windows = list(dict.fromkeys(
            (row["valid_from"], row["valid_to"]) for row in windows
        ))
        windows = [{"valid_from": start, "valid_to": end} for start, end in windows]
    return {
        "valid_from": windows[0]["valid_from"] if len(windows) == 1 else None,
        "valid_to": windows[0]["valid_to"] if len(windows) == 1 else None,
        "validity_windows": windows,
    }


def _relative_event_day_validity(clause: str, notice_text: str,
                                 published_at: str | None) -> dict:
    """Resolve a relative event day only when this notice states one event date."""
    empty = {"valid_from": None, "valid_to": None, "validity_windows": []}
    if not re.search(
        r"\u5f53\u5929|\u5f53\u65e5|\u5178\u793c\u671f\u95f4|"
        r"\u6d3b\u52a8\u671f\u95f4|\u7ed3\u675f\u540e", clause,
    ):
        return empty
    event_pattern = (
        r"(?:\u6bd5\u4e1a\u5178\u793c|\u5178\u793c|\u8fce\u65b0\u6d3b\u52a8|"
        r"\u6821\u5e86\u6d3b\u52a8|\u9a6c\u62c9\u677e|\u8003\u8bd5).*?"
        r"(?:\u5c06\u4e8e|\u5b9a\u4e8e|\u4e8e)\s*"
        r"(?:(?P<year>20\d{2})\u5e74)?"
        r"(?P<month>\d{1,2})\u6708(?P<day>\d{1,2})\u65e5"
    )
    event_dates = list(re.finditer(event_pattern, str(notice_text or "")))
    if len(event_dates) != 1:
        return empty
    match = event_dates[0]
    anchor_date = None
    try:
        anchor_value = str(published_at or "").strip()
        if anchor_value:
            anchor_date = datetime.fromisoformat(
                anchor_value.replace("Z", "+00:00"),
            ).astimezone(_CHINA_TZ).date()
    except ValueError:
        anchor = _parse_published_at(published_at or "")
        if anchor:
            anchor_date = datetime.fromisoformat(
                anchor.replace("Z", "+00:00"),
            ).astimezone(_CHINA_TZ).date()
    year = int(match.group("year") or (anchor_date.year if anchor_date else 0))
    if not year:
        return empty
    try:
        event_day = date(year, int(match.group("month")), int(match.group("day")))
        if not match.group("year") and anchor_date and event_day < anchor_date - timedelta(days=180):
            event_day = date(year + 1, event_day.month, event_day.day)
        time_ranges = list(_TIME_RANGE_RE.finditer(clause))
        if len(time_ranges) > 1:
            return empty
        if time_ranges:
            item = time_ranges[0]
            start_clock = time(int(item.group("start_hour")), int(item.group("start_minute")))
            end_clock = time(int(item.group("end_hour")), int(item.group("end_minute")))
            if end_clock <= start_clock:
                return empty
        else:
            start_clock, end_clock = time.min, time(23, 59, 59)
    except ValueError:
        return empty
    start = datetime.combine(event_day, start_clock, tzinfo=_CHINA_TZ)
    end = datetime.combine(event_day, end_clock, tzinfo=_CHINA_TZ)
    window = {
        "valid_from": start.astimezone(timezone.utc).isoformat(
            timespec="seconds").replace("+00:00", "Z"),
        "valid_to": end.astimezone(timezone.utc).isoformat(
            timespec="seconds").replace("+00:00", "Z"),
    }
    return {**window, "validity_windows": [window]}


def _notice_clause_location(text: str) -> tuple[str, str, str]:
    """Return the named road/access object, its scope, and a direction hint."""
    source = " ".join(str(text or "").split())
    single_cycle = re.search(
        r"(?P<origin>[^，,；;。]{2,40}路口)进\s*[，,]?\s*"
        r"(?P<destination>[^，,；;。]{2,40}方向)出",
        source,
    )
    if "单循环通行" in source and single_cycle:
        origin = single_cycle.group("origin").strip()
        destination = single_cycle.group("destination").strip()
        hint = f"单循环通行（{origin}进，{destination}出）"
        return f"{origin}→{destination}", "maneuver", hint
    if "校门" in source:
        road_match = re.search(
            r"沿(?P<road>[^，,；;。]{2,50}?(?:大道|公路|路))的?(?:所有|各)?校门",
            source,
        )
        names_match = re.search(r"校门[（(]([^）)]{1,100})[）)]", source)
        names = f"（{names_match.group(1)}）" if names_match else ""
        if road_match and any(word in source for word in ("关闭", "封闭", "禁止")):
            road = road_match.group("road").strip(" 的")
            return f"{road}沿线校门{names}", "gate_access", ""
        if names_match and any(word in source for word in ("关闭", "封闭", "禁止")):
            return "校门" + names, "gate_access", ""
    gate_match = re.search(
        r"(?P<gate>(?:弘毅|茶港|文澜|洪波|凌波|扬波|珞珈|自强|杏林|"
        r"珞瑜|桂园|梅园)[一二三四五六七八九十]?(?:门|门出|门入口))",
        source,
    )
    if gate_match and any(word in source for word in ("专用通道", "禁止", "关闭", "封闭")):
        return gate_match.group("gate"), "gate_access", ""

    side_road = re.search(
        r"(?:关闭|封闭)[^，,；;。]{0,10}?"
        r"(?P<road>[\u4e00-\u9fffA-Za-z0-9·]{2,30}?(?:大道|公路|路|街))"
        r"(?=两侧通道)",
        source,
    )
    if side_road:
        return side_road.group("road"), "road_segment", ""

    maneuver = re.search(
        r"从(?P<origin>[^，,；;。]{1,60}?)驶入(?P<destination>[^，,；;。]{1,60})",
        source,
    )
    if maneuver:
        origin = maneuver.group("origin").strip(" 的")
        destination = maneuver.group("destination").strip(" 的")
        return f"{origin}→{destination}", "maneuver", ""

    directional = re.search(
        r"从(?P<road>[^，,；;。]{1,100}?)(?P<movement>上行|下行)至"
        r"(?P<destination>[^，,；;。]{1,50})",
        source,
    )
    if directional:
        road = directional.group("road").strip(" 的")
        hint = directional.group("movement") + "至" + directional.group("destination").strip()
        return road, "road_segment", hint

    road_group = re.search(
        r"(?P<road>[\u4e00-\u9fffA-Za-z0-9·]{2,40}?(?:大道|公路|路|街))"
        r"(?P<direction>由(?:南向北|北向南|东向西|西向东))",
        source,
    )
    if road_group:
        return road_group.group("road"), "road_segment", road_group.group("direction")

    one_way_route = re.search(
        r"(?P<road>[\u4e00-\u9fffA-Za-z0-9·]{2,30}(?:大道|公路|路|街)"
        r"(?:至|到)[\u4e00-\u9fffA-Za-z0-9·]{2,30}(?:大道|公路|路|街))"
        r"(?P<tail>单向行驶(?:[（(][^）)]{1,80}[）)])?)",
        source,
    )
    if one_way_route:
        return (
            one_way_route.group("road"),
            "road_segment",
            one_way_route.group("tail"),
        )
    one_way = re.search(
        r"(?P<road>[^，,；;。]{2,40}?(?:大道|公路|路|街))"
        r"(?P<tail>[^，,；;。]{0,50}?单向(?:进出|通行|行驶))",
        source,
    )
    if one_way:
        road = one_way.group("road").strip()
        if "电动自行车" in road:
            road = road.replace("电动自行车", "").strip()
        tail = one_way.group("tail").strip()
        if tail.startswith(road):
            tail = tail[len(road):].strip()
        tail = tail.replace("电动自行车", "").replace("自行车", "").strip()
        return road, "road_segment", tail

    control = re.search(
        r"实行(?:车辆)?限行管控|实行(?:道路)?交通(?:临时)?管控|"
        r"实施(?:道路)?(?:交通)?(?:临时)?管控|实行管控|实施管控|"
        r"全线封闭|临时封闭|封闭施工|"
        r"禁止|车辆限行|单边通行|单向(?:通行|行驶)|单循环通行",
        source,
    )
    before = source[:control.start()] if control else source
    before_parts = re.split(r"[，,]", before)
    location = before_parts[-1].strip(" 对于 ")
    location = re.sub(r"^\d+\s*[.、．]\s*", "", location)
    location = re.sub(
        r"^(?:(?:20\d{2}年)?\d{1,2}月\d{1,2}(?:至|到|[-—~～])"
        r"\d{1,2}日?\s*)?(?:\d{1,2}[:：]\d{2}\s*(?:至|到|[-—~～])"
        r"\d{1,2}[:：]\d{2}\s*[，,]?\s*)?",
        "",
        location,
    )
    location = re.sub(r"^(?:对|在|于)\s*", "", location).strip(" ：:")
    if not re.search(
        r"(?:大道|公路|道路|路段|路口|街|路(?=[（(，,；;。至到]|$))",
        location,
    ):
        road_match = re.search(
            r"[\u4e00-\u9fffA-Za-z0-9·]{2,40}(?:大道|公路|路|街)"
            r"(?=路段|[（(，,；;。]|$|由|实行|实施|禁止|全线|单向)",
            source,
        )
        location = road_match.group(0) if road_match else ""

    direction_match = re.search(
        r"(?:从[^，,；;。]{1,40}方向)?单向(?:进出|通行)|"
        r"由(?:南向北|北向南|东向西|西向东)|"
        r"单向行驶(?:[（(][^）)]{1,80}[）)])?|"
        r"机动车顺时针单向通行|顺时针单向通行|"
        r"(?:东|西|南|北)侧道路[^，,；;。]{0,20}(?:单边|单向)通行|"
        r"(?:上行|下行)至[^，,；;。]{1,40}",
        source,
    )
    return location, "road_segment", direction_match.group(0) if direction_match else ""


def _notice_clause_modes(text: str) -> list[str]:
    source = str(text or "")
    modes = []
    if any(word in source for word in ("机动车", "汽车", "车辆")):
        modes.append("drive")
    if any(word in source for word in ("非机动车", "自行车", "骑行")):
        modes.append("bike")
    if any(word in source for word in ("行人", "步行")):
        modes.append("walk")
    return modes


def _notice_control_clauses(text: str, published_at: str | None) -> list[dict]:
    """Extract reviewable, clause-level constraints without publishing events."""
    clauses = []
    for raw_line in str(text or "").splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        line = re.sub(r"^\s*\d+\s*[.、．]\s*", "", line).strip()
        if (
            "具体事项如下" in line or "管控如下" in line
            or re.match(r"^(?:封闭|管制|施工)(?:路段|道路|时间)\s*[:：]", line)
        ):
            continue
        line_validity = _notice_clause_validity(line, published_at)
        pieces = [piece.strip() for piece in re.split(
            r"[；;。]|(?=[，,][^，,。；]{0,25}(?:"
            r"\u6240\u6709\u8f66\u8f86\u53ef\u5c31\u8fd1\u4ece|"
            r"\u8f66\u8f86\u53ef\u5c31\u8fd1\u4ece|"
            r"\u53ef\u5c31\u8fd1\u4ece|\u53ef\u4ece))", line,
        ) if piece.strip()]
        segments = []
        for piece in pieces:
            one_way = re.search(
                r"[，,](?=[^，,]{0,30}(?:单向进出|单向通行|单向行驶))", piece,
            )
            if one_way:
                segments.extend(part.strip() for part in (
                    piece[:one_way.start()], piece[one_way.end():],
                ) if part.strip())
            else:
                segments.append(piece)
        for segment in segments:
            movement_control = any(term in segment for term in (
                "封闭", "关闭", "禁止", "限行", "单向", "单边",
                "单循环", "顺时针",
            ))
            parking_section = any(word in segment for word in ("停车地点", "停车管理"))
            explicit_movement = re.search(
                r"单向行驶|单向通行|单循环通行|顺时针单向通行|"
                r"由(?:南向北|北向南|东向西|西向东)",
                segment,
            )
            if parking_section and not explicit_movement:
                continue
            if not movement_control or (
                any(word in segment for word in ("停放", "停车"))
                and not any(term in segment for term in (
                    "通行", "驶入", "驶出", "单向", "封闭", "关闭",
                ))
            ):
                continue
            location, scope, direction_hint = _notice_clause_location(segment)
            if not location:
                continue
            segment_validity = _notice_clause_validity(segment, published_at)
            if not segment_validity["validity_windows"]:
                segment_validity = line_validity
            if not segment_validity["validity_windows"]:
                segment_validity = _relative_event_day_validity(
                    segment, text, published_at,
                )

            directional_roads = list(re.finditer(
                r"(?P<road>[\u4e00-\u9fffA-Za-z0-9·]{2,40}?(?:大道|公路|路|街))"
                r"(?P<direction>由(?:南向北|北向南|东向西|西向东))",
                segment,
            ))
            if len(directional_roads) > 1:
                for match in directional_roads:
                    clauses.append({
                        "road_hint": match.group("road"),
                        "binding_scope": "road_segment",
                        "direction_hint": match.group("direction"),
                        "action": "notice",
                        "blocked_modes": [],
                        "affected_modes": [],
                        "description": segment[:300],
                        "validity": segment_validity,
                    })
                continue

            modes = _notice_clause_modes(segment)
            action = "closure" if any(word in segment for word in (
                "封闭", "关闭", "禁止", "限行", "谢绝",
            )) else "notice"
            clauses.append({
                "road_hint": location,
                "binding_scope": scope,
                "direction_hint": direction_hint,
                "action": action,
                "blocked_modes": modes if action == "closure" else [],
                "affected_modes": modes,
                "description": segment[:300],
                "validity": segment_validity,
            })
    return clauses


def _notice_candidate_drafts(title: str, body: str, published_at: str,
                             validity: dict) -> list[dict]:
    """Combine compatible clause fields while retaining each active time window."""
    clauses = _notice_control_clauses(body, published_at)
    if not clauses:
        base = _notice_draft(title, body, validity)
        windows = validity["validity_windows"] or [{
            "valid_from": base.get("valid_from"), "valid_to": base.get("valid_to"),
        }]
        return [{**base, **window} for window in windows]
    inherited_windows = (
        validity["validity_windows"]
        if _TIME_RANGE_RE.search(body)
        else []
    )
    explicit_road = re.search(
        r"(?:封闭路段|管制路段|施工路段|封闭道路|管制道路|影响道路|涉及道路)"
        r"\s*[:：]\s*([^\n。；;]{2,160})",
        body,
    )
    grouped: dict[tuple, dict] = {}
    for clause in clauses:
        clause_validity = clause["validity"]
        windows = clause_validity["validity_windows"] or inherited_windows
        if not windows:
            windows = [{"valid_from": None, "valid_to": None}]
        for window in windows:
            key = (
                clause["action"], tuple(clause["blocked_modes"]),
                tuple(clause["affected_modes"]), clause["binding_scope"],
                clause["direction_hint"], window["valid_from"], window["valid_to"],
            )
            row = grouped.setdefault(key, {
                "event_type": clause["action"],
                "name": title[:300],
                "description_parts": [],
                "road_hints": [],
                "road_segments": [],
                "direction": "",
                "direction_hint": clause["direction_hint"],
                "binding_scope": clause["binding_scope"],
                "action": clause["action"],
                "blocked_modes": clause["blocked_modes"],
                "affected_modes": clause["affected_modes"],
                "cost_multiplier": None,
                "valid_from": window["valid_from"],
                "valid_to": window["valid_to"],
                "evidence": [],
            })
            if clause["road_hint"] and clause["road_hint"] not in row["road_hints"]:
                row["road_hints"].append(clause["road_hint"])
            row["description_parts"].append(clause["description"])
            if clause["binding_scope"] == "road_segment" and clause["road_hint"]:
                for segment in _road_segments_from_hint(clause["road_hint"]):
                    if segment not in row["road_segments"]:
                        row["road_segments"].append(segment)
            row["evidence"].append(clause["description"])
    drafts = []
    for row in grouped.values():
        road_hints = row.pop("road_hints")
        if explicit_road and len(clauses) == 1:
            road_hint = " ".join(explicit_road.group(1).split())
        else:
            road_hint = "；".join(road_hints)
        row["road_hint"] = road_hint
        row["place"] = road_hint
        row["description"] = "；".join(dict.fromkeys(row.pop("description_parts")))[:300]
        row["road_segments"] = row["road_segments"][:12]
        row["evidence"] = list(dict.fromkeys(row["evidence"]))[:10]
        drafts.append(row)
    return drafts


def _road_segment_hints(location: str) -> dict:
    """Keep explicit road endpoints from a notice as reviewable text hints."""
    pair = re.search(
        r"[（(]\s*([^()（）]{1,80}?)\s*(?:[—–－]|-|至|到|→)\s*"
        r"([^()（）]{1,80}?)\s*[）)]",
        location,
    )
    if not pair:
        pair = re.search(
            r"(?:从|由)\s*([^，,；;（）()]{1,80}?)\s*(?:至|到)\s*"
            r"([^，,；;（）()]{1,80}?)(?=路段|实行|实施|$)",
            location,
        )
    if not pair:
        return {"start_location_hint": "", "end_location_hint": ""}
    return {
        "start_location_hint": pair.group(1).strip(" ，,：:。"),
        "end_location_hint": pair.group(2).strip(" ，,：:。"),
    }


def _road_segments_from_hint(location: str) -> list[dict]:
    segments = []
    for component in re.split(r"[、，,；;]", str(location or "")):
        road_hint = " ".join(component.split()).strip()
        if not road_hint:
            continue
        endpoints = _road_segment_hints(road_hint)
        if not endpoints["start_location_hint"] and not endpoints["end_location_hint"]:
            route_parts = [
                part.strip(" ，,：:。")
                for part in re.split(r"[－—–→-]+", road_hint)
                if part.strip(" ，,：:。")
            ]
            if len(route_parts) >= 2 and "路口" in route_parts[0]:
                endpoints = {
                    "start_location_hint": route_parts[0],
                    "end_location_hint": route_parts[-1],
                }
            else:
                between = re.search(r"(.{1,60}?)(?:至|到)(.{1,60}?)(?:路段)?$", road_hint)
                if between:
                    endpoints = {
                        "start_location_hint": between.group(1).strip(" ，,：:。"),
                        "end_location_hint": between.group(2).strip(" ，,：:。"),
                    }
        segment = {"road_hint": road_hint, **endpoints}
        if segment not in segments:
            segments.append(segment)
    return segments


def _notice_draft(title: str, body: str, validity: dict) -> dict:
    """Extract only fields supported by explicit phrases in a public notice."""
    road_match = re.search(
        r"(?:封闭路段|管制路段|施工路段|封闭道路|管制道路|影响道路|涉及道路)"
        r"\s*[:：]\s*([^\n。；;]{2,160})",
        body,
    )
    road_hint = " ".join(road_match.group(1).split()) if road_match else ""
    narrative_control_lines = []
    narrative_locations = []
    control_phrase = re.compile(r"(?:实行|实施)\s*(?:道路)?交通(?:临时)?管控")
    for line in body.splitlines():
        normalized_line = " ".join(line.split())
        if not re.match(r"^\s*\d+\s*[.、．]", normalized_line):
            continue
        control_match = control_phrase.search(normalized_line)
        if not control_match:
            continue
        before_control = normalized_line[:control_match.start()]
        before_control = re.sub(r"^\s*\d+\s*[.、．]\s*", "", before_control)
        time_and_place = re.split(r"[，,]", before_control, maxsplit=1)
        if (len(time_and_place) != 2
                or not _DATE_RANGE_RE.search(time_and_place[0])):
            continue
        location = time_and_place[1].strip(" ，,：:")
        if location:
            narrative_control_lines.append(normalized_line)
            narrative_locations.append(location)
    if not road_hint and narrative_locations:
        road_hint = "；".join(narrative_locations)
    segment_locations = narrative_locations or ([road_match.group(1).strip()]
                                                 if road_match else [])
    road_segments = []
    seen_segment_locations = set()
    for location in segment_locations:
        normalized_location = " ".join(location.split())
        if not normalized_location or normalized_location in seen_segment_locations:
            continue
        seen_segment_locations.add(normalized_location)
        road_segments.extend(_road_segments_from_hint(normalized_location))
    restriction_lines = [
        " ".join(line.split()) for line in body.splitlines()
        if any(term in line for term in ("禁止", "不得", "限行", "封闭施工", "全封闭"))
    ]
    description_lines = narrative_control_lines or restriction_lines
    restriction_text = "\n".join(description_lines)
    explicit_vehicle_closure = re.search(
        r"禁止[^。；\n]{0,60}(?:机动车|车辆)[^。；\n]{0,60}(?:通行|通车|驶入)",
        body,
    )
    action = "closure" if (any(
        term in body for term in ("封闭路段", "全封闭", "禁止通行", "封闭施工")
    ) or explicit_vehicle_closure) else ""
    modes = []
    motor_vehicle_text = restriction_text.replace("非机动车", "")
    if action and "机动车" in motor_vehicle_text:
        modes.append("drive")
    if action and any(term in restriction_text for term in ("非机动车", "自行车", "骑行")):
        modes.append("bike")
    if action and any(term in restriction_text for term in ("行人", "步行")):
        modes.append("walk")
    evidence = []
    if road_hint:
        if road_match:
            evidence.append(road_match.group(0).strip())
        else:
            evidence.extend(narrative_control_lines[:5])
    evidence.extend(line for line in restriction_lines if line not in evidence)
    return {
        "event_type": action,
        "name": title[:300],
        "description": " ".join(description_lines)[:300],
        "place": road_hint,
        "road_hint": road_hint,
        "road_segments": road_segments[:12],
        "direction": "",
        "direction_hint": "",
        "validity_hint": "",
        "binding_scope": "road_segment" if road_hint else "unknown",
        "action": action,
        "blocked_modes": modes,
        "affected_modes": modes,
        "cost_multiplier": None,
        "valid_from": validity.get("valid_from"),
        "valid_to": validity.get("valid_to"),
        "evidence": evidence[:10],
    }


def fetch_notice_candidates(*, query_keyword: str | None = None,
                            source_url: str | None = None,
                            deadline_monotonic: float | None = None) -> list[dict]:
    """Read listed road notices or one direct official article URL.

    Route-time calls can pass a monotonic deadline. Every request uses the
    remaining portion of that deadline so the adapter does not start another
    page fetch after its caller's evidence budget has expired. Direct URLs are
    restricted to the same official article path and host as listed notices.
    """
    normalized_query = re.sub(r"[\W_]+", "", str(query_keyword or "").casefold())

    def fetch(url, *, article):
        if deadline_monotonic is None:
            return _fetch_public_html(url, article=article)
        return _fetch_public_html(
            url, article=article, deadline_monotonic=deadline_monotonic,
        )

    if source_url:
        notice_urls = [_validated_public_url(source_url, article=True)]
    else:
        first_page = _NoticeListParser()
        first_page.feed(fetch(LIST_URL, article=False))
        list_urls = [LIST_URL]
        for page_number, href in first_page.links:
            if page_number not in {"2", "3"}:
                continue
            url = urljoin(LIST_URL, href)
            try:
                _validated_public_url(url, article=False)
            except ClueSourceUnavailable:
                continue
            if url not in list_urls:
                list_urls.append(url)
            if len(list_urls) >= 3:
                break

        notice_urls = []
        seen = set()
        scanned_rows = 0
        for page_index, list_url in enumerate(list_urls):
            listing = first_page if page_index == 0 else _NoticeListParser()
            if page_index > 0:
                listing.feed(fetch(list_url, article=False))
            for list_title, href in listing.links:
                if not _is_road_related(list_title):
                    continue
                scanned_rows += 1
                url = urljoin(list_url, href)
                try:
                    _validated_public_url(url, article=True)
                except ClueSourceUnavailable:
                    continue
                if url not in seen:
                    seen.add(url)
                    notice_urls.append(url)
                if scanned_rows >= _MAX_LIST_ROWS_TO_SCAN:
                    break
            if scanned_rows >= _MAX_LIST_ROWS_TO_SCAN:
                break

    candidates = []
    for url in notice_urls:
        if len(candidates) >= _MAX_NOTICE_PAGES:
            break
        article = _NoticeArticleParser()
        article.feed(fetch(url, article=True))
        title = article.meta.get("articletitle", "").strip()
        if not title or not _is_road_related(title):
            continue
        body_lines = [" ".join(line.split()) for line in "".join(article.content).splitlines()]
        body = "\n".join(line for line in body_lines if line)
        if len(body) < 10:
            continue
        publisher = article.meta.get("contentsource", "").strip()
        page_text = "".join(article.page_text)
        publisher_match = re.search(r"发布单位\s*[:：]\s*([^\n]{1,80})", page_text)
        if publisher_match:
            publisher = publisher_match.group(1).strip() or publisher
        published_at = _published_at_source_text(page_text, article.meta)
        validity = _notice_validity_window(body, published_at)
        drafts = _notice_candidate_drafts(title, body, published_at, validity)
        provenance = ["武汉大学公开通知公告"]
        if publisher:
            provenance.append("发布单位：" + publisher)
        if published_at:
            provenance.append("发布日期：" + published_at)
        raw_text = "\n".join(provenance) + "\n\n" + body
        if (normalized_query
                and normalized_query not in re.sub(r"[\W_]+", "", raw_text.casefold())):
            continue
        for draft in drafts:
            window = {
                "valid_from": draft.get("valid_from"),
                "valid_to": draft.get("valid_to"),
            }
            window_draft = {**draft, **window, "source_excerpt": body[:300]}
            candidates.append({
                "kind": "official_notice",
                "summary": title[:60],
                "raw_text": raw_text[:MAX_RAW_TEXT_CHARS],
                "source_url": url,
                "source_label": "武汉大学公开通知公告" + (" / " + publisher if publisher else ""),
                "source_tags": ["whu_public_notice", "public_page", "human_review_required"],
                "reported_at": _parse_published_at(published_at),
                "valid_from": window["valid_from"],
                "valid_to": window["valid_to"],
                "draft": window_draft,
                "edge_candidates": [],
                "confidence": 0.0,
                "need_human": True,
                "status": "reviewing",
            })
    return candidates
