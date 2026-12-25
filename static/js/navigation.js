/* ========================================================================
   珞珈智行 · 实时导航引擎（navigation.js）
   高德同款"北朝上 + 指令卡 + 语音播报"沉浸导航，纯前端无额外依赖：
   · 蓝点投影到路线折线（GCJ-02 局部平面米制）→ 剩余里程 / 贴线距离
   · 偏航判定（步行20m/骑行30m/驾车35m，连续2点确认）→ 静默 /api/route 重算
   · 转向指令三级状态机：远距预报 → 临近(≤6m)动作令 → 到达(剩余≤12m)
   · 相邻 <15m 的连续拐点自动合并；地图北朝上跟随，拖拽后退出跟随
   · Wake Lock 屏幕常亮；10s 无定位回调上抛 GPS 弱网黄条
   坐标系：入参路线坐标/动作点均为 GCJ-02；GPS 推送同时带 WGS-84（重算用）
   ======================================================================== */
(function () {
    'use strict';

    // ---------- 模式参数 ----------
    var OFFROAD_M = { walk: 20, bike: 30, drive: 35 };           // 偏航阈值
    var FAR_M = { walk: 25, bike: 50, drive: 100 };             // 拐点远距预报
    var ARRIVE_FAR_M = { walk: 40, bike: 60, drive: 80 };       // 终点预报
    var VIA_FAR_M = { walk: 25, bike: 40, drive: 60 };          // 途经点预报
    var NEAR_M = 7;          // 临近动作令距离
    var ARRIVE_M = 12;       // 到达判定
    var MERGE_GAP_M = 15;    // 相邻拐点合并窗口
    var OFFROAD_CONFIRM = 2; // 至少两个时间与位置都不同的可靠偏航点
    var VIA_REACHED_M = 20;
    var VIA_REACHED_CONFIRM = 2;
    var REROUTE_COOLDOWN = 30000;
    var STALE_MS = 10000;
    var FIX_MAX_AGE_MS = 15000;
    var OFFROAD_MIN_SPACING_MS = 700;
    var MODE_SPEED_MS = { walk: 1.25, bike: 3.9, drive: 6.9 };

    // action → {中文口令, 箭头角度(北朝上顺时针), 图标类型}
    var ACTIONS = {
        depart:        { verb: '出发', angle: 0, icon: 'arrow' },
        straight:      { verb: '继续直行', angle: 0, icon: 'arrow' },
        slight_left:   { verb: '稍向左转', angle: -30, icon: 'arrow' },
        left:          { verb: '左转', angle: -90, icon: 'arrow' },
        sharp_left:    { verb: '急向左转', angle: -135, icon: 'arrow' },
        slight_right:  { verb: '稍向右转', angle: 30, icon: 'arrow' },
        right:         { verb: '右转', angle: 90, icon: 'arrow' },
        sharp_right:   { verb: '急向右转', angle: 135, icon: 'arrow' },
        uturn:         { verb: '掉头', angle: 180, icon: 'arrow' },
        via:           { verb: '到达途经点', angle: 0, icon: 'via' },
        arrive:        { verb: '到达终点', angle: 0, icon: 'arrive' },
    };

    var nav = null;
    var gpsTimer = null;

    function haversine(lat1, lng1, lat2, lng2) {
        var R = 6371000;
        var toRad = Math.PI / 180;
        var dLat = (lat2 - lat1) * toRad;
        var dLng = (lng2 - lng1) * toRad;
        var a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
            Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) *
            Math.sin(dLng / 2) * Math.sin(dLng / 2);
        return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
    }

    function humanDist(m) {
        if (m < 15) return '马上';
        if (m < 100) return Math.round(m / 5) * 5 + ' 米';
        if (m < 1000) return Math.round(m / 10) * 10 + ' 米';
        return (m / 1000).toFixed(1) + ' 公里';
    }

    // 最短角差（a-b 归一到 -180..180]，任意实数输入安全）
    function angDiff(a, b) {
        return (((a - b) % 360) + 540) % 360 - 180;
    }

    // 所在路段的方位角（0=北, 90=东；pts 为米制平面坐标 x=东 y=北）
    function segBearingAt(geo, segIdx) {
        if (!geo || !geo.pts || segIdx == null) return null;
        var i = Math.max(0, Math.min(geo.pts.length - 2, segIdx));
        var dx = geo.pts[i + 1].x - geo.pts[i].x;
        var dy = geo.pts[i + 1].y - geo.pts[i].y;
        if (Math.sqrt(dx * dx + dy * dy) < 2) return null;  // 过短路段方向不可信
        return (Math.atan2(dx, dy) * 180 / Math.PI + 360) % 360;
    }

    // ---------- 路线几何 ----------
    function buildGeometry(coords) {
        if (!coords || coords.length < 2) return null;
        var lat0 = coords[0].lat;
        var mPerLng = 111320 * Math.cos(lat0 * Math.PI / 180);
        var mPerLat = 111320;
        var pts = coords.map(function (c) {
            return { x: (c.lng - coords[0].lng) * mPerLng, y: (c.lat - lat0) * mPerLat, lng: c.lng, lat: c.lat };
        });
        var cum = [0];
        for (var i = 1; i < pts.length; i++) {
            var dx = pts[i].x - pts[i - 1].x, dy = pts[i].y - pts[i - 1].y;
            cum.push(cum[i - 1] + Math.sqrt(dx * dx + dy * dy));
        }
        return { pts: pts, cum: cum, total: cum[cum.length - 1], mPerLng: mPerLng, mPerLat: mPerLat, origin: coords[0] };
    }

    function projectCandidates(geo, lng, lat, accuracy) {
        var px = (lng - geo.origin.lng) * geo.mPerLng;
        var py = (lat - geo.origin.lat) * geo.mPerLat;
        var candidates = [];
        for (var i = 0; i < geo.pts.length - 1; i++) {
            var a = geo.pts[i], b = geo.pts[i + 1];
            var dx = b.x - a.x, dy = b.y - a.y;
            var len2 = dx * dx + dy * dy || 1e-9;
            var t = Math.max(0, Math.min(1, ((px - a.x) * dx + (py - a.y) * dy) / len2));
            var jx = a.x + dx * t, jy = a.y + dy * t;
            var cross = Math.hypot(px - jx, py - jy);
            candidates.push({
                progress: geo.cum[i] + t * (geo.cum[i + 1] - geo.cum[i]),
                cross: cross, t: t, seg: i, lng: lng, lat: lat,
                bearing: (Math.atan2(dx, dy) * 180 / Math.PI + 360) % 360,
            });
        }
        candidates.sort(function (a, b) { return a.cross - b.cross; });
        if (!candidates.length) return [];
        var radius = Math.max(80, Math.min(180, (Number(accuracy) || 0) * 3));
        var close = candidates.filter(function (candidate) { return candidate.cross <= radius; }).slice(0, 8);
        return close.length ? close : [candidates[0]];
    }

    function matchRouteFix(navState, loc, timestamp) {
        var accuracy = Number(loc.accuracy) || 0;
        var candidates = projectCandidates(navState.geo, loc.gcjLng, loc.gcjLat, accuracy);
        if (!candidates.length) return null;

        var previousLayer = navState.matchHistory.length
            ? navState.matchHistory[navState.matchHistory.length - 1] : null;
        var currentFix = {
            lng: Number(loc.gcjLng), lat: Number(loc.gcjLat),
            accuracy: accuracy, timestamp: timestamp,
        };
        var emissionSigma = Math.max(4, Math.min(45, accuracy > 0 ? accuracy / 1.5 : 25));

        candidates.forEach(function (candidate) {
            var emission = (candidate.cross / emissionSigma) * (candidate.cross / emissionSigma) * 0.5;
            var bestScore = emission;
            if (previousLayer) {
                var elapsed = (timestamp - previousLayer.fix.timestamp) / 1000;
                var observed = haversine(previousLayer.fix.lat, previousLayer.fix.lng,
                    currentFix.lat, currentFix.lng);
                var sensorHeading = Number(loc.heading);
                var moving = Number(loc.speed) >= 0.8 && isFinite(sensorHeading);
                var transitionBest = Infinity;
                previousLayer.candidates.forEach(function (previous) {
                    var routeDelta = candidate.progress - previous.progress;
                    var backwards = routeDelta < -Math.max(4, accuracy * 0.5)
                        ? 3 + Math.abs(routeDelta) / Math.max(8, accuracy) : 0;
                    var expected = Math.max(0, routeDelta);
                    var tolerance = Math.max(10, accuracy + previousLayer.fix.accuracy + observed * 0.2);
                    var movement = Math.min(24, Math.abs(expected - observed) / tolerance);
                    var headingCost = 0;
                    if (moving && observed > 3) {
                        var angle = Math.abs(angDiff(candidate.bearing, sensorHeading));
                        if (angle > 65) headingCost = Math.min(5, (angle - 65) / 16);
                    }
                    var elapsedCost = elapsed > 20 ? Math.min(3, (elapsed - 20) / 10) : 0;
                    transitionBest = Math.min(transitionBest,
                        previous.score + backwards + movement + headingCost + elapsedCost);
                });
                bestScore += transitionBest;
            }
            candidate.score = bestScore;
        });

        var minimum = Math.min.apply(null, candidates.map(function (candidate) { return candidate.score; }));
        candidates.forEach(function (candidate) { candidate.score -= minimum; });
        candidates.sort(function (a, b) { return a.score - b.score; });
        navState.matchHistory.push({ fix: currentFix, candidates: candidates });
        if (navState.matchHistory.length > 5) navState.matchHistory.shift();
        return candidates[0];
    }

    function countDistinctOffRouteFix(navState, loc, timestamp, crossTrack, threshold) {
        var accuracy = Number(loc.accuracy) || 0;
        if (!accuracy || accuracy > 65 || crossTrack <= threshold
                || !isFinite(Number(loc.lng)) || !isFinite(Number(loc.lat))) {
            navState.offRouteFixes = [];
            return 0;
        }
        var point = { lng: Number(loc.lng), lat: Number(loc.lat), timestamp: timestamp };
        var previous = navState.offRouteFixes[navState.offRouteFixes.length - 1];
        if (previous) {
            if (timestamp - previous.timestamp < OFFROAD_MIN_SPACING_MS) return navState.offRouteFixes.length;
            var movement = haversine(previous.lat, previous.lng, point.lat, point.lng);
            if (movement < Math.max(5, Math.min(accuracy * 0.5, 8))) return navState.offRouteFixes.length;
        }
        navState.offRouteFixes.push(point);
        if (navState.offRouteFixes.length > OFFROAD_CONFIRM) navState.offRouteFixes.shift();
        return navState.offRouteFixes.length;
    }

    // ---------- 指令列表预处理（合并相邻 <15m 拐点） ----------
    function buildManeuvers(steps) {
        var list = (steps || []).map(function (s) {
            return Object.assign({}, s, { spokeFar: false, spokeNear: false, absorbed: false });
        });
        for (var i = 0; i < list.length - 1; i++) {
            var cur = list[i], nxt = list[i + 1];
            // 当前是拐点、下一条也是动作点（拐点/途经），间距过小 → 合并掉前者
            if (cur.type === 'turn' && (nxt.type === 'turn' || nxt.type === 'via') &&
                (nxt.cumulative_m - cur.cumulative_m) < MERGE_GAP_M) {
                cur.absorbed = true;
            }
        }
        return list;
    }

    function nextManeuver(navState, progress) {
        for (var i = 0; i < navState.maneuvers.length; i++) {
            var m = navState.maneuvers[i];
            if (m.absorbed) continue;
            if (m.cumulative_m - progress > -NEAR_M) {
                // depart 与第一拐点同点：拐点进入远距预报窗口后 depart 让位，
                // 否则第一条转向指令会被 depart 永久遮蔽（同 cumulative）
                if (m.type === 'depart') {
                    for (var j = i + 1; j < navState.maneuvers.length; j++) {
                        var n = navState.maneuvers[j];
                        if (n.absorbed) continue;
                        if (n.type === 'arrive') break;
                        if ((n.cumulative_m - m.cumulative_m) <= NEAR_M &&
                            (n.cumulative_m - progress) <= (FAR_M[navState.mode] || FAR_M.walk)) {
                            return { m: n, idx: j };
                        }
                        break;
                    }
                }
                return { m: m, idx: i };
            }
        }
        return null;
    }

    // ---------- 地图箭头标记（北朝上，箭头随 heading 旋转） ----------
    var ARROW_HTML = ''
        + '<div class="nav-arrow-marker" data-heading="0">'
        + '<svg width="30" height="30" viewBox="0 0 24 24">'
        + '<path d="M12 2 L17 20 L12 16 L7 20 Z"></path></svg></div>';

    function ensureArrowMarker(navState, gcjLat, gcjLng) {
        var map = navState.map;
        if (!navState.arrow) {
            navState.arrow = L.marker([gcjLat, gcjLng], {
                icon: L.divIcon({
                    className: 'nav-arrow-icon',
                    html: ARROW_HTML,
                    iconSize: [30, 30],
                    iconAnchor: [15, 15],
                }),
                interactive: false,
                zIndexOffset: 2000,
            }).addTo(map);
        } else {
            navState.arrow.setLatLng([gcjLat, gcjLng]);
        }
    }

    function setArrowHeading(navState, deg) {
        if (!navState.arrow) return;
        var el = navState.arrow.getElement && navState.arrow.getElement();
        if (el) {
            var inner = el.querySelector('.nav-arrow-marker');
            if (inner) {
                inner.setAttribute('data-heading', Math.round(deg));
                inner.style.transform = 'rotate(' + deg + 'deg)';
            }
        }
    }

    // ---------- Wake Lock（浏览器 Screen Wake Lock；APK 内走原生常亮桥） ----------
    function acquireWake(navState) {
        if (window.WhuWalkerScreen && typeof window.WhuWalkerScreen.setKeepScreenOn === 'function') {
            try { window.WhuWalkerScreen.setKeepScreenOn(true); } catch (e) { /* ignore */ }
        }
        if (!('wakeLock' in navigator)) return;
        navigator.wakeLock.request('screen').then(function (wl) {
            navState.wakeLock = wl;
            wl.addEventListener('release', function () { navState.wakeLock = null; });
        }).catch(function () { /* 不支持/拒绝时静默 */ });
    }
    function onVisibility() {
        if (nav && !nav.arrived && document.visibilityState === 'visible') acquireWake(nav);
    }

    // ---------- 对外状态回调 ----------
    function emitCard(navState, m, distTo, remaining, speed) {
        var info = ACTIONS[m.action] || ACTIONS.straight;
        var sub = '';
        var main;
        if (m.type === 'arrive') {
            main = '到达终点' + (navState.endName ? ' · ' + navState.endName : '');
        } else if (m.type === 'via') {
            main = m.text || '到达途经点';
        } else if (m.type === 'depart') {
            main = '沿' + (m.road_name || '道路') + '前行';
        } else if (info.verb === '继续直行') {
            main = '继续直行';
            if (m.next_road_name) sub = '进入' + m.next_road_name;
        } else {
            main = info.verb;
            if (m.next_road_name) sub = '进入' + m.next_road_name;
        }
        var distText = '';
        if (m.type !== 'arrive') distText = humanDist(Math.max(0, distTo));
        navState._cb.onCard({
            icon: info.icon,
            angle: info.angle,
            main: main,
            sub: sub,
            maneuverDist: distText,
            remainingM: Math.max(0, Math.round(remaining)),
            remainingText: humanDist(Math.max(0, remaining)),
            remainingMin: Math.max(1, Math.round(remaining / speed / 60)),
            roadName: m.road_name || '',
        });
    }

    function updateConfirmedViaPoints(navState, loc) {
        if (navState.request && navState.request.route_kind === 'multimodal') {
            navState.viaConfirmCount = 0;
            return;
        }
        var vias = navState.maneuvers.filter(function (m) { return m.type === 'via'; });
        if (navState.completedViaCount >= vias.length) {
            navState.viaConfirmCount = 0;
            return;
        }
        var accuracy = Number(loc.accuracy || 0);
        var point = vias[navState.completedViaCount].point;
        if (!point || point.lng == null || point.lat == null
                || accuracy <= 0 || accuracy > VIA_REACHED_M) {
            navState.viaConfirmCount = 0;
            return;
        }
        if (haversine(loc.gcjLat, loc.gcjLng, point.lat, point.lng) <= VIA_REACHED_M) {
            navState.viaConfirmCount += 1;
            if (navState.viaConfirmCount >= VIA_REACHED_CONFIRM) {
                navState.completedViaCount += 1;
                navState.viaConfirmCount = 0;
            }
        } else {
            navState.viaConfirmCount = 0;
        }
    }

    // ---------- 偏航自动重算与语音状态反馈 ----------
    function reroute(navState, fix) {
        if (navState.rerouting) return;
        if (!navState.request || !navState.request.end) return;
        if (Date.now() - navState.lastRerouteAt < REROUTE_COOLDOWN) return;
        if (fix.lng == null || fix.lat == null
                || !isFinite(Number(fix.lng)) || !isFinite(Number(fix.lat))) {
            if (navState._cb.onToast) navState._cb.onToast('无法获取准确位置，路线未更新');
            return;
        }
        navState.rerouting = true;
        navState.lastRerouteAt = Date.now();
        if (navState._cb.onToast) navState._cb.onToast('已偏航，正在重新规划');
        if (window.WhuWalkerVoiceOutput && !window.WhuWalkerVoiceOutput.isMuted()) {
            window.WhuWalkerVoiceOutput.speak('已偏离路线，正在重新规划', { priority: 'critical' });
        }

        var requestRouteId = navState.request.route_id || null;
        var start = {
            type: 'coord',
            coordinates: { lng: Number(fix.lng), lat: Number(fix.lat) },
            name: '我的位置',
        };
        var hasRouteState = navState.request.schema_version === 1 && requestRouteId;
        var body = hasRouteState ? {
            route_state: navState.request,
            change: { navigation_progress: {
                start: start,
                completed_via_count: navState.completedViaCount,
                current_leg_index: navState.legIdx || 0,
            } },
        } : {
            task_type: 'path_planning',
            start: start,
            end: navState.request.end,
            constraints: navState.request.constraints || {},
            weights: navState.request.weights || null,
            travel_mode: navState.mode,
        };
        fetch(hasRouteState ? '/api/route/replan' : '/api/route', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        }).then(function (r) { return r.json().then(function (j) { return { ok: r.ok, j: j }; }); })
            .then(function (res) {
                navState.rerouting = false;
                if (!nav || navState !== nav || navState.arrived
                        || (requestRouteId && navState.request.route_id !== requestRouteId)) return;
                if (!res.ok || !res.j || !res.j.data || !(res.j.data.recommended || []).length) {
                    if (navState._cb.onToast) navState._cb.onToast('重算失败，将继续按原路线导航');
                    if (window.WhuWalkerVoiceOutput && !window.WhuWalkerVoiceOutput.isMuted()) {
                        window.WhuWalkerVoiceOutput.speak('路线重算失败，请按屏幕提示继续', { priority: 'high' });
                    }
                    return;
                }
                var data = res.j.data;
                if (hasRouteState && (!data.route_state || !data.route_state.route_id
                        || !data.route_state.start || data.route_state.start.name !== '我的位置')) {
                    if (navState._cb.onToast) navState._cb.onToast('重算结果未保留当前行程，继续按原路线导航');
                    if (window.WhuWalkerVoiceOutput && !window.WhuWalkerVoiceOutput.isMuted()) {
                        window.WhuWalkerVoiceOutput.speak('路线更新未通过核验，继续按原路线导航', { priority: 'high' });
                    }
                    return;
                }
                navState.request = data.route_state || Object.assign({}, navState.request, { start: start });
                applyRoute(navState, data);
                if (navState._cb.onRouteState && data.route_state) {
                    navState._cb.onRouteState(data.route_state);
                }
                if (navState._cb.renderRoute) navState._cb.renderRoute(data);
                if (window.WhuWalkerVoiceOutput && !window.WhuWalkerVoiceOutput.isMuted()) {
                    window.WhuWalkerVoiceOutput.speak('已为您重新规划路线', { priority: 'urgent' });
                }
                if (navState._cb.onToast) navState._cb.onToast('路线已更新');
            })
            .catch(function () {
                navState.rerouting = false;
                if (nav && navState === nav && navState._cb.onToast) {
                    navState._cb.onToast('网络异常，暂时无法重新规划');
                    if (window.WhuWalkerVoiceOutput && !window.WhuWalkerVoiceOutput.isMuted()) {
                        window.WhuWalkerVoiceOutput.speak('网络异常，暂时无法重算路线', { priority: 'high' });
                    }
                }
            });
    }

    // 用新路线数据重建几何/指令（偏航重算、导航中换交通方式/新查询共用）
    function applyRoute(navState, routeData) {
        var geo = buildGeometry(routeData.recommended || []);
        if (!geo) return;
        var nextRouteId = routeData.route_state && routeData.route_state.route_id;
        if (nextRouteId && nextRouteId !== navState.routeId) {
            navState.routeId = nextRouteId;
            navState.conditionalWindowLastCheckAt = 0;
            navState.conditionalWindowLastKey = '';
            navState.conditionalWindowAssessment = null;
        }
        navState.geo = geo;
        navState.maneuvers = buildManeuvers(routeData.steps || []);
        navState.mode = (routeData.mode || navState.mode);
        navState.offCount = 0;
        navState.progress = 0;
        navState.lastProjection = null;
        navState.matchHistory = [];
        navState.offRouteFixes = [];
        navState.lastProjTs = 0;
        navState.lastProgress = 0;
        navState.completedViaCount = 0;
        navState.viaConfirmCount = 0;
        navState.speed = MODE_SPEED_MS[navState.mode] || MODE_SPEED_MS.walk;
        if (routeData.end && routeData.end.name) navState.endName = routeData.end.name;
        // 多模态路径：保存 legs 以便跨段切换 mode（每段 mode 不同，影响速度/偏航阈值）
        setLegState(navState, routeData);
    }

    function conditionalSnapshot(navState) {
        var policy = navState && navState.conditionalPolicy;
        var cutoff = policy ? Number(policy.observation_cutoff_after_start_s) : 0;
        var elapsed = navState ? Math.max(0, (Date.now() - navState.conditionalStartedAt) / 1000) : 0;
        return {
            active: !!(policy && policy.status === 'ready'),
            locked: !!(navState && navState.conditionalLocked),
            pending: !!(navState && navState.conditionalSelectionPending),
            outcome: navState ? navState.conditionalResolvedOutcome : null,
            routeLabel: navState ? navState.conditionalRouteLabel : null,
            cutoffRemainingS: Number.isFinite(cutoff) ? Math.max(0, cutoff - elapsed) : 0,
            requiresPredepartureCheck: !!(policy && Number(policy.shared_prefix_edge_count) === 0),
            timeWindowAssessment: navState ? navState.conditionalWindowAssessment || null : null,
        };
    }

    function conditionalWindowRouteIds(policy) {
        var options = policy && policy.route_options || {};
        var fallback = options[policy && policy.fallback_label];
        var openBranch = (policy && Array.isArray(policy.branches) ? policy.branches : []).find(
            function (branch) { return branch && branch.observation_outcome === 'verified_open'; }
        );
        var open = openBranch && options[openBranch.route_label || openBranch.label];
        var fallbackId = fallback && fallback.route_state && fallback.route_state.route_id;
        var openId = open && open.route_state && open.route_state.route_id;
        return {
            fallback: typeof fallbackId === 'string' && fallbackId ? fallbackId : null,
            open: typeof openId === 'string' && openId ? openId : null,
        };
    }

    function reassessConditionalWindow(navState, force) {
        var policy = navState && navState.conditionalPolicy;
        var initial = policy && policy.evidence_basis
            && policy.evidence_basis.time_window_assessment;
        if (!policy || !initial || !Array.isArray(initial.candidate_edge_windows)) return false;
        if (navState.conditionalSelectionPending) return false;
        if (navState.conditionalLocked && navState.conditionalResolvedOutcome !== 'verified_open') {
            return false;
        }
        var routeIds = conditionalWindowRouteIds(policy);
        if ((!routeIds.fallback && !routeIds.open)
                || (navState.routeId !== routeIds.fallback && navState.routeId !== routeIds.open)) return false;

        var nowMs = Date.now();
        if (!force && nowMs - Number(navState.conditionalWindowLastCheckAt || 0) < 30000) return false;
        navState.conditionalWindowLastCheckAt = nowMs;
        var current = navState.lastProjection;
        var fresh = nowMs - Number(navState.lastFixAt || 0) <= STALE_MS;
        var reliable = current && Number(navState.lastFixAccuracy) > 0
            && Number(navState.lastFixAccuracy) <= 35
            && current.cross <= Math.max(25, Number(navState.lastFixAccuracy) * 2);
        var result = {
            status: 'position_unavailable',
            eta_is_estimate: true,
            field_truth_verified: false,
            recheck_required_after_delay_or_deviation: true,
            candidate_edge_windows: [],
        };
        if (!fresh || !reliable || !Number.isFinite(Number(current && current.progress))) {
            result.reason = 'position_not_fresh_or_reliable';
        } else {
            var startValue = initial.window_start == null ? null : Date.parse(initial.window_start) / 1000;
            var endValue = initial.window_end == null ? null : Date.parse(initial.window_end) / 1000;
            if ((startValue != null && !Number.isFinite(startValue))
                    || (endValue != null && !Number.isFinite(endValue))) {
                result.status = 'window_unavailable';
                result.reason = 'invalid_clue_window';
            } else if (startValue == null && endValue == null) {
                result.status = 'unbounded_window';
                result.window_start = initial.window_start || null;
                result.window_end = initial.window_end || null;
            } else {
                var speed = Number(navState.speed);
                var typical = MODE_SPEED_MS[navState.mode] || MODE_SPEED_MS.walk;
                if (!Number.isFinite(speed) || speed < typical * 0.25 || speed > typical * 2) {
                    speed = typical;
                }
                var progress = Number(current.progress);
                var nowEpoch = nowMs / 1000;
                var windows = [];
                var passed = 0;
                initial.candidate_edge_windows.forEach(function (planned) {
                    var startDistance = Number(planned.distance_from_route_start_m);
                    var edgeDistance = Number(planned.distance_m);
                    if (!Number.isFinite(startDistance) || !Number.isFinite(edgeDistance)
                            || startDistance < 0 || edgeDistance < 0) return;
                    var edgeEnd = startDistance + edgeDistance;
                    if (progress > edgeEnd + 8) {
                        passed += 1;
                        return;
                    }
                    var remainingEntry = Math.max(0, startDistance - progress);
                    var remainingExit = Math.max(remainingEntry, edgeEnd - progress);
                    var entryEpoch = nowEpoch + remainingEntry / speed;
                    var exitEpoch = nowEpoch + remainingExit / speed;
                    var overlaps = (startValue == null || exitEpoch >= startValue)
                        && (endValue == null || entryEpoch < endValue);
                    windows.push({
                        edge: planned.edge,
                        estimated_entry_epoch: entryEpoch,
                        estimated_exit_epoch: exitEpoch,
                        estimated_entry: new Date(entryEpoch * 1000).toISOString(),
                        estimated_exit: new Date(exitEpoch * 1000).toISOString(),
                        overlaps_clue_window: overlaps,
                    });
                });
                result.window_start = initial.window_start || null;
                result.window_end = initial.window_end || null;
                result.candidate_edge_windows = windows;
                if (windows.length) {
                    result.status = windows.some(function (item) { return item.overlaps_clue_window; })
                        ? 'estimated_overlap' : 'estimated_no_overlap';
                } else {
                    result.status = passed ? 'candidate_edge_passed' : 'no_remaining_candidate_edge';
                }
            }
        }
        var key = result.status + ':' + result.candidate_edge_windows.map(function (item) {
            return String(item.edge) + ':' + Math.floor(item.estimated_entry_epoch / 30)
                + ':' + Math.floor(item.estimated_exit_epoch / 30);
        }).join('|');
        if (key === navState.conditionalWindowLastKey) return false;
        navState.conditionalWindowLastKey = key;
        navState.conditionalWindowAssessment = result;
        notifyConditionalState(navState);
        return true;
    }

    function activeConditionalPolicy(routeData) {
        var policy = routeData && routeData.conditional_execution_policy;
        if (!policy || policy.status !== 'ready') return null;
        var schedule = policy.verification_schedule;
        if (!schedule || policy.selected_outcome
                || ['scheduled', 'manual_optional', 'predeparture_only']
                    .indexOf(schedule.status) >= 0) return policy;
        return null;
    }

    function notifyConditionalState(navState) {
        if (navState && navState._cb.onConditionalStateChange) {
            navState._cb.onConditionalStateChange(conditionalSnapshot(navState));
        }
    }

    function expireConditionalPolicy(navState, reason) {
        if (!navState || !navState.conditionalPolicy || navState.conditionalLocked) return false;
        var policy = navState.conditionalPolicy;
        var attemptedOutcome = navState.conditionalPendingOutcome || null;
        navState.conditionalSelectionPending = false;
        navState.conditionalPendingOutcome = null;
        navState.conditionalLocked = true;
        navState.conditionalResolvedOutcome = 'unknown';
        navState.conditionalRouteLabel = policy.fallback_label;
        if (navState._cb.onConditionalExpired) {
            navState._cb.onConditionalExpired({
                outcome: 'unknown', routeLabel: policy.fallback_label,
                reason: reason || 'cutoff_reached',
                attemptedOutcome: attemptedOutcome,
            });
        }
        if (window.WhuWalkerVoiceOutput && !window.WhuWalkerVoiceOutput.isMuted()) {
            window.WhuWalkerVoiceOutput.speak(
                '尚未在分岔点前核实道路情况，继续走保底路线', { priority: 'high' }
            );
        }
        if (navState._cb.onToast) navState._cb.onToast('查证时间已过，继续沿保底路线导航');
        notifyConditionalState(navState);
        return true;
    }

    function conditionalSelectionStillSafe(navState) {
        if (!navState || !navState.conditionalPolicy || navState.conditionalLocked
                || !navState.conditionalSelectionPending) return false;
        var policy = navState.conditionalPolicy;
        var cutoffS = Number(policy.observation_cutoff_after_start_s);
        var elapsedS = (Date.now() - navState.conditionalStartedAt) / 1000;
        var prefixDistance = Number(policy.shared_prefix_distance_m);
        var progress = Number(navState.lastProjection && navState.lastProjection.progress);
        var guardM = Math.max(8, Math.min(18, prefixDistance * 0.05));
        var positionFresh = navState.lastFixWgs && Date.now() - navState.lastFixAt <= STALE_MS;
        var projectedReliably = navState.lastProjection && navState.lastFixAccuracy > 0
            && navState.lastFixAccuracy <= 35
            && navState.lastProjection.cross <= Math.max(25, navState.lastFixAccuracy * 2);
        return Number.isFinite(cutoffS) && cutoffS > elapsedS
            && Number.isFinite(prefixDistance) && prefixDistance > 0
            && Number.isFinite(progress) && progress < prefixDistance - guardM
            && !!positionFresh && !!projectedReliably;
    }

    function requestConditionalBranch(navState, route, routeLabel, outcome, token) {
        var routeState = route && route.route_state;
        var fix = navState && navState.lastFixWgs;
        var policy = navState && navState.conditionalPolicy;
        if (!routeState || !fix || typeof fetch !== 'function' || !token
                || !policy || !policy.branch_token_base_route_id) {
            return Promise.reject(new Error('conditional route request is unavailable'));
        }
        return fetch('/api/route/replan', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                route_state: routeState,
                conditional_branch: {
                    outcome: outcome,
                    base_route_id: policy.branch_token_base_route_id,
                    token: token,
                },
                change: { navigation_progress: {
                    start: {
                        type: 'coord',
                        coordinates: { lng: Number(fix.lng), lat: Number(fix.lat) },
                        name: '我的位置',
                    },
                    completed_via_count: navState.completedViaCount || 0,
                    current_leg_index: navState.legIdx || 0,
                } },
            }),
        }).then(function (response) {
            return response.json().then(function (body) {
                var data = body && body.data;
                if (!response.ok || !data || !data.route_state
                        || !Array.isArray(data.recommended) || data.recommended.length < 2
                        || !data.route_state.start || data.route_state.start.name !== '我的位置') {
                    throw new Error((body && body.error && body.error.message)
                        || '条件路线未通过服务端重规划核验');
                }
                if (nav !== navState || navState.arrived
                        || !conditionalSelectionStillSafe(navState)) {
                    throw new Error('查证结果到达时已越过安全切换窗口');
                }
                var observation = {
                    source: 'manual_user_report',
                    outcome: outcome,
                    reported_at_client_epoch: Date.now() / 1000,
                    initial_data_version: routeState.data_version || null,
                    initial_road_condition_version: routeState.road_condition_version || null,
                    replanned_data_version: data.route_state.data_version || null,
                    replanned_road_condition_version: data.route_state.road_condition_version || null,
                    truth_status: 'user_report_not_independently_verified',
                };
                navState.conditionalSelectionPending = false;
                navState.conditionalPendingOutcome = null;
                navState.conditionalLocked = true;
                navState.conditionalResolvedOutcome = outcome;
                navState.conditionalRouteLabel = routeLabel;
                if (navState._cb.onConditionalChoice) {
                    navState._cb.onConditionalChoice(data, outcome, routeLabel, observation);
                } else {
                    applyRoute(navState, data);
                }
                notifyConditionalState(navState);
                var message = outcome === 'verified_open'
                    ? '已收到你的现场可通行报告；服务端已重新核验路线并切换分支'
                    : '已收到你的现场绕行报告；服务端已重新核验路线并切换分支';
                if (navState._cb.onToast) navState._cb.onToast(message);
                return data;
            });
        });
    }

    function conditionalCutoffReached(navState, progress) {
        var policy = navState && navState.conditionalPolicy;
        if (!policy || navState.conditionalLocked) return false;
        var cutoffS = Number(policy.observation_cutoff_after_start_s);
        if (!Number.isFinite(cutoffS) || cutoffS <= 0
                || (Date.now() - navState.conditionalStartedAt) / 1000 >= cutoffS) return true;
        var prefixDistance = Number(policy.shared_prefix_distance_m);
        if (!Number.isFinite(prefixDistance) || prefixDistance <= 0) return true;
        var guardM = Math.max(8, Math.min(18, prefixDistance * 0.05));
        return Number.isFinite(Number(progress)) && Number(progress) >= prefixDistance - guardM;
    }

    // ---------- GPS 推送（app.js 蓝点更新时调用） ----------
    function onFix(loc) {
        if (!nav || nav.arrived || !loc) return;
        var timestamp = Number(loc.timestamp);
        if (!isFinite(timestamp) || timestamp <= 0) timestamp = Date.now();
        if (timestamp > Date.now() + 5000 || Date.now() - timestamp > FIX_MAX_AGE_MS) {
            if (nav._cb.onGps) nav._cb.onGps(true);
            return;
        }
        if (nav.lastFixTimestamp != null && timestamp <= nav.lastFixTimestamp) return;
        var gcjLng = loc.gcjLng, gcjLat = loc.gcjLat;
        if (gcjLng == null || gcjLat == null) return;
        nav.lastFixAt = Date.now();
        nav.lastFixTimestamp = timestamp;
        if (nav._cb.onGps) nav._cb.onGps(false);

        if (isFinite(Number(loc.lng)) && isFinite(Number(loc.lat))) {
            nav.lastFixWgs = { lng: Number(loc.lng), lat: Number(loc.lat), timestamp: timestamp };
        }
        nav.lastFixAccuracy = Number(loc.accuracy) || 0;
        var proj = matchRouteFix(nav, loc, timestamp);
        if (!proj) return;
        updateConfirmedViaPoints(nav, loc);

        // 速度 EMA（沿线进度增量 / 时间）
        var nowMs = Date.now();
        if (nav.lastProjTs && proj.progress > nav.lastProgress - 5) {
            var dt = (nowMs - nav.lastProjTs) / 1000;
            if (dt > 0.5 && dt < 6) {
                var v = (proj.progress - nav.lastProgress) / dt;
                // 静止或定位抖动不能作为行进速度，否则 ETA 会无限增长。
                var typical = MODE_SPEED_MS[nav.mode] || MODE_SPEED_MS.walk;
                if (v >= typical * 0.4 && v <= typical * 2) {
                    nav.speed = nav.speed * 0.6 + v * 0.4;
                }
            }
        }
        nav.lastProjTs = nowMs;
        nav.lastProgress = proj.progress;
        nav.lastProjection = proj;
        if (conditionalCutoffReached(nav, proj.progress)) {
            expireConditionalPolicy(nav, 'shared_prefix_cutoff_reached');
        }
        reassessConditionalWindow(nav, false);
        if (nav._cb.onProgress) {
            var a = nav.geo.pts[proj.seg], b = nav.geo.pts[proj.seg + 1];
            var remainingPath = [{
                lat: a.lat + (b.lat - a.lat) * proj.t,
                lng: a.lng + (b.lng - a.lng) * proj.t,
            }];
            for (var p = proj.seg + 1; p < nav.geo.pts.length; p++) {
                remainingPath.push({ lat: nav.geo.pts[p].lat, lng: nav.geo.pts[p].lng });
            }
            nav._cb.onProgress(remainingPath);
        }

        // 航向决策：
        //   A) 沿线行进中（贴线≤30m 且在移动）→ 箭头吸附到所在路段方位角，
        //      顺路即贴路，彻底消除罗盘磁偏/噪声带来的方向偏差；
        //      与设备航向夹角>100°（逆行/掉头中）不吸附，显示真实朝向
        //   B) 其余情况用设备航向（原生融合罗盘+GPS bearing / 浏览器 coords.heading）
        //   C) 无传感器时相邻点位移≥3m 用 atan2 推算兜底
        var deviceHeading = (loc.heading != null && isFinite(loc.heading)) ? loc.heading : null;
        var targetHeading = null;
        var snapAlpha = 0.5;
        var moving = (loc.speed != null && isFinite(loc.speed)) ? loc.speed >= 0.5
                   : (nav.lastProjTs > 0 && nav.speed >= 0.5);
        var onRoute = proj.cross <= 30 && proj.progress > 2 && proj.progress < nav.geo.total - 2;
        if (onRoute && moving) {
            var segBear = segBearingAt(nav.geo, proj.seg);
            if (segBear != null &&
                (deviceHeading == null || Math.abs(angDiff(segBear, deviceHeading)) <= 100)) {
                targetHeading = segBear;
                snapAlpha = 0.55;
            }
        }
        if (targetHeading == null && deviceHeading != null) targetHeading = deviceHeading;

        if (targetHeading != null) {
            if (nav.heading == null) {
                nav.heading = targetHeading;  // 首次直接采用，避免从北慢慢转过去
            } else {
                // 角度最短路径低通：抑制抖动，同时 0.5s 一次的更新下转向跟手
                var dh = angDiff(targetHeading, nav.heading);
                nav.heading = (nav.heading + dh * snapAlpha + 360) % 360;
            }
        } else if (nav.lastFixGcj) {
            var moved = haversine(nav.lastFixGcj.lat, nav.lastFixGcj.lng, gcjLat, gcjLng);
            if (moved >= 3) {
                var h = Math.atan2(
                    gcjLng - nav.lastFixGcj.lng,
                    gcjLat - nav.lastFixGcj.lat
                ) * 180 / Math.PI;  // 0=北, 90=东
                nav.heading = (h + 360) % 360;
            }
        }
        nav.lastFixGcj = { lng: gcjLng, lat: gcjLat, ts: Date.now() };

        // 地图箭头 + 北朝上跟随
        ensureArrowMarker(nav, gcjLat, gcjLng);
        // 显示角展平（不归一）：避免 359↔0 跨越正北时 CSS 过渡绕远路整圈打转
        var disp = 0;
        if (nav.heading != null) {
            if (nav.headingDisp == null) nav.headingDisp = nav.heading;
            else nav.headingDisp += angDiff(nav.heading, nav.headingDisp);
            disp = nav.headingDisp;
        }
        setArrowHeading(nav, disp);
        if (nav.follow) {
            nav.map.panTo([gcjLat, gcjLng], { animate: true, duration: 0.4 });
        }

        // 偏航判定：只累计独立、精度可用且超出动态误差范围的位置点。
        var threshold = OFFROAD_M[nav.mode] || OFFROAD_M.walk;
        var dynamicThreshold = threshold + Math.min(20, (Number(loc.accuracy) || 0) * 0.5);
        if (proj.progress > 20 && proj.progress < nav.geo.total - 20) {
            nav.offCount = countDistinctOffRouteFix(nav, loc, timestamp, proj.cross, dynamicThreshold);
            if (nav.offCount >= OFFROAD_CONFIRM) {
                nav.offCount = 0;
                nav.offRouteFixes = [];
                reroute(nav, loc);
            }
        } else {
            nav.offCount = 0;
            nav.offRouteFixes = [];
        }

        updateGuidance(nav, proj.progress);
    }

    function updateGuidance(navState, progress) {
        var remaining = navState.geo.total - progress;

        // 到达
        if (remaining <= ARRIVE_M && !navState.arrived) {
            finishArrive(navState);
            return;
        }

        var upcoming = nextManeuver(navState, progress);
        if (!upcoming) return;
        var m = upcoming.m;
        var distTo = m.cumulative_m - progress;
        var info = ACTIONS[m.action] || ACTIONS.straight;
        var V = window.WhuWalkerVoiceOutput;

        // 语音状态机
        if (m.type === 'arrive') {
            if (!m.spokeFar && remaining <= ARRIVE_FAR_M[navState.mode]) {
                m.spokeFar = true;
                if (V) V.speak('即将到达终点' + (navState.endName ? '，' + navState.endName : ''), { priority: 'high' });
            }
            if (!m.spokeNear && remaining <= NEAR_M) {
                m.spokeNear = true;
                if (V) V.speak(m.text || '到达终点，导航结束', { priority: 'urgent' });
                finishArrive(navState);
                return;
            }
        } else if (m.type === 'via') {
            if (!m.spokeFar && distTo <= VIA_FAR_M[navState.mode]) {
                m.spokeFar = true;
                if (V) V.speak(m.text || '即将到达途经点', { priority: 'high' });
            }
            if (!m.spokeNear && distTo <= NEAR_M) {
                m.spokeNear = true;
                // 多模态换乘：跨 leg 时切换 mode + 重置偏航计数（避免 mode 阈值突变误触）
                if (navState.legs && navState.legs.length > 1 &&
                    navState.legIdx < navState.legs.length - 1) {
                    navState.legIdx += 1;
                    var nextLeg = navState.legs[navState.legIdx];
                    var nextMode = nextLeg && (nextLeg.mode || nextLeg.travel_mode);
                    if (nextMode && nextMode !== navState.mode) {
                        navState.mode = nextMode;
                        navState.offCount = 0;
                        var modeLabel = { walk: '步行', bike: '骑行', drive: '驾车' }[nextMode] || nextMode;
                        if (V) V.speak('已到达换乘点，切换为' + modeLabel + '模式，继续前行', { priority: 'urgent' });
                    } else {
                        if (V) V.speak('到达途经点，继续前行', { priority: 'urgent' });
                    }
                } else {
                    if (V) V.speak('到达途经点，继续前行', { priority: 'urgent' });
                }
            }
        } else if (m.type === 'turn' || m.type === 'depart' || m.type === 'straight' || ACTIONS[m.action]) {
            var farAt = FAR_M[navState.mode];
            if (!m.spokeFar && distTo <= farAt) {
                m.spokeFar = true;
                if (V) {
                    if (m.action === 'straight' || m.action === 'depart') {
                        V.speak(m.text || info.verb, { priority: 'high' });
                    } else {
                        V.speak(humanDist(Math.max(0, distTo)) + '后' + info.verb +
                            (m.next_road_name ? '，进入' + m.next_road_name : ''), { priority: 'high' });
                    }
                }
            }
            if (!m.spokeNear && distTo <= NEAR_M && m.type !== 'depart') {
                m.spokeNear = true;
                if (V && m.action !== 'straight') V.speak(info.verb, { priority: 'urgent' });
            }
        }

        emitCard(navState, m, distTo, remaining, navState.speed);
    }

    function finishArrive(navState) {
        navState.arrived = true;
        navState.follow = false;
        var V = window.WhuWalkerVoiceOutput;
        var arrive = navState.maneuvers.filter(function (m) { return m.type === 'arrive'; })[0];
        if (V) V.speak((arrive && arrive.text) || '到达终点，导航结束', { priority: 'urgent' });
        if (window.WhuWalkerLocation && typeof window.WhuWalkerLocation.stopNavigation === 'function') {
            try { window.WhuWalkerLocation.stopNavigation(); } catch (e) { /* ignore */ }
        }
        releaseWake(navState);
        if (navState._cb.onArrive) navState._cb.onArrive(navState.endName || '');
        navState._cb.onCard({
            icon: 'arrive', angle: 0,
            main: '到达终点' + (navState.endName ? ' · ' + navState.endName : ''),
            sub: '', maneuverDist: '',
            remainingM: 0, remainingText: '已到达', remainingMin: 0,
            roadName: '',
        });
    }

    function setLegState(navState, routeData) {
        if (routeData.route_kind === 'multimodal' && routeData.legs && routeData.legs.length > 1) {
            navState.legs = routeData.legs;
        } else {
            navState.legs = null;
        }
        navState.legIdx = 0;
    }

    function releaseWake(navState) {
        if (window.WhuWalkerScreen && typeof window.WhuWalkerScreen.setKeepScreenOn === 'function') {
            try { window.WhuWalkerScreen.setKeepScreenOn(false); } catch (e) { /* ignore */ }
        }
        if (navState.wakeLock) {
            try { navState.wakeLock.release(); } catch (e) { /* ignore */ }
            navState.wakeLock = null;
        }
    }

    // GPS 心跳：10s 没收到 fix → 上抛弱网状态
    function startGpsHeartbeat(navState) {
        stopGpsHeartbeat();
        gpsTimer = setInterval(function () {
            if (!nav || navState !== nav) { stopGpsHeartbeat(); return; }
            var stale = Date.now() - navState.lastFixAt > STALE_MS;
            if (stale !== navState._stale) {
                navState._stale = stale;
                if (navState._cb.onGps) navState._cb.onGps(stale);
            }
        }, 2000);
    }
    function stopGpsHeartbeat() {
        if (gpsTimer) { clearInterval(gpsTimer); gpsTimer = null; }
    }

    // ===================== 对外 API =====================
    var Navigation = {
        /**
         * @param {Object} opts
         *   map         Leaflet 地图实例
         *   routeData   /api/route|/chat 的路径响应（含 recommended/steps/mode）
         *   request     canonical route_state 投影（{start,end,constraints,weights}，偏航重算用）
         *   onCard(d)   顶部指令卡刷新
         *   onGps(stale) GPS 弱网黄条
         *   onArrive(endName)
         *   onToast(msg)
         *   renderRoute(data) 重算后让 app.js 重绘折线（导航态不 fitBounds）
         */
        start: function (opts) {
            this.stop();
            var map = opts.map;
            var geo = buildGeometry((opts.routeData && opts.routeData.recommended) || []);
            if (!map || !geo) return false;

            var endName = '';
            if (opts.request && opts.request.end) endName = opts.request.end.name || '';
            if (!endName && opts.routeData && opts.routeData.end) endName = opts.routeData.end.name || '';

            nav = {
                map: map,
                mode: opts.routeData.mode || 'walk',
                geo: geo,
                maneuvers: buildManeuvers(opts.routeData.steps || []),
                request: opts.request || { end: opts.routeData.end || null },
                endName: endName,
                arrow: null,
                follow: true,
                heading: null,  // 首个设备航向到来前不绘制方向（避免误导性地朝北）
                speed: MODE_SPEED_MS[opts.routeData.mode || 'walk'] || MODE_SPEED_MS.walk,
                progress: 0,
                offCount: 0,
                completedViaCount: 0,
                viaConfirmCount: 0,
                lastProgress: 0,
                lastProjTs: 0,
                lastRerouteAt: 0,
                rerouting: false,
                arrived: false,
                wakeLock: null,
                lastFixAt: Date.now(),
                lastFixGcj: null,
                lastFixTimestamp: null,
                lastFixWgs: null,
                lastFixAccuracy: 0,
                matchHistory: [],
                offRouteFixes: [],
                lastProjection: null,
                _stale: false,
                _cb: opts,
                conditionalPolicy: activeConditionalPolicy(opts.routeData),
                routeId: opts.routeData.route_state && opts.routeData.route_state.route_id,
                conditionalWindowAssessment: null,
                conditionalWindowLastCheckAt: 0,
                conditionalWindowLastKey: '',
                conditionalStartedAt: Date.now(),
                conditionalSelectionPending: false,
                conditionalLocked: !!(opts.routeData.conditional_execution_policy
                    && opts.routeData.conditional_execution_policy.selected_outcome),
                conditionalResolvedOutcome: (opts.routeData.conditional_execution_policy || {}).selected_outcome || null,
                conditionalRouteLabel: (opts.routeData.conditional_execution_policy || {}).selected_route_label
                    || (opts.routeData.conditional_execution_policy || {}).fallback_label || null,
            };
            setLegState(nav, opts.routeData);

            // 拖拽地图 → 退出跟随
            nav._onDragStart = function () {
                if (nav && nav.follow) {
                    nav.follow = false;
                    if (nav._cb.onFollowChange) nav._cb.onFollowChange(false);
                }
            };
            map.on('dragstart', nav._onDragStart);

            document.addEventListener('visibilitychange', onVisibility);
            acquireWake(nav);
            startGpsHeartbeat(nav);
            if (opts.onFollowChange) opts.onFollowChange(true);

            // 出发播报 + 首屏指令卡（语音异常不得阻断导航启动）
            var V = window.WhuWalkerVoiceOutput;
            if (V) {
                try { V.warmup(); V.speak('导航开始' + (endName ? '，前往' + endName : '')); }
                catch (e) { /* 语音引擎异常时静默 */ }
            }
            var depart = nav.maneuvers[0];
            if (depart) emitCard(nav, depart, depart.cumulative_m, geo.total, nav.speed);
            if (opts.onStateChange) opts.onStateChange(true);
            notifyConditionalState(nav);
            if (nav.conditionalPolicy && !nav.conditionalLocked
                    && Number(nav.conditionalPolicy.shared_prefix_edge_count) === 0) {
                expireConditionalPolicy(nav, 'no_shared_prefix');
            }
            return true;
        },

        // app.js 蓝点订阅入口
        onFix: onFix,

        setFollow: function (v) {
            if (!nav) return;
            nav.follow = !!v;
            if (v && nav.lastFixGcj) {
                nav.map.panTo([nav.lastFixGcj.lat, nav.lastFixGcj.lng], { animate: true });
            }
            if (nav._cb.onFollowChange) nav._cb.onFollowChange(nav.follow);
        },

        isFollowing: function () { return !!(nav && nav.follow); },

        isActive: function () { return !!nav; },

        // 当前定位用于路况更新预览；没有新鲜 GPS 时不以旧起点误算剩余路线。
        getReplanProgress: function () {
            if (!nav || nav.arrived || !nav.lastFixWgs
                    || Date.now() - nav.lastFixAt > STALE_MS) return null;
            var lng = Number(nav.lastFixWgs.lng);
            var lat = Number(nav.lastFixWgs.lat);
            if (!Number.isFinite(lng) || !Number.isFinite(lat)) return null;
            return {
                start: {
                    type: 'coord',
                    coordinates: { lng: lng, lat: lat },
                    name: '我的位置',
                },
                completed_via_count: nav.completedViaCount,
                current_leg_index: nav.legIdx || 0,
            };
        },

        getConditionalState: function () {
            return conditionalSnapshot(nav);
        },

        selectConditionalOutcome: function (outcome) {
            if (!nav || !nav.conditionalPolicy) return { ok: false, reason: 'inactive' };
            if (nav.conditionalLocked || nav.conditionalSelectionPending) {
                return { ok: false, reason: 'already_resolved' };
            }
            if (outcome !== 'verified_open' && outcome !== 'verified_closed' && outcome !== 'unknown') {
                return { ok: false, reason: 'invalid_outcome' };
            }
            var policy = nav.conditionalPolicy;
            var schedule = policy.verification_schedule;
            if (schedule && ['not_needed', 'budget_exhausted'].indexOf(schedule.status) >= 0
                    && outcome !== 'unknown') {
                return { ok: false, reason: 'verification_not_scheduled' };
            }
            var branches = Array.isArray(policy.branches) ? policy.branches : [];
            var branch = branches.find(function (item) {
                return item && item.observation_outcome === outcome;
            });
            if (!branch) return { ok: false, reason: 'branch_unavailable' };

            if (outcome !== 'unknown') {
                if (Number(policy.shared_prefix_edge_count) <= 0) {
                    return { ok: false, reason: 'predeparture_only' };
                }
                if (conditionalCutoffReached(nav, nav.lastProjection && nav.lastProjection.progress)) {
                    expireConditionalPolicy(nav, 'shared_prefix_cutoff_reached');
                    return { ok: false, reason: 'cutoff_reached' };
                }
                var positionFresh = nav.lastFixWgs && Date.now() - nav.lastFixAt <= STALE_MS;
                var projectedReliably = nav.lastProjection && nav.lastFixAccuracy > 0
                    && nav.lastFixAccuracy <= 35
                    && nav.lastProjection.cross <= Math.max(25, nav.lastFixAccuracy * 2);
                if (!positionFresh || !projectedReliably) {
                    return { ok: false, reason: 'position_unreliable' };
                }
            }

            var fallbackLabel = policy.fallback_label;
            var routeLabel = branch.action === 'follow_fallback' ? fallbackLabel
                : (branch.route_label || branch.label);
            var routeOptions = policy.route_options || {};
            var selectedRoute = routeOptions[routeLabel];
            if (!selectedRoute || !Array.isArray(selectedRoute.recommended)
                    || selectedRoute.recommended.length < 2 || !selectedRoute.route_state) {
                return { ok: false, reason: 'route_unavailable' };
            }

            if (outcome !== 'unknown') {
                var token = policy.branch_tokens && policy.branch_tokens[outcome];
                if (typeof token !== 'string' || !policy.branch_token_base_route_id) {
                    return { ok: false, reason: 'branch_unverified' };
                }
                nav.conditionalSelectionPending = true;
                nav.conditionalPendingOutcome = outcome;
                notifyConditionalState(nav);
                var pendingNav = nav;
                requestConditionalBranch(pendingNav, selectedRoute, routeLabel, outcome, token).catch(function () {
                    if (!nav || nav !== pendingNav || pendingNav.conditionalLocked
                            || !pendingNav.conditionalSelectionPending) return;
                    expireConditionalPolicy(pendingNav, 'verification_replan_failed');
                });
                return { ok: true, pending: true, outcome: outcome, routeLabel: routeLabel };
            }

            nav.conditionalLocked = true;
            nav.conditionalResolvedOutcome = outcome;
            nav.conditionalRouteLabel = routeLabel;
            if (nav._cb.onConditionalChoice) {
                nav._cb.onConditionalChoice(selectedRoute, outcome, routeLabel, {
                    source: outcome === 'unknown' ? 'user_selected_unknown' : 'manual_user_report',
                    outcome: outcome,
                    reported_at_client_epoch: Date.now() / 1000,
                    truth_status: outcome === 'unknown'
                        ? 'not_observed' : 'user_report_not_independently_verified',
                });
            }
            notifyConditionalState(nav);
            var message = outcome === 'verified_open' ? '已记录你的现场可通行报告，正在切换到对应备选路线'
                : outcome === 'verified_closed' ? '已记录你的现场绕行报告，正在采用对应路线'
                    : '道路情况仍未知，继续走保底路线';
            if (window.WhuWalkerVoiceOutput && !window.WhuWalkerVoiceOutput.isMuted()) {
                window.WhuWalkerVoiceOutput.speak(message, { priority: 'urgent' });
            }
            if (nav._cb.onToast) nav._cb.onToast(message);
            return { ok: true, outcome: outcome, routeLabel: routeLabel };
        },

        isArrived: function () { return !!(nav && nav.arrived); },

        // 导航进行中路线被替换（切交通方式/新查询/偏航重算统一入口）
        update: function (routeData) {
            if (!nav || !routeData || !(routeData.recommended || []).length) return;
            if (routeData.route_state) nav.request = routeData.route_state;
            nav.conditionalPolicy = activeConditionalPolicy(routeData);
            if (!nav.conditionalPolicy) {
                nav.conditionalLocked = true;
                nav.conditionalResolvedOutcome = null;
                nav.conditionalRouteLabel = null;
            }
            applyRoute(nav, routeData);
            nav.arrived = false;
            notifyConditionalState(nav);
        },

        stop: function () {
            if (!nav) return;
            var n = nav;
            releaseWake(n);
            document.removeEventListener('visibilitychange', onVisibility);
            try { n.map.off('dragstart', n._onDragStart); } catch (e) { /* ignore */ }
            if (n.arrow) {
                try { n.map.removeLayer(n.arrow); } catch (e) { /* ignore */ }
            }
            stopGpsHeartbeat();
            if (window.WhuWalkerVoiceOutput) window.WhuWalkerVoiceOutput.stop();
            if (window.WhuWalkerLocation && typeof window.WhuWalkerLocation.stopNavigation === 'function') {
                try { window.WhuWalkerLocation.stopNavigation(); } catch (e) { /* ignore */ }
            }
            nav = null;
            if (n._cb.onStateChange) n._cb.onStateChange(false);
        },
    };

    window.WhuWalkerNavigation = Navigation;
})();
