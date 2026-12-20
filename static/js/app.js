(function () {
    'use strict';

    var CFG = (function () {
        var fallback = {
            TIANDITU_KEY: '',
            API_BASE_URL: '',
            DEFAULT_CENTER: [114.3630, 30.5365],
            MAP_ZOOM: 16,
        };
        var w = window.WHU_WALKER_CONFIG || {};
        return {
            TIANDITU_KEY: w.TIANDITU_KEY || w.tiandituKey || fallback.TIANDITU_KEY,
            API_BASE_URL: w.API_BASE_URL || w.apiBase || fallback.API_BASE_URL,
            DEFAULT_CENTER: w.DEFAULT_CENTER || w.mapCenter || fallback.DEFAULT_CENTER,
            MAP_ZOOM: w.MAP_ZOOM != null ? w.MAP_ZOOM : (w.mapZoom != null ? w.mapZoom : fallback.MAP_ZOOM),
        };
    })();

    var API_BASE = CFG.API_BASE_URL;
    var adminCsrfToken = '';
    var MAP_CENTER = CFG.DEFAULT_CENTER;
    var MAP_ZOOM = CFG.MAP_ZOOM;
    var CONTEXT_KEY_PREFIX = 'whu_walker:context:';
    var SESSION_ID_KEY = 'whu_walker:active_session';
    var SERVER_CONVERSATION_KEY = 'whu_walker:server_conversation'; // 旧版共享键，仅用于一次性迁移
    var SERVER_CONVERSATION_PREFIX = 'whu_walker:server_conversation:';
    var SERVER_CONVERSATION_MIGRATION_KEY = 'whu_walker:server_conversation_migration_v1';
    var EXPLICIT_RESET_KEY = 'whu_walker:explicit_reset_session';
    var PREFS_KEY = 'whu_walker:preferences';
    var TRAVEL_MODE_KEY = 'whu_walker:travel_mode';  // 出行方式持久化偏好

    // 产品能力边界：原生 App、手机和平板进入导航模式；普通电脑进入规划模式。
    // PC 不做定位能力探测，避免权限弹窗、IP/WiFi 粗定位和错误蓝点。
    function isNavigationDevice() {
        if (window.WhuWalkerLocation && typeof window.WhuWalkerLocation.start === 'function') return true;
        if (navigator.userAgentData && navigator.userAgentData.mobile === true) return true;
        if (/Mobile|Android|iPhone|iPad|iPod/i.test(navigator.userAgent)) return true;
        return navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1;
    }

    var state = {
        map: null,
        recommendedLine: null,
        shortestLine: null,
        poiMarkers: [],
        poiFocusMarker: null,   // 聚焦单个 POI 的独立高亮标记，与路线途经点/候选钉共用数组解耦
        activeCandidateMarkerClear: null,
        roadConditionMarkers: [],  // 路况事件标记
        loading: false,
        sessionId: null,
        serverConversationId: null,
        activeRuns: {},
        serverConversationCreateRecord: null,
        restoredActiveRuns: [],
        restoredPending: null,
        pendingServerTaskId: null,
        pendingServerTaskRevision: null,
        pendingServerQuestion: null,
        pendingServerTaskTurnId: 0,
        conversationHistory: [],
        diningCandidatePages: new Map(), // 当前对话内相同餐饮搜索的浏览位置，不持久化
        pendingIntent: null,  // 尚未补全的路线意图；成功路线统一由 routeStore 持有
        activeMode: null,
        roadConditionMonitorTimer: null,
        roadConditionMonitorInFlight: false,
        roadConditionMonitorLastPreviewKey: null,
        conditionalRouteStale: null,
        roadConditionPendingPreview: null,
        requestSeq: 0,  // 请求序号：防止先发的请求后返回覆盖后发请求的结果
        conversationEpoch: 0, // 显式重置后使在途请求失效
        nextConversationTurnId: 0,
        latestRouteTurnId: 0,
        latestRouteSequence: 0,
        travelMode: 'walk',  // 出行方式：walk / bike / drive（持久化偏好，默认步行）
        routeStore: window.WHURouteState ? window.WHURouteState.createStore(null) : null,
        mapPointRouteActive: false,
        mapPointRevision: 0,
        userLocation: null,  // GPS 定位结果（WGS-84）：{lng, lat, accuracy}
        userMarker: null,    // 藍点标记
        userAccuracyCircle: null,  // 定位精度圈
        locateWatchId: null, // navigator.geolocation.watchPosition 句柄
        _hadUserLocation: false,  // 是否已收到本页实时定位（缓存位置不消耗首次居中）
        _hasCenteredOnLiveLocation: false,
        _outsideCampusLocationNoticeShown: false,
        _userInteractedWithMap: false,
        mobilePaneHeight: null,
        mobilePaneRatio: 0.55,
        latestRoute: null,       // 最近一次路径响应完整数据（含 steps，供开始导航）
        conditionalRouteSelection: null,
        locSubscribers: [],      // 定位更新订阅者（导航引擎用），不干预蓝点渲染
        _navUnsubscribe: null,   // 导航引擎的定位订阅注销函数
        productMode: null,       // navigation（手机/App）/ planning（电脑）
    };

    function applyProductMode() {
        state.productMode = isNavigationDevice() ? 'navigation' : 'planning';
        document.body.classList.toggle('is-navigation-mode', state.productMode === 'navigation');
        document.body.classList.toggle('is-planning-mode', state.productMode === 'planning');
        var tagline = document.querySelector('.header-tagline');
        if (tagline) {
            tagline.textContent = state.productMode === 'planning'
                ? '电脑路线规划工作台'
                : '武大校园 · 出行向导';
        }
        var welcomeText = document.querySelector('#welcome-bubble .bubble-text');
        if (welcomeText && state.productMode === 'planning') {
            welcomeText.textContent = '输入起点和终点，或在地图上选点。';
        }
    }

    // ========== 用户标识与行为埋点（P4：画像学习 + 产品观测） ==========
    var UID_KEY = 'whu_walker:uid';

    // 匿名用户 ID：首次访问生成并持久化，用于后端用户画像（EMA 权重先验）
    function getUid() {
        var uid = null;
        try { uid = window.localStorage.getItem(UID_KEY); } catch (e) { /* 隐私模式降级 */ }
        if (!uid) {
            uid = 'u_' + Date.now().toString(36) + Math.random().toString(36).slice(2, 10);
            try { window.localStorage.setItem(UID_KEY, uid); } catch (e) { /* 写不进就用本次的 */ }
        }
        return uid;
    }

    // 埋点上报：sendBeacon 优先（页面关闭也不丢），任何失败静默——绝不影响主流程
    function trackEvent(event, payload) {
        try {
            var body = JSON.stringify(Object.assign({ uid: getUid(), event: event }, payload || {}));
            var url = API_BASE + '/api/telemetry';
            if (navigator.sendBeacon) {
                navigator.sendBeacon(url, new Blob([body], { type: 'application/json' }));
            } else {
                fetch(url, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: body,
                    keepalive: true,
                }).catch(function () {});
            }
        } catch (e) { /* 埋点失败静默 */ }
    }

    function trackRouteSignal(event, routeState, extra) {
        if (!routeState || !routeState.route_id || !routeState.strategy) return;
        var strategy = routeState.strategy;
        if (!strategy.weights) return;
        trackEvent(event, Object.assign({
            route_id: routeState.route_id,
            strategy: strategy.name,
            strategy_source: strategy.source,
            applied_weights: strategy.weights,
            route_kind: routeState.route_kind,
        }, extra || {}));
    }

    function trackRouteShown() {
        var current = state.routeStore ? state.routeStore.current() : null;
        trackRouteSignal('route_shown', current);
    }

    // ========== 出行方式配置（珞珈秋色：步行=樱花粉 / 骑行=松绿 / 驾车=黛蓝） ==========
    var TRAVEL_MODES = {
        walk: {
            label: '步行',
            color: '#E8929C',
            speedKmh: 4.5,   // 前端兜底估速（后端未返回 duration_min 时用）
        },
        bike: {
            label: '骑行',
            color: '#7BA37B',
            speedKmh: 14,
        },
        drive: {
            label: '驾车',
            color: '#6A9FB5',
            speedKmh: 25,
        },
    };

    // ========== 出行方式：固定默认步行（不持久化其他模式） ==========
    function loadTravelMode() {
        state.travelMode = 'walk';  // 固定默认步行，不读取 localStorage
    }

    function persistTravelMode() {
        // 不再持久化出行方式，每次刷新默认步行
    }

    // 同步分段选择器选中态、aria、图例配色与文案、驾车模式下隐藏"平坦优先"
    function syncTravelModeUI() {
        var mode = TRAVEL_MODES[state.travelMode] ? state.travelMode : 'walk';
        state.travelMode = mode;

        document.querySelectorAll('.travel-mode-btn').forEach(function (btn) {
            var active = btn.getAttribute('data-travel-mode') === mode;
            btn.classList.toggle('active', active);
            btn.setAttribute('aria-pressed', active ? 'true' : 'false');
        });

        var chips = document.getElementById('quick-chips');
        if (chips) chips.classList.toggle('is-drive', mode === 'drive');

        // 驾车不关心坡度：若"平坦优先"正高亮，清掉高亮，避免重算时带上矛盾偏好
        if (mode === 'drive' && state.activeMode === 'slope_avoid') {
            state.activeMode = null;
            document.querySelectorAll('.quick-chip').forEach(function (c) { c.classList.remove('active'); });
        }

        // 图例：推荐路线色块 + 文案随模式
        var tm = TRAVEL_MODES[mode];
        var legendLine = document.getElementById('legend-recommended-line');
        if (legendLine) legendLine.style.background = tm.color;
        var legendText = document.getElementById('legend-recommended-text');
        if (legendText) legendText.textContent = '推荐路线（' + tm.label + '）';

        // 模式色渗透：模式栏底色 / 说明卡左边框 / 预计用时数字色
        var modeBar = document.getElementById('mode-bar');
        if (modeBar) {
            modeBar.classList.remove('mode-walk', 'mode-bike', 'mode-drive');
            modeBar.classList.add('mode-' + mode);
        }
        var expBox = document.getElementById('explanation-box');
        if (expBox) {
            expBox.classList.remove('mode-walk', 'mode-bike', 'mode-drive');
            expBox.classList.add('mode-' + mode);
        }
        var durCard = document.getElementById('duration-card');
        if (durCard) {
            durCard.setAttribute('data-mode-color', mode);
        }
    }

    function strategyToShortcutMode(strategy) {
        return {
            shortest: 'distance_first',
            scenery: 'scenery_first',
            greenery: 'greenery_first',
            flat: 'slope_avoid',
        }[strategy] || null;
    }

    function syncRouteStrategyUI() {
        var current = state.routeStore ? state.routeStore.current() : null;
        var selector = document.getElementById('route-strategy-switch');
        if (!selector) return;
        var results = document.getElementById('results-section');
        var hasDisplayedRoute = !!current && !!state.latestRoute && !!results && !results.hidden;
        var canReplan = hasDisplayedRoute && !state.pendingServerTaskId;
        selector.hidden = false;
        var input = document.getElementById('nl-input');
        var draft = input && String(input.value || '').match(/(?:^|[，,；;])\s*全程(风景优先|绿意优先|平坦优先|最短路径)(?=$|[，,；;])/);
        var draftStrategy = draft && { '风景优先': 'scenery', '绿意优先': 'greenery', '平坦优先': 'flat', '最短路径': 'shortest' }[draft[1]];
        var strategyName = canReplan && current.strategy ? current.strategy.name : draftStrategy;
        document.querySelectorAll('.route-strategy-btn').forEach(function (btn) {
            var active = btn.getAttribute('data-route-strategy') === strategyName;
            btn.classList.toggle('active', active);
            btn.setAttribute('aria-pressed', active ? 'true' : 'false');
            var disabled = btn.getAttribute('data-route-strategy') === 'flat' && state.travelMode === 'drive';
            btn.disabled = disabled;
            btn.title = disabled ? '驾车暂不支持平坦优先' : '';
        });
        state.activeMode = strategyToShortcutMode(strategyName);
        document.querySelectorAll('.quick-chip').forEach(function (chip) {
            chip.classList.toggle('active', chip.getAttribute('data-mode') === state.activeMode);
        });
    }

    function stageRouteStrategy(strategyName) {
        var phrase = { shortest: '全程最短路径', scenery: '全程风景优先', greenery: '全程绿意优先', flat: '全程平坦优先' }[strategyName];
        var input = document.getElementById('nl-input');
        if (!phrase || !input) return;
        var previous = String(input.value || '').replace(
            /(^|[，,；;])\s*全程(?:风景优先|绿意优先|平坦优先|最短路径)\s*(?=$|[，,；;])/g, '$1'
        ).replace(/^[，,；;\s]+|[，,；;\s]+$/g, '');
        var next = previous ? previous + '，' + phrase : phrase + '，';
        if (next.length > 200) {
            showError('输入内容太长', '请精简需求后再添加路线偏好。');
            return;
        }
        input.value = next;
        input.dispatchEvent(new Event('input', { bubbles: true }));
        input.focus();
        input.setSelectionRange(input.value.length, input.value.length);
        syncRouteStrategyUI();
    }

    function adoptRouteState(data) {
        if (!data || !data.route_state || !state.routeStore) return;
        state.routeStore.replace(data.route_state);
        clearRoadConditionUpdateNotice();
        if (TRAVEL_MODES[data.route_state.travel_mode]) {
            state.travelMode = data.route_state.travel_mode;
            syncTravelModeUI();
        }
        syncRouteStrategyUI();
        saveContext();
    }

    // 用户手动切换出行方式：已有路线时先请求完整状态重规划，成功后才切换界面。
    function setTravelMode(mode) {
        if (!TRAVEL_MODES[mode]) mode = 'walk';
        if (mode === state.travelMode) return;
        var current = state.routeStore ? state.routeStore.current() : null;
        if (current) {
            replanCurrentRoute({ travel_mode: mode }, '切换为' + TRAVEL_MODES[mode].label);
            return;
        }
        state.travelMode = mode;
        persistTravelMode();
        syncTravelModeUI();
        syncRouteStrategyUI();
        if (state.map) loadAndRenderRoadConditions(state.roadConditionAdminView);
    }

    // 服务端响应里的 mode（NL 识别"骑车/开车"）以服务端为准，回写选择器状态
    function syncModeFromServer(data) {
        if (data && data.mode && TRAVEL_MODES[data.mode] && data.mode !== state.travelMode) {
            state.travelMode = data.mode;
            persistTravelMode();
            syncTravelModeUI();
            if (state.map) loadAndRenderRoadConditions(state.roadConditionAdminView);
        }
    }

    // 用服务端签发的完整路线状态重规划。请求期间不修改已提交状态，失败时保留原路线。
    async function replanCurrentRoute(change, actionText) {
        if (!state.routeStore) return false;
        var current = state.routeStore.current();
        if (!current) return false;
        var previousRoute = state.latestRoute;

        var token = state.routeStore.begin(change);
        state.requestSeq += 1;
        var mySeq = state.requestSeq;
        var targetMode = change.travel_mode || current.travel_mode;
        var tm = TRAVEL_MODES[targetMode] || TRAVEL_MODES.walk;
        hideError();
            showLoading((actionText || '更新路线') + '…');

        try {
            var result = await apiRequest('/api/route/replan', {
                route_state: current,
                change: change,
            });
            if (mySeq !== state.requestSeq) return false;
            if (!result.recommended || result.recommended.length === 0 || !result.route_state) {
                throw new Error(tm.label + '路线暂时不可达');
            }
            if (!state.routeStore.commit(token, result.route_state)) return false;
            clearRoadConditionUpdateNotice();
            if (change.strategy) {
                trackRouteSignal('strategy_abandoned', current);
                trackRouteSignal('strategy_selected', result.route_state);
            }
            state.travelMode = result.route_state.travel_mode;
            persistTravelMode();
            syncTravelModeUI();
            syncRouteStrategyUI();
            if (state.map) loadAndRenderRoadConditions(state.roadConditionAdminView);
            renderRoute(result);
            showResults(result);
            var changeSummary = document.getElementById('route-change-summary');
            if (changeSummary && window.WHURouteDelta) {
                changeSummary.textContent = window.WHURouteDelta.summarize(
                    previousRoute, result, actionText || '路线已更新',
                );
                changeSummary.hidden = false;
            }
            trackRouteShown();
            if (window.WhuWalkerNavigation && window.WhuWalkerNavigation.isActive()) {
                trackRouteSignal('navigation_started', result.route_state);
            }
            return true;
        } catch (err) {
            if (mySeq !== state.requestSeq) return false;
            state.routeStore.rollback(token);
            state.travelMode = current.travel_mode;
            syncTravelModeUI();
            syncRouteStrategyUI();
            showError('没有切换路线', ((err && err.message) || '重算失败') + '，当前路线仍然保留。');
            return false;
        } finally {
            if (mySeq === state.requestSeq) {
                hideLoading();
            }
        }
    }

    function generateSessionId() {
        return 'sess_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
    }

    var transientSessionId = null;
    function sessionStorageTarget() {
        try {
            var bridge = window.WhuWalkerSession;
            var launch = bridge && typeof bridge.getId === 'function' ? bridge.getId() : null;
            if (typeof launch === 'string' && /^[a-zA-Z0-9_-]{1,100}$/.test(launch)) {
                return { storage: localStorage, key: SESSION_ID_KEY + ':native:' + launch };
            }
            if (window.sessionStorage) return { storage: window.sessionStorage, key: SESSION_ID_KEY };
        } catch (e) {}
        return null;
    }

    function setCurrentSessionId(value) {
        transientSessionId = value;
        var target = sessionStorageTarget();
        try { if (target) target.storage.setItem(target.key, value); } catch (e) {}
    }

    function getOrCreateSessionId() {
        try {
            var target = sessionStorageTarget();
            var existing = target ? target.storage.getItem(target.key) : transientSessionId;
            if (existing) return existing;
            var created = generateSessionId();
            setCurrentSessionId(created);
            return created;
        } catch (e) {
            return generateSessionId();
        }
    }

    function getContextKey() {
        return CONTEXT_KEY_PREFIX + (state.sessionId || 'default');
    }

    function getServerConversationKey(sessionId) {
        return SERVER_CONVERSATION_PREFIX + (sessionId || state.sessionId || 'default');
    }

    function readServerConversationId() {
        try {
            var key = getServerConversationKey();
            var conversationId = localStorage.getItem(key);
            if (conversationId) return conversationId;
            return null;
        } catch (e) {
            return null;
        }
    }

    function beginExplicitRefreshSession() {
        var previousSessionId = state.sessionId;
        var freshSessionId = generateSessionId();
        state.sessionId = freshSessionId;
        // 应用内刷新原地开启新会话，不触发页面初始化与历史恢复。
        // 清除旧构建遗留的一次性标记，避免之后普通 F5 误清空新会话。
        try { localStorage.removeItem(EXPLICIT_RESET_KEY); } catch (e) {}
        setCurrentSessionId(freshSessionId);
        if (previousSessionId) {
            try { localStorage.removeItem(CONTEXT_KEY_PREFIX + previousSessionId); } catch (e) {}
            try { localStorage.removeItem(getServerConversationKey(previousSessionId)); } catch (e) {}
        }
        try { localStorage.setItem(SERVER_CONVERSATION_MIGRATION_KEY, '1'); } catch (e) {}
        try { localStorage.removeItem(SERVER_CONVERSATION_KEY); } catch (e) {}
    }

    function loadContext() {
        try {
            var raw = localStorage.getItem(getContextKey());
            if (raw) {
                var parsed = JSON.parse(raw);
                // 新结构 {history, routeState, pendingIntent}；
                // 旧结构 [{query,...}] 直接丢弃，避免污染
                if (parsed && Array.isArray(parsed.history)) {
                    state.conversationHistory = parsed.history;
                    state.pendingIntent = parsed.pendingIntent || parsed.routeSlot || null;
                    state.pendingServerTaskId = parsed.pendingServerTaskId || null;
                    state.pendingServerTaskRevision = Number.isInteger(parsed.pendingServerTaskRevision)
                        ? parsed.pendingServerTaskRevision : null;
                    state.pendingServerQuestion = parsed.pendingServerQuestion || null;
                    state.pendingServerTaskTurnId = Number.isInteger(parsed.pendingServerTaskTurnId)
                        ? parsed.pendingServerTaskTurnId : 0;
                    var savedSelection = parsed.conditionalRouteSelection;
                    if (savedSelection && typeof savedSelection === 'object'
                            && ['verified_open', 'verified_closed', 'unknown'].indexOf(savedSelection.outcome) >= 0
                            && savedSelection.baseRouteId && savedSelection.selectedRouteId) {
                        state.conditionalRouteSelection = savedSelection;
                    }
                    if (state.routeStore && parsed.routeState) state.routeStore.replace(parsed.routeState);
                }
            }
        } catch (e) {
            state.conversationHistory = [];
        }
    }

    function saveContext() {
        try {
            state.conditionalRouteSelection = conditionalSelectionForRoute(state.latestRoute);
            localStorage.setItem(getContextKey(), JSON.stringify({
                history: state.conversationHistory,
                routeState: state.routeStore ? state.routeStore.current() : null,
                conditionalRouteSelection: state.conditionalRouteSelection,
                pendingIntent: state.pendingIntent,
                pendingServerTaskId: state.pendingServerTaskId,
                pendingServerTaskRevision: state.pendingServerTaskRevision,
                pendingServerQuestion: state.pendingServerQuestion,
                pendingServerTaskTurnId: state.pendingServerTaskTurnId,
            }));
        } catch (e) {}
    }

    async function restoreCompletedRouteFromRun(runId, expectedRoute, expectedTurnId,
                                                expectedSequence, restoreEpoch,
                                                restoreConversationId, restoreTurnId) {
        if (!runId || !expectedRoute || !expectedRoute.route_id
                || !expectedRoute.data_version || !expectedRoute.road_condition_version) return;
        function isCurrent() {
            var current = state.routeStore && state.routeStore.current();
            return restoreEpoch === state.conversationEpoch
                && restoreConversationId === state.serverConversationId
                && restoreTurnId === state.nextConversationTurnId
                && expectedTurnId === state.latestRouteTurnId
                && expectedSequence === state.latestRouteSequence
                && current && current.route_id === expectedRoute.route_id;
        }
        try {
            var run = await apiRequest('/api/runs/' + encodeURIComponent(runId)
                + '?conversation_id=' + encodeURIComponent(restoreConversationId), null, 'GET', 15000);
            if (!isCurrent()) return;
            if (!run || (run.status !== 'completed' && run.status !== 'partial'
                    && run.status !== 'needs_input')) return;
            var result = run && run.result;
            if (!result || !Array.isArray(result.recommended) || !result.recommended.length
                    || !result.route_state || result.route_state.route_id !== expectedRoute.route_id
                    || result.route_state.data_version !== expectedRoute.data_version
                    || result.route_state.road_condition_version !== expectedRoute.road_condition_version) return;
            var versions = await apiRequest(
                '/api/road-conditions?version_only=1&include_route_data_version=1',
                null, 'GET', 15000
            );
            if (!isCurrent()) return;
            if (!versions || versions.data_version !== expectedRoute.data_version) {
                showTopBanner('校园地图数据已更新，请重新规划这段行程。', 'warning');
                return;
            }
            if (versions.active_event_version !== expectedRoute.road_condition_version) {
                showTopBanner('校园路况已更新，请按最新路况重新规划。', 'warning');
                return;
            }
            result = restoreConditionalRouteSelection(result);
            syncModeFromServer(result);
            renderRoute(result);
            showResults(result);
        } catch (error) {
            if (isCurrent()) {
                console.warn('[SESSION] 上次路线暂时无法恢复:', error && error.message);
                showTopBanner('上次路线暂时无法恢复，请稍后重试或重新规划。', 'warning');
            }
        }
    }

    async function restoreServerConversation() {
        if (!state.serverConversationId) return false;
        var restoreEpoch = state.conversationEpoch;
        var restoreTurnId = state.nextConversationTurnId;
        var restoreConversationId = state.serverConversationId;
        try {
            var data = await apiRequest(
                '/api/conversations/' + encodeURIComponent(restoreConversationId), null, 'GET', 15000
            );
            // A reset or a new user turn makes this snapshot stale. Never let
            // delayed hydration resurrect the old transcript or its active runs.
            if (restoreEpoch !== state.conversationEpoch
                    || restoreTurnId !== state.nextConversationTurnId
                    || restoreConversationId !== state.serverConversationId) return false;
            var messages = Array.isArray(data.messages) ? data.messages : [];
            state.restoredActiveRuns = Array.isArray(data.active_runs) ? data.active_runs : [];
            var pendingTask = (data.tasks || []).find(function (task) { return task.status === 'needs_input'; });
            state.restoredPending = null;
            if (pendingTask) {
                state.pendingServerTaskId = pendingTask.task_id;
                state.pendingServerTaskRevision = pendingTask.revision;
                var questions = pendingTask.state && pendingTask.state.pending_questions;
                state.pendingServerQuestion = Array.isArray(questions) && questions.length
                    ? questions[questions.length - 1] : null;
                var latestUser = messages.slice().reverse().find(function (message) { return message && message.role === 'user'; });
                var latestReply = messages.slice().reverse().find(function (message) {
                    return message && message.role === 'assistant' && message.task_id === pendingTask.task_id;
                });
                var placeRequest = (pendingTask.state && pendingTask.state.place_request) || {};
                if (latestUser && latestUser.task_id === pendingTask.task_id && latestReply
                        && !state.restoredActiveRuns.length) {
                    state.restoredPending = { taskId: pendingTask.task_id, revision: pendingTask.revision,
                        candidates: placeRequest.candidate_places || [],
                        responseKind: (latestReply.metadata || {}).response_kind,
                        clarify: (latestReply.metadata || {}).clarify || null,
                        pendingSlot: placeRequest.pending_slot };
                }
            } else {
                state.pendingServerTaskId = null;
                state.pendingServerTaskRevision = null;
                state.pendingServerQuestion = null;
                state.pendingServerTaskTurnId = 0;
            }
            if (!messages.length) return true;
            var turnByTask = Object.create(null);
            var nextHistory = [];
            var nextTurn = 0;
            var latestRouteState = null;
            var latestRouteTurnId = 0;
            var latestRouteSequence = 0;
            var latestRouteRunId = null;
            messages.forEach(function (message) {
                if (!message || (message.role !== 'user' && message.role !== 'assistant')) return;
                var key = message.task_id || ('message-' + message.seq);
                if (!turnByTask[key]) turnByTask[key] = ++nextTurn;
                var item = { role: message.role, content: message.content || '', _turnId: turnByTask[key],
                    _taskId: message.task_id || null,
                    _seq: Number.isFinite(Number(message.seq)) ? Number(message.seq) : null };
                if (message.role === 'assistant' && message.metadata) {
                    item.task_type = message.metadata.task_type || null;
                    if (message.metadata.route_state
                            && (!message.metadata.status
                                || ['completed', 'partial', 'needs_input'].includes(message.metadata.status))) {
                        var routeSequence = Number(message.metadata.source_message_seq) || item._seq || 0;
                        if (!latestRouteState || routeSequence >= latestRouteSequence) {
                            latestRouteState = message.metadata.route_state;
                            latestRouteTurnId = item._turnId;
                            latestRouteSequence = routeSequence;
                            latestRouteRunId = message.metadata.run_id || null;
                        }
                    }
                }
                nextHistory.push(item);
            });
            if (pendingTask) {
                state.pendingServerTaskTurnId = turnByTask[pendingTask.task_id] || nextTurn;
            }
            state.conversationHistory = nextHistory;
            state.nextConversationTurnId = nextTurn;
            state.latestRouteTurnId = latestRouteTurnId;
            state.latestRouteSequence = latestRouteSequence;
            if (latestRouteState && state.routeStore) {
                try { state.routeStore.replace(latestRouteState); } catch (e) {
                    console.warn('[SESSION] 忽略无法恢复的路线状态');
                }
            }
            saveContext();
            if (latestRouteRunId) {
                restoreCompletedRouteFromRun(latestRouteRunId, latestRouteState,
                    latestRouteTurnId, latestRouteSequence, restoreEpoch,
                    restoreConversationId, state.nextConversationTurnId);
            }
            return true;
        } catch (error) {
            if (restoreEpoch !== state.conversationEpoch
                    || restoreTurnId !== state.nextConversationTurnId
                    || restoreConversationId !== state.serverConversationId) return false;
            if (error && error.code === 'conversation_not_found') {
                state.serverConversationId = null;
                try { localStorage.removeItem(getServerConversationKey()); } catch (e) {}
            } else {
                console.warn('[SESSION] 服务端会话恢复暂不可用:', error && error.message);
            }
            return false;
        }
    }

    function addConversationTurn(query, result, turnId, acceptRouteState, displayedText) {
        // 对话历史：真实的用户/助手消息流（含回复内容与涉及地点，供指代消解）
        turnId = Number.isFinite(turnId) ? turnId : ++state.nextConversationTurnId;
        state.nextConversationTurnId = Math.max(state.nextConversationTurnId, turnId);
        var pair = [{ role: 'user', content: query, _turnId: turnId }];
        var replyText = typeof displayedText === 'string'
            ? displayedText : (result.assistant_text || result.explanation || result.reply || result.message || '');
        // Candidate cards are paged separately; the raw shortlist is not a
        // record of which candidates were actually visible to the user.
        pair.push({
            role: 'assistant',
            content: replyText,
            _turnId: turnId,
            task_type: result.task_type || null,
            entities: {
                start: result.start && result.start.name ? result.start.name : null,
                end: result.end && result.end.name ? result.end.name : null,
                poi: result.poi && result.poi.name ? result.poi.name : null,
                mode: result.mode || null,
            },
        });
        var insertion = state.conversationHistory.findIndex(function (item) {
            return Number(item._turnId || 0) > turnId;
        });
        if (insertion < 0) insertion = state.conversationHistory.length;
        state.conversationHistory.splice.apply(state.conversationHistory, [insertion, 0].concat(pair));
        // 规划槽位：路径规划轮次才更新（闲聊/候选/澄清不冲掉在途规划）
        var isPlanningTurn = result.task_type === 'path_planning'
            || (result.response_kind === 'route' && result.start && result.end);
        if (result.route_state && acceptRouteState !== false && turnId >= state.latestRouteTurnId) {
            state.latestRouteTurnId = turnId;
            state.pendingIntent = null;
        } else if (isPlanningTurn && acceptRouteState !== false && turnId >= state.latestRouteTurnId) {
            state.pendingIntent = {
                task_type: result.task_type || 'path_planning',
                start: result.start || null,
                end: result.end || null,
                constraints: result.constraints || null,
                weights: result.weights || result.applied_weights || null,
                ambiguity: result.ambiguity || null,
                mode: result.mode || state.travelMode,
            };
        }
        saveContext();
    }

    function wgs84ToGcj02(lng, lat) {
        var a = 6378245.0;
        var ee = 0.006693421622965823;

        if (lng < 72.004 || lng > 137.8347 || lat < 0.8293 || lat > 55.8271) {
            return [lng, lat];
        }

        var dlat = _transformLat(lng - 105.0, lat - 35.0);
        var dlng = _transformLng(lng - 105.0, lat - 35.0);
        var radlat = lat / 180.0 * Math.PI;
        var magic = Math.sin(radlat);
        magic = 1 - ee * magic * magic;
        var sqrtmagic = Math.sqrt(magic);
        dlat = (dlat * 180.0) / ((a * (1 - ee)) / (magic * sqrtmagic) * Math.PI);
        dlng = (dlng * 180.0) / (a / sqrtmagic * Math.cos(radlat) * Math.PI);
        return [lng + dlng, lat + dlat];
    }

    function gcj02ToWgs84(lng, lat) {
        var clng = lng;
        var clat = lat;
        for (var i = 0; i < 3; i++) {
            var wlng = clng;
            var wlat = clat;
            var glng_lat = wgs84ToGcj02(wlng, wlat);
            clng += (lng - glng_lat[0]);
            clat += (lat - glng_lat[1]);
        }
        return [clng, clat];
    }

    function _transformLat(x, y) {
        var ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * Math.sqrt(Math.abs(x));
        ret += (20.0 * Math.sin(6.0 * x * Math.PI) + 20.0 * Math.sin(2.0 * x * Math.PI)) * 2.0 / 3.0;
        ret += (20.0 * Math.sin(y * Math.PI) + 40.0 * Math.sin(y / 3.0 * Math.PI)) * 2.0 / 3.0;
        ret += (160.0 * Math.sin(y / 12.0 * Math.PI) + 320 * Math.sin(y * Math.PI / 30.0)) * 2.0 / 3.0;
        return ret;
    }

    function _transformLng(x, y) {
        var ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * Math.sqrt(Math.abs(x));
        ret += (20.0 * Math.sin(6.0 * x * Math.PI) + 20.0 * Math.sin(2.0 * x * Math.PI)) * 2.0 / 3.0;
        ret += (20.0 * Math.sin(x * Math.PI) + 40.0 * Math.sin(x / 3.0 * Math.PI)) * 2.0 / 3.0;
        ret += (150.0 * Math.sin(x / 12.0 * Math.PI) + 300.0 * Math.sin(x / 30.0 * Math.PI)) * 2.0 / 3.0;
        return ret;
    }

    function toGcj02Path(coords) {
        return coords.map(function (c) {
            return wgs84ToGcj02(c.lng || c[0], c.lat || c[1]);
        });
    }

    // 两点球面距离（米），用于 GPS 抖动抑制
    function _haversineMeters(lat1, lng1, lat2, lng2) {
        var rad = Math.PI / 180;
        var dLat = (lat2 - lat1) * rad, dLng = (lng2 - lng1) * rad;
        var a = Math.sin(dLat / 2) * Math.sin(dLat / 2)
            + Math.cos(lat1 * rad) * Math.cos(lat2 * rad)
            * Math.sin(dLng / 2) * Math.sin(dLng / 2);
        return 6371000 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
    }

    // navigator.geolocation 返回的坐标系在国内不确定：
    //   - 标准 WGS-84（Chrome/Edge 规范行为，手机 GPS）
    //   - GCJ-02（国内 Windows Location Platform 可能用高德数据源，已偏移）
    // 无法从 API 层直接判断坐标系。利用"校园中心"作为锚点对比：
    //   把坐标当成 WGS-84 转一次 GCJ-02，看转换前后哪个离校园中心更近。
    //   转换后更近 → 原始是 WGS-84；直接更近 → 原始已是 GCJ-02，需逆转回 WGS-84。
    // 返回统一为 WGS-84，交给 renderUserLocation 做最终渲染转换。
    function _guessWgs84FromNavigator(lng, lat) {
        var center = MAP_CENTER; // GCJ-02 [lng, lat]
        var dDirect = _haversineMeters(lat, lng, center[1], center[0]);
        var gcj = wgs84ToGcj02(lng, lat);
        var dConverted = _haversineMeters(gcj[1], gcj[0], center[1], center[0]);
        if (dConverted < dDirect) {
            // 转换后更近 → 原始是 WGS-84
            return [lng, lat];
        }
        // 直接更近 → 原始是 GCJ-02，逆转回 WGS-84
        return gcj02ToWgs84(lng, lat);
    }

    // 后端所有坐标（POI、路径、路况）均为 GCJ-02；高德瓦片也是 GCJ-02，
    // 直接用 GCJ-02 坐标入图（[lat, lng]），无需转换
    function gcjToLatLng(lng, lat) {
        return [lat, lng];
    }

    // Leaflet divIcon 小工具
    function divMarker(latlng, html, size, anchor, title, extraCls) {
        var icon = L.divIcon({
            className: 'whu-div-icon' + (extraCls ? ' ' + extraCls : ''),
            html: html,
            iconSize: size,
            iconAnchor: anchor,
        });
        return L.marker(latlng, { icon: icon, title: title || '', keyboard: false });
    }

    function initMap() {
        if (typeof L === 'undefined') {
            setTimeout(initMap, 300);
            return;
        }

        if (state.map) return;

        var placeholder = document.getElementById('map-placeholder');
        if (placeholder) placeholder.style.display = 'none';

        try {
            // 手机屏幕小，用更小的 zoom（比例尺更小）显示更大范围；电脑保持 16
            var initialZoom = MAP_ZOOM;
            if (window.innerWidth <= 767) {
                initialZoom = 14;
            }
            var center = gcjToLatLng(MAP_CENTER[0], MAP_CENTER[1]);

            state.map = L.map('map-container', {
                center: center,
                zoom: initialZoom,
                zoomControl: true,
                attributionControl: true,
                preferCanvas: false,
            });
            bindUserMapInteraction(state.map);

            // 用户拖拽地图 → 退出选点模式（如有）
            state.map.on('dragstart', function () {
                if (_pointPickMode) stopPointPick();
            });

            // 底图：高德瓦片（GCJ-02，国内秒开，中文标注，高缩放全覆盖）
            // 全站统一 GCJ-02：POI/路线/GPS 均按 GCJ-02 渲染，底图不可混入 WGS-84 源
            // （OSM/Esri/天地图 vec_w 为 WGS-84/CGCS2000，与 GCJ-02 路线串位约 500m，禁止接入）
            var baseLayers = {};
            var defaultLayer = null;

            // ===== 高德矢量街道图（GCJ-02，国内手机端秒开，无需 Key）=====
            var amap = L.tileLayer(
                'https://webrd0{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}',
                { subdomains: ['1', '2', '3', '4'],
                  maxZoom: 18,
                  attribution: '© <a href="https://ditu.amap.com/" target="_blank" rel="noopener">高德地图</a>' }
            );
            baseLayers['高德矢量'] = amap;

            // 高德卫星影像 + 路网注记（GCJ-02，无需 Key；与 POI/路线同坐标系，天然对齐）
            var amapSat = L.layerGroup([
                L.tileLayer(
                    'https://webst0{s}.is.autonavi.com/appmaptile?style=6&x={x}&y={y}&z={z}',
                    { subdomains: ['1', '2', '3', '4'],
                      maxZoom: 18,
                      attribution: '© <a href="https://ditu.amap.com/" target="_blank" rel="noopener">高德地图</a>' }
                ),
                L.tileLayer(
                    'https://webst0{s}.is.autonavi.com/appmaptile?style=8&x={x}&y={y}&z={z}',
                    { subdomains: ['1', '2', '3', '4'], maxZoom: 18 }
                ),
            ]);
            baseLayers['卫星影像'] = amapSat;

            if (!defaultLayer) {
                // 默认用高德矢量（国内手机端秒开，GCJ-02 与 POI/路径天然对齐）
                amap.addTo(state.map);
                defaultLayer = amap;
            }

            L.control.layers(baseLayers, null, { position: 'topright', collapsed: true }).addTo(state.map);
            L.control.scale({ imperial: false, position: 'bottomleft' }).addTo(state.map);

            addLocateControl();

            // 容器在隐藏状态下初始化时需要刷新尺寸
            setTimeout(function () { if (state.map) state.map.invalidateSize(); }, 0);

            // 加载路况事件标记
            loadAndRenderRoadConditions();
            // 加载实时天气徽章
            loadWeatherBadge();
        } catch (e) {
            console.error('地图初始化失败:', e);
            showError('地图加载失败', '无法初始化地图组件，请刷新页面重试');
        }
    }

    function setPendingServerClarification(taskId, revision, question, turnId) {
        var turn = Number.isInteger(turnId) ? turnId : 0;
        if (turn < state.pendingServerTaskTurnId) return false;
        if (taskId !== state.pendingServerTaskId || revision !== state.pendingServerTaskRevision) {
            clearActiveCandidateMarkers();
        }
        state.pendingServerTaskId = taskId || null;
        state.pendingServerTaskRevision = Number.isInteger(revision) ? revision : null;
        state.pendingServerQuestion = question || null;
        state.pendingServerTaskTurnId = turn;
        return true;
    }

    function clearPendingServerClarification(taskId, turnId) {
        var turn = Number.isInteger(turnId) ? turnId : 0;
        if (taskId !== state.pendingServerTaskId || turn < state.pendingServerTaskTurnId) return false;
        clearActiveCandidateMarkers();
        state.pendingServerTaskId = null;
        state.pendingServerTaskRevision = null;
        state.pendingServerQuestion = null;
        state.pendingServerTaskTurnId = 0;
        return true;
    }

    // ========== 地图选点控制（起点/途经/终点） ==========
    function addLocateControl() {
        var container = L.DomUtil.create('div', 'whu-locate-group');

        // 起点、途经、终点三个按钮
        var btnDefs = [
            { key: 'start', label: '起点', title: '点击设置出发点' },
            { key: 'via',   label: '途经', title: '点击设置途经点' },
            { key: 'end',   label: '终点', title: '点击设置终点' },
        ];
        for (var i = 0; i < btnDefs.length; i++) {
            (function (def) {
                var btn = L.DomUtil.create('button', 'whu-point-btn whu-point-btn--' + def.key, container);
                btn.type = 'button';
                btn.setAttribute('aria-label', def.title);
                btn.setAttribute('aria-pressed', 'false');
                btn.title = def.title;
                btn.innerHTML = '<span class="whu-point-icon" aria-hidden="true"></span>'
                    + '<span class="whu-point-label">' + def.label + '</span>';
                L.DomEvent.disableClickPropagation(btn);
                L.DomEvent.disableScrollPropagation(btn);
                btn.addEventListener('click', function () { togglePointPickMode(def.key); });
                btn.dataset.pointKey = def.key;
                state['pointBtn_' + def.key] = btn;
            })(btnDefs[i]);
        }

        var PointCtrl = L.Control.extend({
            options: { position: 'topright' },
            onAdd: function () { return container; },
        });
        state.locateControl = new PointCtrl().addTo(state.map);
    }

    function setLocateBtnState(busy) {
        // 兼容：旧的 locateBtn 引用可能不存在了
    }

    // ====== 地图选点模式（起点/途经/终点） ======
    var _pointPickMode = null;   // 'start' | 'via' | 'end' | null
    var _pointPickHandler = null;
    // 地图上的选点标记
    state.pointMarkers = { start: null, via: [], end: null };
    state.mapPoints = { start: null, via: [], end: null };  // {lng, lat, gcjLng, gcjLat} WGS-84

    function togglePointPickMode(key) {
        if (_pointPickMode === key) {
            // 再次点击同一个按钮 → 退出选点模式
            stopPointPick();
            return;
        }
        stopPointPick();
        _pointPickMode = key;
        var labels = { start: '出发点', via: '途经点', end: '终点' };
        showTopBanner('点击地图设置' + labels[key], 'info');
        // 高亮当前按钮
        var btn = state['pointBtn_' + key];
        if (btn) {
            btn.classList.add('is-picking');
            btn.setAttribute('aria-pressed', 'true');
        }
        state.map.getContainer().style.cursor = 'crosshair';

        _pointPickHandler = function (e) {
            // leaflet 坐标即 GCJ-02（高德瓦片）
            var gcjLat = e.latlng.lat, gcjLng = e.latlng.lng;
            var wgs = gcj02ToWgs84(gcjLng, gcjLat);
            setMapPoint(key, wgs[0], wgs[1], gcjLng, gcjLat);
            stopPointPick();
            // 起终点都设置后自动规划
            if (state.mapPoints.start && state.mapPoints.end) {
                autoPlanFromMapPoints();
            }
        };
        state.map.on('click', _pointPickHandler);
    }

    function stopPointPick() {
        if (_pointPickHandler && state.map) state.map.off('click', _pointPickHandler);
        _pointPickHandler = null;
        _pointPickMode = null;
        // 清除按钮高亮
        ['start', 'via', 'end'].forEach(function (k) {
            var b = state['pointBtn_' + k];
            if (b) {
                b.classList.remove('is-picking');
                b.setAttribute('aria-pressed', 'false');
            }
        });
        if (state.map) state.map.getContainer().style.cursor = '';
    }

    function bindMapPointRemoval(marker, key, label) {
        var buttonLabel = key === 'via' ? '删除此途经点' : key === 'start' ? '删除此起点' : '删除此终点';
        marker.bindPopup('<div class="whu-point-popup"><strong>' + label + '</strong>'
            + '<button type="button" class="whu-point-delete">' + buttonLabel + '</button></div>');
        marker.on('popupopen', function (event) {
            var popupElement = event.popup && event.popup.getElement ? event.popup.getElement() : null;
            var deleteButton = popupElement && popupElement.querySelector('.whu-point-delete');
            if (!deleteButton) return;
            deleteButton.addEventListener('click', function (clickEvent) {
                clickEvent.preventDefault();
                clickEvent.stopPropagation();
                var index = key === 'via' ? state.pointMarkers.via.indexOf(marker) : undefined;
                removeMapPoint(key, index);
            }, { once: true });
        });
    }

    function removeMapPoint(key, index) {
        var label;
        var marker;
        if (key === 'via') {
            if (!Number.isInteger(index) || index < 0 || index >= state.mapPoints.via.length) return false;
            label = '途经点' + (index + 1);
            marker = state.pointMarkers.via[index];
            state.mapPoints.via.splice(index, 1);
            state.pointMarkers.via.splice(index, 1);
        } else if (key === 'start' || key === 'end') {
            if (!state.mapPoints[key] && !state.pointMarkers[key]) return false;
            label = key === 'start' ? '起点' : '终点';
            marker = state.pointMarkers[key];
            state.mapPoints[key] = null;
            state.pointMarkers[key] = null;
        } else {
            return false;
        }

        state.mapPointRevision += 1;
        if (marker && state.map) state.map.removeLayer(marker);
        if (state.map && typeof state.map.closePopup === 'function') state.map.closePopup();
        showTopBanner('已删除' + label, 'info');

        // 已按手选点生成的路线不能继续展示旧的起终点/途经关系。
        if (state.mapPointRouteActive) {
            if (state.mapPoints.start && state.mapPoints.end) {
                autoPlanFromMapPoints();
            } else {
                clearMapPointRoute();
            }
        }
        return true;
    }

    function clearMapPointRoute() {
        state.mapPointRouteActive = false;
        clearRouteResult();
        state.latestRoute = null;
        if (state.routeStore) state.routeStore.replace(null);
        syncRouteStrategyUI();
        saveContext();
    }

    function setMapPoint(key, lng, lat, gcjLng, gcjLat) {
        var pt = { lng: lng, lat: lat, gcjLng: gcjLng, gcjLat: gcjLat };
        var labels = { start: '起点', via: '途经', end: '终点' };
        var colors = { start: '#1B7F3B', via: '#E67E22', end: '#C0392B' };
        var icons = { start: '🟢', via: '🚏', end: '🔴' };

        if (key === 'via') {
            if (state.mapPoints.via.length >= 10) {
                showTopBanner('最多可设置 10 个途经点', 'warning');
                return;
            }
            // 途经点可多个
            state.mapPoints.via.push(pt);
            state.mapPointRevision += 1;
            var viaIdx = state.mapPoints.via.length;
            var m = L.marker([gcjLat, gcjLng], {
                icon: L.divIcon({
                    html: '<div style="font-size:20px;">' + icons.via + '</div>',
                    className: 'whu-div-icon',
                    iconSize: [24, 24], iconAnchor: [12, 12],
                }),
                // 手动点位只通过地图鼠标/触屏操作，避免 Leaflet 键盘焦点框留在图标上。
                keyboard: false,
            }).addTo(state.map);
            bindMapPointRemoval(m, 'via', labels.via);
            state.pointMarkers.via.push(m);
            showTopBanner('已设置途经点' + viaIdx + '（点标记可删除）', 'success');
        } else {
            // 起点或终点：替换已有标记
            state.mapPoints[key] = pt;
            state.mapPointRevision += 1;
            if (state.pointMarkers[key]) state.map.removeLayer(state.pointMarkers[key]);
            var mk = L.marker([gcjLat, gcjLng], {
                icon: L.divIcon({
                    html: '<div style="font-size:20px;">' + icons[key] + '</div>',
                    className: 'whu-div-icon',
                    iconSize: [24, 24], iconAnchor: [12, 12],
                }),
                keyboard: false,
            }).addTo(state.map);
            bindMapPointRemoval(mk, key, labels[key]);
            state.pointMarkers[key] = mk;
            showTopBanner('已设置' + labels[key] + '（点标记可删除）', 'success');
        }
    }

    function clearMapPoints() {
        state.mapPoints = { start: null, via: [], end: null };
        state.mapPointRevision += 1;
        if (state.map && state.pointMarkers.start) state.map.removeLayer(state.pointMarkers.start);
        state.pointMarkers.start = null;
        state.pointMarkers.via.forEach(function (m) { if (state.map) state.map.removeLayer(m); });
        state.pointMarkers.via = [];
        if (state.map && state.pointMarkers.end) state.map.removeLayer(state.pointMarkers.end);
        state.pointMarkers.end = null;
        state.mapPointRouteActive = false;
        if (state.map && typeof state.map.closePopup === 'function') state.map.closePopup();
    }

    function snapshotMapPoints() {
        var points = state.mapPoints || { start: null, via: [], end: null };
        function copyPoint(point) {
            return point ? { lng: point.lng, lat: point.lat } : null;
        }
        return {
            revision: state.mapPointRevision,
            start: copyPoint(points.start),
            via: points.via.map(copyPoint),
            end: copyPoint(points.end),
        };
    }

    function requestUsesMapPoints(requestBody, selectedPoints) {
        var selected = [selectedPoints.start, selectedPoints.end].filter(Boolean)
            .concat(selectedPoints.via || []);
        var requested = [requestBody.coord_start, requestBody.coord_end].filter(Boolean)
            .concat(requestBody.coord_waypoints || []);
        return selected.some(function (point) {
            return requested.some(function (coord) {
                return coord && coord.lng === point.lng && coord.lat === point.lat;
            });
        });
    }

    // 设置起终点后自动触发路径规划
    function autoPlanFromMapPoints() {
        var s = state.mapPoints.start, e = state.mapPoints.end;
        if (!s || !e) return;
        if (state.mapPointRouteActive || state.routeStore && state.routeStore.current()) clearMapPointRoute();
        var vias = state.mapPoints.via;
        var query = vias.length
            ? '从地图标记的起点途经地图标记点到终点'
            : '从地图起点到地图终点';
        state.mapPointRouteActive = true;
        handleNlSubmit(query, false, null, {
            coord_start: { lng: s.lng, lat: s.lat, name: '地图起点' },
            coord_end: { lng: e.lng, lat: e.lat, name: '地图终点' },
            coord_waypoints: vias.map(function (v) { return { lng: v.lng, lat: v.lat }; }),
        }, snapshotMapPoints());
    }

    // ===== 持续跟踪定位（核心逻辑：共享 state.locateWatchId，防重复 watch） =====
    // 统一入口：startTracking() 负责清理旧 watch + 启动新 watch（AMap优先 + 原生fallback）
    // 调用方：autoLocateSilent（页面加载自动定位）

    // 页面上可见的定位状态指示器（微信里看不到 console，靠这个排查）
    // success/warn/info 类型：成功后自动淡出隐藏；error 类型：保持显示直到用户点掉
    var _locStatusHideTimer = null;
    function _setLocStatus(text, type) {
        var el = document.getElementById('loc-status');
        if (!el) return;
        if (_locStatusHideTimer) { clearTimeout(_locStatusHideTimer); _locStatusHideTimer = null; }
        if (!text) { el.style.display = 'none'; return; }
        el.textContent = text;
        el.style.display = 'block';
        el.style.opacity = '1';
        el.className = 'loc-status loc-status--' + (type || 'info');
        console.log('[LOC_STATUS]', text);
        // 成功/信息/警告 → 3 秒后淡出隐藏
        if (type !== 'error') {
            _locStatusHideTimer = setTimeout(function () {
                el.style.transition = 'opacity 0.5s ease';
                el.style.opacity = '0';
                setTimeout(function () { el.style.display = 'none'; el.style.transition = ''; }, 500);
            }, 3000);
        }
    }

    function _clearWatch() {
        if (state.locateWatchId != null) {
            try { navigator.geolocation.clearWatch(state.locateWatchId); } catch(e) {}
            state.locateWatchId = null;
        }
        if (state._nativeLocActive) {
            try { window.WhuWalkerLocation && window.WhuWalkerLocation.stop(); } catch(e) {}
            state._nativeLocActive = false;
        }
        if (state._amapWatchListener) {
            try { state._amapGeolocation && state._amapGeolocation.clearWatch(state._amapWatchListener); } catch(e) {}
            state._amapWatchListener = null;
        }
    }

    // ===== APK 原生定位桥（LocationManager + 罗盘融合） =====
    // 国产 ROM WebView 的 navigator.geolocation 存在授权时序问题：页面加载即 watch，
    // 授权弹窗未返回时拿到 PERMISSION_DENIED，句柄死亡且授权返回后不会恢复。
    // 原生桥在"权限授予成功"回调里才启动定位，时序确定；同时回传设备航向（罗盘/GPS bearing）。
    function _startAppNativeWatch(silent) {
        state._nativeLocActive = true;
        window.__whuWalkerLocationCallback = function (d) {
            if (!d) return;
            if (d.event === 'error') {
                // 权限拒绝 / 系统定位服务关闭 → AMap WiFi 定位（服务端基站/WiFi 定位）仍可能可用
                if (!state._amapFallbackStarted) {
                    state._amapFallbackStarted = true;
                    console.warn('[TRACK] 原生桥定位失败:', d.message, '→ 降级 AMap');
                    _setLocStatus((d.message || '定位失败') + '，切换 WiFi 定位…', 'warn');
                    _startAmapWatch(silent);
                }
                return;
            }
            if (d.event !== 'fix') return;
            if (!silent) setLocateBtnState(false);
            var hd = (d.heading == null) ? null : d.heading;
            renderUserLocation(d.lng, d.lat, d.accuracy > 0 ? d.accuracy : 0,
                false, false, hd, d.speed || 0, d.ts);
        };
        _setLocStatus('定位中…（原生 GPS）', 'info');
        try {
            window.WhuWalkerLocation.start();
            console.log('[TRACK] APP 原生定位桥已启动');
        } catch (e) {
            console.warn('[TRACK] 原生桥调用异常 → 降级网页定位:', e);
            state._nativeLocActive = false;
            _startAmapWatch(silent);
        }
    }

    function _startNativeWatch(silent, onError) {
        if (!navigator.geolocation || window.isSecureContext === false) {
            var reason = !navigator.geolocation ? '浏览器不支持定位' : '非 HTTPS 环境';
            if (!silent) showError('定位不可用', reason);
            _setLocStatus('定位不可用：' + reason, 'error');
            console.warn('[TRACK] 环境不支持原生定位:', reason);
            return false;
        }
        _clearWatch();
        _setLocStatus('定位中…（原生 GPS）', 'info');
        state.locateWatchId = navigator.geolocation.watchPosition(
            function (pos) {
                if (!silent) setLocateBtnState(false);
                var c = pos.coords;
                // 系统航向/速度（手机浏览器一般支持；静止时 heading 常为 null）
                var hd = (c.heading != null && isFinite(c.heading)) ? c.heading : null;
                var sp = (c.speed != null && isFinite(c.speed)) ? c.speed : null;
                // navigator.geolocation 坐标系不确定（国内 Windows 可能返回 GCJ-02），
                // 用校园中心锚点猜测并统一为 WGS-84
                var wgs = _guessWgs84FromNavigator(c.longitude, c.latitude);
                renderUserLocation(wgs[0], wgs[1], c.accuracy, false, false, hd, sp, pos.timestamp);
                console.log('[TRACK] 原生位置更新(猜系后 WGS-84):', wgs[1].toFixed(4), wgs[0].toFixed(4),
                    '原始:', c.latitude.toFixed(4), c.longitude.toFixed(4),
                    hd != null ? 'heading=' + Math.round(hd) : '');
            },
            function (err) {
                var msg = '定位失败：';
                if (err && err.code === 1) msg += '你拒绝了定位授权';
                else if (err && err.code === 2) msg += '获取不到位置信号';
                else if (err && err.code === 3) msg += '定位超时';
                else msg += '请稍后再试';
                if (!silent) { setLocateBtnState(false); showError('定位失败', msg); }
                console.warn('[TRACK] 原生 watch 错误:', err && err.code, err && err.message);
                // 句柄已失效，置空（否则降级判断和 _clearWatch 会拿到死句柄）
                state.locateWatchId = null;
                // 防重入：watch 的 error 可能连续触发多次，降级只做一次
                if (onError && !state._amapFallbackStarted) {
                    state._amapFallbackStarted = true;
                    _setLocStatus(msg + '，切换 WiFi 定位…', 'warn');
                    onError(err);
                } else if (!onError) {
                    _setLocStatus(msg, 'error');
                }
            },
            { enableHighAccuracy: true, timeout: 8000, maximumAge: 3000 }
        );
        _setLocStatus('已启动原生 GPS 跟踪', 'success');
        console.log('[TRACK] 原生 watch 已启动, id:', state.locateWatchId);
        return true;
    }

    function _startAmapWatch(silent) {
        _setLocStatus('切换 WiFi 定位…', 'info');
        // SDK 异步加载，最多等 4 秒——原生失败后它是唯一兜底，绝不能静默放弃
        // （旧版 SDK 未就绪时直接 return false，定位链整个死亡，蓝点消失）
        var waited = 0, interval = 150, maxWait = 4000;
        var tick = setInterval(function () {
            waited += interval;
            if (window.AMap && window.AMap.plugin) {
                clearInterval(tick);
                try {
                    AMap.plugin('AMap.Geolocation', function () {
                        try {
                            // 不要 _clearWatch()：原生 watch 报错后仍可能自愈出点，
                            // 两条流并存谁先到用谁，renderUserLocation 幂等
                            // convert: true 强制 AMap 返回 GCJ-02——PC 浏览器上 navigator.geolocation
                            // 坐标系不可信（Windows Location Platform 在国内可能返回已被偏移的 GCJ-02），
                            // 让 AMap 统一处理转换，避免下游链路二次偏移
                            var geo = new AMap.Geolocation({
                                enableHighAccuracy: true, timeout: 10000, maximumAge: 30000, convert: true,
                            });
                            state._amapGeolocation = geo;
                            state._amapWatchListener = geo.watchPosition(function (status, result) {
                                if (status === 'complete' && result && result.position) {
                                    var gcjLng = result.position.lng, gcjLat = result.position.lat;
                                    var wgs = gcj02ToWgs84(gcjLng, gcjLat);
                                    if (!silent) setLocateBtnState(false);
                                    renderUserLocation(wgs[0], wgs[1], result.accuracy || 0,
                                        false, false, null, null, Number(result.position.timestamp) || Date.now());
                                    console.log('[TRACK] AMap 位置更新, GCJ:', gcjLng.toFixed(4), gcjLat.toFixed(4));
                                } else {
                                    console.warn('[TRACK] AMap watch 状态:', status);
                                    if (!state.locateWatchId) {
                                        _setLocStatus('定位失败：GPS 和 WiFi 定位都不可用', 'error');
                                    }
                                }
                            });
                            _setLocStatus('已切换 AMap WiFi 定位', 'success');
                            console.log('[TRACK] AMap watch 已启动');
                        } catch (e) {
                            console.warn('[TRACK] AMap watch 异常:', e.message, '→ 重试原生');
                            _setLocStatus('WiFi 定位异常，重试 GPS…', 'warn');
                            _startNativeWatch(silent);
                        }
                    });
                } catch (e) {
                    console.warn('[TRACK] AMap.plugin 异常:', e.message, '→ 重试原生');
                    _startNativeWatch(silent);
                }
            } else if (waited >= maxWait) {
                clearInterval(tick);
                console.warn('[TRACK] AMap SDK 4 秒未加载 → 回退原生 GPS 重试');
                _setLocStatus('WiFi 定位不可用，重试 GPS…', 'warn');
                _startNativeWatch(silent);
            }
        }, interval);
        return true;
    }

    // ===== 两段式定位：先粗后精 =====
    // 高精度 GPS 首次锁定需下载卫星星历（冷启动 5-30s，热启动 1-5s），干等体验差。
    // 先用低精度网络定位（WiFi/基站 + 操作系统缓存，maximumAge 5 分钟）秒出粗点，
    // 粗点标记 provisional，GPS 精修一到即无条件接管。
    function _quickFix() {
        if (!navigator.geolocation) return;
        try {
            navigator.geolocation.getCurrentPosition(
                function (pos) {
                    // 高精度流已经出点（非 provisional）→ 粗点别来添乱
                    if (state._dispFix && !state._dispFix.provisional) return;
                    var wgs = _guessWgs84FromNavigator(pos.coords.longitude, pos.coords.latitude);
                    renderUserLocation(wgs[0], wgs[1], pos.coords.accuracy, false, true);
                    _setLocStatus('已粗定位（误差约 ' + Math.round(pos.coords.accuracy || 999) + ' 米），GPS 精修中…', 'info');
                    console.log('[TRACK] 粗定位(网络,猜系后):', wgs[1].toFixed(4), wgs[0].toFixed(4),
                        '原始:', pos.coords.latitude.toFixed(4), pos.coords.longitude.toFixed(4),
                        '±', Math.round(pos.coords.accuracy || 0), 'm');
                },
                function (err) {
                    console.log('[TRACK] 粗定位失败 code:', err && err.code, '（GPS 主流程继续）');
                },
                { enableHighAccuracy: false, timeout: 6000, maximumAge: 300000 }
            );
        } catch (e) { /* 忽略 */ }
    }

    // 对外：启动持续跟踪（原生 GPS 优先，0 等待；AMap 仅作为台式机等无 GPS 环境的兜底）
    // 原生 GPS 手机上通常 1-3 秒出首个定位点，比等 AMap SDK 加载 + 服务器 WiFi 定位快
    function startTracking(silent) {
        if (state.productMode === 'planning' || !isNavigationDevice()) {
            _clearWatch();
            console.log('[TRACK] 电脑规划模式不启动定位');
            return false;
        }
        _clearWatch();
        state._amapFallbackStarted = false;
        // APK 内走原生定位桥：无授权时序问题，且带罗盘/GPS 融合航向
        if (window.WhuWalkerLocation && typeof window.WhuWalkerLocation.start === 'function') {
            _startAppNativeWatch(silent);
            return;
        }
        _setLocStatus('定位中…（原生 GPS）', 'info');
        _quickFix();  // 并行：网络粗定位秒出占位点，GPS 随后精修
        // 原生启动失败（不支持/非HTTPS）或定位出错（超时/无信号）→ 降级 AMap WiFi 定位
        var fallbackFn = function (err) {
            // code 1 = 用户拒绝授权，AMap 高精度定位同样需要授权，降级无意义
            if (err && err.code === 1) return;
            console.warn('[TRACK] 原生定位失败 code:', err && err.code, '→ 降级 AMap SDK');
            _startAmapWatch(silent);
        };
        if (!_startNativeWatch(silent, fallbackFn)) {
            // 环境根本不支持原生定位 → 直接 AMap（其自带 WiFi/IP 定位，不依赖浏览器权限）
            console.warn('[TRACK] 原生定位不可用 → 降级 AMap SDK');
            _startAmapWatch(silent);
        }
    }

    // 首页地图展示的是武大主校区；约 3 km 范围覆盖校园边缘及相邻校门，
    // 远处的 GPS 仍用于位置状态/导航，但不把地图镜头带离校园。
    var WHU_CAMPUS_VIEW_RADIUS_M = 3000;

    function isWithinCampusView(lng, lat) {
        if (!isFinite(lng) || !isFinite(lat)) return false;
        var centerWgs = gcj02ToWgs84(MAP_CENTER[0], MAP_CENTER[1]);
        return _haversineMeters(lat, lng, centerWgs[1], centerWgs[0]) <= WHU_CAMPUS_VIEW_RADIUS_M;
    }

    function consumeFirstUserLocationFix(isCached, mapReady) {
        if (isCached || !mapReady) return false;
        var isFirstFix = !state._hadUserLocation;
        state._hadUserLocation = true;
        return isFirstFix;
    }

    function locationViewAction(lng, lat, canChooseInitialView, isCached, isManual,
        campusViewAlreadyKept, userInteractedWithMap) {
        if (isManual) return 'user';
        if (isCached || !canChooseInitialView) return 'preserve';
        if (userInteractedWithMap) return 'preserve';
        if (isWithinCampusView(lng, lat)) return 'user';
        return campusViewAlreadyKept ? 'preserve' : 'campus';
    }

    function bindUserMapInteraction(map) {
        var container = map && map.getContainer && map.getContainer();
        if (!container || !container.addEventListener || state._mapIntentContainer === container) return;
        state._mapIntentContainer = container;
        ['pointerdown', 'touchstart', 'mousedown', 'wheel', 'keydown'].forEach(function (type) {
            container.addEventListener(type, function () {
                state._userInteractedWithMap = true;
            }, { capture: true, passive: true });
        });
    }

    function clampMobileMapHeight(viewportHeight, requestedHeight) {
        var height = Math.max(1, Number(viewportHeight) || 1);
        var requested = Number(requestedHeight);
        if (!isFinite(requested)) requested = height * 0.35;
        var minimum = Math.min(180, Math.max(100, height * 0.28));
        var maximum = Math.max(minimum, Math.min(height * 0.76, height - 240));
        return Math.round(Math.max(minimum, Math.min(maximum, requested)));
    }

    function shouldFollowChatUpdates(scrollTop, clientHeight, scrollHeight, tolerance) {
        var safeTolerance = isFinite(tolerance) ? Math.max(0, tolerance) : 64;
        return (Number(scrollHeight) || 0) - (Number(scrollTop) || 0) - (Number(clientHeight) || 0)
            <= safeTolerance;
    }

    function chatIsNearLatest(chatContent) {
        return !!chatContent && shouldFollowChatUpdates(
            chatContent.scrollTop, chatContent.clientHeight, chatContent.scrollHeight, 64
        );
    }

    function scrollChatToLatest(chatContent, force) {
        if (!chatContent || (!force && !chatIsNearLatest(chatContent))) return;
        setTimeout(function () {
            chatContent.scrollTo({ top: chatContent.scrollHeight, behavior: 'smooth' });
        }, 100);
    }

    // ===== 页面加载自动定位（静默版，持续跟踪） =====
    function autoLocateSilent() {
        if (state.productMode === 'planning' || !isNavigationDevice()) {
            _clearWatch();
            console.log('[AUTO_LOC] 电脑规划模式已禁用自动定位');
            return;
        }
        if (!state.map) { console.warn('[AUTO_LOC] map 未就绪，跳过'); _setLocStatus('地图未就绪，跳过自动定位', 'warn'); return; }
        // PC 端无 GPS，缓存位置可能来自上次 IP 定位（偏差数百米到公里），
        // 直接显示会误导用户，跳过缓存只走实时定位（不达标则引导手动选点）
        var _isMobileUA = /Mobile|Android|iPhone|iPad/i.test(navigator.userAgent);
        // 先画上次的位置（24 小时内有效，标注时长）：感知秒出，GPS/网络定位在后台接管
        if (_isMobileUA) {
            try {
                var raw = localStorage.getItem('whu_last_pos');
                if (raw) {
                    var c = JSON.parse(raw);
                    var ageMin = (Date.now() - (c.ts || 0)) / 60000;
                    if (c.lng && c.lat && ageMin >= 0 && ageMin <= 24 * 60) {
                        renderUserLocation(c.lng, c.lat, c.accuracy || 0, false, true);
                        var ageTxt = ageMin < 1 ? '刚刚' : (ageMin < 60 ? Math.round(ageMin) + ' 分钟前' : Math.round(ageMin / 60) + ' 小时前');
                        _setLocStatus('先显示 ' + ageTxt + ' 的位置，正在重新定位…', 'info');
                        console.log('[AUTO_LOC] 使用缓存位置（' + Math.round(ageMin) + ' 分钟前），等待新定位接管');
                    }
                }
            } catch (e) { /* 缓存损坏忽略 */ }
        } else {
            console.log('[AUTO_LOC] PC 环境跳过缓存位置，等待实时定位或手动选点');
        }
        _setLocStatus('自动定位中…', 'info');
        startTracking(true);
    }

    function renderUserLocation(lng, lat, accuracy, isManual, isCached, heading, speed, fixTimestamp) {
        // 电脑端只接受用户在地图上的明确选点；系统、浏览器和地图商定位一律不进入状态。
        if ((state.productMode === 'planning' || !isNavigationDevice()) && !isManual) {
            console.log('[TRACK] 电脑规划模式忽略非手动位置');
            return;
        }
        var incomingFixTime = Number(fixTimestamp) || 0;
        var previousFixTime = state.userLocation ? Number(state.userLocation.timestamp) || 0 : 0;
        var previousFixIsProvisional = state.userLocation
            && (state.userLocation.manual || state.userLocation.cached);
        if (!isManual && !isCached && !previousFixIsProvisional
                && incomingFixTime > 0 && previousFixTime > incomingFixTime) {
            return; // AMap 与原生定位切换时，迟到的旧点不得把蓝点拉回去。
        }
        // ===== PC 端精度门槛 =====
        // PC 无 GPS，定位多走 Windows 位置服务（WiFi 指纹）或纯 IP，精度差时会乱跳到
        // 校外/其他校区。手机端 GPS/网络定位稳定，不受此门槛影响。
        // 拦截条件：非手机 UA + 非手动点 + (精度 >100m 或 accuracy=0)
        //   缓存点也拦——避免上次 IP 定位留下的错位置继续误导 PC 用户
        // 拦截后：不画蓝点、不更新 state._dispFix，只弹横幅引导手动选点
        var isMobileUA = /Mobile|Android|iPhone|iPad/i.test(navigator.userAgent);
        if (!isMobileUA && !isManual) {
            var pcAcc = accuracy || 0;
            if (pcAcc === 0 || pcAcc > 100) {
                console.warn('[TRACK] PC 精度不足（±' + (pcAcc || '∞') + 'm），拒显蓝点，引导手动选点');
                _setLocStatus('电脑定位精度不足，请点右上角「起点」手动选点', 'warn');
                showLowAccuracyWarning(pcAcc);
                return;  // 不画蓝点、不更新 state
            }
        }

        // heading/speed：设备航向（°，0北90东）。独立于坐标——坐标被噪声抑制钉住时，
        // 原地转身航向仍然要透传给导航箭头
        var hasHeading = heading != null && isFinite(heading);
        if (hasHeading) heading = ((heading % 360) + 360) % 360;
        // ===== GPS 抖动抑制 =====
        // 高德 App 定位稳是因为有传感器融合（GPS+WiFi+惯导）+ 卡尔曼滤波 + 路网吸附；
        // 网页只能拿到操作系统吐出的原始定位流（±10-50m 噪声），蓝点稳不稳全靠前端自己滤：
        //   1) 隐含速度 > 25 m/s → 异常跳变（多径反射/基站切换），直接丢弃
        //   2) 新点落在旧点精度圈噪声内 → 蓝点钉住不动，只收紧精度圈
        //      连续钉住 10 次后强制校准一次，防止慢速漂移让蓝点永久滞后
        var disp = state._dispFix;
        if (!isManual && !isCached && disp) {
            var dtSec = (Date.now() - disp.ts) / 1000;
            var jump = _haversineMeters(disp.lat, disp.lng, lat, lng);
            // 缓存/手动点位只是"临时占位"（provisional），真实 GPS 一到就无条件接管——
            // 否则换了个地方打开页面，GPS 会被判"隐含速度异常"永久丢弃，蓝点卡在旧位置
            var provisional = !!disp.provisional;
            var fresh = dtSec > 0 && dtSec <= 5;  // 速度检测只对新鲜基线有意义
            var reject = false;
            if (!provisional && fresh) {
                if (jump / dtSec > 25) {
                    reject = true;  // 多径反射/基站切换造成的异常跳变
                } else if (jump <= Math.max(disp.acc || 0, accuracy || 0) * 0.7 && (disp.holds || 0) < 10) {
                    // 噪声内漂移：蓝点钉住不动，只收紧精度圈；10 次后强制校准防滞后
                    lng = disp.lng; lat = disp.lat;
                    accuracy = Math.min(accuracy || 1e9, disp.acc || 1e9);
                    disp.holds = (disp.holds || 0) + 1;
                } else {
                    disp.holds = 0;
                }
            }
            if (reject) {
                state._rejects = (state._rejects || 0) + 1;
                // 位置点丢弃，但设备航向（罗盘/GPS bearing）仍然有效：原地转身时箭头必须能动
                if (state.userLocation && hasHeading) {
                    state.userLocation.heading = heading;
                    state.userLocation.speed = speed || 0;
                    if (state.locSubscribers.length) {
                        state.locSubscribers.slice().forEach(function (fn) {
                            try { fn(state.userLocation); } catch (e) { console.warn('[LOC] 订阅者异常:', e); }
                        });
                    }
                }
                if (state._rejects < 5) {
                    console.log('[TRACK] 丢弃异常跳变点(' + state._rejects + '/5): ' + Math.round(jump) + 'm/' + dtSec.toFixed(1) + 's');
                    return;  // 蓝点保持原位不动
                }
                // 连续 5 次被拒 → 基线本身坏了，强制接受本次修复
                console.warn('[TRACK] 连续丢弃 5 次，强制接受修复');
            }
            state._rejects = 0;
        }
        state._dispFix = {
            lat: lat, lng: lng, acc: accuracy || 0, ts: Date.now(),
            holds: (disp && disp.holds) || 0,
            provisional: !!(isManual || isCached),
        };

        // GPS 返回 WGS-84；高德瓦片 GCJ-02，渲染前需转换
        var gcj = wgs84ToGcj02(lng, lat);
        var gcjLng = gcj[0], gcjLat = gcj[1];
        var prevLoc = state.userLocation;
        state.userLocation = {
            lng: lng, lat: lat,
            gcjLng: gcjLng, gcjLat: gcjLat,
            accuracy: accuracy || 0,
            timestamp: incomingFixTime > 0 ? incomingFixTime : Date.now(),
            manual: !!isManual,
            cached: !!isCached,
            // 本次无航向（如 AMap/WiFi 源）时保留上一次航向，避免箭头突然朝北
            heading: hasHeading ? heading : (prevLoc ? prevLoc.heading : null),
            speed: (speed != null && isFinite(speed)) ? speed : (prevLoc ? prevLoc.speed : 0),
        };
        // 定位订阅者（实时导航引擎）：只推送，不干预蓝点逻辑
        if (state.locSubscribers.length) {
            state.locSubscribers.slice().forEach(function (fn) {
                try { fn(state.userLocation); } catch (e) { console.warn('[LOC] 订阅者异常:', e); }
            });
        }
        // 缓存 GPS 修复（非手动点位、精度可信时），供下次打开秒显
        if (!isManual && !isCached && accuracy > 0 && accuracy <= 300) {
            try {
                localStorage.setItem('whu_last_pos', JSON.stringify({
                    lng: lng, lat: lat, accuracy: Math.round(accuracy), ts: Date.now()
                }));
            } catch (e) { /* 隐私模式等场景忽略 */ }
        }
        // 缓存位置只作临时显示，不消耗首次实时定位，也不抢地图镜头。
        var isFirstFix = consumeFirstUserLocationFix(isCached, !!state.map);
        if (isFirstFix || isManual) {
            var accText = accuracy > 0 ? '（精度约 ' + Math.round(accuracy) + 'm）' : '';
            _setLocStatus('已定位' + accText, 'success');
        }
        if (isCached) {
            _setLocStatus('已显示上次位置，正在精确刷新…', 'info');
        }
        if (!state.map) return;

        // 精度警告：accuracy 过大或无数据 → 显示黄色警告 banner（缓存点位跳过，等真实修复再判）
        // 导航中不弹：它固定在顶部 12px，会与导航指令卡重叠；导航态有专属 #nav-gps-warn 黄条
        var acc = accuracy || 0;
        var inNavigation = document.body.classList.contains('nav-running');
        if (!isManual && !isCached && (acc > 500 || acc === 0) && !inNavigation) {
            showLowAccuracyWarning(acc);
        } else if (isManual || acc <= 500 || inNavigation) {
            hideLowAccuracyWarning();
        }

        // 精度圈
        if (state.userAccuracyCircle) {
            state.userAccuracyCircle.setLatLng([gcjLat, gcjLng]);
            if (acc > 0) state.userAccuracyCircle.setRadius(acc);
            state.userAccuracyCircle.setStyle({
                opacity: isManual ? 0.3 : 0.5,
                fillOpacity: isManual ? 0.08 : 0.12,
            });
        } else if (acc > 0) {
            state.userAccuracyCircle = L.circle([gcjLat, gcjLng], {
                radius: acc,
                color: isManual ? '#E67E22' : '#2B7CFF',
                weight: 1, opacity: 0.5,
                fillColor: isManual ? '#E67E22' : '#2B7CFF',
                fillOpacity: isManual ? 0.08 : 0.12,
                interactive: false,
            }).addTo(state.map);
        }

        // 蓝点标记：已有 marker → setLatLng 更新位置（不销毁重建，避免闪烁）
        // 没有 marker → 新建（首次定位 / 手动设点后被移除）
        var dotColor = isManual ? '#E67E22' : '#2B7CFF';
        var dotHtml = '<div style="position:relative;width:20px;height:20px;">'
            + '<div style="position:absolute;inset:0;border-radius:50%;background:' + dotColor + ';opacity:0.25;"></div>'
            + '<div style="position:absolute;left:5px;top:5px;width:10px;height:10px;border-radius:50%;'
            + 'background:' + dotColor + ';border:2px solid #fff;box-sizing:border-box;box-shadow:0 1px 3px rgba(0,0,0,0.4);"></div>'
            + '</div>';
        var tooltipTxt = isManual
            ? '我的位置（手动设置）· 说「从我这到樱顶」'
            : '我的位置' + (acc > 0 ? '（精度约 ' + Math.round(acc) + 'm）' : '（IP定位精度可能低）') + ' · 说「从我这到樱顶」';

        if (state.userMarker) {
            // 持续跟踪更新：只移动位置（setLatLng 不闪烁）
            state.userMarker.setLatLng([gcjLat, gcjLng]);
            // 颜色变化时（手动↔GPS）才重建 marker——这种情况极少
            if (state.userMarker._dotColor !== dotColor) {
                state.map.removeLayer(state.userMarker);
                state.userMarker = null;
            }
        }
        if (!state.userMarker) {
            if (state.userMarkerRaw) { state.map.removeLayer(state.userMarkerRaw); state.userMarkerRaw = null; }
            // 创建时不带过渡类：首次放置会从地图原点(0,0)飞入，落稳后再启用平滑
            state.userMarker = divMarker([gcjLat, gcjLng], dotHtml, [20, 20], [10, 10], '我的位置');
            state.userMarker._dotColor = dotColor;
            state.userMarker.bindTooltip(tooltipTxt, { direction: 'top', offset: [0, -12], opacity: 0.95 })
                .addTo(state.map);
            var dotEl = state.userMarker.getElement && state.userMarker.getElement();
            if (dotEl) setTimeout(function () { dotEl.classList.add('user-dot-smooth'); }, 150);
        }

        // 首次实时定位在校园附近聚焦用户；远处定位明确回到武大校园全局视野。
        var canChooseInitialView = !state._hasCenteredOnLiveLocation && !!state.map;
        var viewAction = locationViewAction(
            lng, lat, canChooseInitialView, isCached, isManual,
            state._outsideCampusLocationNoticeShown, state._userInteractedWithMap
        );
        if (viewAction === 'user') {
            state.map.setView([gcjLat, gcjLng], 17);
            state._hasCenteredOnLiveLocation = true;
        } else if (viewAction === 'campus') {
            state.map.setView(gcjToLatLng(MAP_CENTER[0], MAP_CENTER[1]), MAP_ZOOM);
            if (!state._outsideCampusLocationNoticeShown) {
                state._outsideCampusLocationNoticeShown = true;
                var outsideCampusMessage = '当前位置不在武大校园附近，已保留校园地图视野';
                _setLocStatus(outsideCampusMessage, 'warn');
                showTopBanner(outsideCampusMessage, 'info');
            }
        }
    }

    // 精度警告 banner（桌面 Chrome IP 定位精度差时弹）
    var _lowAccBanner = null;
    function showLowAccuracyWarning(acc) {
        if (_lowAccBanner) return;
        var msg = acc === 0
            ? '⚠️ 当前位置由 IP 推断，精度差。点右上角「起点」按钮在地图上手动选点。'
            : '⚠️ 定位精度约 ' + Math.round(acc) + 'm（' + (acc > 1000 ? '误差较大' : '可能不够准') + '）。点「起点」按钮手动选点。';
        _lowAccBanner = showTopBanner(msg, 'warning');
    }
    function hideLowAccuracyWarning() {
        if (_lowAccBanner) {
            _lowAccBanner.remove();
            _lowAccBanner = null;
        }
    }

    // 轻量顶部 banner（精度警告 / 手动选点提示）
    function showTopBanner(msg, type) {
        var el = document.createElement('div');
        var bg = type === 'warning' ? '#FFF3CD' : type === 'success' ? '#D4EDDA' : '#D1ECF1';
        var color = type === 'warning' ? '#856404' : type === 'success' ? '#155724' : '#0C5460';
        var border = type === 'warning' ? '#FFC107' : type === 'success' ? '#28A745' : '#17A2B8';
        el.style.cssText = 'position:fixed;top:12px;left:50%;transform:translateX(-50%);z-index:1000;'
            + 'padding:8px 16px;background:' + bg + ';color:' + color + ';border:1px solid ' + border + ';'
            + 'border-radius:6px;font-size:13px;box-shadow:0 2px 8px rgba(0,0,0,0.15);'
            + 'max-width:90%;text-align:center;pointer-events:auto;cursor:pointer;';
        el.textContent = msg;
        el.addEventListener('click', function () { el.remove(); });
        document.body.appendChild(el);
        setTimeout(function () { if (el.parentNode) el.remove(); }, 10000);  // 10 秒自动消失
        return el;
    }

    function renderRoute(routeData) {
        if (!state.map) return;

        state.latestRoute = routeData;
        // 导航态：隐藏最短路径对照线、不 fitBounds（地图由导航引擎北朝上跟随）
        var navActive = window.WhuWalkerNavigation && window.WhuWalkerNavigation.isActive();

        clearMap();

        var recommended = routeData.recommended || [];
        var shortest = routeData.shortest || [];

        if (recommended.length > 0) {
            // 后端返回 GCJ-02，高德瓦片也是 GCJ-02，直接入图（[lat, lng]）
            var recPath = recommended.map(function (c) {
                return gcjToLatLng(c.lng, c.lat);
            });

            // 推荐线配色按出行方式：步行=樱花粉 / 骑行=松绿 / 驾车=黛蓝（响应 mode 优先，兜底当前选择器）
            var routeMode = (routeData && routeData.mode && TRAVEL_MODES[routeData.mode])
                ? routeData.mode : state.travelMode;
            var recColor = (TRAVEL_MODES[routeMode] || TRAVEL_MODES.walk).color;

            state.recommendedLine = L.polyline(recPath, {
                color: recColor,
                weight: navActive ? 7 : 6,
                opacity: 0.9,
                lineJoin: 'round',
                lineCap: 'round',
            }).addTo(state.map);
        }

        if (!navActive && routeData.shortest_baseline_feasible !== false && shortest.length > 0) {
            // 最短路径：灰色虚线对照
            var shortPath = shortest.map(function (c) {
                return gcjToLatLng(c.lng, c.lat);
            });

            state.shortestLine = L.polyline(shortPath, {
                color: '#B5B0AB',
                weight: 4,
                opacity: 0.7,
                dashArray: '6,8',
                lineJoin: 'round',
                lineCap: 'round',
            }).addTo(state.map);
        }

        var pois = routeData.pois || [];
        // 只标前 8 个途经点，避免大量标签遮挡路线；用小圆点，悬停显示名称
        pois.slice(0, 8).forEach(function (poi) {
            var lng = poi.lng || poi.lon;
            var lat = poi.lat;
            if (lng == null || lat == null) return;

            var dotHtml = '<div style="width:10px;height:10px;border-radius:50%;background:#D4915C;'
                + 'border:2px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,0.35);"></div>';
            var marker = divMarker(gcjToLatLng(lng, lat), dotHtml, [10, 10], [5, 5], poi.name || '')
                .addTo(state.map);
            state.poiMarkers.push(marker);
        });

        var bounds = [];
        if (state.recommendedLine) bounds.push(state.recommendedLine.getBounds());
        if (state.shortestLine) bounds.push(state.shortestLine.getBounds());
        state.poiMarkers.forEach(function (m) { bounds.push(m.getLatLng()); });

        if (navActive) {
            // 导航中：新路线（偏航重算/切方式）交给引擎重建投影，视角保持北朝上跟随
            if (window.WhuWalkerNavigation) window.WhuWalkerNavigation.update(routeData);
        } else if (bounds.length > 0) {
            var b = bounds[0];
            bounds.slice(1).forEach(function (x) { b.extend(x); });
            state.map.fitBounds(b, { paddingTopLeft: [40, 90], paddingBottomRight: [40, 40], maxZoom: 17 });
        }
    }

    function clearMap() {
        if (state.recommendedLine) {
            state.map.removeLayer(state.recommendedLine);
            state.recommendedLine = null;
        }
        if (state.shortestLine) {
            state.map.removeLayer(state.shortestLine);
            state.shortestLine = null;
        }
        state.poiMarkers.forEach(function (m) { state.map.removeLayer(m); });
        state.poiMarkers = [];
        if (state.poiFocusMarker) {
            state.map.removeLayer(state.poiFocusMarker);
            state.poiFocusMarker = null;
        }
    }

    // ===================== 路况事件 =====================

    // 路况类型对应的图标、颜色、线型（实线=硬封，虚线=软影响）
    var ROAD_CONDITION_STYLES = {
        closure:     { icon: '🚫', color: '#C0392B', label: '封闭', dash: null },
        construction:{ icon: '🚧', color: '#E67E22', label: '施工', dash: '10 7' },
        event:       { icon: '🎉', color: '#9B59B6', label: '活动', dash: '4 7' },
        flooding:    { icon: '🌊', color: '#2980B9', label: '积水', dash: '7 5' },
        accident:    { icon: '⚠️', color: '#F39C12', label: '事故', dash: '12 7' },
    };
    // 仅供旧版事件记录兼容；新记录必须使用 action + affected_modes。
    var CONDITION_MODE_EFFECTS = {
        closure:      { walk: 'block', bike: 'block', drive: 'block' },
        construction: { walk: 1.5,     bike: 'block', drive: 'block' },
        flooding:     { walk: 'block', bike: 'block', drive: 1.5 },
        accident:     { walk: 1.3,     bike: 1.3,     drive: 'block' },
        event:        { walk: 1.2,     bike: 1.2,     drive: 'block' },
    };
    var COND_STATUS_LABELS = { active: '生效中', scheduled: '未开始', expired: '已结束' };

    function getRoadConditionModeEffect(cond, mode) {
        if (cond && cond.action != null) {
            var affected = Array.isArray(cond.affected_modes) ? cond.affected_modes : [];
            if (!['notice', 'slowdown', 'closure'].includes(cond.action)
                    || !affected.length
                    || affected.some(function (item) { return !['walk', 'bike', 'drive'].includes(item); })) {
                return { status: 'unknown' };
            }
            if (!affected.includes(mode)) return { status: 'unaffected' };
            if (cond.action === 'closure') return { status: 'blocked' };
            if (cond.action === 'slowdown') {
                var multiplier = Number(cond.cost_multiplier);
                return Number.isFinite(multiplier) && multiplier >= 1
                    ? { status: 'slowdown', costMultiplier: multiplier }
                    : { status: 'unknown' };
            }
            if (cond.action === 'notice') return { status: 'notice' };
            return { status: 'unknown' };
        }
        if (cond && Object.prototype.hasOwnProperty.call(cond, 'blocked_modes')) {
            if (!Array.isArray(cond.blocked_modes) || !cond.blocked_modes.length
                    || cond.blocked_modes.some(function (item) { return !['walk', 'bike', 'drive'].includes(item); })) {
                return { status: 'unknown' };
            }
            return { status: cond.blocked_modes.includes(mode) ? 'blocked' : 'unaffected' };
        }
        if (cond && (Object.prototype.hasOwnProperty.call(cond, 'action')
                || Object.prototype.hasOwnProperty.call(cond, 'affected_modes'))) {
            return { status: 'unknown' };
        }
        var legacyEffect = (CONDITION_MODE_EFFECTS[(cond || {}).type] || {})[mode];
        if (legacyEffect === 'block') return { status: 'blocked' };
        if (typeof legacyEffect === 'number') {
            return { status: 'slowdown', costMultiplier: legacyEffect };
        }
        return { status: 'unknown' };
    }

    var ROAD_CONDITION_EFFECT_STYLES = {
        blocked:    { icon: '🚫', color: '#C0392B', label: '封闭', dash: null },
        slowdown:   { icon: '⚠️', color: '#D97706', label: '缓行', dash: '10 6' },
        notice:     { icon: 'ℹ️', color: '#2878A8', label: '仅提示', dash: '3 6' },
        unaffected: { icon: 'ℹ️', color: '#2878A8', label: '本方式不受影响', dash: '3 6' },
        unknown:    { icon: '⚠️', color: '#6B7280', label: '影响待核实', dash: '3 6' },
    };

    function getRoadConditionDisplayStyle(cond, mode) {
        var type = (cond || {}).type;
        var baseStyle = ROAD_CONDITION_STYLES[type]
            || { icon: '⚠️', color: '#999', label: type || '路况', dash: null };
        var hasExplicitEffect = !!cond && (
            cond.action != null
            || Object.prototype.hasOwnProperty.call(cond, 'affected_modes')
            || Object.prototype.hasOwnProperty.call(cond, 'blocked_modes')
        );
        if (!hasExplicitEffect) return baseStyle;
        var effect = getRoadConditionModeEffect(cond, mode);
        return ROAD_CONDITION_EFFECT_STYLES[effect.status] || ROAD_CONDITION_EFFECT_STYLES.unknown;
    }

    function describeRoadConditionModeEffect(cond, mode, modeName) {
        var effect = getRoadConditionModeEffect(cond, mode);
        if (effect.status === 'blocked') return '该路段当前方式（' + modeName + '）禁止通行';
        if (effect.status === 'slowdown') {
            return '当前方式（' + modeName + '）可通行，规划成本约 ×' + effect.costMultiplier;
        }
        if (effect.status === 'notice') return '当前方式（' + modeName + '）仅提示，不改变路线';
        if (effect.status === 'unaffected') return '当前方式（' + modeName + '）不受此事件影响';
        return '当前方式的路线影响未配置，请联系管理员核对';
    }

    // 清除路况标记（线段 + 胶囊）
    function clearRoadConditionMarkers() {
        state.roadConditionMarkers.forEach(function (m) {
            if (state.map) state.map.removeLayer(m);
        });
        state.roadConditionMarkers = [];
    }

    // 拉取并渲染路况。includeAll=true 为管理员视图（含未开始/已结束，灰显）
    function loadAndRenderRoadConditions(includeAll) {
        if (!state.map) return;
        var url = '/api/road-conditions' + (includeAll ? '?all=1' : '');
        apiRequest(url, null, 'GET').then(function (data) {
            clearRoadConditionMarkers();
            state.roadConditionAdminView = !!includeAll;
            var conditions = (data && data.conditions) || [];
            var hasClosure = false, hasSlow = false, hasInfo = false, hasUnknown = false;
            conditions.forEach(function (cond) {
                var active = !includeAll || !cond.status || cond.status === 'active';
                if (active) {
                    var effect = getRoadConditionModeEffect(cond, state.travelMode);
                    if (effect.status === 'blocked') hasClosure = true;
                    else if (effect.status === 'slowdown') hasSlow = true;
                    else if (effect.status === 'notice' || effect.status === 'unaffected') hasInfo = true;
                    else if (effect.status === 'unknown') hasUnknown = true;
                }
                try {
                    renderRoadCondition(cond, !!includeAll);
                } catch (err) {
                    console.warn('[路况] 单条事件渲染失败，跳过:', err, cond && cond.id);
                }
            });
            updateRoadConditionLegend(hasClosure, hasSlow, hasInfo, hasUnknown);
        }).catch(function (e) {
            console.warn('[路况] 加载失败:', e);
        });
    }

    function clearRoadConditionUpdateNotice() {
        var notice = document.getElementById('road-condition-update-notice');
        if (notice) {
            notice.hidden = true;
            notice.textContent = '';
            notice.classList.remove('is-urgent');
        }
        state.roadConditionPendingPreview = null;
    }

    function roadConditionEventKey(event) {
        if (event && event.id != null) return String(event.id);
        return [event && event.name, event && event.road_name, event && event.action,
            event && event.direction].map(function (value) { return String(value || ''); }).join('|');
    }

    function roadConditionEventSignature(event) {
        return JSON.stringify([
            event && event.name || '', event && event.road_name || '', event && event.action || '',
            event && event.direction || '', event && event.start_time || null,
            event && event.end_time || null, event && event.cost_multiplier || null,
        ]);
    }

    function routeConditionEventSignature(event) {
        return JSON.stringify([
            event && event.road_name || '', event && event.name || '', event && event.action || '',
            event && event.direction || '', event && event.start_time || null,
            event && event.end_time || null, event && event.cost_multiplier || null,
        ]);
    }

    function routeEventsDiffer(before, after) {
        function signatures(events) {
            return (Array.isArray(events) ? events : []).map(routeConditionEventSignature).sort();
        }
        return JSON.stringify(signatures(before)) !== JSON.stringify(signatures(after));
    }

    function routePathSignature(route) {
        if (Array.isArray(route && route.recommended_edge_ids)) {
            return JSON.stringify(route.recommended_edge_ids.map(function (edge) {
                return Array.isArray(edge) ? edge.map(String) : edge;
            }));
        }
        if (Array.isArray(route && route.recommended)) {
            return JSON.stringify(route.recommended.map(function (point) {
                if (Array.isArray(point)) return point.map(Number);
                return [Number(point && (point.lng != null ? point.lng : point.lon)), Number(point && point.lat)];
            }));
        }
        return null;
    }

    function changedRoadConditionNames(before, after) {
        var oldEvents = Array.isArray(before && before.road_condition_overview)
            ? before.road_condition_overview : [];
        var newEvents = Array.isArray(after && after.road_condition_overview)
            ? after.road_condition_overview : [];
        var oldByKey = new Map(oldEvents.map(function (event) {
            return [roadConditionEventKey(event), roadConditionEventSignature(event)];
        }));
        var newByKey = new Map(newEvents.map(function (event) {
            return [roadConditionEventKey(event), roadConditionEventSignature(event)];
        }));
        var changed = [];
        oldEvents.concat(newEvents).forEach(function (event) {
            var key = roadConditionEventKey(event);
            if (oldByKey.get(key) === newByKey.get(key)) return;
            var name = String(event.road_name || event.name || '').trim();
            if (name && changed.indexOf(name) === -1) changed.push(name);
        });
        return changed.slice(0, 3);
    }

    function routeLengthMeters(route) {
        var value = Number(route && (route.recommended_length_m != null
            ? route.recommended_length_m : route.distance_m));
        return Number.isFinite(value) && value >= 0 ? value : null;
    }

    function formatRouteDistance(meters) {
        if (!Number.isFinite(meters)) return '距离待核算';
        if (meters >= 1000) return (meters / 1000).toFixed(1) + ' 公里';
        return Math.round(meters / 10) * 10 + ' 米';
    }

    function routeChangeSummary(before, after, roads) {
        var affectedRoads = roads.length ? roads.join('、') : '相关道路';
        var oldLength = routeLengthMeters(before);
        var newLength = routeLengthMeters(after);
        var routeChanged = routePathSignature(before) !== null
            && routePathSignature(after) !== null
            && routePathSignature(before) !== routePathSignature(after);
        if (!routeChanged) {
            return {
                routeChanged: false,
                text: '路况更新影响沿途' + affectedRoads + '。核算后仍推荐沿用当前路线。',
            };
        }
        var summary = '路况变化影响' + affectedRoads + '。新路线约 ' + formatRouteDistance(newLength);
        if (oldLength != null) {
            var delta = newLength - oldLength;
            if (Math.abs(delta) >= 10) {
                summary += '，较原路线' + (delta > 0 ? '长 ' : '短 ')
                    + formatRouteDistance(Math.abs(delta));
            }
            summary += '（原路线约 ' + formatRouteDistance(oldLength) + '）';
        }
        return { routeChanged: true, text: summary + '。' };
    }

    function navigationProgressMoved(before, after) {
        if (!before || !after
                || before.completed_via_count !== after.completed_via_count
                || before.current_leg_index !== after.current_leg_index) return true;
        var oldPoint = before.start && before.start.coordinates;
        var newPoint = after.start && after.start.coordinates;
        if (!oldPoint || !newPoint) return true;
        var toRadians = Math.PI / 180;
        var lat1 = Number(oldPoint.lat) * toRadians;
        var lat2 = Number(newPoint.lat) * toRadians;
        var dLat = lat2 - lat1;
        var dLng = (Number(newPoint.lng) - Number(oldPoint.lng)) * toRadians;
        if (![lat1, lat2, dLng].every(Number.isFinite)) return true;
        var haversine = Math.sin(dLat / 2) * Math.sin(dLat / 2)
            + Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLng / 2) * Math.sin(dLng / 2);
        haversine = Math.max(0, Math.min(1, haversine));
        var distance = 6371000 * 2 * Math.atan2(Math.sqrt(haversine), Math.sqrt(1 - haversine));
        return distance > 20;
    }

    function appendRoadConditionNoticeButton(notice, label, action, onClick) {
        var button = document.createElement('button');
        button.type = 'button';
        button.dataset.action = action;
        button.textContent = label;
        button.addEventListener('click', onClick);
        notice.appendChild(button);
        return button;
    }

    function showRoadConditionPreviewNotice(sourceRouteId, version, before, preview,
                                            navigationProgress, trafficVersion) {
        var notice = document.getElementById('road-condition-update-notice');
        var roads = changedRoadConditionNames(before, preview);
        if (routeEventsDiffer(before && before.route_events, preview && preview.route_events)
                && Array.isArray(preview.route_events)) {
            preview.route_events.forEach(function (event) {
                var name = String(event.road_name || event.name || '').trim();
                if (name && roads.indexOf(name) === -1 && roads.length < 3) roads.push(name);
            });
        }
        var comparison = routeChangeSummary(before, preview, roads);
        notice.textContent = comparison.text;
        notice.hidden = false;
        notice.classList.remove('is-urgent');
        if (!comparison.routeChanged) {
            appendRoadConditionNoticeButton(notice, '知道了', 'dismiss-road-condition-preview', function () {
                clearRoadConditionUpdateNotice();
            });
            return;
        }
        state.roadConditionPendingPreview = {
            sourceRouteId: sourceRouteId,
            version: version,
            trafficVersion: typeof trafficVersion === 'string' ? trafficVersion : null,
            result: preview,
            navigationProgress: navigationProgress
                ? JSON.parse(JSON.stringify(navigationProgress)) : null,
        };
        var accept = appendRoadConditionNoticeButton(
            notice, '采用新路线', 'accept-road-condition-preview', function () {
                return acceptRoadConditionPreview(accept);
            }
        );
    }

    function showRoadConditionBlockedNotice(message, retryAction) {
        var notice = document.getElementById('road-condition-update-notice');
        notice.textContent = message;
        notice.hidden = false;
        notice.classList.add('is-urgent');
        state.roadConditionPendingPreview = null;
        appendRoadConditionNoticeButton(notice, '重试规划', 'retry-road-condition-preview', retryAction);
    }

    function routeUsesLiveDriveTraffic(routeState) {
        if (!routeState || typeof routeState !== 'object') return false;
        if (routeState.travel_mode === 'drive') return true;
        return Array.isArray(routeState.legs) && routeState.legs.some(function (leg) {
            return leg && (leg.travel_mode === 'drive' || leg.mode === 'drive');
        });
    }

    async function acceptRoadConditionPreview(button) {
        var pending = state.roadConditionPendingPreview;
        var current = state.routeStore && state.routeStore.current();
        if (!pending || !current || current.route_id !== pending.sourceRouteId) {
            clearRoadConditionUpdateNotice();
            return false;
        }
        button.disabled = true;
        try {
            var includeLiveTraffic = routeUsesLiveDriveTraffic(current);
            var versionUrl = '/api/road-conditions?version_only=1'
                + (includeLiveTraffic ? '&include_live_traffic=1' : '');
            var latest = await apiRequest(versionUrl, null, 'GET');
            var currentRoute = state.routeStore && state.routeStore.current();
            if (!currentRoute || currentRoute.route_id !== pending.sourceRouteId) {
                clearRoadConditionUpdateNotice();
                return false;
            }
            var trafficChanged = includeLiveTraffic && pending.trafficVersion
                && latest && latest.live_traffic_version !== pending.trafficVersion;
            if (!latest || latest.active_event_version !== pending.version || trafficChanged) {
                state.roadConditionMonitorLastPreviewKey = null;
                clearRoadConditionUpdateNotice();
                await checkRouteConditionVersion();
                return false;
            }
            var navigation = window.WhuWalkerNavigation;
            var navigationActive = navigation && navigation.isActive();
            if (pending.navigationProgress && !navigationActive) {
                state.roadConditionMonitorLastPreviewKey = null;
                clearRoadConditionUpdateNotice();
                await checkRouteConditionVersion();
                return false;
            }
            if (navigationActive) {
                var progress = typeof navigation.getReplanProgress === 'function'
                    ? navigation.getReplanProgress() : null;
                if (!progress) {
                    showRoadConditionBlockedNotice(
                        '无法取得新鲜定位，暂时没有更换路线。请确认定位后重试。',
                        function () {
                            state.roadConditionMonitorLastPreviewKey = null;
                            return checkRouteConditionVersion();
                        }
                    );
                    return false;
                }
                if (navigationProgressMoved(pending.navigationProgress, progress)) {
                    state.roadConditionMonitorLastPreviewKey = null;
                    clearRoadConditionUpdateNotice();
                    await checkRouteConditionVersion();
                    return false;
                }
            }
            var result = pending.result;
            if (!result || !result.route_state
                    || result.route_state.road_condition_version !== pending.version
                    || !Array.isArray(result.recommended) || !result.recommended.length) {
                clearRoadConditionUpdateNotice();
                return false;
            }
            state.routeStore.replace(result.route_state);
            state.latestRoute = result;
            if (state.map) loadAndRenderRoadConditions(state.roadConditionAdminView);
            renderRoute(result);
            showResults(result);
            trackRouteShown();
            clearRoadConditionUpdateNotice();
            return true;
        } catch (error) {
            console.warn('[路况] 重新确认路线预览失败:', error);
            var notice = document.getElementById('road-condition-update-notice');
            if (notice) notice.textContent = '无法确认最新路况，暂时没有更换路线。请稍后重试。';
            button.disabled = false;
            return false;
        }
    }

    function checkRouteConditionVersion() {
        if (state.roadConditionMonitorInFlight || !state.routeStore) return Promise.resolve(false);
        var current = state.routeStore.current();
        var notice = document.getElementById('road-condition-update-notice');
        if (!current || !current.road_condition_version || !notice) {
            clearRoadConditionUpdateNotice();
            return Promise.resolve(false);
        }
        state.roadConditionMonitorInFlight = true;
        var routeId = current.route_id;
        var monitorRoute = state.latestRoute;
        var includeLiveTraffic = routeUsesLiveDriveTraffic(current);
        var versionUrl = '/api/road-conditions?version_only=1'
            + (includeLiveTraffic ? '&include_live_traffic=1' : '');
        return apiRequest(versionUrl, null, 'GET').then(function (data) {
            var latest = state.routeStore && state.routeStore.current();
            if (!latest || latest.route_id !== routeId) {
                clearRoadConditionUpdateNotice();
                return false;
            }
            if (!data || !data.active_event_version) {
                clearRoadConditionUpdateNotice();
                return false;
            }
            var currentTrafficVersion = monitorRoute && monitorRoute.live_traffic
                && monitorRoute.live_traffic.condition_version;
            var trafficChanged = includeLiveTraffic
                && typeof data.live_traffic_version === 'string'
                && data.live_traffic_version !== currentTrafficVersion;
            var eventsChanged = data.active_event_version !== latest.road_condition_version;
            if (!eventsChanged && !trafficChanged) {
                if (state.conditionalRouteStale
                        && state.conditionalRouteStale.routeId === routeId) {
                    state.conditionalRouteStale = null;
                    updateConditionalRouteControls(state.latestRoute);
                }
                clearRoadConditionUpdateNotice();
                return false;
            }
            state.conditionalRouteStale = {
                routeId: routeId,
                activeVersion: String(data.active_event_version),
                routeVersion: String(latest.road_condition_version || ''),
                trafficVersion: trafficChanged ? String(data.live_traffic_version) : null,
            };
            updateConditionalRouteControls(state.latestRoute);
            var previewKey = routeId + ':' + data.active_event_version + ':'
                + (trafficChanged ? data.live_traffic_version : '');
            if (state.roadConditionMonitorLastPreviewKey === previewKey) return false;
            state.roadConditionMonitorLastPreviewKey = previewKey;
            var route = state.latestRoute;
            if (!route || !Array.isArray(route.recommended) || !route.recommended.length) return false;
            var change = { refresh_road_conditions: true };
            var navigation = window.WhuWalkerNavigation;
            if (navigation && navigation.isActive()) {
                if (typeof navigation.getReplanProgress !== 'function') return false;
                var progress = navigation.getReplanProgress();
                if (!progress) {
                    showRoadConditionBlockedNotice(
                        '路况有更新，但当前定位不足以核对剩余路线。请确认定位后重试。',
                        function () {
                            state.roadConditionMonitorLastPreviewKey = null;
                            return checkRouteConditionVersion();
                        }
                    );
                    return false;
                }
                change = { navigation_progress: progress };
            }
            return apiRequest('/api/route/replan', {
                route_state: latest,
                change: change,
            }).then(function (preview) {
                var currentRoute = state.routeStore && state.routeStore.current();
                if (!currentRoute || currentRoute.route_id !== routeId) return false;
                if (!preview || !preview.route_state
                        || preview.route_state.road_condition_version !== data.active_event_version
                        || !Array.isArray(preview.recommended) || !preview.recommended.length) return false;
                if (includeLiveTraffic && typeof data.live_traffic_version === 'string'
                        && (!preview.live_traffic
                            || preview.live_traffic.condition_version !== data.live_traffic_version)) {
                    // The provider snapshot changed between version check and route search.
                    // Keep the current route and let the next monitor tick preview the newer state.
                    state.roadConditionMonitorLastPreviewKey = null;
                    return false;
                }
                var routeChanged = routePathSignature(route) !== null
                    && routePathSignature(preview) !== null
                    && routePathSignature(route) !== routePathSignature(preview);
                var eventsChanged = routeEventsDiffer(route.route_events, preview.route_events);
                if (!routeChanged && !eventsChanged) return false;
                showRoadConditionPreviewNotice(routeId, data.active_event_version, route, preview,
                    change.navigation_progress,
                    includeLiveTraffic ? data.live_traffic_version : null);
                return true;
            }).catch(function (error) {
                var currentRoute = state.routeStore && state.routeStore.current();
                if (!currentRoute || currentRoute.route_id !== routeId) return false;
                if (error && error.code === 'route_state_version_conflict') {
                    state.roadConditionMonitorLastPreviewKey = null;
                    return false;
                }
                if (error && error.code === 'route_not_found') {
                    showRoadConditionBlockedNotice(
                        '当前路线受最新路况影响，尚未找到可核验的替代路线。原路线仍保留，请确认路况后再继续。',
                        function () {
                            state.roadConditionMonitorLastPreviewKey = null;
                            return checkRouteConditionVersion();
                        }
                    );
                    return false;
                }
                console.warn('[路况] 重算路线失败，保留当前路线:', error);
                showRoadConditionBlockedNotice(
                    '暂时无法核验最新路况，当前路线仍保留。请稍后重试。',
                    function () {
                        state.roadConditionMonitorLastPreviewKey = null;
                        return checkRouteConditionVersion();
                    }
                );
                return false;
            });
        }).catch(function (error) {
            console.warn('[路况] 检查路线版本失败:', error);
            var latest = state.routeStore && state.routeStore.current();
            if (latest && latest.route_id === routeId) {
                showRoadConditionBlockedNotice(
                    '暂时无法查询最新路况，当前路线仍保留。请稍后重试。',
                    function () {
                        state.roadConditionMonitorLastPreviewKey = null;
                        return checkRouteConditionVersion();
                    }
                );
            }
            return false;
        }).finally(function () {
            state.roadConditionMonitorInFlight = false;
        });
    }

    function startRoadConditionVersionMonitor() {
        if (state.roadConditionMonitorTimer) return;
        checkRouteConditionVersion();
        state.roadConditionMonitorTimer = setInterval(checkRouteConditionVersion, 30000);
    }

    // 图例只显示当前出行方式下实际出现的路线影响状态。
    function updateRoadConditionLegend(hasClosure, hasSlow, hasInfo, hasUnknown) {
        var elClosure = document.getElementById('legend-closure-item');
        var elSlow = document.getElementById('legend-slow-item');
        var elInfo = document.getElementById('legend-info-item');
        var elUnknown = document.getElementById('legend-unknown-item');
        if (elClosure) elClosure.hidden = !hasClosure;
        if (elSlow) elSlow.hidden = !hasSlow;
        if (elInfo) elInfo.hidden = !hasInfo;
        if (elUnknown) elUnknown.hidden = !hasUnknown;
    }

    function renderRoadCondition(cond, adminView) {
        var style = getRoadConditionDisplayStyle(cond, state.travelMode);
        var inactive = adminView && cond.status && cond.status !== 'active';
        var color = inactive ? '#9AA5B1' : style.color;
        var edge = cond.edge || {};
        var anchor = edge.snap || cond.coordinates || null;
        if (!anchor) return;
        var latlng = gcjToLatLng(anchor.lng, anchor.lat);
        var layers = [];

        // 沿真实路段画高亮线：当前模式禁行画实线，其余影响画虚线区分
        var modeEffect = getRoadConditionModeEffect(cond, state.travelMode);
        var hardClosed = modeEffect.status === 'blocked';
        var geom = edge.geometry_gcj || [];
        if (geom.length >= 2) {
            var lineLatLngs = geom.map(function (p) { return gcjToLatLng(p[0], p[1]); });
            var lineOpt = { color: color, weight: 6, opacity: inactive ? 0.4 : 0.9, lineCap: 'round' };
            if (inactive) {
                lineOpt.dashArray = '3 8';
            } else if (!hardClosed && style.dash) {
                lineOpt.dashArray = style.dash;
            }
            var line = L.polyline(lineLatLngs, lineOpt);
            line.addTo(state.map);
            layers.push(line);
            if (cond.direction === 'forward' || cond.direction === 'reverse') {
                [0, lineLatLngs.length - 1].forEach(function (index, number) {
                    var endpoint = number ? 'B' : 'A';
                    var point = divMarker(lineLatLngs[index],
                        '<div class="whu-road-direction-endpoint">' + endpoint + '</div>',
                        [24, 24], [12, 12], '道路端点 ' + endpoint);
                    point.addTo(state.map);
                    layers.push(point);
                });
            }
        } else if (cond.radius_m) {
            // 兼容旧版半径圆数据
            var circle = L.circle(latlng, {
                radius: cond.radius_m, color: color, weight: 1, opacity: 0.6,
                fillColor: color, fillOpacity: 0.12,
            });
            circle.addTo(state.map);
            layers.push(circle);
        }

        // 吸附点胶囊（加大点击区域）
        var label = cond.name || style.label;
        if (inactive && cond.status) label = label + '（' + COND_STATUS_LABELS[cond.status] + '）';
        var pillHtml = '<div class="whu-map-pill" style="background:' + color + ';color:white;'
            + (inactive ? 'opacity:0.65;' : '') + '">'
            + style.icon + ' ' + escapeHTML(label) + '</div>';
        var marker = divMarker(latlng, pillHtml, [0, 0], [0, 0], label);
        marker.addTo(state.map);
        layers.push(marker);

        var onClick = function () { showConditionPopup(cond, style, color, inactive, layers); };
        layers.forEach(function (ly) { ly.on('click', onClick); });
        state.roadConditionMarkers = state.roadConditionMarkers.concat(layers);
    }

    // 路况事件信息窗
    function showConditionPopup(cond, style, color, inactive, layers) {
        try {
            var edge = cond.edge || {};
            var anchor = edge.snap || cond.coordinates;
            var fmt = function (ts) {
                var d = new Date(ts * 1000);
                var p = function (n) { return (n < 10 ? '0' : '') + n; };
                return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) +
                    ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
            };
            var rows = [];
            if (edge.road_name) rows.push('<div style="font-size:12px;">📍 路段：<b>' + escapeHTML(edge.road_name) + '</b></div>');
            if (cond.direction === 'forward' || cond.direction === 'reverse') {
                rows.push('<div style="font-size:12px;">影响方向：'
                    + (cond.direction === 'forward' ? 'A → B' : 'B → A') + '（见地图端点）</div>');
            }
            if (edge.chain_length_m) {
                rows.push('<div style="color:#888;font-size:12px;">影响长度：约 '
                    + Math.round(edge.chain_length_m) + ' 米（两端路口之间整段）</div>');
            }
            if (!inactive) {
                var modeName = (TRAVEL_MODES[state.travelMode] || {}).label || state.travelMode;
                var effText = '🚦 ' + escapeHTML(describeRoadConditionModeEffect(cond, state.travelMode, modeName));
                rows.push('<div style="font-size:12px;color:' + color + ';">' + effText + '</div>');
            }
            var start = cond.start_time || 0, end = cond.end_time || 0;
            if (start || end) {
                rows.push('<div style="color:#888;font-size:12px;">⏱ '
                    + (start ? fmt(start) : '即时') + ' 至 ' + (end ? fmt(end) : '长期有效') + '</div>');
            }
            if (cond.status && cond.status !== 'active') {
                rows.push('<div style="font-size:12px;color:#9AA5B1;">状态：'
                    + (COND_STATUS_LABELS[cond.status] || cond.status) + '</div>');
            }
            if (cond.description) {
                rows.push('<div style="font-size:12px;color:#555;">' + escapeHTML(cond.description) + '</div>');
            }
            var info = '<div style="padding:4px 2px;font-size:13px;line-height:1.7;min-width:180px;max-width:240px;">' +
                '<div style="font-weight:600;color:' + color + ';margin-bottom:4px;font-size:14px;">' +
                style.icon + ' ' + escapeHTML(cond.name || style.label) + '</div>' +
                rows.join('') +
                '<div class="cond-actions" style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;"></div>' +
                '</div>';

            var popup = L.popup({ offset: [0, -6], closeButton: true, autoPan: true })
                .setContent(info)
                .setLatLng(gcjToLatLng(anchor.lng, anchor.lat));
            layers.forEach(function (ly) { ly.bindPopup(popup); });
            popup.openOn(state.map);

            // 已登录管理员才注入操作按钮
            apiRequest('/api/admin/status', null, 'GET').then(function (data) {
                if (!(data && data.is_admin)) return;
                setTimeout(function () {
                    var area = popup.getElement()
                        ? popup.getElement().querySelector('.cond-actions')
                        : document.querySelector('.leaflet-popup .cond-actions');
                    if (!area) return;
                    var btnStyle = 'border:none;padding:7px 14px;border-radius:8px;font-size:13px;cursor:pointer;font-weight:600;color:white;';
                    if (!cond.end_time && !inactive) {
                        var endBtn = document.createElement('button');
                        endBtn.type = 'button';
                        endBtn.textContent = '⏹ 结束';
                        endBtn.style.cssText = btnStyle + 'background:#7F8C8D;';
                        endBtn.addEventListener('click', function () { endRoadCondition(cond.id, popup); });
                        area.appendChild(endBtn);
                    }
                    var delBtn = document.createElement('button');
                    delBtn.type = 'button';
                    delBtn.textContent = '🗑 删除';
                    delBtn.style.cssText = btnStyle + 'background:#e74c3c;';
                    delBtn.addEventListener('click', function () { deleteRoadCondition(cond.id, popup); });
                    area.appendChild(delBtn);
                }, 80);
            }).catch(function () {});
        } catch (e) {
            console.error('[路况] 信息窗错误:', e);
        }
    }

    // 结束路况（保留记录，end_time=now）
    function endRoadCondition(id, popup) {
        apiRequest('/api/road-conditions/' + id, { action: 'end' }, 'PATCH').then(function () {
            if (popup) state.map.closePopup();
            loadAndRenderRoadConditions(state.roadConditionAdminView);
        }).catch(function (err) {
            alert('结束失败：' + (err && err.message ? err.message : '请重试'));
        });
    }

    // 删除路况事件
    function deleteRoadCondition(id, popup) {
        if (!window.confirm('确定删除这条路况？删除后不可恢复（若只需让它失效，建议用「结束」保留记录）。')) return;
        apiRequest('/api/road-conditions/' + id, null, 'DELETE').then(function () {
            if (popup) state.map.closePopup();
            loadAndRenderRoadConditions(state.roadConditionAdminView);
        }).catch(function (err) {
            alert('删除失败：' + (err && err.message ? err.message : '请重试'));
        });
    }

    // 天气图标映射
    var WEATHER_ICONS = {
        '晴': '☀️', '少云': '🌤', '晴间多云': '🌤', '多云': '⛅', '阴': '☁️',
        '有风': '🌬', '风': '🌬', '霾': '😷', '雾': '🌫',
        '小雨': '🌦', '中雨': '🌧', '大雨': '🌧', '暴雨': '⛈', '阵雨': '🌦',
        '雷阵雨': '⛈', '雨': '🌧', '雪': '🌨', '小雪': '🌨', '中雪': '🌨',
        '大雪': '❄️', '暴雪': '❄️', '雨夹雪': '🌨'
    };

    // 加载实时天气徽章（真实动态路况来源之一：雨雪避坡、高温走树荫）
    function loadWeatherBadge() {
        apiRequest('/api/weather', null, 'GET').then(function (w) {
            if (!w) return;
            var badge = document.getElementById('weather-badge');
            var iconEl = document.getElementById('weather-icon');
            var textEl = document.getElementById('weather-text');
            if (!badge) return;
            var icon = WEATHER_ICONS[w.weather] || '🌡';
            var temp = w.temperature != null ? Math.round(w.temperature) : null;
            var text = w.weather || '';
            if (temp != null) text += ' ' + temp + '°';
            if (w.label) text += ' · ' + w.label;
            if (iconEl) iconEl.textContent = icon;
            if (textEl) textEl.textContent = text;
            badge.title = w.advice || ('当前武汉天气：' + w.weather + (temp != null ? '，' + temp + '°C' : ''));
            badge.hidden = false;
            if (w.slippery) badge.classList.add('weather-slippery');
            else if (w.hot) badge.classList.add('weather-hot');
        }).catch(function () { /* 静默失败 */ });
    }

    // ====== 上报路况（需管理员登录）======
    // HTML 转义（主 IIFE 内的本地工具；候选面板 IIFE 内另有同名函数，作用域独立）
    function escapeHTML(str) {
        if (str == null) return '';
        return String(str).replace(/[&<>"']/g, function (c) {
            return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
        });
    }

    var _pickHandler = null;
    var _pickMarker = null;      // 吸附后的红点
    var _pickEdgeLine = null;    // 吸附路段的高亮预览线
    var _pickBanner = null;      // 选点模式地图顶部浮层提示
    var _isAdmin = false;

    function openRoadReport() {
        // 先检查管理员登录态
        apiRequest('/api/admin/status', null, 'GET').then(function (data) {
            if (data && data.is_admin) {
                _isAdmin = true;
                showRoadReportForm();
                loadAndRenderRoadConditions(true);  // 管理员视图：含未开始/已结束
            } else {
                openAdminLogin();
            }
        }).catch(function () {
            openAdminLogin();
        });
    }

    function showRoadReportForm() {
        var section = document.getElementById('road-report-section');
        if (section) section.hidden = false;
        var hint = document.getElementById('road-report-hint');
        if (hint) hint.textContent = '';
    }

    // 彻底清理选点状态：解绑点击、移除红点与路段预览、清浮层与已选坐标。
    // 取消 / 退出管理 / 提交完成 都必须走这里（修复旧版红点残留在点击位置的 bug）。
    function clearPickState() {
        stopPickLocation();
        if (_pickMarker && state.map) { state.map.removeLayer(_pickMarker); _pickMarker = null; }
        if (_pickEdgeLine && state.map) { state.map.removeLayer(_pickEdgeLine); _pickEdgeLine = null; }
        hidePickBanner();
        state._pickedLng = null;
        state._pickedLat = null;
    }

    function closeRoadReport() {
        var section = document.getElementById('road-report-section');
        if (section) section.hidden = true;
        clearPickState();
        var form = document.getElementById('road-report-form');
        if (form) form.reset();
        syncRoadReportActionFields();
        var loc = document.getElementById('rr-location');
        if (loc) loc.value = '';
    }

    function showPickBanner(text, isError) {
        hidePickBanner();
        if (!state.map) return;
        var el = document.createElement('div');
        el.textContent = text;
        el.style.cssText = 'position:absolute;top:12px;left:50%;transform:translateX(-50%);z-index:1000;'
            + 'background:' + (isError ? 'rgba(192,57,43,0.95)' : 'rgba(33,33,33,0.9)')
            + ';color:white;padding:9px 18px;border-radius:20px;font-size:13px;max-width:86%;text-align:center;'
            + 'box-shadow:0 2px 10px rgba(0,0,0,0.25);pointer-events:auto;cursor:pointer;';
        // 点击浮层可取消选点
        el.addEventListener('click', function () {
            stopPickLocation();
            hidePickBanner();
            var section = document.getElementById('road-report-section');
            if (section) section.hidden = false;
        });
        state.map.getContainer().appendChild(el);
        _pickBanner = el;
    }

    function hidePickBanner() {
        if (_pickBanner && _pickBanner.parentNode) _pickBanner.parentNode.removeChild(_pickBanner);
        _pickBanner = null;
    }

    // ====== 管理员登录 ======
    function openAdminLogin() {
        var section = document.getElementById('admin-login-section');
        if (section) section.hidden = false;
        var hint = document.getElementById('admin-login-hint');
        if (hint) hint.textContent = '';
        var pwd = document.getElementById('admin-password');
        if (pwd) pwd.value = '';
        setTimeout(function () { if (pwd) pwd.focus(); }, 100);
    }

    function closeAdminLogin() {
        var section = document.getElementById('admin-login-section');
        if (section) section.hidden = true;
    }

    function handleAdminLogin(e) {
        e.preventDefault();
        var pwd = document.getElementById('admin-password');
        var password = pwd ? pwd.value : '';
        var hint = document.getElementById('admin-login-hint');
        var submitBtn = document.getElementById('admin-login-submit');
        if (submitBtn) { submitBtn.disabled = true; submitBtn.textContent = '登录中…'; }

        apiRequest('/api/admin/login', { password: password }).then(function () {
            _isAdmin = true;
            closeAdminLogin();
            showRoadReportForm();
            loadAndRenderRoadConditions(true);  // 进入管理视图
        }).catch(function (err) {
            if (hint) hint.textContent = (err && err.message) ? err.message : '登录失败，请重试';
            if (pwd) pwd.select();
        }).finally(function () {
            if (submitBtn) { submitBtn.disabled = false; submitBtn.textContent = '登录'; }
        });
    }

    function adminLogout() {
        apiRequest('/api/admin/logout', {}).catch(function () {}).then(function () {
            _isAdmin = false;
            closeRoadReport();               // 内含 clearPickState，红点必被移除
            loadAndRenderRoadConditions(false);  // 回到普通用户视图
        });
    }

    function startPickLocation() {
        if (!state.map) {
            var hint0 = document.getElementById('road-report-hint');
            if (hint0) hint0.textContent = '地图尚未加载，请稍后再试';
            return;
        }
        // 重置上一次选择，进入地图选点模式
        if (_pickMarker) { state.map.removeLayer(_pickMarker); _pickMarker = null; }
        if (_pickEdgeLine) { state.map.removeLayer(_pickEdgeLine); _pickEdgeLine = null; }
        state._pickedLng = null;
        state._pickedLat = null;
        var loc0 = document.getElementById('rr-location');
        if (loc0) loc0.value = '';

        var section = document.getElementById('road-report-section');
        if (section) section.hidden = true;
        showPickBanner('📍 请直接点击事发路段，系统会自动吸附到道路上（点此取消）');

        if (_pickHandler) return;
        _pickHandler = function (e) {
            var gcjLng = e.latlng.lng, gcjLat = e.latlng.lat;
            showPickBanner('⏳ 正在吸附到道路…');
            var snapQuery = 'lng=' + encodeURIComponent(gcjLng)
                + '&lat=' + encodeURIComponent(gcjLat);
            var reportAction = document.getElementById('rr-action');
            var reportType = document.getElementById('rr-type');
            var reportModes = getSelectedRoadReportModes();
            if (reportAction && reportAction.value && reportModes.length && reportType) {
                snapQuery += '&type=' + encodeURIComponent(reportType.value)
                    + '&action=' + encodeURIComponent(reportAction.value)
                    + '&modes=' + encodeURIComponent(reportModes.join(','));
                if (reportAction.value === 'slowdown') {
                    var reportCost = document.getElementById('rr-cost-multiplier');
                    if (reportCost) snapQuery += '&cost_multiplier=' + encodeURIComponent(reportCost.value);
                }
            }
            apiRequest('/api/road-conditions/snap?' + snapQuery, null, 'GET')
                .then(function (data) {
                    var snap = data && data.snap;
                    if (!snap) {
                        showPickBanner('⚠️ 吸附失败，请再点一次道路', true);
                        return;
                    }
                    // 吸附成功：红点落到路上，并高亮该路段
                    if (_pickMarker) state.map.removeLayer(_pickMarker);
                    if (_pickEdgeLine) state.map.removeLayer(_pickEdgeLine);
                    var snapLatLng = gcjToLatLng(snap.snap_lng_gcj, snap.snap_lat_gcj);
                    var pickHtml = '<div style="width:16px;height:16px;background:#e74c3c;border-radius:50%;'
                        + 'border:2px solid white;box-shadow:0 1px 4px rgba(0,0,0,0.4);"></div>';
                    _pickMarker = divMarker(snapLatLng, pickHtml, [16, 16], [8, 8], '事发位置')
                        .addTo(state.map);
                    if ((snap.geometry_gcj || []).length >= 2) {
                        var edgeLatLngs = snap.geometry_gcj.map(function (p) {
                            return gcjToLatLng(p[0], p[1]);
                        });
                        _pickEdgeLine = L.polyline(edgeLatLngs, {
                            color: '#FFD400', weight: 8, opacity: 0.75, lineCap: 'round',
                        }).addTo(state.map);
                    }
                    // 提交时仍发原始点击点，服务端重新吸附（不信任前端）
                    state._pickedLng = gcjLng;
                    state._pickedLat = gcjLat;
                    stopPickLocation();
                    hidePickBanner();
                    if (section) section.hidden = false;
                    var loc = document.getElementById('rr-location');
                    if (loc) loc.value = (snap.road_name || '未命名道路')
                        + '（吸附偏移 ' + (snap.dist_m != null ? snap.dist_m : '?') + ' 米）';
                    var hint = document.getElementById('road-report-hint');
                    if (hint) {
                        hint.style.color = '#27AE60';
                        hint.textContent = '已吸附到「' + (snap.road_name || '未命名道路')
                            + '」，偏移 ' + (snap.dist_m != null ? snap.dist_m : '?') + ' 米'
                            + (snap.chain_length_m
                                ? '，关联路段约 ' + Math.round(snap.chain_length_m) + ' 米'
                                : '');
                    }
                })
                .catch(function (err) {
                    var msg = err && err.message ? err.message : '吸附失败';
                    showPickBanner('⚠️ ' + msg + '，请点在道路上重试', true);
                });
        };
        state.map.on('click', _pickHandler);
    }

    function stopPickLocation() {
        if (_pickHandler) {
            state.map.off('click', _pickHandler);
            _pickHandler = null;
        }
    }

    function handleRoadReportSubmit(e) {
        e.preventDefault();
        var type = document.getElementById('rr-type').value;
        var actionEl = document.getElementById('rr-action');
        var action = actionEl ? actionEl.value : '';
        var affectedModes = getSelectedRoadReportModes();
        var name = document.getElementById('rr-name').value.trim();
        var descEl = document.getElementById('rr-desc');
        var desc = descEl ? descEl.value.trim() : '';
        var lng = state._pickedLng;
        var lat = state._pickedLat;

        var hint = document.getElementById('road-report-hint');
        if (hint) hint.style.color = '';
        if (lng == null || lat == null) {
            if (hint) hint.textContent = '请先在地图上选择事发路段';
            return;
        }
        if (!name) {
            if (hint) hint.textContent = '请填写事件名称';
            return;
        }
        if (!action) {
            if (hint) hint.textContent = '请明确选择仅提示、缓行或封路';
            return;
        }
        if (!affectedModes.length) {
            if (hint) hint.textContent = '请至少选择一种受影响的出行方式';
            return;
        }

        var costMultiplier = null;
        if (action === 'slowdown') {
            var costEl = document.getElementById('rr-cost-multiplier');
            costMultiplier = costEl ? Number(costEl.value) : NaN;
            if (!Number.isFinite(costMultiplier) || costMultiplier < 1 || costMultiplier > 5) {
                if (hint) hint.textContent = '缓行成本倍数需在 1 到 5 之间';
                return;
            }
        }

        var startTime = document.getElementById('rr-start-time').value;
        var endTime = document.getElementById('rr-end-time').value;
        if (startTime && endTime && endTime <= startTime) {
            if (hint) hint.textContent = '结束时间必须晚于开始时间';
            return;
        }

        var submitBtn = document.getElementById('rr-submit-btn');
        if (submitBtn) { submitBtn.disabled = true; submitBtn.textContent = '提交中…'; }

        var payload = {
            type: type, action: action, affected_modes: affectedModes,
            name: name, lng: lng, lat: lat, description: desc,
        };
        if (action === 'slowdown') payload.cost_multiplier = costMultiplier;
        if (startTime) payload.start_time = startTime;
        if (endTime) payload.end_time = endTime;

        apiRequest('/api/road-conditions', payload).then(function () {
            var actionSummary = action === 'closure' ? '封路并绕行'
                : action === 'slowdown' ? '允许通行并增加规划成本' : '发布提示，不改变路线';
            if (hint) {
                hint.style.color = '#27AE60';
                hint.textContent = '已发布：' + actionSummary + '；仅作用于所选出行方式。';
            }
            clearPickState();
            loadAndRenderRoadConditions(true);  // 保持管理员视图刷新
            setTimeout(function () {
                closeRoadReport();
                if (submitBtn) { submitBtn.disabled = false; submitBtn.textContent = '提交'; }
            }, 1200);
        }).catch(function (err) {
            if (hint) {
                hint.style.color = '#C0392B';
                hint.textContent = '提交失败：' + (err && err.message ? err.message : '请重试');
            }
            if (submitBtn) { submitBtn.disabled = false; submitBtn.textContent = '提交'; }
        });
    }

    function getSelectedRoadReportModes() {
        return ['walk', 'bike', 'drive'].filter(function (mode) {
            var input = document.getElementById('rr-mode-' + mode);
            return !!(input && input.checked);
        });
    }

    function syncRoadReportActionFields() {
        var action = document.getElementById('rr-action');
        var costWrap = document.getElementById('rr-cost-wrap');
        var costInput = document.getElementById('rr-cost-multiplier');
        var usesCost = !!(action && action.value === 'slowdown');
        if (costWrap) costWrap.hidden = !usesCost;
        if (costInput) costInput.required = usesCost;
    }

    // ===================== 实时导航（高德同款沉浸态） =====================

    function subscribeLocation(fn) {
        state.locSubscribers.push(fn);
        return function () {
            var i = state.locSubscribers.indexOf(fn);
            if (i >= 0) state.locSubscribers.splice(i, 1);
        };
    }

    var _navToastTimer = null;
    function showNavToast(msg) {
        var t = document.getElementById('nav-toast');
        if (!t) return;
        t.textContent = msg;
        t.hidden = false;
        if (_navToastTimer) clearTimeout(_navToastTimer);
        _navToastTimer = setTimeout(function () { t.hidden = true; }, 2600);
    }

    function renderNavCard(d) {
        var iconBox = document.getElementById('nav-card-icon');
        var arrow = iconBox ? iconBox.querySelector('.nav-card__arrow') : null;
        var emoji = document.getElementById('nav-card-emoji');
        if (iconBox && arrow && emoji) {
            if (d.icon === 'arrow') {
                arrow.hidden = false;
                emoji.hidden = true;
                arrow.style.transform = 'rotate(' + (d.angle || 0) + 'deg)';
            } else {
                arrow.hidden = true;
                emoji.hidden = false;
                emoji.textContent = d.icon === 'arrive' ? '🏁' : '⭐';
            }
        }
        var distEl = document.getElementById('nav-maneuver-dist');
        if (distEl) distEl.textContent = d.maneuverDist || '';
        var mainEl = document.getElementById('nav-instruction');
        if (mainEl) mainEl.textContent = d.main || '';
        var subEl = document.getElementById('nav-sub');
        if (subEl) subEl.textContent = d.sub || '';
        var rdEl = document.getElementById('nav-remain-dist');
        if (rdEl) rdEl.textContent = d.remainingText || '—';
        var tmEl = document.getElementById('nav-remain-time');
        if (tmEl) tmEl.textContent = d.remainingMin ? '约 ' + d.remainingMin + ' 分钟' : '';
        var roadEl = document.getElementById('nav-remain-road');
        if (roadEl) roadEl.textContent = d.roadName || '';
    }

    function syncMuteIcon() {
        var ic = document.getElementById('nav-mute-icon');
        var button = document.getElementById('nav-mute');
        var voice = window.WhuWalkerVoiceOutput;
        if (!voice) return;
        var mode = voice.getMode ? voice.getMode() : (voice.isMuted() ? 'silent' : 'standard');
        var labels = { standard: '标准播报', concise: '精简播报', silent: '静音' };
        var icons = { standard: '🔊', concise: '🔉', silent: '🔇' };
        if (ic) ic.textContent = icons[mode] || icons.standard;
        if (button) {
            button.setAttribute('aria-label', '语音模式：' + (labels[mode] || labels.standard));
            button.title = '点击切换语音模式（标准、精简、静音）';
        }
    }

    function startNavigation() {
        if (state.productMode === 'planning' || !isNavigationDevice()) {
            showTopBanner('电脑端用于路线规划，请复制手机打开链接后开始实时导航。', 'info');
            return;
        }
        var route = state.latestRoute;
        var Nav = window.WhuWalkerNavigation;
        if (!Nav || !state.map) return;
        if (!route || !(route.recommended || []).length) {
            showError('还没有路线', '先规划一条路线，再开始导航。');
            return;
        }
        // 导航态不显示最短路径灰线（等下引擎接管后重绘）
        if (state.shortestLine) {
            state.map.removeLayer(state.shortestLine);
            state.shortestLine = null;
        }

        var overlay = document.getElementById('nav-overlay');
        var arriveBox = document.getElementById('nav-arrive');
        if (arriveBox) arriveBox.hidden = true;
        syncMuteIcon();

        var routeState = state.routeStore ? state.routeStore.current() : null;
        var navRequest = routeState || { end: route.end || null };
        var ok = Nav.start({
            map: state.map,
            routeData: route,
            request: navRequest,
            onCard: renderNavCard,
            onGps: function (stale) {
                var w = document.getElementById('nav-gps-warn');
                if (w) w.hidden = !stale;
            },
            onArrive: function (endName) {
                var box = document.getElementById('nav-arrive');
                var nm = document.getElementById('nav-arrive-name');
                if (nm) nm.textContent = endName || '';
                if (box) box.hidden = false;
                trackRouteSignal(
                    'navigation_completed',
                    state.routeStore ? state.routeStore.current() : null
                );
                trackEvent('nav_arrive', { mode: route.mode || 'walk' });
            },
            onToast: showNavToast,
            onConditionalChoice: function (routeData, outcome, routeLabel) {
                applyConditionalRouteChoice(routeData, outcome, routeLabel, true);
            },
            onConditionalExpired: function (selection) {
                var currentRoute = state.latestRoute;
                var currentPolicy = currentRoute && currentRoute.conditional_execution_policy;
                if (!currentPolicy || !selection) return;
                var nextPolicy = Object.assign({}, currentPolicy, {
                    selected_outcome: 'unknown',
                    selected_route_label: currentPolicy.fallback_label,
                    selected_at_epoch: Date.now() / 1000,
                });
                state.latestRoute = Object.assign({}, currentRoute, {
                    conditional_execution_policy: nextPolicy,
                });
                updateConditionalRouteControls(state.latestRoute);
            },
            onConditionalStateChange: function (snapshot) {
                updateConditionalRouteControls(state.latestRoute, snapshot);
            },
            onRouteState: function (nextRouteState) {
                adoptRouteState({ route_state: nextRouteState });
            },
            onProgress: function (path) {
                if (state.recommendedLine) {
                    state.recommendedLine.setLatLngs(path.map(function (point) {
                        return gcjToLatLng(point.lng, point.lat);
                    }));
                }
            },
            onFollowChange: function (following) {
                var btn = document.getElementById('nav-recenter');
                if (btn) btn.hidden = following;
            },
            onStateChange: function (active) {
                if (!active) {
                    document.body.classList.remove('nav-running');
                    if (overlay) overlay.hidden = true;
                    if (state._navUnsubscribe) { state._navUnsubscribe(); state._navUnsubscribe = null; }
                    if (state.latestRoute) renderRoute(state.latestRoute);
                    updateConditionalRouteControls(state.latestRoute);
                    refreshNavigationMapSize();
                }
            },
            renderRoute: function (data) { renderRoute(data); },
        });
        if (!ok) {
            showError('导航启动失败', '路线数据不完整，重新规划一次试试。');
            return;
        }
        if (window.WhuWalkerLocation && typeof window.WhuWalkerLocation.startNavigation === 'function') {
            try { window.WhuWalkerLocation.startNavigation(); }
            catch (e) { showTopBanner('后台定位未能启动，请保持导航页面在前台。', 'warning'); }
        }
        trackRouteSignal('navigation_started', routeState);

        document.body.classList.add('nav-running');
        if (overlay) overlay.hidden = false;
        updateConditionalRouteControls(route, Nav.getConditionalState
            ? Nav.getConditionalState() : null);
        refreshNavigationMapSize();
        state._navUnsubscribe = subscribeLocation(function (loc) { Nav.onFix(loc); });

        // 立即推一次已有位置（避免等下一个 GPS 回调）
        if (state.userLocation) Nav.onFix(state.userLocation);
        // 后台补定位（已有 watch 在跑则几乎立即回调）
        try { startTracking(true); } catch (e) { /* ignore */ }

        // 移动端点地图面板可见（桌面端无影响）
        var mapPanel = document.getElementById('map-panel');
        if (mapPanel && window.innerWidth <= 767 && mapPanel.scrollIntoView) {
            mapPanel.scrollIntoView({ block: 'start' });
        }
        trackEvent('nav_start', { mode: route.mode || state.travelMode });
    }

    function refreshNavigationMapSize() {
        var refresh = function () {
            if (state.map) state.map.invalidateSize({ pan: false, debounceMoveend: true });
        };
        if (window.requestAnimationFrame) window.requestAnimationFrame(refresh);
        else setTimeout(refresh, 0);
    }

    function stopNavigation() {
        var Nav = window.WhuWalkerNavigation;
        if (Nav && Nav.isActive()) Nav.stop();  // onStateChange(false) 里收 UI
        else if (window.WhuWalkerLocation && typeof window.WhuWalkerLocation.stopNavigation === 'function') {
            try { window.WhuWalkerLocation.stopNavigation(); } catch (e) { /* ignore */ }
        }
        var w = document.getElementById('nav-gps-warn');
        if (w) w.hidden = true;
        var t = document.getElementById('nav-toast');
        if (t) t.hidden = true;
        var btn = document.getElementById('nav-recenter');
        if (btn) btn.hidden = true;
    }

    window.__whuWalkerNavigationServiceStopped = function () {
        var Nav = window.WhuWalkerNavigation;
        if (Nav && Nav.isActive() && !Nav.isArrived()) {
            Nav.stop();
            showNavToast('后台导航已结束');
        }
    };

    // ===================== 语音输入 =====================

    function setVoiceBtnState(listening) {
        var btn = document.getElementById('voice-btn');
        if (btn) btn.classList.toggle('listening', !!listening);
    }

    function showVoiceUnsupported(reason) {
        if (reason === 'wechat') {
            showTopBanner('微信里语音用不了：点右上角「⋯」→「在浏览器打开」就能语音输入', 'info');
        } else if (reason === 'permission') {
            showTopBanner('麦克风权限被拒绝，可在浏览器设置里开启后重试', 'warning');
        } else {
            showTopBanner('当前浏览器不支持语音输入，换 Chrome / Edge，或安装珞珈智行 App', 'info');
        }
    }

    // 按住说话：pointerdown → press；pointerup → release；上滑超过阈值 → cancel（单向，越过即取消）
    var voiceHold = {
        active: false, pointerId: null, startY: 0,
        cancelled: false, committed: false, baseText: '',
    };
    var VOICE_CANCEL_DY = 70;

    function resetVoiceBtn() {
        var btn = document.getElementById('voice-btn');
        if (btn) btn.classList.remove('listening', 'will-cancel');
        if (btn) btn.blur();
    }

    function startVoiceHold(clientY, pointerId) {
        var VI = window.WhuWalkerVoiceInput;
        var input = document.getElementById('nl-input');
        var btn = document.getElementById('voice-btn');
        if (!VI || !input || voiceHold.active) return;

        var cap = VI.capability();
        if (!cap.ok) { showVoiceUnsupported(cap.reason); return; }

        voiceHold.active = true;
        voiceHold.pointerId = pointerId;
        voiceHold.startY = clientY;
        voiceHold.cancelled = false;
        voiceHold.committed = false;
        voiceHold.baseText = input.value.trim();

        if (btn) btn.classList.add('listening');
        VI.press({
            onStateChange: function (s) {
                setVoiceBtnState(s === 'listening');
                if (s === 'idle') {
                    voiceHold.active = false;
                    resetVoiceBtn();
                    // 取消、没说话、无匹配：还原按下前的输入框内容
                    if (!voiceHold.committed) {
                        input.value = voiceHold.baseText;
                        input.dispatchEvent(new Event('input'));
                    }
                }
            },
            onInterim: function (text) {
                input.value = voiceHold.baseText ? (voiceHold.baseText + ' ' + text) : text;
                input.dispatchEvent(new Event('input'));
            },
            onFinal: function (text) {
                voiceHold.committed = true;
                input.value = voiceHold.baseText ? (voiceHold.baseText + ' ' + text) : text;
                input.dispatchEvent(new Event('input'));
                setVoiceBtnState(false);
                var submitBtn = document.getElementById('submit-btn');
                if (submitBtn && text.trim()) submitBtn.click();
            },
            onUnsupported: function (reason) {
                setVoiceBtnState(false);
                showVoiceUnsupported(reason);
            },
            onError: function (msg) {
                setVoiceBtnState(false);
                showTopBanner('🎤 ' + msg, 'info');
            },
        });
    }

    function moveVoiceHold(clientY, pointerId) {
        if (!voiceHold.active || pointerId !== voiceHold.pointerId || voiceHold.cancelled) return;
        if (voiceHold.startY - clientY > VOICE_CANCEL_DY) {
            voiceHold.cancelled = true;
            var btn = document.getElementById('voice-btn');
            var VI = window.WhuWalkerVoiceInput;
            if (btn) { btn.classList.add('will-cancel'); btn.classList.remove('listening'); }
            if (VI) VI.setCancelHint(true);
        }
    }

    function endVoiceHold(pointerId, abort) {
        if (!voiceHold.active || (pointerId != null && pointerId !== voiceHold.pointerId)) return;
        var VI = window.WhuWalkerVoiceInput;
        voiceHold.active = false;
        resetVoiceBtn();
        if (!VI) return;
        if (abort || voiceHold.cancelled) VI.cancel();
        else VI.release();
    }

    function clearRouteResult() {
        stopNavigation();
        clearMap();
        var section = document.getElementById('results-section');
        if (section) section.hidden = true;
        document.body.classList.remove('has-route-results');
        syncRouteStrategyUI();
    }

    // 定位单个 POI：清空现有覆盖物，移动地图中心到该 POI 并高亮标记
    function focusPoiOnMap(poi) {
        if (!state.map) return;
        var lng = poi.lon != null ? poi.lon : poi.lng;
        var lat = poi.lat;
        if (lng == null || lat == null) return;

        if (state.poiFocusMarker) state.map.removeLayer(state.poiFocusMarker);
        var pillHtml = '<div class="whu-map-pill whu-map-pill-poi">' + escapeHtml(poi.name || 'POI') + '</div>';
        var marker = divMarker(gcjToLatLng(lng, lat), pillHtml, [0, 0], [0, 0], poi.name || '')
            .addTo(state.map);
        state.poiFocusMarker = marker;
        state.map.setView(gcjToLatLng(lng, lat), 17);
    }

    // 返回键：清空路线 + 清空对话 + 复位地图，回到初始欢迎状态
    function handleReset() {
        cancelActiveRuns();
        state.requestSeq += 1;
        state.conversationEpoch += 1;
        state.latestRouteTurnId = state.nextConversationTurnId + 1;
        state.latestRouteSequence = 0;
        stopNavigation();     // 退出实时导航
        // 1. 清空路线、路线途经标记和手动选点
        stopPointPick();
        clearMapPoints();
        clearActiveCandidateMarkers();
        clearMap();
        // 2. 复位地图视角（GCJ 中心点转 WGS-84）
        if (state.map) {
            var resetCenter = gcjToLatLng(MAP_CENTER[0], MAP_CENTER[1]);
            var resetZoom = window.innerWidth <= 767 ? 14 : MAP_ZOOM;
            state.map.setView(resetCenter, resetZoom);
            state._userInteractedWithMap = false;
        }
        // 3. 清空对话气泡（保留欢迎元素）
        var chatContent = document.getElementById('chat-content');
        if (chatContent) {
            chatContent.querySelectorAll('.chat-bubble-row').forEach(function (b) {
                b.remove();
            });
        }
        // 4. 恢复欢迎元素
        var welcomeBubble = document.getElementById('welcome-bubble');
        var shortcutCards = document.getElementById('shortcut-cards-row');
        if (welcomeBubble) welcomeBubble.style.display = '';
        if (shortcutCards) shortcutCards.style.display = '';
        // 5. 隐藏结果区
        var results = document.getElementById('results-section');
        if (results) results.hidden = true;
        document.body.classList.remove('has-route-results');
        var suggestions = document.getElementById('suggestions-area');
        if (suggestions) suggestions.hidden = true;
        // 6. 清空多轮对话上下文
        state.conversationHistory = [];
        state.diningCandidatePages.clear();
        state.pendingIntent = null;
        state.pendingServerTaskId = null;
        state.pendingServerTaskRevision = null;
        state.pendingServerQuestion = null;
        state.pendingServerTaskTurnId = 0;
        state.latestRoute = null;
        state.conditionalRouteSelection = null;
        state.serverConversationId = null;
        state.restoredPending = null;
        try { localStorage.removeItem(getServerConversationKey()); } catch (e) {}
        try { localStorage.removeItem(SERVER_CONVERSATION_KEY); } catch (e) {}
        if (state.routeStore) state.routeStore.replace(null);
        saveContext();
        // 7. 清空输入框
        var nlInput = document.getElementById('nl-input');
        if (nlInput) { nlInput.value = ''; nlInput.style.height = 'auto'; }
        // 8. 隐藏错误与加载遮罩
        hideError();
        hideLoading();
        // 9. 重置快捷 chip 高亮
        state.activeMode = null;
        syncRouteStrategyUI();
        document.querySelectorAll('.quick-chip').forEach(function (c) { c.classList.remove('active'); });
    }

    // 预计用时文案：后端 duration_min 优先（≥1 分钟"约 X 分钟"，<1 显示"约 1 分钟"）；
    // 后端未给时用前端兜底速度 walk 4.5 / bike 14 / drive 25 km/h 按推荐距离估算
    function estimateDurationText(data) {
        var min = data ? data.duration_min : null;
        if (min == null || isNaN(min) || min <= 0) {
            var recM = (data && (data.recommended_length_m || data.distance_m)) || 0;
            var mode = (data && data.mode && TRAVEL_MODES[data.mode]) ? data.mode : state.travelMode;
            var speed = (TRAVEL_MODES[mode] || TRAVEL_MODES.walk).speedKmh;
            min = recM > 0 ? (recM / 1000) / speed * 60 : null;
        }
        if (min == null || isNaN(min)) return '—';
        return '约 ' + Math.max(1, Math.round(min)) + ' 分钟';
    }

    var STRATEGY_LABELS = {
        shortest: '最短路径',
        recommended: '综合推荐',
        scenery: '风景优先',
        greenery: '绿意优先',
        flat: '平坦优先',
        custom: '个性化路线',
    };

    function endpointLabel(endpoint, fallback) {
        if (!endpoint || typeof endpoint !== 'object') return fallback;
        return endpoint.name || endpoint.label || fallback;
    }

    function strategyWeightsText(strategy) {
        var weights = strategy && strategy.weights;
        if (!weights) return '使用当前路线策略';
        var d = Number(weights.distance || 0);
        var s = Number(weights.slope || 0);
        var c = Number(weights.scenery || 0);
        var g = Number(weights.greenery || 0);
        var parts = ['距离 ' + Math.round(d * 100) + '%', '平坦 ' + Math.round(s * 100) + '%', '风景 ' + Math.round(c * 100) + '%'];
        if (g > 0) parts.push('绿量 ' + Math.round(g * 100) + '%');
        return parts.join(' · ');
    }

    function formatStepDistance(value) {
        var metres = Number(value || 0);
        if (!isFinite(metres) || metres <= 0) return '';
        return metres >= 1000 ? (metres / 1000).toFixed(1) + ' km' : Math.round(metres) + ' m';
    }

    function renderDesktopRouteWorkbench(data) {
        if (state.productMode !== 'planning') return;
        var details = document.getElementById('desktop-route-details');
        if (details) details.open = false;
        var stepsList = document.getElementById('desktop-route-steps');
        if (!stepsList) return;
        stepsList.innerHTML = '';
        var steps = Array.isArray(data.steps) ? data.steps : [];
        var stepCount = document.getElementById('desktop-route-step-count');
        if (stepCount) stepCount.textContent = steps.length ? steps.length + ' 段 · 展开查看' : '暂无分段';
        if (!steps.length) {
            var empty = document.createElement('li');
            empty.className = 'desktop-route-step desktop-route-step--empty';
            empty.textContent = '这条路线暂无分段指引，可查看地图。';
            stepsList.appendChild(empty);
            return;
        }
        steps.forEach(function (step, index) {
            var li = document.createElement('li');
            li.className = 'desktop-route-step';
            var button = document.createElement('button');
            button.type = 'button';
            button.className = 'desktop-route-step__button';
            var marker = document.createElement('span');
            marker.className = 'desktop-route-step__index';
            marker.textContent = step.type === 'arrive' ? '✓' : String(index + 1);
            var body = document.createElement('span');
            body.className = 'desktop-route-step__body';
            var text = document.createElement('strong');
            text.textContent = step.text || step.instruction || '沿路线继续前行';
            var meta = document.createElement('small');
            var metaParts = [];
            var dist = formatStepDistance(step.distance_m);
            if (dist) metaParts.push('本段 ' + dist);
            if (step.road_name) metaParts.push(step.road_name);
            meta.textContent = metaParts.join(' · ') || '点击查看位置';
            body.appendChild(text);
            body.appendChild(meta);
            button.appendChild(marker);
            button.appendChild(body);
            if (step.point && isFinite(step.point.lng) && isFinite(step.point.lat)) {
                button.addEventListener('click', function () {
                    if (!state.map) return;
                    document.querySelectorAll('.desktop-route-step').forEach(function (el) {
                        el.classList.remove('is-active');
                    });
                    li.classList.add('is-active');
                    state.map.setView(gcjToLatLng(Number(step.point.lng), Number(step.point.lat)), Math.max(state.map.getZoom(), 17));
                });
            } else {
                button.disabled = true;
            }
            li.appendChild(button);
            stepsList.appendChild(li);
        });
    }

    function routePlanText() {
        var data = state.latestRoute || {};
        var current = state.routeStore ? state.routeStore.current() : null;
        var strategy = (current && current.strategy) || data.strategy || {};
        var lines = [];
        if (current) {
            lines.push(endpointLabel(current.start, '起点') + ' → ' + endpointLabel(current.end, '终点'));
        } else {
            lines.push('珞珈智行路线方案');
        }
        lines.push('方式：' + (TRAVEL_MODES[data.mode || state.travelMode] || TRAVEL_MODES.walk).label);
        lines.push('策略：' + (STRATEGY_LABELS[strategy.name] || '综合推荐') + '（' + strategyWeightsText(strategy) + '）');
        lines.push('距离：' + Number(data.recommended_length_m || data.distance_m || 0).toFixed(0) + ' m；用时：' + estimateDurationText(data));
        if (data.hard_budget_fallback) lines.push('说明：原偏好路线超过上限，已采用符合上限的最短路线。');
        if (data.explanation) lines.push('说明：' + data.explanation);
        var steps = Array.isArray(data.steps) ? data.steps : [];
        if (steps.length) {
            lines.push('分段路线：');
            steps.forEach(function (step, index) {
                var dist = formatStepDistance(step.distance_m);
                lines.push((index + 1) + '. ' + (step.text || step.instruction || '沿路线继续前行') + (dist ? '（' + dist + '）' : ''));
            });
        }
        return lines.join('\n');
    }

    function encodeRouteState(routeState) {
        if (!routeState) return '';
        try {
            return btoa(unescape(encodeURIComponent(JSON.stringify(routeState))))
                .replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
        } catch (e) {
            return '';
        }
    }

    function decodeRouteState(encoded) {
        if (!encoded) return null;
        try {
            var base64 = encoded.replace(/-/g, '+').replace(/_/g, '/');
            while (base64.length % 4) base64 += '=';
            return JSON.parse(decodeURIComponent(escape(atob(base64))));
        } catch (e) {
            return null;
        }
    }

    function mobileHandoffUrl() {
        var current = state.routeStore ? state.routeStore.current() : null;
        var query = current && current.original_query ? current.original_query.trim() : '';
        if (!query && current) {
            query = '从' + endpointLabel(current.start, '起点') + '到' + endpointLabel(current.end, '终点');
        }
        if (!query) query = '查看刚才规划的校园路线';
        var strategyName = current && current.strategy ? current.strategy.name : null;
        var strategyPrompt = { shortest: '最短路径', scenery: '风景优先', greenery: '绿意优先', flat: '平坦优先' }[strategyName];
        if (strategyPrompt && query.indexOf(strategyPrompt) < 0) query += '，' + strategyPrompt;
        var mode = (current && current.travel_mode) || state.travelMode;
        if (mode === 'bike' && !/骑|自行车/.test(query)) query += '，骑行';
        if (mode === 'drive' && !/驾车|开车/.test(query)) query += '，驾车';
        var url = new URL(window.location.href);
        url.search = '';
        url.hash = '';
        url.searchParams.set('plan', query);
        url.searchParams.set('mode', mode);
        var encodedState = encodeRouteState(current);
        if (encodedState) url.searchParams.set('route_state', encodedState);
        return url.toString();
    }

    function copyText(text, button, successLabel) {
        function done() {
            if (!button) return;
            var old = button.textContent;
            button.textContent = successLabel;
            button.classList.add('is-copied');
            setTimeout(function () { button.textContent = old; button.classList.remove('is-copied'); }, 1800);
        }
        if (navigator.clipboard && window.isSecureContext) {
            navigator.clipboard.writeText(text).then(done).catch(function () { fallback(); });
            return;
        }
        fallback();
        function fallback() {
            var area = document.createElement('textarea');
            area.value = text;
            area.style.position = 'fixed';
            area.style.opacity = '0';
            document.body.appendChild(area);
            area.select();
            try { document.execCommand('copy'); done(); }
            catch (e) { showTopBanner('复制失败，请手动复制路线说明。', 'warning'); }
            area.remove();
        }
    }

    function consumeMobileHandoff() {
        var params = new URLSearchParams(window.location.search);
        var query = (params.get('plan') || '').trim();
        var sharedState = decodeRouteState(params.get('route_state'));
        if (!query && !sharedState) return;
        var mode = params.get('mode');
        if (TRAVEL_MODES[mode]) {
            state.travelMode = mode;
            persistTravelMode();
            syncTravelModeUI();
        }
        try { localStorage.setItem('whu_welcome_seen', '1'); } catch (e) { /* ignore */ }
        params.delete('plan');
        params.delete('mode');
        params.delete('route_state');
        var clean = window.location.pathname + (params.toString() ? '?' + params.toString() : '') + window.location.hash;
        try { history.replaceState(null, '', clean); } catch (e) { /* ignore */ }
        var attempts = 0;
        function submitWhenReady() {
            attempts += 1;
            if (state.map || attempts >= 12) {
                if (sharedState && sharedState.strategy && sharedState.strategy.name) {
                    hideWelcomeElements();
                    showUserBubble(query || '打开电脑端规划的路线');
                    var bubble = showChatBubble('', '', { pending: true });
                    showLoading('正在更新路线…');
                    apiRequest('/api/route/replan', {
                        route_state: sharedState,
                        change: { strategy: sharedState.strategy.name },
                    }).then(function (result) {
                        hideLoading();
                        if (!result || !result.recommended || !result.recommended.length) throw new Error('路线恢复失败');
                        renderRoute(result);
                        showResults(result);
                        trackRouteShown();
                        updateChatBubble(bubble, buildRouteSummary(result));
                    }).catch(function () {
                        hideLoading();
                        updateChatBubble(bubble, '路线需要重新规划。');
                        if (query) handleNlSubmit(query);
                    });
                } else if (query) {
                    handleNlSubmit(query);
                }
                return;
            }
            setTimeout(submitWhenReady, 250);
        }
        setTimeout(submitWhenReady, 400);
    }

    function showResults(data) {
        var routeChangeSummary = document.getElementById('route-change-summary');
        if (routeChangeSummary) {
            routeChangeSummary.textContent = '';
            routeChangeSummary.hidden = true;
        }
        var resultChatContent = document.getElementById('chat-content');
        var followLatestMessage = chatIsNearLatest(resultChatContent);
        adoptRouteState(data);
        updateConditionalRouteControls(data);
        // 隐藏欢迎气泡
        var welcomeBubble = document.getElementById('welcome-bubble');
        var shortcutCards = document.getElementById('shortcut-cards-row');
        if (welcomeBubble) welcomeBubble.style.display = 'none';
        if (shortcutCards) shortcutCards.style.display = 'none';

        var section = document.getElementById('results-section');
        section.hidden = false;
        document.body.classList.toggle('has-route-results', state.productMode === 'planning');
        syncRouteStrategyUI();

        document.getElementById('recommended-distance').textContent =
            (data.recommended_length_m || data.distance_m || 0).toFixed(0) + ' m';

        // 路线类型差异化展示：via → 绕行比，tour → 景点数，direct → 最短/重叠率
        var routeKind = data.route_kind || 'direct';
        var shortestCard = document.querySelector('#shortest-distance').closest('.summary-card');
        var shortestLabel = shortestCard ? shortestCard.querySelector('.summary-label') : null;
        var overlapCard = document.querySelector('#overlap-rate').closest('.summary-card');
        var overlapLabel = overlapCard ? overlapCard.querySelector('.summary-label') : null;

        if (routeKind === 'tour') {
            // 游览环线：最短距离 → 景点数，重叠率 → 环线标志
            var tourInfo = data.tour || {};
            var poiCount = (tourInfo.ordered_pois || data.pois || []).length;
            document.getElementById('shortest-distance').textContent = poiCount + ' 个';
            if (shortestLabel) shortestLabel.textContent = '游览景点';
            document.getElementById('overlap-rate').textContent = tourInfo.loop ? '环线' : '单程';
            if (overlapLabel) overlapLabel.textContent = '游览方式';
        } else if (routeKind === 'itinerary') {
            var itineraryInfo = data.itinerary || {};
            var stopCount = itineraryInfo.stop_count || (itineraryInfo.stop_names || []).length;
            document.getElementById('shortest-distance').textContent = stopCount + ' 个';
            if (shortestLabel) shortestLabel.textContent = '行程地点';
            document.getElementById('overlap-rate').textContent = itineraryInfo.total_duration_min != null
                ? itineraryInfo.total_duration_min.toFixed(0) + '/' + (itineraryInfo.time_budget_min || 0).toFixed(0) + ' 分钟'
                : '预算已核验';
            if (overlapLabel) overlapLabel.textContent = '用时 / 预算';
        } else if (routeKind === 'multimodal') {
            // 多模态换乘：最短距离 → 换乘次数，重叠率 → 换乘点列表
            var legs = data.legs || [];
            var transferCount = Math.max(0, legs.length - 1);
            document.getElementById('shortest-distance').textContent = transferCount + ' 次';
            if (shortestLabel) shortestLabel.textContent = '换乘次数';
            // 换乘点 = 每个 leg 的 end_name（除最后一段）
            var transfers = legs.slice(0, -1).map(function (lg) { return lg.end_name || ''; })
                                .filter(function (n) { return n; });
            document.getElementById('overlap-rate').textContent =
                transfers.length ? transfers.join(' → ') : '—';
            if (overlapLabel) overlapLabel.textContent = '换乘点';
        } else if (routeKind === 'via') {
            // 途经路线：最短距离 → 途经点，重叠率 → 绕行比
            var viaInfo = data.via || {};
            document.getElementById('shortest-distance').textContent = viaInfo.name || '—';
            if (shortestLabel) shortestLabel.textContent = '途经点';
            var detour = data.detour_ratio;
            document.getElementById('overlap-rate').textContent =
                detour != null ? '+' + (detour * 100).toFixed(0) + '%' : '—';
            if (overlapLabel) overlapLabel.textContent = '绕行比';
        } else {
            // 直接路线：保持原有逻辑
            document.getElementById('shortest-distance').textContent =
                data.shortest_baseline_feasible === false ? '超出时限' :
                    (data.shortest_length_m || data.shortest_distance_m || 0).toFixed(0) + ' m';
            if (shortestLabel) shortestLabel.textContent =
                data.shortest_baseline_feasible === false ? '最短路参考' : '最短距离';
            document.getElementById('overlap-rate').textContent =
                ((data.overlap_rate || 0) * 100).toFixed(0) + '%';
            if (overlapLabel) overlapLabel.textContent = '重叠率';
        }

        // 预计用时：优先用后端 duration_min，缺失时按模式兜底速度估算（fail-soft）
        var durationEl = document.getElementById('estimated-duration');
        if (durationEl) durationEl.textContent = estimateDurationText(data);

        var environmentSummary = document.getElementById('route-environment-summary');
        if (environmentSummary) {
            var greenLevel = data.greenery_level_avg_recommended;
            var greenNdvi = data.greenery_ndvi_avg_recommended;
            var greenCoverage = data.greenery_coverage_recommended;
            var hasGreenMetrics = typeof greenLevel === 'number' && Number.isFinite(greenLevel)
                && typeof greenCoverage === 'number' && Number.isFinite(greenCoverage)
                && greenCoverage > 0;
            var selectedStrategy = data.strategy && data.strategy.name;
            if (hasGreenMetrics) {
                environmentSummary.textContent = '路侧绿量（遥感非实时）'
                    + greenLevel.toFixed(1) + '/5 · NDVI 路段覆盖 '
                    + (greenCoverage * 100).toFixed(0) + '%'
                    + (typeof greenNdvi === 'number' && Number.isFinite(greenNdvi)
                        ? ' · NDVI 均值 ' + greenNdvi.toFixed(2) : '');
                environmentSummary.hidden = false;
            } else if (selectedStrategy === 'greenery') {
                environmentSummary.textContent = '当前路线缺少可用的 NDVI 绿量记录，绿意偏好无法核验。';
                environmentSummary.hidden = false;
            } else {
                environmentSummary.textContent = '';
                environmentSummary.hidden = true;
            }
        }

        var poiList = document.getElementById('poi-items');
        poiList.innerHTML = '';
        var pois = data.pois || [];
        // 游览环线：优先用 tour.ordered_pois 显示有序编号
        if (routeKind === 'tour' && data.tour && data.tour.ordered_pois) {
            pois = data.tour.ordered_pois;
        }
        var poiDisclosure = document.getElementById('poi-disclosure');
        var poiCount = document.getElementById('poi-count');
        if (poiDisclosure) {
            poiDisclosure.hidden = !pois.length;
            poiDisclosure.open = state.productMode !== 'planning' && pois.length > 0;
        }
        if (poiCount) poiCount.textContent = pois.length ? pois.length + ' 处 · 展开查看' : '暂无地点';
        if (pois.length > 0) {
            pois.forEach(function (poi, i) {
                var li = document.createElement('li');
                if (routeKind === 'tour') {
                    li.textContent = (i + 1) + '. ' + (poi.name || poi.id || '未知');
                } else {
                    li.textContent = poi.name || poi.id || '未知';
                }
                poiList.appendChild(li);
            });
        }

        var explanation = appendRouteStepNotice(data.explanation || '已规划好路线', data);
        document.getElementById('explanation-text').textContent = explanation;

        // 路况提示：若有生效的路况事件，在解释下方显示提醒
        var roadNoticeEl = document.getElementById('road-conditions-notice');
        if (roadNoticeEl) {
            var routeCopy = [data.assistant_text, data.explanation, data.reply, data.message]
                .filter(function (value) { return typeof value === 'string'; }).join(' ');
            var alongRoute = routePanelSummary(data, routeCopy);
            if (alongRoute) {
                roadNoticeEl.style.display = 'block';
                roadNoticeEl.textContent = alongRoute;
            } else {
                roadNoticeEl.style.display = 'none';
            }
        }

        renderDesktopRouteWorkbench(data);

        // 跟进建议
        showSuggestions(data);

        // 自动滚到结果区：让摘要卡顶部对齐可视区（结果卡片在用户气泡之前，
        // 短面板上若直接滚到底会把结果滚出可视区，手机端尤其明显）
        var chatContent = resultChatContent;
        if (chatContent && followLatestMessage) {
            setTimeout(function () {
                var contentRect = chatContent.getBoundingClientRect();
                var sectionRect = section.getBoundingClientRect();
                var target = chatContent.scrollTop + (sectionRect.top - contentRect.top) - 8;
                chatContent.scrollTo({ top: Math.max(0, target), behavior: 'smooth' });
            }, 100);
        }
    }

    function showSuggestions(data, anchor) {
        var area = document.getElementById('suggestions-area');
        var chips = document.getElementById('suggestions-chips');
        if (!area || !chips) return;

        var placement = anchor || document.getElementById('explanation-box');
        if (placement && typeof placement.after === 'function') placement.after(area);

        var suggestions = data.needs_input && Array.isArray(data.candidates) && data.candidates.length
            ? []
            : (data.suggestions && data.suggestions.length > 0)
                ? data.suggestions
                : buildSuggestions(data);
        if (suggestions.length === 0) { area.hidden = true; return; }

        chips.innerHTML = '';
        suggestions.forEach(function (s) {
            var chip = document.createElement('button');
            chip.className = 'suggestion-chip';
            chip.textContent = s.label;
            chip.title = s.query;
            chip.addEventListener('click', function () {
                document.getElementById('nl-input').value = s.query;
                document.getElementById('submit-btn').click();
            });
            chips.appendChild(chip);
        });
        area.hidden = false;
    }

    function buildSuggestions(data) {
        var suggestions = [];
        var constraints = data.constraints || {};
        var recLen = data.recommended_length_m || data.distance_m || 0;
        var shortLen = data.shortest_length_m || data.shortest_distance_m || 0;
        var mode = (data && data.mode && TRAVEL_MODES[data.mode]) ? data.mode : state.travelMode;

        // 偏好类建议
        if (mode === 'drive') {
            if (constraints.distance !== 'short') {
                suggestions.push({ label: '⚡ 最快到达', query: '帮我规划最快到达的路线' });
            }
        } else {
            if (constraints.slope !== 'avoid') {
                suggestions.push({ label: '🪜 走更平坦的路', query: '帮我找一条更平坦的路线' });
            }
        }
        if (constraints.scenery !== 'high') {
            suggestions.push({ label: '🌸 想看风景好的路', query: '走风景更好的路线' });
        }
        if (mode !== 'drive' && data.shortest_baseline_feasible !== false &&
                recLen > shortLen * 1.3 && constraints.distance !== 'short') {
            suggestions.push({ label: '⚡ 我要最短路径', query: '帮我规划最短路径' });
        }

        // 校园生活场景建议（基于起终点推断）
        var start = data.start && data.start.name ? data.start.name : '';
        var end = data.end && data.end.name ? data.end.name : '';
        var routeText = (start + end) || '';

        // 不重复已有的偏好建议
        var existingLabels = suggestions.map(function (s) { return s.label; });
        function addIfNew(label, query) {
            if (existingLabels.indexOf(label) === -1) {
                suggestions.push({ label: label, query: query });
                existingLabels.push(label);
            }
        }

        // 吃饭场景
        if (routeText.indexOf('食堂') === -1 && routeText.indexOf('餐') === -1) {
            addIfNew('🍜 去附近食堂', '从' + (end || '这里') + '去最近的食堂');
        }
        // 学习场景
        if (routeText.indexOf('图书馆') === -1 && routeText.indexOf('教') === -1) {
            addIfNew('📚 去图书馆', '从' + (end || '这里') + '去总图书馆');
        }
        // 赏樱/景点场景
        if (routeText.indexOf('樱') === -1) {
            addIfNew('🌸 去樱花大道', '从' + (end || '这里') + '去樱花大道');
        }
        // 校门场景
        if (routeText.indexOf('门') === -1) {
            addIfNew('🚪 去最近校门', '从' + (end || '这里') + '去最近的校门');
        }

        // 兜底
        if (suggestions.length === 0) {
            if (mode === 'drive') {
                suggestions.push({ label: '⚡ 换条更快的路线', query: '换一条更快到达的路线' });
            } else {
                suggestions.push({ label: '🪜 换条更平坦的', query: '换一条更平坦的路线' });
            }
            suggestions.push({ label: '🌸 换条风景更好的', query: '换一条风景更好的路线' });
        }
        return suggestions.slice(0, 4);
    }

    function collapseResults() {
        var section = document.getElementById('results-section');
        section.classList.toggle('collapsed');
    }

    function showLoading(text, subtext) {
        state.loading = true;
        var section = document.getElementById('loading-section');
        section.hidden = false;
        document.getElementById('loading-text').textContent = text || '处理中…';
        document.getElementById('loading-subtext').textContent = subtext || '请稍候';
    }

    function hideLoading() {
        state.loading = false;
        document.getElementById('loading-section').hidden = true;
    }

    function showError(title, message) {
        var section = document.getElementById('error-section');
        document.getElementById('error-title').textContent = title || '操作未完成';
        document.getElementById('error-message').textContent = message || '请重试。';
        section.hidden = false;
    }

    function hideError() {
        document.getElementById('error-section').hidden = true;
    }

    async function apiRequest(endpoint, data, method) {
        var url = API_BASE + endpoint;
        var httpMethod = method || 'POST';
        var options = {
            method: httpMethod,
            headers: { 'Content-Type': 'application/json' },
        };
        if (httpMethod !== 'GET' && adminCsrfToken) {
            options.headers['X-CSRF-Token'] = adminCsrfToken;
        }
        // GET 请求不带 body（否则部分服务器/缓存层会拒绝）
        if (httpMethod !== 'GET') {
            options.body = JSON.stringify(data);
        }

        var response;
        var controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
        if (controller) options.signal = controller.signal;
        var timeoutHandle;
        try {
            var timeoutMs = arguments.length > 3 && Number(arguments[3]) > 0 ? Number(arguments[3]) : 45000;
            response = await Promise.race([
                fetch(url, options),
                new Promise(function (_, reject) {
                    timeoutHandle = setTimeout(function () {
                        if (controller) controller.abort();
                        var timeoutError = new Error('请求超时，请稍后重试');
                        timeoutError.code = 'request_timeout';
                        reject(timeoutError);
                    }, timeoutMs);
                }),
            ]);
        } catch (e) {
            if (e && e.code === 'request_timeout') throw e;
            throw new Error('网络请求失败，请检查网络连接');
        } finally {
            if (timeoutHandle) clearTimeout(timeoutHandle);
        }

        var result;
        try {
            result = await response.json();
        } catch (e) {
            throw new Error('服务器响应格式错误');
        }

        if (!response.ok) {
            var errMsg = (result && result.message) || ('请求失败 (' + response.status + ')');
            var errCode = result && result.error;
            var userMsg = mapError(errCode, errMsg);
            var err = new Error(userMsg);
            err.code = errCode;  // 带上错误码，供调用方判断是否对话式引导
            throw err;
        }

        var payload = result.data || result;
        if (endpoint === '/api/admin/status' || endpoint === '/api/admin/login') {
            adminCsrfToken = payload && payload.csrf_token ? payload.csrf_token : '';
        } else if (endpoint === '/api/admin/logout') {
            adminCsrfToken = '';
        }
        return payload;
    }

    function mapError(code, msg) {
        var errorMap = {
            'missing_query': '告诉我你想去哪儿吧。',
            'missing_endpoints': '请补充起点和终点。',
            'missing_poi_names': '请补充起点和终点的名称。',
            'poi_not_found': '没找到这个地点，换个说法试试？',
            'route_not_found': '这条路线暂时走不通，试试附近的地点？',
            'network_not_initialized': '地图还在加载，请稍候。',
            'network_load_failed': '地图加载失败，请重试。',
            'parse_failed': '我还没听懂，换种说法告诉我吧。',
            'parse_validation_error': '输入没识别出来，试试简短描述。',
            'route_computation_failed': '路线暂时没算出来，请重试。',
            'nearest_node_failed': '这个位置无法用于导航，换个附近地点试试？',
            'unsupported_task': '我暂时处理不了这个请求，可以试试问路或查附近地点。',
            'internal_error': '服务暂时不可用，请稍后重试。',
        };
        return errorMap[code] || msg || '请求没完成，请重试。';
    }

    function makeRequestId() {
        if (window.crypto && typeof window.crypto.randomUUID === 'function') return window.crypto.randomUUID();
        return 'msg-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2);
    }

    async function ensureServerConversation(epoch) {
        if (!Number.isInteger(epoch)) epoch = state.conversationEpoch;
        if (!state.serverConversationId) {
            try { state.serverConversationId = localStorage.getItem(getServerConversationKey()); }
            catch (e) { state.serverConversationId = null; }
        }
        if (state.serverConversationId) return state.serverConversationId;
        var existing = state.serverConversationCreateRecord;
        if (existing && existing.epoch === epoch) return existing.promise;
        // Creation is serialized across resets: each response sets an auth cookie,
        // so an old in-flight create must finish before the new session is created.
        var previous = existing ? existing.promise.catch(function () {}) : Promise.resolve();
        var promise = previous.then(async function () {
            if (epoch !== state.conversationEpoch) return null;
            if (state.serverConversationId) return state.serverConversationId;
            var created = await apiRequest('/api/conversations', {});
            if (!created || !created.conversation_id) throw new Error('会话没有成功建立，请稍后重试。');
            if (epoch !== state.conversationEpoch) return null;
            state.serverConversationId = created.conversation_id;
            try { localStorage.setItem(getServerConversationKey(), state.serverConversationId); } catch (e) {}
            return state.serverConversationId;
        });
        var record = { epoch: epoch, promise: promise };
        state.serverConversationCreateRecord = record;
        promise.catch(function () {
            if (state.serverConversationCreateRecord === record) state.serverConversationCreateRecord = null;
        });
        return promise;
    }

    function waitForNextPoll(delayMs) {
        return new Promise(function (resolve) { setTimeout(resolve, delayMs || 900); });
    }

    function normalizeTerminalRun(run) {
        var result = run && run.result && typeof run.result === 'object' ? run.result : null;
        var status = run && run.status;
        if (status === 'cancelled' || status === 'superseded') {
            result = {
                task_type: 'chat', response_kind: 'chat',
                message: status === 'cancelled'
                    ? '已取消，原有条件已保留。'
                    : '这次结果已过期，请查看最新结果。',
            };
        } else if (status === 'failed') {
            var failure = (result && (result.assistant_text || result.message || result.reply))
                || (run.error && run.error.code === 'deadline_exceeded' ? '本轮处理超时，请重试。' : null)
                || '本轮处理未完成，请稍后重试。';
            var failureCode = (result && result.failure_code) || (run.error && run.error.code);
            var retryableFailureCodes = ['deadline_exceeded', 'model_empty_response', 'model_rate_limited',
                'model_timeout', 'model_unavailable', 'place_service_unavailable',
                'road_conditions_unavailable', 'weather_unavailable', 'worker_error'];
            var retryable = result && typeof result.retryable === 'boolean' ? result.retryable
                : run.error && typeof run.error.retryable === 'boolean' ? run.error.retryable
                    : retryableFailureCodes.indexOf(failureCode) >= 0;
            result = Object.assign({}, result || {}, {task_type: 'chat', response_kind: 'chat',
                message: failure, reply: failure, execution_status: 'failed', needs_input: false,
                retryable: retryable});
        }
        if (!result) {
            var fallback = '这一步暂时没有完成，请重试。';
            result = {
                task_type: 'chat', response_kind: 'chat', message: fallback, reply: fallback,
                execution_status: 'failed',
            };
        }
        if (run && run.task_id) result._task_id = run.task_id;
        if (run && Number.isInteger(run.current_task_revision)) {
            result._task_revision = run.current_task_revision;
        }
        return result;
    }

    async function submitQueuedMessage(query, requestBody, _replyBubble, epoch) {
        var conversationId = await ensureServerConversation(epoch);
        if (epoch !== state.conversationEpoch) return null;
        var statusRow = createChatRunStatus(query);
        var requestId = makeRequestId();
        var payload = Object.assign({ query: query, request_id: requestId }, requestBody || {});
        var accepted;
        async function postWithRecovery() {
            var failures = 0;
            while (epoch === state.conversationEpoch) {
                try {
                    return await apiRequest('/api/conversations/' + encodeURIComponent(conversationId) + '/messages', payload);
                } catch (err) {
                    if (epoch !== state.conversationEpoch) return null;
                    var transient = err && (err.code === 'request_timeout' || err.code === 'internal_error'
                        || /网络请求失败|服务器响应格式错误/.test(err.message || ''));
                    if (!transient) throw err;
                    failures++;
                    updateChatRunStatus(statusRow, '连接中断，重试中…');
                    // Keep the same payload and request_id: the server may have
                    // accepted the previous POST even if its response was lost.
                    await waitForNextPoll(Math.min(5000, 900 * failures));
                }
            }
            return null;
        }
        try {
            try {
                accepted = await postWithRecovery();
            } catch (err) {
                if (!err || err.code !== 'conversation_not_found') throw err;
                // Do not let one stale response invalidate a newer conversation that
                // a concurrent request has already created.
                if (state.serverConversationId === conversationId) {
                    state.serverConversationId = null;
                    state.serverConversationCreateRecord = null;
                    try { localStorage.removeItem(getServerConversationKey()); } catch (e) {}
                }
                conversationId = await ensureServerConversation(epoch);
                if (epoch !== state.conversationEpoch) return null;
                payload.request_id = makeRequestId();
                accepted = await postWithRecovery();
            }
            if (!accepted && epoch !== state.conversationEpoch) return null;
            var runId = accepted && accepted.run_id;
            if (!runId) throw new Error('任务没有进入处理队列，请重试。');
            state.activeRuns[runId] = { conversationId: conversationId, epoch: epoch };
            if (epoch !== state.conversationEpoch) {
                apiRequest('/api/runs/' + encodeURIComponent(runId) + '/cancel', {
                    conversation_id: conversationId,
                }).catch(function () {});
                delete state.activeRuns[runId];
                return null;
            }
            addRunCancelButton(statusRow, runId, conversationId);
            startRunStatusRotation(statusRow);
            return await pollRun(runId, conversationId, epoch, statusRow);
        } finally {
            removeChatRunStatus(statusRow);
        }
    }

    // 等待状态文案：按用户问题关键词挑首条，再跟两条通用推进语轮播。
    function pickRunStatusMessages(query) {
        var q = String(query || '');
        var first = '正在为您规划路线…';
        if (/吃|饭|食堂|饿|餐厅/.test(q)) first = '正在帮您找餐厅…';
        else if (/咖啡|奶茶|喝|饮品/.test(q)) first = '正在找饮品店…';
        else if (/逛|参观|游览|旅游/.test(q)) first = '正在安排游览路线…';
        else if (/买|超市|快递|顺路/.test(q)) first = '正在找顺路的店…';
        else if (/天气|下雨|带伞/.test(q)) first = '正在查看天气…';
        else if (/修路|封|施工|管制|积水/.test(q)) first = '正在查看路况…';
        else if (/樱花|赏花/.test(q)) first = '正在安排赏花路线…';
        var messages = [first, '正在计算路线…', '马上就好…'];
        return messages.filter(function (text, index) {
            return messages.indexOf(text) === index;
        });
    }

    function createChatRunStatus(query) {
        var region = document.getElementById('chat-run-statuses');
        if (!region) return null;
        var row = document.createElement('div');
        var spinner = document.createElement('span');
        var label = document.createElement('span');
        row.className = 'chat-run-status-row';
        row.setAttribute('data-run-status', 'active');
        spinner.className = 'chat-run-status-spinner';
        spinner.setAttribute('aria-hidden', 'true');
        label.className = 'chat-run-status-label';
        label.setAttribute('role', 'status');
        label.setAttribute('aria-live', 'polite');
        row._statusMessages = pickRunStatusMessages(query);
        row._statusIndex = 0;
        label.textContent = row._statusMessages[0];
        row._statusLabel = label;
        row.appendChild(spinner);
        row.appendChild(label);
        region.hidden = false;
        region.appendChild(row);
        return row;
    }

    function startRunStatusRotation(row) {
        if (!row || !row._statusMessages || row._statusMessages.length < 2) return;
        stopRunStatusRotation(row);
        row._rotTimer = setInterval(function () {
            if (!row._statusLabel) return;
            row._statusIndex = (row._statusIndex + 1) % row._statusMessages.length;
            row._statusLabel.textContent = row._statusMessages[row._statusIndex];
        }, 2200);
    }

    function stopRunStatusRotation(row) {
        if (row && row._rotTimer) {
            clearInterval(row._rotTimer);
            row._rotTimer = null;
        }
    }

    function updateChatRunStatus(row, text) {
        if (!row || !row._statusLabel) return;
        // 取消、重试等明确状态优先，停掉轮播避免被覆盖。
        stopRunStatusRotation(row);
        row._statusLabel.textContent = text;
    }

    function removeChatRunStatus(row) {
        if (!row) return;
        stopRunStatusRotation(row);
        var region = document.getElementById('chat-run-statuses');
        if (row.remove) row.remove();
        else if (region && Array.isArray(region.children)) {
            var index = Array.prototype.indexOf.call(region.children, row);
            if (index >= 0) region.children.splice(index, 1);
        }
        if (region && !region.children.length) region.hidden = true;
    }

    function addRunCancelButton(statusRow, runId, conversationId) {
        if (!statusRow || typeof statusRow.appendChild !== 'function') return null;
        var button = document.createElement('button');
        button.type = 'button';
        button.className = 'chat-run-status-cancel';
        button.textContent = '取消';
        button.setAttribute('aria-label', '取消本次处理');
        button.addEventListener('click', function () {
            button.disabled = true;
            updateChatRunStatus(statusRow, '正在取消…');
            apiRequest('/api/runs/' + encodeURIComponent(runId) + '/cancel', {
                conversation_id: conversationId,
            }).catch(function () {
                button.disabled = false;
                updateChatRunStatus(statusRow, '正在为您规划路线…');
            });
        });
        statusRow.appendChild(button);
        return button;
    }

    async function pollRun(runId, conversationId, epoch, statusRow) {
        state.activeRuns[runId] = { conversationId: conversationId, epoch: epoch };
        var afterSeq = 0;
        var terminal = ['completed', 'partial', 'failed', 'needs_input', 'cancelled', 'superseded'];
        var terminalReached = false;
        var pollFailures = 0;
        try {
            while (epoch === state.conversationEpoch) {
                var run;
                try {
                    run = await apiRequest(
                        '/api/runs/' + encodeURIComponent(runId) + '?conversation_id=' + encodeURIComponent(conversationId)
                            + '&after_seq=' + afterSeq,
                        null, 'GET', 15000
                    );
                    pollFailures = 0;
                } catch (err) {
                    var transient = err && (err.code === 'request_timeout' || err.code === 'internal_error'
                        || /网络请求失败|服务器响应格式错误/.test(err.message || ''));
                    if (!transient) throw err;
                    pollFailures++;
                    updateChatRunStatus(statusRow, '连接中断，重试中…');
                    await waitForNextPoll(Math.min(5000, 900 * pollFailures));
                    continue;
                }
                (run.events || []).forEach(function (event) {
                    afterSeq = Math.max(afterSeq, Number(event.seq) || 0);
                });
                if (terminal.indexOf(run.status) !== -1) {
                    terminalReached = true;
                    return normalizeTerminalRun(run);
                }
                await waitForNextPoll();
            }
            return null;
        } finally {
            if (terminalReached || epoch !== state.conversationEpoch) delete state.activeRuns[runId];
        }
    }

    function cancelActiveRuns() {
        Object.keys(state.activeRuns).forEach(function (runId) {
            var active = state.activeRuns[runId];
            if (!active) return;
            apiRequest('/api/runs/' + encodeURIComponent(runId) + '/cancel', {
                conversation_id: active.conversationId,
            }).catch(function () {});
        });
    }

    // 可"对话式引导"的错误码：信息不完整 / 输入无法理解，用气泡友好提示而非报错弹窗
    var GUIDEABLE_ERRORS = [
        'missing_query', 'missing_endpoints', 'missing_poi_names',
        'poi_not_found', 'same_poi', 'parse_failed',
        'parse_validation_error', 'unsupported_task',
    ];
    function isGuideableError(code) {
        return GUIDEABLE_ERRORS.indexOf(code) !== -1;
    }

    // 附近推荐只接收近期、精度合格的真实 GPS 修复；缓存点和手动临时点不能当作当前位置。
    function hasFreshAccurateGpsFix() {
        var fix = state._dispFix;
        if (!state.userLocation || !fix || fix.provisional) return false;
        var age = Date.now() - Number(fix.ts);
        var accuracy = Number(fix.acc);
        return isFinite(age) && age >= 0 && age <= 120000
            && isFinite(accuracy) && accuracy > 0 && accuracy <= 100;
    }

    async function handleNlSubmit(query, isAutoLocationRetry, continuation, extraContext, mapPointContext) {
        hideError();
        if (!isAutoLocationRetry) state._autoLocated = false;  // 同一请求自动补定位最多一次
        var selectedPointContext = mapPointContext || snapshotMapPoints();
        hideWelcomeElements();
        var turnId = continuation ? continuation.turnId : ++state.nextConversationTurnId;
        var conversationEpoch = continuation ? continuation.conversationEpoch : state.conversationEpoch;
        var thinkingBubble = continuation && continuation.thinkingBubble;
        if (!continuation) {
            showUserBubble(query);
            // 先预留最终回复的位置，等待状态单独显示在输入区上方。
            thinkingBubble = showChatBubble(query, '', { pending: true });
        }

        try {
            var requestBody = {
                travel_mode: state.travelMode,
            };
            if (extraContext) requestBody = Object.assign(requestBody, extraContext);
            // 用户手动选过起点/途经点时，将其作为后续自然语言路线请求的坐标上下文。
            // 明确说“从我这里出发”时，上面的实时定位仍优先于地图手选点。
            if (!requestBody.coord_start && selectedPointContext.start) {
                var selectedStart = selectedPointContext.start;
                requestBody.coord_start = {
                    lng: selectedStart.lng, lat: selectedStart.lat, name: '地图起点',
                };
            }
            if (!requestBody.coord_end && selectedPointContext.end) {
                var selectedEnd = selectedPointContext.end;
                requestBody.coord_end = {
                    lng: selectedEnd.lng, lat: selectedEnd.lat, name: '地图终点',
                };
            }
            if (!requestBody.coord_waypoints && selectedPointContext.via.length) {
                requestBody.coord_waypoints = selectedPointContext.via.map(function (point) {
                    return { lng: point.lng, lat: point.lat };
                });
            }
            if (hasFreshAccurateGpsFix()) {
                requestBody.location_observation = {lng: state.userLocation.lng, lat: state.userLocation.lat,
                    accuracy_m: state._dispFix.acc, observed_at: new Date(state._dispFix.ts).toISOString(), crs: 'WGS84'};
            }
            var requestUsesSelectedMapPoints = requestUsesMapPoints(requestBody, selectedPointContext);
            if (requestUsesSelectedMapPoints && selectedPointContext.revision !== state.mapPointRevision) {
                updateChatBubble(thinkingBubble, '地图选点刚有变化，请按当前选点重新发送路线需求。');
                return;
            }
            var result = await submitQueuedMessage(query, requestBody, thinkingBubble, conversationEpoch);
            if (!result) return;
            if (result.execution_status === 'failed') {
                updateChatBubble(thinkingBubble, result.assistant_text || result.message || result.reply || '本轮处理未完成，请重试。');
                addConversationTurn(query, result, turnId, false);
                renderFailureActions(thinkingBubble, query, requestBody, result);
                return;
            }
            if (requestUsesSelectedMapPoints && selectedPointContext.revision !== state.mapPointRevision) {
                updateChatBubble(thinkingBubble, '地图选点已更新，这条旧路线已取消显示。请按当前选点继续规划。');
                return;
            }
            if (result.execution_status === 'partial' && result.failure_code) {
                renderFailureActions(thinkingBubble, query, requestBody, result);
            }

            if (result.response_kind === 'clarify') {
                var acceptedClarification = setPendingServerClarification(
                    result._task_id, result._task_revision,
                    result.clarify && result.clarify.question, turnId
                );
                if (acceptedClarification) {
                    saveContext();
                } else {
                    var staleClarificationMessage = '这个问题已过期，请继续最新任务。';
                    updateChatBubble(thinkingBubble, staleClarificationMessage);
                    addConversationTurn(query, { task_type: 'chat', reply: staleClarificationMessage }, turnId, false);
                    return;
                }
            } else if (requestBody.continuation_task_id
                    && requestBody.continuation_task_id === state.pendingServerTaskId) {
                if (clearPendingServerClarification(requestBody.continuation_task_id, turnId)) saveContext();
            } else if (result._task_id && result._task_id === state.pendingServerTaskId
                    && result.response_kind !== 'candidates') {
                if (clearPendingServerClarification(result._task_id, turnId)) saveContext();
            }

            if (conversationEpoch !== state.conversationEpoch) return;

            var taskType = result.task_type;

            if (taskType === 'path_planning' && requestUsesSelectedMapPoints) state.mapPointRouteActive = true;

            // A comparison is a read-only answer with its own deterministic payload;
            // keep it out of the generic chat branch so the measurements stay visible.
            if (result.response_kind === 'route_comparison') {
                hideWelcomeElements();
                updateChatBubble(thinkingBubble, result.assistant_text || result.reply || result.message || '路线比较结果见下方。');
                if (result.route_comparison) renderRouteComparisonCard(result.route_comparison);
                if (Array.isArray(result.suggestions) && result.suggestions.length) {
                    showSuggestions(result, thinkingBubble);
                } else {
                    var comparisonSuggestions = document.getElementById('suggestions-area');
                    if (comparisonSuggestions) comparisonSuggestions.hidden = true;
                }
                addConversationTurn(query, result, turnId);
                return;
            }

            if (result.response_kind === 'no_route') {
                hideWelcomeElements();
                updateChatBubble(thinkingBubble, result.assistant_text || result.reply || result.message || '当前条件下没有找到完整路线。');
                if (turnId >= state.latestRouteTurnId) {
                    state.latestRouteTurnId = turnId;
                    clearRouteResult();
                    state.latestRoute = null;
                    state.mapPointRouteActive = false;
                    if (state.routeStore) state.routeStore.replace(null);
                    var rejectedRoute = result.route_state;
                    state.pendingIntent = rejectedRoute && rejectedRoute.start && rejectedRoute.end ? {
                        task_type: 'path_planning', start: rejectedRoute.start,
                        end: rejectedRoute.end,
                        constraints: rejectedRoute.hard_constraints || null,
                        mode: rejectedRoute.travel_mode || state.travelMode,
                    } : null;
                    syncRouteStrategyUI();
                }
                addConversationTurn(query, result, turnId, false);
                return;
            }

            if (taskType === 'chat') {
                hideWelcomeElements();
                updateChatBubble(thinkingBubble, result.assistant_text || result.reply || result.message || '这次没能规划出来，换个目的地试试？');
                if (Array.isArray(result.suggestions) && result.suggestions.length) {
                    showSuggestions(result, thinkingBubble);
                } else {
                    var suggestionsArea = document.getElementById('suggestions-area');
                    if (suggestionsArea) suggestionsArea.hidden = true;
                }
                addConversationTurn(query, result, turnId);
                return;
            }

            // clarify（response_kind）：Agent 主动追问 → 渲染可点选项
            if (result.response_kind === 'clarify' && result.clarify) {
                var clarifyMsg = result.assistant_text || (result.clarify && result.clarify.question) || result.message || '';
                hideWelcomeElements();
                updateChatBubble(thinkingBubble, clarifyMsg || '能再具体一点吗？');
                renderClarifyOptions(result.clarify.options || [], result._task_id, result._task_revision);
                addConversationTurn(query, result, turnId);
                return;
            }

            // candidates（response_kind）：目标型需求 → 渲染候选卡片
            if (result.response_kind === 'candidates') {
                hideWelcomeElements();
                var cands = result.candidates || [];
                var candidateMessage = result.assistant_text || result.message || (cands.length ? '附近可以看看这些地方。' : '附近没找到合适的地点。');
                updateChatBubble(thinkingBubble, candidateMessage);
                // 候选本身也是一个待完成任务：保留任务版本，点选时把
                // 稳定 poi_id 续回后端，避免按名称重新匹配到别的地点。
                var acceptedCandidatePending = setPendingServerClarification(
                    result._task_id, result._task_revision,
                    cands.length ? '请选择一个地点继续规划路线。' : null, turnId
                );
                if (acceptedCandidatePending) {
                    saveContext();
                    if (cands.length) {
                        renderCandidateCards(cands, result._task_id, result._task_revision, {
                            query: query, newSearch: !requestBody.continuation_task_id,
                        });
                    }
                } else {
                    var staleCandidateMessage = '这组地点选择已过期，请继续最新任务。';
                    updateChatBubble(thinkingBubble, staleCandidateMessage);
                    addConversationTurn(query, { task_type: 'chat', reply: staleCandidateMessage }, turnId, false);
                    return;
                }
                addConversationTurn(query, result, turnId, undefined, candidateMessage);
                return;
            }

            if (taskType === 'help' || taskType === 'unknown') {
                hideWelcomeElements();
                updateChatBubble(thinkingBubble, result.assistant_text || result.message || '有什么可以帮你的？');
                addConversationTurn(query, result, turnId);
                return;
            }

            if (taskType === 'poi_query') {
                hideWelcomeElements();
                var poi = result.poi;
                updateChatBubble(thinkingBubble, result.assistant_text || result.message || (poi ? poi.description : '找到相关信息了'));
                if (poi && state.map) {
                    focusPoiOnMap(poi);
                }
                addConversationTurn(query, result, turnId);
                return;
            }

            // path_planning → 渲染路线 + 对话反馈
            if (result.recommended && result.recommended.length > 0) {
                if (turnId >= state.latestRouteTurnId
                        && (!state.pendingServerTaskId || turnId >= state.pendingServerTaskTurnId)) {
                    state.latestRouteTurnId = turnId;
                    syncModeFromServer(result);
                    renderRoute(result);
                    showResults(result);
                    trackRouteShown();
                    var reply = result.assistant_text;
                    if (!reply) {
                        reply = state.productMode === 'planning'
                            ? buildRouteSummary(result)
                            : appendRouteStepNotice(result.explanation || buildRouteSummary(result), result);
                        if (state.productMode !== 'planning' && result.explanation) {
                            var alongRoute = routeEventsSummary(result);
                            if (alongRoute) reply += ' ' + alongRoute;
                        }
                    }
                    updateChatBubble(thinkingBubble, reply);
                    if (result.needs_input && result._task_id
                            && Number.isInteger(result._task_revision)) {
                        var nextQuestion = result.clarify && result.clarify.question;
                        var acceptedRoutePending = setPendingServerClarification(
                            result._task_id, result._task_revision, nextQuestion, turnId
                        );
                        if (acceptedRoutePending) {
                            saveContext();
                            if (nextQuestion && !result.assistant_text) showChatBubble('', nextQuestion);
                            if (Array.isArray(result.candidates) && result.candidates.length) {
                                renderCandidateCards(result.candidates, result._task_id, result._task_revision);
                            } else if (result.clarify && Array.isArray(result.clarify.options)) {
                                renderClarifyOptions(result.clarify.options,
                                    result._task_id, result._task_revision);
                            }
                        }
                    }
                    addConversationTurn(query, result, turnId);
                } else {
                    updateChatBubble(thinkingBubble, '这条较早提交的路线已返回；地图保留了你之后生成的路线。');
                    addConversationTurn(query, result, turnId, false);
                }
            } else {
                updateChatBubble(thinkingBubble, '这条路线暂时走不通，换个目的地试试？');
                addConversationTurn(query, result, turnId);
            }
        } catch (err) {
            if (conversationEpoch !== state.conversationEpoch) return;
            hideWelcomeElements();
            var recoveryQuestion = '这次没完成，可以重试。';
            updateChatBubble(thinkingBubble, recoveryQuestion);
            renderClarifyOptions([{ label: '重试刚才的需求', query: String(query || '') }], null, null);
            addConversationTurn(query, {
                task_type: 'chat', response_kind: 'chat',
                message: recoveryQuestion, reply: recoveryQuestion,
            }, turnId);
        } finally {
            if (thinkingBubble && thinkingBubble.hidden && thinkingBubble.remove) thinkingBubble.remove();
        }
    }

    // 显示用户输入气泡（靠右，主题色）
    function showUserBubble(query) {
        if (!query) return;
        var chatContent = document.getElementById('chat-content');
        if (!chatContent) return;

        var bubble = document.createElement('div');
        bubble.className = 'chat-bubble-row';
        bubble.innerHTML =
            '<div class="chat-bubble chat-bubble-user">' +
                '<div class="chat-bubble-body">' +
                    '<p class="chat-bubble-text">' + escapeHtml(query) + '</p>' +
                '</div>' +
            '</div>';
        chatContent.appendChild(bubble);
        // 用户主动发起新请求时跟随到自己的新消息；后续回复仅在用户仍靠近底部时跟随。
        scrollChatToLatest(chatContent, true);
    }

    function plainAssistantText(value) {
        return String(value || '')
            .replace(/\[([^\]]+)\]\(https?:\/\/[^)]+\)/g, '$1')
            .replace(/^\s{0,3}#{1,6}\s+/gm, '')
            .replace(/^\s{0,3}(?:[-+*]|\d+[.)])\s+/gm, '')
            .replace(/(\*\*|__)(.*?)\1/g, '$2')
            .replace(/(^|[^\w])\*([^*\n]+)\*(?=$|[^\w])/gm, '$1$2')
            .replace(/`([^`\n]*)`/g, '$1')
            .replace(/[ \t]+$/gm, '')
            .replace(/\n{3,}/g, '\n\n')
            .trim();
    }

    // 在对话流中显示聊天气泡，返回气泡元素供后续 updateChatBubble 替换内容
    function showChatBubble(query, reply, options) {
        var chatContent = document.getElementById('chat-content');
        if (!chatContent) return null;
        var followLatest = chatIsNearLatest(chatContent);

        var bubble = document.createElement('div');
        bubble.className = 'chat-bubble-row';
        var isPending = !!(options && options.pending);
        if (isPending) {
            bubble.classList.add('chat-pending-reply');
            bubble.hidden = true;
        }
        bubble.innerHTML =
            '<div class="chat-bubble chat-bubble-reply">' +
                '<div class="chat-bubble-avatar" aria-hidden="true"><span class="luojia-mark"></span></div>' +
                '<div class="chat-bubble-body">' +
                    '<p class="chat-bubble-text">' + escapeHtml(plainAssistantText(reply)) + '</p>' +
                '</div>' +
            '</div>';
        chatContent.appendChild(bubble);
        scrollChatToLatest(chatContent, followLatest);

        return bubble;
    }

    function renderRouteComparisonCard(comparison) {
        var chatContent = document.getElementById('chat-content');
        if (!chatContent || !comparison) return;
        var alternatives = Array.isArray(comparison.alternatives) ? comparison.alternatives : [];
        var unavailable = Array.isArray(comparison.unavailable) ? comparison.unavailable : [];
        var modeLabels = { walk: '步行', bike: '骑行', drive: '驾车' };
        var start = String(comparison.start_name || '起点');
        var end = String(comparison.end_name || '终点');

        var row = document.createElement('div');
        row.className = 'chat-bubble-row route-comparison-row';
        var card = document.createElement('section');
        card.className = 'route-comparison-card';
        card.setAttribute('role', 'group');
        card.setAttribute('aria-label', '路线方案比较');

        var heading = document.createElement('div');
        heading.className = 'route-comparison-heading';
        var endpoints = document.createElement('strong');
        endpoints.className = 'route-comparison-endpoints';
        endpoints.textContent = start + ' → ' + end;
        var availability = document.createElement('span');
        availability.className = 'route-comparison-availability';
        availability.textContent = (modeLabels[comparison.mode] || '步行') + ' · ' + alternatives.length + ' 种可用';
        heading.appendChild(endpoints);
        heading.appendChild(availability);
        card.appendChild(heading);

        if (!alternatives.length) {
            var empty = document.createElement('p');
            empty.className = 'route-comparison-empty';
            empty.textContent = '当前条件下没有可行方案。';
            card.appendChild(empty);
        }

        alternatives.forEach(function (item) {
            if (!item || typeof item !== 'object') return;
            var option = document.createElement('div');
            option.className = 'route-comparison-option';
            var primary = document.createElement('div');
            primary.className = 'route-comparison-option-primary';
            var label = document.createElement('span');
            label.className = 'route-comparison-label';
            label.textContent = String(item.label || item.strategy || '路线方案');
            var distance = document.createElement('strong');
            distance.className = 'route-comparison-distance';
            var metres = Number(item.distance_m);
            distance.textContent = isFinite(metres)
                ? (metres >= 1000 ? (metres / 1000).toFixed(1) + ' km' : Math.round(metres) + ' m')
                : '距离未知';
            primary.appendChild(label);
            primary.appendChild(distance);
            option.appendChild(primary);

            var details = [];
            var duration = Number(item.duration_min);
            if (item.duration_min != null && isFinite(duration)) details.push('约 ' + duration.toFixed(1) + ' 分钟');
            var delta = Number(item.distance_delta_from_shortest_m);
            if (item.distance_delta_from_shortest_m != null && isFinite(delta) && delta > 0) {
                details.push('比最短多 ' + Math.round(delta) + ' m');
            }
            var slope = Number(item.slope_level_avg);
            if (item.slope_level_avg != null && isFinite(slope)) details.push('坡度 ' + slope.toFixed(1));
            var scenery = Number(item.scenery_level_avg);
            if (item.scenery_level_avg != null && isFinite(scenery)) details.push('风景 ' + scenery.toFixed(1));
            var greenery = Number(item.greenery_level_avg);
            var greeneryNdvi = Number(item.greenery_ndvi_avg);
            var greeneryCoverage = Number(item.greenery_coverage);
            if (item.greenery_level_avg != null && isFinite(greenery)) {
                details.push('绿量等级 ' + greenery.toFixed(1) + '/5');
            }
            if (item.greenery_ndvi_avg != null && isFinite(greeneryNdvi)) {
                details.push('NDVI ' + greeneryNdvi.toFixed(2));
            }
            if (item.greenery_coverage != null && isFinite(greeneryCoverage)) {
                details.push('绿量覆盖 ' + Math.round(greeneryCoverage * 100) + '%');
            }
            if (details.length) {
                var meta = document.createElement('p');
                meta.className = 'route-comparison-meta';
                meta.textContent = details.join(' · ');
                option.appendChild(meta);
            }
            card.appendChild(option);
        });

        unavailable.forEach(function (item) {
            if (!item || typeof item !== 'object') return;
            var missing = document.createElement('div');
            missing.className = 'route-comparison-option is-unavailable';
            var primary = document.createElement('div');
            primary.className = 'route-comparison-option-primary';
            var label = document.createElement('span');
            label.className = 'route-comparison-label';
            label.textContent = String(item.label || item.strategy || '路线方案');
            var status = document.createElement('span');
            status.className = 'route-comparison-unavailable-label';
            status.textContent = '暂不可用';
            primary.appendChild(label);
            primary.appendChild(status);
            missing.appendChild(primary);
            if (item.reason) {
                var reason = document.createElement('p');
                reason.className = 'route-comparison-meta';
                reason.textContent = String(item.reason);
                missing.appendChild(reason);
            }
            card.appendChild(missing);
        });

        var frontier = comparison.pareto_frontier || {};
        if (frontier.status === 'complete') {
            var frontierNote = document.createElement('p');
            frontierNote.className = 'route-comparison-note';
            var objectiveLabels = {
                distance_m: '路网距离', duration_s: '模型用时',
                slope_step_burden_m: '坡度与台阶负担',
                scenery_deficit_m: '人工景观', greenery_deficit_m: 'NDVI 绿量',
                unknown_annotation_m: '未知标注暴露', outside_road_m: '非道路长度',
            };
            var objectiveNames = Array.isArray(frontier.objective_names)
                ? frontier.objective_names.map(function (name) { return objectiveLabels[name] || name; })
                : [];
            frontierNote.textContent = '多目标搜索完整前沿共 ' + Number(frontier.frontier_size || 0) +
                ' 条，本卡展示 ' + Number(frontier.representative_count || 0) +
                ' 条代表路线；优化指标：' + (objectiveNames.join('、') || '未提供') +
                '。NDVI 为静态遥感指标，不代表实时或现场状态；人工景观和坡度依赖路网标注。';
            card.appendChild(frontierNote);
        } else if (frontier.status === 'incomplete') {
            var incompleteNote = document.createElement('p');
            incompleteNote.className = 'route-comparison-note';
            incompleteNote.textContent = '多目标搜索未能确认完整前沿；当前仅展示可核验的固定策略路线。' +
                (frontier.reason ? ' ' + String(frontier.reason) : '');
            card.appendChild(incompleteNote);
        }
        var note = document.createElement('p');
        note.className = 'route-comparison-note';
        note.textContent = '用时按速度模型估算；坡度数值越低越平缓，风景数值越高沿线景观越好；NDVI 绿量来自静态遥感数据，不代表实时或现场绿化状态，覆盖率表示有有效遥感记录的路线长度占比。';
        card.appendChild(note);
        row.appendChild(card);
        var followLatest = chatIsNearLatest(chatContent);
        chatContent.appendChild(row);
        scrollChatToLatest(chatContent, followLatest);
    }

    // 替换已有气泡内容（用于临时状态到最终回复）
    function updateChatBubble(bubble, text) {
        if (!bubble) return;
        if (bubble.classList && bubble.classList.contains('chat-pending-reply')) {
            bubble.classList.remove('chat-pending-reply');
            bubble.hidden = false;
        }
        var chatContent = document.getElementById('chat-content');
        var followLatest = chatIsNearLatest(chatContent);
        var textEl = bubble.querySelector('.chat-bubble-text');
        if (textEl) {
            textEl.textContent = plainAssistantText(text);
        }
        scrollChatToLatest(chatContent, followLatest);
    }

    function renderFailureActions(bubble, query, requestBody, result) {
        if (!bubble || typeof bubble.appendChild !== 'function') return;
        var controls = document.createElement('div');
        var dismiss = document.createElement('button');
        dismiss.type = 'button';
        dismiss.className = 'clarify-chip';
        dismiss.textContent = '关闭';
        if (result && result.retryable === true) {
            var retry = document.createElement('button');
            retry.type = 'button';
            retry.className = 'clarify-chip';
            retry.textContent = '重试';
            retry.addEventListener('click', function () {
                retry.disabled = dismiss.disabled = true;
                var next = Object.assign({}, requestBody, {ui_action: {type: 'retry', value: query}});
                if (result._task_id && Number.isInteger(result._task_revision)) {
                    next.continuation_task_id = result._task_id;
                    next.base_revision = result._task_revision;
                }
                handleNlSubmit(query, false, null, next);
            });
            controls.appendChild(retry);
        }
        dismiss.addEventListener('click', function () { if (controls.remove) controls.remove(); });
        controls.appendChild(dismiss);
        bubble.appendChild(controls);
    }

    function routeOverviewEndpoint(endpoint, fallback) {
        if (typeof endpoint === 'string' && endpoint.trim()) return endpoint.trim();
        return endpointLabel(endpoint, fallback);
    }

    function routeOverviewStopCount(routeKind, current, data) {
        var itinerary = data.itinerary || (current && current.itinerary) || {};
        if (routeKind === 'itinerary') {
            return Number(itinerary.stop_count || (itinerary.stop_names || []).length || 0);
        }
        var via = (current && current.via) || data.via;
        if (Array.isArray(via)) return via.length;
        if (via && Array.isArray(via.points)) return via.points.length;
        return routeKind === 'via' && via ? 1 : 0;
    }

    function routeOverviewPoiCount(routeKind, data) {
        var pois = data.pois || [];
        if (routeKind === 'tour' && data.tour && Array.isArray(data.tour.ordered_pois)) {
            pois = data.tour.ordered_pois;
        }
        return Array.isArray(pois) ? pois.length : 0;
    }

    function conciseRouteReason(explanation) {
        var text = String(explanation || '').trim();
        if (!text) return '';
        return text
            // Only discard a complete, standard route-summary sentence.
            // Other distances/times can describe detours, connectors or wait
            // times and must not be stripped from the user's answer.
            .replace(/^(?:(?:已为你|已为您|为你|为您)?规划(?:好了|好|完成)?从[^。；;！？!?]{1,160}?到[^。；;！？!?]{1,160}?的(?:步行|骑行|驾车)?路线)(?:[，,]\s*约\s*\d+(?:[.,]\d+)?\s*(?:公里|km|米|m)(?:[、,，]\s*\d+(?:[.,]\d+)?\s*分钟)?)?[。；;]\s*/i, '')
            .replace(/^(?:(?:已为你|已为您|为你|为您)?规划(?:好了|好|完成)?(?:一条)?(?:步行|骑行|驾车)?路线)(?:[，,]\s*约\s*\d+(?:[.,]\d+)?\s*(?:公里|km|米|m)(?:[、,，]\s*\d+(?:[.,]\d+)?\s*分钟)?)?[。；;]\s*/i, '')
            .replace(/^(?:(?:已为你|已为您|为你|为您)?规划(?:好|好了|完成)?从.+?到(?:终点|目的地)的(?:步行|骑行|驾车)?路线)[，,。；;\s]*/g, '')
            .replace(/^(?:路线已规划|路线规划完成)[，,。；;\s]*/g, '')
            .replace(/^(?:(?:已为你|已为您|为你|为您)?规划(?:好了|好|完成)?(?:一条)?(?:步行|骑行|驾车)?路线)[，,。；;\s]*/g, '')
            .replace(/(?:最短路径|风景优先|平坦优先|综合推荐|个性化路线|优先较短路线)(?:策略)?/g, '')
            .replace(/按(?:默认|快捷|当前|您的|用户)?偏好[，,、]*/g, '')
            .replace(/^[，,、；;。\s]+|[，,、；;。\s]+$/g, '')
            .trim();
    }

    function appendRouteStepNotice(text, data) {
        var summary = String(text || '').trim();
        var route = data && data.route_state || {};
        var constraints = route.hard_constraints || {};
        var statuses = String(data && data.filter_status || '').split(';').filter(Boolean);
        var tokens = statuses.map(function (status) { return status.split('+'); });
        var unverified = tokens.some(function (items) { return items.indexOf('steps_unverified') !== -1; });
        if (!unverified && constraints.avoid_steps !== true) return summary;
        if (/(?:台阶|楼梯).{0,20}(?:尚未|未完全|无法|不能).{0,8}(?:核实|确认|验证)/.test(summary)) {
            return summary;
        }
        var allFiltered = tokens.length > 0 && tokens.every(function (items) {
            return items.indexOf('steps_avoid') !== -1;
        });
        var notice = allFiltered
            ? '提示：已排除路网中标注的台阶，其余路段是否有台阶尚未核实。'
            : '提示：路线中是否有台阶尚未核实。';
        return summary ? summary + ' ' + notice : notice;
    }

    function liveTrafficRouteSummary(data) {
        var traffic = data && data.live_traffic;
        if (!traffic || typeof traffic !== 'object') return '';

        var source = String(traffic.source_label || '高德交通').trim() || '高德交通';
        if (source === '高德实时交通态势') source = '高德当前路况（按需查询）';
        if (traffic.status === 'stale' || traffic.freshness === 'stale') {
            return source + '快照已过期，本次路线未使用过期数据。';
        }
        if (traffic.status === 'mapping_unavailable') {
            return source + '查询成功，但校园路段匹配暂不可用，本次路线未使用该数据。';
        }
        if (traffic.status === 'disabled') {
            return source + '查询未启用，本次路线未使用该数据。';
        }
        if (traffic.status === 'ok' && traffic.freshness !== 'fresh') {
            return source + '快照时效无法确认，本次路线未使用该数据。';
        }
        if (traffic.status !== 'ok') {
            return source + '当前不可用，本次路线未使用该数据。';
        }

        function count(value) {
            var parsed = Number(value);
            return Number.isFinite(parsed) && parsed >= 0 ? Math.floor(parsed) : null;
        }
        var roads = count(traffic.roads_count);
        var matched = count(traffic.matched_road_count);
        var slowdowns = count(traffic.slowdown_segments_available);
        if (roads === null || matched === null || slowdowns === null) {
            return source + '已取得新鲜快照，但道路匹配统计暂缺。';
        }

        var updatedAt = '';
        if (traffic.fetched_at) {
            var date = new Date(traffic.fetched_at);
            if (Number.isFinite(date.getTime())) {
                updatedAt = date.toLocaleString('zh-CN', {
                    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
                    hour12: false,
                });
            }
        }
        var updateLabel = updatedAt ? '，' + updatedAt + '更新' : '';
        var slowdownLabel = slowdowns
            ? '其中' + slowdowns + '条缓行路段参与搜索，最终路线未必经过这些路段'
            : '当前未匹配到可纳入计算的缓行路段';
        return source + updateLabel + '，返回' + roads + '条道路，匹配' + matched
            + '条校园驾车路段，' + slowdownLabel + '。未返回的道路不代表畅通。';
    }

    function routeEventSummary(data) {
        var events = Array.isArray(data && data.route_events) ? data.route_events : [];
        var applicable = events.filter(function (event) {
            return event && (event.action === 'notice' || event.action === 'slowdown');
        });
        var labels = applicable.slice(0, 3).map(function (event) {
            var location = String(event.road_name || event.name || '沿途路段').trim() || '沿途路段';
            var name = String(event.name || '').trim().slice(0, 40);
            var detail = name && name !== location ? '：' + name : '';
            var modes = Array.isArray(event.travel_modes) ? event.travel_modes : [];
            var modeLabels = modes.map(function (mode) {
                return ({ walk: '步行', bike: '骑行', drive: '驾车' })[mode] || '';
            }).filter(Boolean);
            var modeInfo = modeLabels.length ? modeLabels.join('、') + '段' : '';
            var direction = event.direction === 'forward' ? 'A → B 方向' :
                event.direction === 'reverse' ? 'B → A 方向' : '';
            return location + '（' + modeInfo + direction + (event.action === 'slowdown' ? '缓行' : '提示') + detail + '）';
        });
        return labels.length ? '沿途路况：' + labels.join('；') + '。' : '';
    }

    function routeEventsSummary(data) {
        var summaries = [];
        var eventSummary = routeEventSummary(data);
        if (eventSummary) summaries.push(eventSummary);
        var trafficSummary = liveTrafficRouteSummary(data);
        if (trafficSummary) summaries.push(trafficSummary);
        return summaries.join(' ');
    }

    function routePanelSummary(data, routeCopy) {
        var events = Array.isArray(data && data.route_events) ? data.route_events : [];
        var copy = typeof routeCopy === 'string' ? routeCopy : '';
        var eventAlreadyExplained = events.some(function (event) {
            if (!event || (event.action !== 'notice' && event.action !== 'slowdown')) return false;
            var location = String(event.road_name || event.name || '').trim();
            var detail = String(event.name || '').trim();
            var action = event.action === 'slowdown' ? '缓行' : '提示';
            return !!location && copy.includes(location)
                && ((detail && copy.includes(detail)) || copy.includes(action));
        });
        var summaries = [];
        var eventSummary = eventAlreadyExplained ? '' : routeEventSummary(data);
        var trafficSummary = liveTrafficRouteSummary(data);
        if (eventSummary) summaries.push(eventSummary);
        if (trafficSummary) summaries.push(trafficSummary);
        return summaries.join(' ');
    }

    // 电脑端把路线信息合并成一条可读总览，避免统计卡与助手反馈重复报数。
    function buildRouteSummary(data) {
        data = data || {};
        var current = state.routeStore ? state.routeStore.current() : null;
        var start = routeOverviewEndpoint((current && current.start) || data.start, '地图起点');
        var end = routeOverviewEndpoint((current && current.end) || data.end, '地图终点');
        var mode = (current && current.travel_mode) || data.mode || state.travelMode;
        var modeLabel = (TRAVEL_MODES[mode] || TRAVEL_MODES.walk).label;
        var routeLength = Number(data.recommended_length_m || data.distance_m || 0);
        var distanceText = routeLength >= 1000
            ? (routeLength / 1000).toFixed(1) + ' 公里'
            : (routeLength > 0 ? Math.round(routeLength) + ' 米' : '距离待估');
        var duration = estimateDurationText(data).replace(/^约\s*/, '');
        var strategy = (current && current.strategy) || data.strategy || {};
        var strategyName = typeof strategy === 'string' ? strategy : strategy.name;
        var strategyLabel = STRATEGY_LABELS[strategyName] || '综合推荐';
        var routeKind = (current && current.route_kind) || data.route_kind || 'direct';
        var tour = data.tour || (current && current.tour) || {};
        var endpointAccess = data.endpoint_access || {};
        var connectorMeters = (function sumConnectorDistances(value) {
            if (!value || typeof value !== 'object') return 0;
            if (Object.prototype.hasOwnProperty.call(value, 'snap_distance_m')) {
                var connector = Number(value.snap_distance_m);
                return Number.isFinite(connector) && connector > 0 ? connector : 0;
            }
            return Object.keys(value).reduce(function (sum, key) {
                return sum + sumConnectorDistances(value[key]);
            }, 0);
        })(endpointAccess);
        var hasConnectorEstimate = connectorMeters >= 1;
        var distancePhrase = modeLabel + (hasConnectorEstimate ? '路网段约 ' : '约 ') + distanceText;
        var connectorDisclosure = hasConnectorEstimate
            ? '端点接驳另按直线估算约 ' + Math.round(connectorMeters) + ' 米，尚未核实实际通行。'
            : '';
        var via = (current && current.via) || data.via;
        var viaPoints = Array.isArray(via) ? via : (via && Array.isArray(via.points) ? via.points : (via ? [via] : []));
        var namedVia = routeKind === 'via' ? viaPoints.map(function (point) {
            return typeof point === 'string' ? point.trim() : String((point && point.name) || '').trim();
        }).filter(Boolean) : [];
        var overviewStops = [start].concat(namedVia, [end]);
        var overview = routeKind === 'tour' && tour.loop !== false
            ? '游览环线：从' + start + '出发，游览后返回' + start + '。' + distancePhrase
            : '路线总览：' + overviewStops.join(' → ') + '。' + distancePhrase;
        if (duration !== '—') overview += '，预计用时约 ' + duration;
        overview += '；采用' + strategyLabel + '策略。';
        if (data.hard_budget_fallback) overview += ' 原偏好路线超过上限，已采用符合上限的最短路线。';
        if (connectorDisclosure) overview += ' ' + connectorDisclosure;
        overview = appendRouteStepNotice(overview, data);

        var facts = [];
        var stopCount = routeOverviewStopCount(routeKind, current, data);
        var poiCount = routeOverviewPoiCount(routeKind, data);
        if (routeKind === 'tour') {
            if (poiCount) facts.push('串联 ' + poiCount + ' 处景点');
        } else if (routeKind === 'itinerary') {
            if (stopCount) facts.push('包含 ' + stopCount + ' 个行程地点');
            var budget = (data.itinerary && data.itinerary.time_budget_min)
                || (current && current.itinerary && current.itinerary.time_budget_min);
            if (budget) facts.push('时间预算 ' + Math.round(Number(budget)) + ' 分钟');
        } else if (stopCount) {
            facts.push('包含 ' + stopCount + ' 个途经点');
        }
        if (poiCount && routeKind !== 'tour' && routeKind !== 'itinerary') {
            facts.push('沿途可查看 ' + poiCount + ' 处地点');
        }
        if (facts.length) overview += ' ' + facts.join('；') + '。';
        var reason = conciseRouteReason(data.explanation);
        if (reason.length >= 4) overview += ' 路线特点：' + reason;
        if ((Array.isArray(data.steps) && data.steps.length) || poiCount) {
            overview += ' 分段路线和地点名单可展开查看。';
        }
        var executionPolicy = data.conditional_execution_policy;
        if (executionPolicy && executionPolicy.status === 'ready') {
            var cutoffSeconds = Number(executionPolicy.observation_cutoff_after_start_s);
            var cutoffText = Number.isFinite(cutoffSeconds) && cutoffSeconds > 0
                ? (cutoffSeconds < 60 ? Math.ceil(cutoffSeconds) + ' 秒' : Math.ceil(cutoffSeconds / 60) + ' 分钟')
                : '';
            var openBranch = (executionPolicy.branches || []).find(function (branch) {
                return branch && branch.observation_outcome === 'verified_open';
            });
            var fallbackLabel = String(executionPolicy.fallback_label || '保底路线').slice(0, 48);
            var openBranchAction = openBranch && openBranch.action === 'follow_fallback'
                ? '仍沿“' + fallbackLabel + '”保底路线（该情景模型估时不满足到达时限）'
                : '采用“' + String(openBranch ? openBranch.label : '开放路线').slice(0, 48) + '”路线';
            var checkQuestion = String(executionPolicy.query || '前方道路是否开放').slice(0, 100);
            if (executionPolicy.shared_prefix_edge_count > 0) {
                overview += ' 执行安排：先沿 ' + executionPolicy.shared_prefix_edge_count
                    + ' 段共同路段前进，同时核实“' + checkQuestion + '”；'
                    + (cutoffText ? '导航开始后约 ' + cutoffText + '内' : '到分岔点前')
                    + '确认开放后' + openBranchAction
                    + '，否则沿“' + fallbackLabel + '”备选继续。';
            } else {
                overview += ' 执行安排：出发前先核实“' + checkQuestion
                    + '”；未在起步前得到匹配确认，就沿“' + fallbackLabel + '”备选出发。';
            }
            if (executionPolicy.arrival_deadline_epoch) {
                var deadlineDate = new Date(Number(executionPolicy.arrival_deadline_epoch) * 1000);
                if (Number.isFinite(deadlineDate.getTime())) {
                    overview += ' 保底路线按当前估时可在 '
                        + deadlineDate.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })
                        + ' 前到达。';
                }
            }
            var evidenceBasis = executionPolicy.evidence_basis;
            if (evidenceBasis && evidenceBasis.status === 'unverified_hypothesis') {
                var evidenceRoad = String(evidenceBasis.road_name || '候选道路').slice(0, 64);
                overview += ' 这组路线根据“' + evidenceRoad
                    + '”的待核实线索预先计算，线索本身不代表道路已经封闭。';
            }
        }
        return overview;
    }

    function conditionalEvidenceCaveat(policy) {
        var evidence = policy && policy.evidence_basis;
        if (!evidence || evidence.status !== 'unverified_hypothesis') return '';
        var road = String(evidence.road_name || '候选道路').slice(0, 64);
        return '这组路线根据“' + road
            + '”的待核实线索生成，线索本身不代表道路已经封闭。';
    }

    function conditionalBranchForOutcome(policy, outcome) {
        var branches = policy && Array.isArray(policy.branches) ? policy.branches : [];
        return branches.find(function (branch) {
            return branch && branch.observation_outcome === outcome;
        }) || null;
    }

    function conditionalRouteForOutcome(policy, outcome) {
        var branch = conditionalBranchForOutcome(policy, outcome);
        if (!branch) return null;
        var routeLabel = branch.action === 'follow_fallback'
            ? policy.fallback_label : (branch.route_label || branch.label);
        var route = policy.route_options && policy.route_options[routeLabel];
        return route && route.route_state && Array.isArray(route.recommended)
            ? { route: route, routeLabel: routeLabel, branch: branch } : null;
    }

    function conditionalSelectionForRoute(routeData) {
        var policy = routeData && routeData.conditional_execution_policy;
        var outcome = policy && policy.selected_outcome;
        if (!policy || policy.status !== 'ready'
                || ['verified_open', 'verified_closed', 'unknown'].indexOf(outcome) < 0) return null;
        var fallback = policy.route_options && policy.route_options[policy.fallback_label];
        var choice = conditionalRouteForOutcome(policy, outcome);
        var baseState = fallback && fallback.route_state;
        var selectedState = choice && choice.route.route_state;
        if (!baseState || !selectedState || !baseState.route_id || !selectedState.route_id
                || String(routeData.route_state && routeData.route_state.route_id || '')
                    !== String(selectedState.route_id)) return null;
        return {
            baseRouteId: String(baseState.route_id),
            selectedRouteId: String(selectedState.route_id),
            dataVersion: String(baseState.data_version || ''),
            roadConditionVersion: String(baseState.road_condition_version || ''),
            outcome: outcome,
        };
    }

    function restoreConditionalRouteSelection(routeData) {
        var saved = state.conditionalRouteSelection;
        var policy = routeData && routeData.conditional_execution_policy;
        var fallback = policy && policy.route_options
            && policy.route_options[policy.fallback_label];
        var baseState = fallback && fallback.route_state;
        if (!saved || !baseState || String(baseState.route_id || '') !== String(saved.baseRouteId || '')
                || String(baseState.data_version || '') !== String(saved.dataVersion || '')
                || String(baseState.road_condition_version || '') !== String(saved.roadConditionVersion || '')) {
            state.conditionalRouteSelection = null;
            return routeData;
        }
        var choice = conditionalRouteForOutcome(policy, saved.outcome);
        var selectedState = choice && choice.route.route_state;
        if (!choice || !selectedState
                || String(selectedState.route_id || '') !== String(saved.selectedRouteId || '')) {
            state.conditionalRouteSelection = null;
            return routeData;
        }
        var selectedPolicy = Object.assign({}, policy, {
            selected_outcome: saved.outcome,
            selected_route_label: choice.routeLabel,
        });
        var restored = Object.assign({}, choice.route, {
            conditional_execution_policy: selectedPolicy,
        });
        state.latestRoute = restored;
        if (state.routeStore) state.routeStore.replace(restored.route_state);
        return restored;
    }

    function updateConditionalRouteControls(routeData, navSnapshot) {
        var policy = routeData && routeData.conditional_execution_policy;
        var routeOptions = policy && policy.route_options;
        var hasPolicy = !!(policy && policy.status === 'ready' && routeOptions
            && routeOptions[policy.fallback_label]);
        var navigation = window.WhuWalkerNavigation;
        var navActive = !!(navigation && navigation.isActive());
        var resultCard = document.getElementById('conditional-route-card');
        var navCard = document.getElementById('nav-conditional-card');
        if (resultCard) resultCard.hidden = !hasPolicy || navActive;
        if (navCard) navCard.hidden = !hasPolicy || !navActive;
        if (!hasPolicy) return;

        var snapshot = navSnapshot || (navActive && navigation.getConditionalState
            ? navigation.getConditionalState() : null);
        var stale = state.conditionalRouteStale;
        var routeId = String(routeData.route_state && routeData.route_state.route_id || '');
        var policyStale = !!(stale && stale.routeId === routeId
            && stale.activeVersion !== stale.routeVersion);
        var selectedOutcome = (snapshot && snapshot.locked && snapshot.outcome)
            || policy.selected_outcome || null;
        var evidenceCaveat = (selectedOutcome === 'verified_open' || selectedOutcome === 'verified_closed')
            ? '' : conditionalEvidenceCaveat(policy);
        var noPrefix = Number(policy.shared_prefix_edge_count) <= 0;
        var cutoffSeconds = Number(policy.observation_cutoff_after_start_s);
        var cutoffText = Number.isFinite(cutoffSeconds) && cutoffSeconds > 0
            ? (cutoffSeconds < 60 ? Math.ceil(cutoffSeconds) + ' 秒' : Math.ceil(cutoffSeconds / 60) + ' 分钟')
            : '分岔前';
        var resultCopy = document.getElementById('conditional-route-copy');
        if (resultCopy) {
            resultCopy.textContent = selectedOutcome
                ? '已选择“' + String(policy.selected_route_label || policy.fallback_label)
                    + '”。导航将沿此分支前进；开始前可重新核实并更改。'
                : noPrefix
                    ? '情景路线从起点就分开。请出发前核实道路；无法确认时沿保底路线出发。系统不会把没有消息当作开放。'
                    : '路线先沿 ' + Number(policy.shared_prefix_edge_count) + ' 段共同路段前进。导航开始后请在约 '
                        + cutoffText + ' 内核实；未知或超时会继续走保底路线。查证结果由你确认，系统不会自动判定现场通行。';
            if (policyStale) {
                resultCopy.textContent = '道路事件版本已更新，预先计算的条件分支已过期。请重新规划后再选择；当前界面不会把旧分支当作最新路况。';
            } else if (evidenceCaveat) {
                resultCopy.textContent = evidenceCaveat + ' ' + resultCopy.textContent;
            }
        }

        var navCopy = document.getElementById('nav-conditional-copy');
        if (navCopy) {
            navCopy.textContent = selectedOutcome
                ? (selectedOutcome === 'unknown'
                    ? '本次未能确认道路状态，保底路线已锁定。'
                    : '已核实并切换到“' + String(policy.selected_route_label || policy.fallback_label) + '”，本次路线选择已锁定。')
                : snapshot && snapshot.requiresPredepartureCheck
                    ? '此方案没有共同路段；本次沿保底路线导航。开放/封闭结果须在出发前选择。'
                    : '请在分岔前核实“' + String(policy.query || '前方道路是否开放')
                        + '”。未确认时系统会沿保底路线继续。';
            if (policyStale) {
                navCopy.textContent = '道路事件版本已更新，本次条件分支已过期。请先重新规划；当前不能依据旧分支切换。';
            } else if (evidenceCaveat) {
                navCopy.textContent = evidenceCaveat + ' ' + navCopy.textContent;
            }
        }

        var resultStatus = document.getElementById('conditional-route-status');
        var navStatus = document.getElementById('nav-conditional-status');
        if (resultStatus) resultStatus.textContent = policyStale
            ? '路况版本已更新，请重新规划后再选择条件路线。'
            : selectedOutcome ? '已选结果：' + String(policy.selected_route_label || policy.fallback_label) : '';
        if (navStatus) navStatus.textContent = snapshot && snapshot.locked
            ? (snapshot.outcome === 'unknown'
                ? '已锁定保底路线。' : '已锁定“' + String(snapshot.routeLabel || policy.selected_route_label || '') + '”分支。')
            : snapshot && snapshot.cutoffRemainingS > 0
                ? '查证截止约剩 ' + Math.ceil(snapshot.cutoffRemainingS) + ' 秒。'
                : '';

        [resultCard, navCard].filter(Boolean).forEach(function (card) {
            card.querySelectorAll('[data-conditional-outcome]').forEach(function (button) {
                var outcome = button.getAttribute('data-conditional-outcome');
                var choice = conditionalRouteForOutcome(policy, outcome);
                var disabledByNavigationBoundary = navActive && noPrefix && outcome !== 'unknown';
                var lockedForNavigation = navActive && (!!(snapshot && snapshot.locked)
                    || !!policy.selected_outcome);
                button.disabled = !choice || policyStale || lockedForNavigation || disabledByNavigationBoundary;
                if (choice && choice.branch.action === 'follow_fallback'
                        && outcome !== 'unknown') {
                    button.title = '该情景的模型估时不满足到达截止时间，将继续走保底路线。';
                } else {
                    button.removeAttribute('title');
                }
            });
        });
    }

    function applyConditionalRouteChoice(route, outcome, routeLabel, fromNavigation) {
        var current = state.latestRoute;
        var existingPolicy = current && current.conditional_execution_policy;
        if (!existingPolicy || !route || !route.route_state) return false;
        var policy = Object.assign({}, existingPolicy, {
            selected_outcome: outcome,
            selected_route_label: routeLabel,
            selected_at_epoch: Date.now() / 1000,
        });
        var nextRoute = Object.assign({}, route, { conditional_execution_policy: policy });
        state.routeStore.replace(nextRoute.route_state);
        state.latestRoute = nextRoute;
        saveContext();
        renderRoute(nextRoute);
        showResults(nextRoute);
        updateConditionalRouteControls(nextRoute);
        trackEvent('conditional_route_selected', {
            outcome: outcome, route_label: routeLabel, during_navigation: !!fromNavigation,
        });
        if (!fromNavigation) {
            showTopBanner('已选择“' + routeLabel + '”路线；开始导航后将按此分支执行。', 'info');
        }
        return true;
    }

    function handleConditionalRouteClick(event) {
        var button = event.target && event.target.closest
            ? event.target.closest('[data-conditional-outcome]') : null;
        if (!button) return;
        event.preventDefault();
        var outcome = button.getAttribute('data-conditional-outcome');
        var policy = state.latestRoute && state.latestRoute.conditional_execution_policy;
        if (!policy || policy.status !== 'ready') return;
        var stale = state.conditionalRouteStale;
        var currentRouteId = String(state.latestRoute.route_state
            && state.latestRoute.route_state.route_id || '');
        if (stale && stale.routeId === currentRouteId
                && stale.activeVersion !== stale.routeVersion) {
            var staleMessage = '路况版本已更新，条件路线已失效，请重新规划。';
            var staleStatus = document.getElementById('conditional-route-status');
            if (staleStatus) staleStatus.textContent = staleMessage;
            showTopBanner(staleMessage, 'warning');
            return;
        }

        var navigation = window.WhuWalkerNavigation;
        if (navigation && navigation.isActive()) {
            var selection = navigation.selectConditionalOutcome(outcome);
            if (selection && selection.ok) return;
            var message = selection && selection.reason === 'position_unreliable'
                ? '定位不够准确，先沿保底路线；定位恢复后再查证。'
                : selection && selection.reason === 'predeparture_only'
                    ? '没有共同路段，请结束导航后在出发前选择。'
                    : selection && selection.reason === 'cutoff_reached'
                        ? '已到分岔点或超过查证时限，继续走保底路线。'
                        : selection && selection.reason === 'already_resolved'
                            ? '本次分支已经锁定。' : '当前无法安全切换，继续沿保底路线。';
            var status = document.getElementById('nav-conditional-status');
            if (status) status.textContent = message;
            showNavToast(message);
            updateConditionalRouteControls(state.latestRoute, navigation.getConditionalState());
            return;
        }

        var choice = conditionalRouteForOutcome(policy, outcome);
        if (!choice) {
            var resultStatus = document.getElementById('conditional-route-status');
            if (resultStatus) resultStatus.textContent = '此路线分支不可用，仍保留当前保底路线。';
            return;
        }
        applyConditionalRouteChoice(choice.route, outcome, choice.routeLabel, false);
    }

    function candidateRouteQuery(candidate) {
        var name = String(candidate && candidate.name || '').trim();
        var startName = String(candidate && candidate.recommendation_start_name || '').trim();
        return startName && startName !== '我的位置'
            ? '从' + startName + '到' + name
            : '去' + name;
    }

    function clearActiveCandidateMarkers() {
        var clear = state.activeCandidateMarkerClear;
        state.activeCandidateMarkerClear = null;
        if (typeof clear === 'function') clear();
    }

    function repeatDiningSearchKey(candidates, options, pageSize) {
        var query = options && options.newSearch && String(options.query || '').trim();
        if (!query || query.length > 200 || candidates.length <= pageSize
                || !/(餐|食|饭|吃|干饭|宵夜)/.test(query)
                || /(最近|最靠近|距离最短|就近|(?:按|依|按照).{0,6}距离|从近到远|距离优先|越近越好)/.test(query)) return null;
        var diningTypes = ['canteen', 'restaurant', 'fastfood'];
        if (!candidates.every(function (place) {
            return place && diningTypes.indexOf(place.subcategory) >= 0
                && typeof (place.poi_id || place.place_id) === 'string'
                && (place.poi_id || place.place_id).length > 0;
        })) return null;
        var ids = candidates.map(function (place) { return place.poi_id || place.place_id; });
        if (new Set(ids).size !== ids.length) return null;
        var ordered = candidates.map(function (place, index) {
            return [ids[index], Number.isFinite(place.distance_m) ? place.distance_m : null];
        });
        return JSON.stringify([query.replace(/\s+/g, '').toLowerCase(), ordered]);
    }

    // 候选 POI 卡片（response_kind=candidates）：点击时沿用文字起点或当前选定位置
    function renderCandidateCards(candidates, taskId, taskRevision, options) {
        options = options || {};
        var chatContent = document.getElementById('chat-content');
        if (!chatContent || !candidates.length) return;
        clearActiveCandidateMarkers();
        var followLatest = chatIsNearLatest(chatContent);

        var row = document.createElement('div');
        row.className = 'chat-bubble-row';
        var wrap = document.createElement('div');
        wrap.className = 'candidate-cards';
        if (taskId) wrap.setAttribute('data-candidate-task-id', taskId);
        if (Number.isInteger(taskRevision)) {
            wrap.setAttribute('data-candidate-task-revision', String(taskRevision));
        }
        var diningTypes = ['canteen', 'restaurant', 'fastfood'];
        if (candidates.every(function (place) { return diningTypes.indexOf(place.subcategory) >= 0; })) {
            wrap.setAttribute('data-dining-selection', 'true');
            wrap.setAttribute('data-task-id', taskId || '');
            wrap.setAttribute('data-task-revision', Number.isInteger(taskRevision) ? String(taskRevision) : '');
        }
        row.appendChild(wrap);
        chatContent.appendChild(row);

        var pageSize = 4;
        var browseKey = repeatDiningSearchKey(candidates, options, pageSize);
        var previousPage = browseKey ? state.diningCandidatePages.get(browseKey) : undefined;
        var pageIndex = Number.isInteger(previousPage)
            ? (previousPage + 1) % Math.ceil(candidates.length / pageSize) : 0;
        var groupMarkers = [];
        var mapZoomHandler = null;
        var locked = false;

        function isCurrentGroup() {
            return !taskId || !Number.isInteger(taskRevision) ||
                (state.pendingServerTaskId === taskId && state.pendingServerTaskRevision === taskRevision);
        }

        function removeGroupMarkers() {
            if (state.map) groupMarkers.forEach(function (marker) { state.map.removeLayer(marker); });
            state.poiMarkers = state.poiMarkers.filter(function (marker) { return groupMarkers.indexOf(marker) < 0; });
            groupMarkers = [];
        }
        function clearGroupMarkers() {
            if (state.map && mapZoomHandler) state.map.off('zoomend', mapZoomHandler);
            mapZoomHandler = null;
            removeGroupMarkers();
        }
        state.activeCandidateMarkerClear = clearGroupMarkers;

        function disableStaleGroup() {
            wrap.querySelectorAll('button').forEach(function (button) { button.disabled = true; });
            var status = wrap.querySelector('.candidate-page-status');
            if (status) status.textContent = '这组候选已过期，请继续最新任务。';
            clearGroupMarkers();
        }

        function choose(p, fromMap) {
            if (locked) return;
            if (!isCurrentGroup()) { disableStaleGroup(); return; }
            locked = true;
            wrap.querySelectorAll('button').forEach(function (button) { button.disabled = true; });
            clearGroupMarkers();
            trackEvent(fromMap ? 'candidate_click_map' : 'candidate_click',
                { name: p.name, subcategory: p.subcategory || null });
            var continuation = taskId && Number.isInteger(taskRevision)
                ? { continuation_task_id: taskId, base_revision: taskRevision,
                    selected_poi_id: p.poi_id || p.place_id || null,
                    ui_action: { type: 'candidate_selection', task_id: taskId, task_revision: taskRevision,
                        poi_id: p.poi_id || p.place_id || null } }
                : { selected_poi_id: p.poi_id || p.place_id || null };
            handleNlSubmit(candidateRouteQuery(p), false, null, continuation);
        }

        function renderPage() {
            if (!isCurrentGroup()) { disableStaleGroup(); return; }
            clearGroupMarkers();
            wrap.textContent = '';
            wrap.setAttribute('data-candidate-page', String(pageIndex));
            if (browseKey) {
                state.diningCandidatePages.delete(browseKey);
                state.diningCandidatePages.set(browseKey, pageIndex);
                if (state.diningCandidatePages.size > 32) {
                    state.diningCandidatePages.delete(state.diningCandidatePages.keys().next().value);
                }
            }
            var start = pageIndex * pageSize;
            var visible = candidates.slice(start, start + pageSize);
            visible.forEach(function (p) {
                var entry = document.createElement('div');
                entry.className = 'candidate-entry';
                var btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'candidate-card';
                var placeId = p.poi_id || p.place_id;
                if (typeof placeId === 'string' && placeId) btn.setAttribute('data-poi-id', placeId);
                btn.setAttribute('aria-label', '选择地点 ' + String(p.name || ''));
                var indexEl = document.createElement('span');
                indexEl.className = 'candidate-index';
                indexEl.textContent = String(start + visible.indexOf(p) + 1);
                btn.appendChild(indexEl);
                var nameEl = document.createElement('span');
                nameEl.className = 'candidate-name';
                nameEl.textContent = p.name || '';
                btn.appendChild(nameEl);
                var reasonText = typeof p.recommendation_reason === 'string'
                    ? plainAssistantText(p.recommendation_reason) : '';
                if (reasonText) {
                    btn.setAttribute('aria-label', '选择地点 ' + String(p.name || '') + '。' + reasonText);
                    var reasonEl = document.createElement('span');
                    reasonEl.className = 'candidate-reason';
                    reasonEl.textContent = reasonText;
                    btn.appendChild(reasonEl);
                }
                var metaEl = document.createElement('span');
                metaEl.className = 'candidate-meta';

                var placeName = String(p.name || '');
                var activityLabels = Array.isArray(p.activity_labels) ? p.activity_labels : [];
                var cat = activityLabels.length
                    ? activityLabels.filter(function (label) {
                        return label && !placeName.includes(String(label));
                    }).join('、')
                    : (p.category_label || p.subcategory_label || p.subcategory || '');
                if (cat && placeName.includes(String(cat))) cat = '';
                if (cat) {
                    var catEl = document.createElement('span');
                    catEl.className = 'candidate-cat';
                    catEl.textContent = cat;
                    metaEl.appendChild(catEl);
                }
                if (p.campus && !placeName.includes(String(p.campus))) {
                    var campusEl = document.createElement('span');
                    campusEl.className = 'candidate-campus';
                    campusEl.textContent = p.campus;
                    metaEl.appendChild(campusEl);
                }
                if (p.distance_m != null) {
                    var distEl = document.createElement('span');
                    distEl.className = 'candidate-dist';
                    var distanceText = p.distance_m >= 1000
                        ? '约 ' + (p.distance_m / 1000).toFixed(1) + ' 公里'
                        : '约 ' + Math.round(p.distance_m) + ' 米';
                    var reference = p.distance_reference_name || '';
                    distEl.textContent = reference ? '距' + reference + distanceText : distanceText;
                    metaEl.appendChild(distEl);
                }
                if (metaEl.childNodes.length) btn.appendChild(metaEl);
                btn.addEventListener('click', function () { choose(p, false); });
                entry.appendChild(btn);

                wrap.appendChild(entry);
            });
            if (candidates.length > pageSize) {
                var pager = document.createElement('div');
                pager.className = 'candidate-pager';
                var status = document.createElement('span');
                status.className = 'candidate-page-status';
                status.setAttribute('aria-live', 'polite');
                status.textContent = '地点 ' + (start + 1) + '–' + (start + visible.length);
                pager.appendChild(status);
                var previous = document.createElement('button');
                previous.type = 'button'; previous.className = 'candidate-page-btn'; previous.textContent = '上一批';
                previous.disabled = pageIndex === 0;
                previous.addEventListener('click', function () { pageIndex -= 1; renderPage(); });
                pager.appendChild(previous);
                var next = document.createElement('button');
                next.type = 'button'; next.className = 'candidate-page-btn'; next.textContent = '换一批';
                next.textContent = start + visible.length >= candidates.length ? '本批已看完' : '换一批';
                next.disabled = start + visible.length >= candidates.length;
                next.addEventListener('click', function () { pageIndex += 1; renderPage(); });
                pager.appendChild(next);
                wrap.appendChild(pager);
            }

            if (state.map) {
                var located = [];
                visible.forEach(function (p, i) {
                    var lng = p.lon != null ? p.lon : p.lng;
                    var lat = p.lat;
                    if (!Number.isFinite(Number(lng)) || !Number.isFinite(Number(lat)) || lng == null || lat == null) return;
                    located.push({ place: p, number: start + i + 1,
                        coordinates: { lng: Number(lng), lat: Number(lat) },
                        latlng: gcjToLatLng(Number(lng), Number(lat)) });
                });
                var bounds = located.map(function (item) { return item.latlng; });
                if (bounds.length > 1) state.map.fitBounds(bounds, { padding: [40, 40], maxZoom: 18, animate: false });
                else if (bounds.length === 1) state.map.setView(bounds[0], 17, { animate: false });

                function drawCandidateMarkers() {
                    removeGroupMarkers();
                    if (!isCurrentGroup() || locked) return;
                    var clusters = [];
                    located.forEach(function (item) {
                        var point = state.map.latLngToContainerPoint(item.latlng);
                        var matches = clusters.filter(function (candidate) {
                            return candidate.points.some(function (other) { return point.distanceTo(other) < 44; });
                        });
                        var cluster = matches[0];
                        if (!cluster) {
                            cluster = { latlng: item.latlng, entries: [], points: [] };
                            clusters.push(cluster);
                        }
                        matches.slice(1).forEach(function (other) {
                            cluster.entries = cluster.entries.concat(other.entries);
                            cluster.points = cluster.points.concat(other.points);
                            clusters.splice(clusters.indexOf(other), 1);
                        });
                        cluster.entries.push(item);
                        cluster.points.push(point);
                    });
                    clusters.forEach(function (cluster) {
                        cluster.entries.sort(function (left, right) { return left.number - right.number; });
                        var numbers = cluster.entries.map(function (item) { return item.number; });
                        var label = numbers.length === 1 ? String(numbers[0]) : numbers.join('·');
                        var title = cluster.entries.map(function (item) { return item.number + '. ' + (item.place.name || ''); }).join('、');
                        var html = '<div class="candidate-map-pin' + (numbers.length > 1 ? ' is-group' : '') + '">' +
                            escapeHtml(label) + '</div>';
                        var marker = divMarker(cluster.latlng, html, [40, 40], [20, 20], title).addTo(state.map);
                        var markerElement = marker.getElement ? marker.getElement() : marker._icon;
                        if (markerElement) {
                            markerElement.setAttribute('data-poi-identities', JSON.stringify(cluster.entries.map(function (item) {
                                return { poi_id: item.place.poi_id || item.place.place_id || null,
                                    lng: item.coordinates.lng, lat: item.coordinates.lat };
                            })));
                        }
                        if (cluster.entries.length === 1) {
                            marker.on('click', function () { choose(cluster.entries[0].place, true); });
                        } else {
                            var popup = document.createElement('div');
                            popup.className = 'candidate-map-popup';
                            var heading = document.createElement('div');
                            heading.className = 'candidate-map-popup-title';
                            heading.textContent = '附近有 ' + cluster.entries.length + ' 个地点';
                            popup.appendChild(heading);
                            cluster.entries.forEach(function (item) {
                                var choice = document.createElement('button');
                                choice.type = 'button';
                                choice.className = 'candidate-map-choice';
                                choice.textContent = item.number + '. ' + (item.place.name || '未命名地点');
                                choice.addEventListener('click', function () { choose(item.place, true); });
                                popup.appendChild(choice);
                            });
                            L.DomEvent.disableClickPropagation(popup);
                            marker.bindPopup(popup, { maxHeight: 125, autoPanPadding: [12, 12], keepInView: true });
                        }
                        groupMarkers.push(marker);
                        state.poiMarkers.push(marker);
                    });
                }
                drawCandidateMarkers();
                mapZoomHandler = drawCandidateMarkers;
                state.map.on('zoomend', mapZoomHandler);
            }
            scrollChatToLatest(chatContent, followLatest);
        }

        renderPage();
        return { initialPage: pageIndex };
    }

    // 澄清选项（response_kind=clarify）：点击选项 → 把选项文本作为新 query 提交
    function renderClarifyOptions(options, taskId, taskRevision) {
        var chatContent = document.getElementById('chat-content');
        if (!chatContent || !options.length) return;
        var followLatest = chatIsNearLatest(chatContent);

        var row = document.createElement('div');
        row.className = 'chat-bubble-row';
        var wrap = document.createElement('div');
        wrap.className = 'clarify-chips';
        row.appendChild(wrap);
        chatContent.appendChild(row);

        function dismissOptions() {
            var followLatest = chatIsNearLatest(chatContent);
            if (row.parentNode) row.parentNode.removeChild(row);
            scrollChatToLatest(chatContent, followLatest);
        }

        options.slice(0, 5).forEach(function (opt) {
            var label = typeof opt === 'string' ? opt : opt && opt.label;
            if (!label) return;
            var answer = typeof opt === 'string' ? opt : (opt.query || label);
            var btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'clarify-chip';
            btn.textContent = label;
            btn.addEventListener('click', function () {
                // “其他”不是一个地点。把输入焦点交还给用户，并保留
                // 当前澄清任务，避免把它提交成固定 POI 查询；选项行已回答，立即收起。
                if (/^其他(?:球类|运动)?$/.test(String(label || '').trim())) {
                    dismissOptions();
                    var input = document.getElementById('nl-input');
                    if (input) {
                        input.placeholder = /球/.test(label)
                            ? '请补充球类，例如排球、网球…'
                            : '请补充运动类型，例如游泳、瑜伽…';
                        input.focus();
                    }
                    trackEvent('clarify_custom_input', { answer: opt });
                    return;
                }
                dismissOptions();
                trackEvent('clarify_answer', { answer: label });
                var continuation = taskId && Number.isInteger(taskRevision)
                    ? { continuation_task_id: taskId, base_revision: taskRevision,
                        ui_action: { type: 'clarification_choice', task_id: taskId, task_revision: taskRevision, value: answer } }
                    : null;
                handleNlSubmit(answer, false, null, continuation);
            });
            wrap.appendChild(btn);
        });

        scrollChatToLatest(chatContent, followLatest);
    }

    function hideWelcomeElements() {
        var welcomeBubble = document.getElementById('welcome-bubble');
        var shortcutCards = document.getElementById('shortcut-cards-row');
        if (welcomeBubble) welcomeBubble.style.display = 'none';
        if (shortcutCards) shortcutCards.style.display = 'none';
    }

    function escapeHtml(text) {
        var div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    async function handleShortcutMode(mode) {
        hideError();
        var strategyName = {
            distance_first: 'shortest',
            scenery_first: 'scenery',
            greenery_first: 'greenery',
            slope_avoid: 'flat',
        }[mode];
        if (!strategyName) return;
        var labels = { shortest: '规划最短路径', scenery: '规划风景路线', greenery: '规划绿意路线', flat: '规划平坦路线' };
        var current = state.routeStore ? state.routeStore.current() : null;
        var results = document.getElementById('results-section');
        if (current && state.latestRoute && results && !results.hidden && !state.pendingServerTaskId) {
            return replanCurrentRoute({ strategy: strategyName }, labels[strategyName]);
        }
        stageRouteStrategy(strategyName);
    }

    // ========== 快捷键系统 ==========

    // 给按钮加 0.35s 闪动反馈（快捷键触发后视觉确认）
    function flashButton(el) {
        if (!el) return;
        el.classList.remove('flash');
        // 强制 reflow 再加 class，确保动画重新播放
        void el.offsetWidth;
        el.classList.add('flash');
        setTimeout(function () { el.classList.remove('flash'); }, 400);
    }

    function showKbdHelp() {
        if (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) return;
        var sec = document.getElementById('kbd-help-section');
        if (sec) sec.hidden = false;
    }
    function hideKbdHelp() {
        var sec = document.getElementById('kbd-help-section');
        if (sec) sec.hidden = true;
    }

    function refreshPage() {
        // 应用内“刷新”开启新一轮规划：原地清除会话和路线，避免页面重载恢复旧聊天。
        // 浏览器 F5 仍是普通重载，会按记忆策略恢复当前会话。
        beginExplicitRefreshSession();
        handleReset();
        state.restoredActiveRuns = [];
    }

    // 全局键盘快捷键
    function handleGlobalKeydown(e) {
        // 输入框/textarea 聚焦时：只放行 Esc，其余字母不拦截（用户在打字）
        var tag = (e.target.tagName || '').toLowerCase();
        var inInput = (tag === 'input' || tag === 'textarea' || e.target.isContentEditable);

        // Esc：关闭所有弹窗（输入框内也生效）
        if (e.key === 'Escape') {
            hideError();
            hideKbdHelp();
            return;
        }

        // 输入框内：不拦截其余按键（Enter/Shift+Enter 已有专门处理）
        if (inInput) return;

        // 数字键 1/2/3：切出行方式（输入框失焦时才触发）
        if (e.key === '1') { triggerTravelMode('walk'); e.preventDefault(); return; }
        if (e.key === '2') { triggerTravelMode('bike'); e.preventDefault(); return; }
        if (e.key === '3') { triggerTravelMode('drive'); e.preventDefault(); return; }

        // 字母快捷键：偏好 chip + 功能键
        var key = e.key.toUpperCase();
        if (key === 'F') { triggerChip('scenery_first'); e.preventDefault(); return; }
        if (key === 'S') { triggerChip('slope_avoid'); e.preventDefault(); return; }
        if (key === 'D') { triggerChip('distance_first'); e.preventDefault(); return; }
        if (key === 'R') { e.preventDefault(); refreshPage(); return; }
        if (e.key === '?' || (e.shiftKey && e.key === '/')) { var hb = document.getElementById('help-btn'); flashButton(hb); showKbdHelp(); e.preventDefault(); return; }

        // / 聚焦输入框
        if (e.key === '/') {
            var inp = document.getElementById('nl-input');
            if (inp) { inp.focus(); inp.select(); e.preventDefault(); }
            return;
        }
    }

    // 快捷键触发出行方式切换
    function triggerTravelMode(mode) {
        var btn = document.querySelector('.travel-mode-btn[data-travel-mode="' + mode + '"]');
        flashButton(btn);
        setTravelMode(mode);
    }

    // 快捷键触发偏好路线（风景/平坦/最短），不再依赖页面上的 chip 元素
    function triggerChip(chipMode, sourceEl) {
        // 驾车模式下 S（平坦优先）无效
        if (chipMode === 'slope_avoid' && state.travelMode === 'drive') return;
        if (sourceEl) flashButton(sourceEl);
        handleShortcutMode(chipMode);
    }

    function bindMobilePanelResizer() {
        var handle = document.getElementById('mobile-panel-resizer');
        if (!handle || !document.body) return;

        function isMobileViewport() {
            return window.matchMedia
                ? window.matchMedia('(max-width: 767px)').matches
                : (window.innerWidth || 0) <= 767;
        }
        function viewportHeight() {
            var visualHeight = window.visualViewport && window.visualViewport.height;
            return Math.max(1, visualHeight || document.documentElement.clientHeight || window.innerHeight || 1);
        }
        function updateAria(height, viewport) {
            var value = Math.round(height / viewport * 100);
            var minimum = clampMobileMapHeight(viewport, 0);
            var maximum = clampMobileMapHeight(viewport, viewport);
            handle.setAttribute('aria-valuemin', String(Math.round(minimum / viewport * 100)));
            handle.setAttribute('aria-valuemax', String(Math.round(maximum / viewport * 100)));
            handle.setAttribute('aria-valuenow', String(value));
            handle.setAttribute('aria-valuetext', '地图约 ' + value + '%，对话约 ' + (100 - value) + '%');
        }
        var mapRefreshPending = false;
        function setPaneHeight(requestedHeight) {
            if (!isMobileViewport()) return;
            var viewport = viewportHeight();
            var height = clampMobileMapHeight(viewport, requestedHeight);
            state.mobilePaneHeight = height;
            state.mobilePaneRatio = height / viewport;
            document.body.style.setProperty('--mobile-map-pane-height', height + 'px');
            updateAria(height, viewport);
            var refreshMap = function () {
                mapRefreshPending = false;
                if (state.map && typeof state.map.invalidateSize === 'function') {
                    state.map.invalidateSize({ pan: false, debounceMoveend: true });
                }
            };
            if (!mapRefreshPending) {
                mapRefreshPending = true;
                if (window.requestAnimationFrame) window.requestAnimationFrame(refreshMap);
                else setTimeout(refreshMap, 0);
            }
        }
        function syncViewport() {
            if (!isMobileViewport()) {
                state.mobilePaneHeight = null;
                document.body.style.removeProperty('--mobile-map-pane-height');
                return;
            }
            var viewport = viewportHeight();
            var requested = state.mobilePaneHeight == null
                ? viewport * 0.35
                : viewport * (state.mobilePaneRatio || 0.35);
            setPaneHeight(requested);
        }

        var activePointer = null;
        var pointerOffset = 0;
        handle.addEventListener('pointerdown', function (event) {
            if (!isMobileViewport() || (event.button != null && event.button !== 0)) return;
            activePointer = event.pointerId;
            pointerOffset = event.clientY - (state.mobilePaneHeight || viewportHeight() * 0.35);
            if (handle.setPointerCapture) {
                try { handle.setPointerCapture(event.pointerId); } catch (e) { /* browser fallback */ }
            }
            document.body.classList.add('is-resizing-mobile-panels');
            event.preventDefault();
        });
        handle.addEventListener('pointermove', function (event) {
            if (activePointer !== event.pointerId) return;
            setPaneHeight(event.clientY - pointerOffset);
            event.preventDefault();
        });
        function finishPointer(event) {
            if (activePointer !== event.pointerId) return;
            activePointer = null;
            document.body.classList.remove('is-resizing-mobile-panels');
            if (handle.releasePointerCapture) {
                try { handle.releasePointerCapture(event.pointerId); } catch (e) { /* already released */ }
            }
        }
        handle.addEventListener('pointerup', finishPointer);
        handle.addEventListener('pointercancel', finishPointer);
        handle.addEventListener('lostpointercapture', function () {
            activePointer = null;
            document.body.classList.remove('is-resizing-mobile-panels');
        });
        handle.addEventListener('keydown', function (event) {
            if (!isMobileViewport()) return;
            var current = state.mobilePaneHeight || viewportHeight() * 0.55;
            var step = event.shiftKey ? 80 : 24;
            if (event.key === 'ArrowUp') setPaneHeight(current - step);
            else if (event.key === 'ArrowDown') setPaneHeight(current + step);
            else if (event.key === 'PageUp') setPaneHeight(current - 80);
            else if (event.key === 'PageDown') setPaneHeight(current + 80);
            else if (event.key === 'Home') setPaneHeight(viewportHeight());
            else if (event.key === 'End') setPaneHeight(0);
            else return;
            event.preventDefault();
        });

        syncViewport();
        window.addEventListener('resize', syncViewport);
        if (window.visualViewport) window.visualViewport.addEventListener('resize', syncViewport);
    }

    function bindEvents() {
        bindMobilePanelResizer();
        document.addEventListener('click', handleConditionalRouteClick);
        var nlInput = document.getElementById('nl-input');
        var submitBtn = document.getElementById('submit-btn');
        var quickChips = document.querySelectorAll('.quick-chip');
        var errorCloseBtn = document.getElementById('error-close-btn');
        var resetBtn = document.getElementById('reset-btn');

        if (nlInput) {
            // auto-resize
            nlInput.addEventListener('input', function () {
                nlInput.style.height = 'auto';
                nlInput.style.height = Math.min(nlInput.scrollHeight, 100) + 'px';
                syncRouteStrategyUI();
            });

            nlInput.addEventListener('keydown', function (e) {
                if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    if (submitBtn) submitBtn.click();
                }
            });
        }

        if (submitBtn) {
            submitBtn.addEventListener('click', function () {
                var query = nlInput.value.trim();
                if (!query) {
                    showError('请补充出发地和目的地', '说一下从哪儿出发、要去哪儿。');
                    nlInput.focus();
                    return;
                }
                handleNlSubmit(query);
                // 提交后清空输入框与高度
                nlInput.value = '';
                nlInput.style.height = 'auto';
                syncRouteStrategyUI();
            });
        }

        // 快捷 Chip 按钮
        quickChips.forEach(function (chip) {
            chip.addEventListener('click', function () {
                quickChips.forEach(function (c) { c.classList.remove('active'); });
                chip.classList.add('active');
                var mode = chip.getAttribute('data-mode');
                state.activeMode = mode;
                handleShortcutMode(mode);
            });
        });

        // 出行方式分段选择器（步行 / 骑行 / 驾车）：只切状态，不自动发请求（有路线结果时自动重算）
        var travelModeBtns = document.querySelectorAll('.travel-mode-btn');
        travelModeBtns.forEach(function (btn) {
            btn.addEventListener('click', function () {
                var travelMode = btn.getAttribute('data-travel-mode');
                setTravelMode(travelMode);
            });
        });

        // 路线偏好选择器：通过 route_state 原子重规划，保留途经点、游览点与硬约束。
        document.querySelectorAll('.route-strategy-btn').forEach(function (btn) {
            btn.addEventListener('click', function () {
                var strategy = btn.getAttribute('data-route-strategy');
                if (strategy === 'flat' && state.travelMode === 'drive') return;
                var shortcutMode = strategyToShortcutMode(strategy);
                if (shortcutMode) handleShortcutMode(shortcutMode);
            });
        });

        // 快捷小卡片（经典路线、赏樱路线）
        var miniCards = document.querySelectorAll('.mini-card');
        miniCards.forEach(function (card) {
            card.addEventListener('click', function () {
                var displayText = card.getAttribute('data-display-text');
                if (nlInput && displayText) {
                    nlInput.value = displayText;
                    nlInput.dispatchEvent(new Event('input'));
                }
                if (submitBtn) submitBtn.click();
            });
        });

        if (errorCloseBtn) {
            errorCloseBtn.addEventListener('click', hideError);
        }

        if (resetBtn) {
            resetBtn.addEventListener('click', refreshPage);
        }

        // ===== 实时导航按钮 =====
        var startNavBtn = document.getElementById('start-nav-btn');
        if (startNavBtn) startNavBtn.addEventListener('click', startNavigation);

        var copyMobileLinkBtn = document.getElementById('copy-mobile-link-btn');
        if (copyMobileLinkBtn) {
            copyMobileLinkBtn.addEventListener('click', function () {
                copyText(mobileHandoffUrl(), copyMobileLinkBtn, '链接已复制');
            });
        }
        var copyRouteSummaryBtn = document.getElementById('copy-route-summary-btn');
        if (copyRouteSummaryBtn) {
            copyRouteSummaryBtn.addEventListener('click', function () {
                copyText(routePlanText(), copyRouteSummaryBtn, '路线说明已复制');
            });
        }

        function bindNavStop(id) {
            var el = document.getElementById(id);
            if (el) el.addEventListener('click', stopNavigation);
        }
        bindNavStop('nav-exit-top');
        bindNavStop('nav-stop');
        bindNavStop('nav-arrive-close');

        var navMuteBtn = document.getElementById('nav-mute');
        if (navMuteBtn) {
            navMuteBtn.addEventListener('click', function () {
                if (window.WhuWalkerVoiceOutput) {
                    var mode = WhuWalkerVoiceOutput.cycleMode();
                    syncMuteIcon();
                    if (mode !== 'silent') {
                        var label = mode === 'concise' ? '已切换为精简播报' : '已开启标准播报';
                        WhuWalkerVoiceOutput.speak(label, { priority: 'high' });
                    }
                }
            });
        }
        var navRecenterBtn = document.getElementById('nav-recenter');
        if (navRecenterBtn) {
            navRecenterBtn.addEventListener('click', function () {
                if (window.WhuWalkerNavigation) WhuWalkerNavigation.setFollow(true);
            });
        }
        ['in', 'out'].forEach(function (direction) {
            var button = document.getElementById('nav-zoom-' + direction);
            if (button) button.addEventListener('click', function () {
                if (!state.map) return;
                if (direction === 'in') state.map.zoomIn(1, { animate: false });
                else state.map.zoomOut(1, { animate: false });
            });
        });

        // ===== 语音输入（按住说话；松开发送，上滑取消） =====
        var voiceBtn = document.getElementById('voice-btn');
        if (voiceBtn) {
            voiceBtn.title = '按住说话，松开发送，上滑取消';
            voiceBtn.setAttribute('aria-label', '按住说话，松开发送，上滑取消');
            voiceBtn.addEventListener('pointerdown', function (e) {
                e.preventDefault();  // 抑制聚焦/合成 click/滚动
                try { voiceBtn.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
                startVoiceHold(e.clientY, e.pointerId);
            });
            voiceBtn.addEventListener('pointermove', function (e) {
                moveVoiceHold(e.clientY, e.pointerId);
            });
            var releaseVoice = function (e) { endVoiceHold(e.pointerId, false); };
            voiceBtn.addEventListener('pointerup', releaseVoice);
            voiceBtn.addEventListener('pointercancel', function (e) { endVoiceHold(e.pointerId, true); });
            // 兜底：捕获失效/手指滑出按钮
            voiceBtn.addEventListener('lostpointercapture', function () {
                if (voiceHold.active) endVoiceHold(voiceHold.pointerId, voiceHold.cancelled);
            });
            // 键盘可达性：空格/回车按住说话
            voiceBtn.addEventListener('keydown', function (e) {
                if ((e.key === ' ' || e.key === 'Enter') && !voiceHold.active) {
                    e.preventDefault();
                    startVoiceHold(0, -1);
                }
            });
            voiceBtn.addEventListener('keyup', function (e) {
                if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); endVoiceHold(-1, false); }
            });
            // 彻底吞掉 click，避免 pointerup 后二次触发
            voiceBtn.addEventListener('click', function (e) { e.preventDefault(); });
            voiceBtn.addEventListener('contextmenu', function (e) { e.preventDefault(); });
        }

        // 帮助按钮 → 快捷键帮助弹窗
        var helpBtn = document.getElementById('help-btn');
        if (helpBtn) {
            helpBtn.addEventListener('click', function () {
                flashButton(helpBtn);
                showKbdHelp();
            });
        }

        // 上报路况按钮
        var roadReportBtn = document.getElementById('road-report-btn');
        if (roadReportBtn) {
            roadReportBtn.addEventListener('click', function () {
                flashButton(roadReportBtn);
                openRoadReport();
            });
        }
        var rrCancel = document.getElementById('rr-cancel-btn');
        if (rrCancel) rrCancel.addEventListener('click', closeRoadReport);
        var rrLogout = document.getElementById('rr-logout-btn');
        if (rrLogout) rrLogout.addEventListener('click', adminLogout);
        var rrPick = document.getElementById('rr-pick-btn');
        if (rrPick) rrPick.addEventListener('click', startPickLocation);
        var rrAction = document.getElementById('rr-action');
        if (rrAction) rrAction.addEventListener('change', syncRoadReportActionFields);
        syncRoadReportActionFields();
        var rrForm = document.getElementById('road-report-form');
        if (rrForm) rrForm.addEventListener('submit', handleRoadReportSubmit);

        // 管理员登录弹窗
        var adminLoginCancel = document.getElementById('admin-login-cancel');
        if (adminLoginCancel) adminLoginCancel.addEventListener('click', closeAdminLogin);
        var adminLoginForm = document.getElementById('admin-login-form');
        if (adminLoginForm) adminLoginForm.addEventListener('submit', handleAdminLogin);

        // 快捷键帮助弹窗关闭按钮
        var kbdHelpClose = document.getElementById('kbd-help-close');
        if (kbdHelpClose) {
            kbdHelpClose.addEventListener('click', hideKbdHelp);
        }

        // 全局键盘快捷键
        document.addEventListener('keydown', handleGlobalKeydown);

        // 底部快捷键提示条：点击 kbd 直接执行对应动作（不依赖焦点，鼠标可用）
        document.querySelectorAll('#kbd-hint-bar kbd[data-kbd]').forEach(function (k) {
            k.addEventListener('click', function () {
                var action = k.getAttribute('data-kbd');
                var active = document.activeElement;
                if (active && active.id !== 'nl-input') active.blur();
                if (action.indexOf('mode:') === 0) {
                    triggerTravelMode(action.slice(5));
                } else if (action.indexOf('chip:') === 0) {
                    triggerChip(action.slice(5), k);
                } else if (action === 'refresh') {
                    flashButton(k);
                    refreshPage();
                } else if (action === 'focus') {
                    var inp = document.getElementById('nl-input');
                    if (inp) inp.focus();
                } else if (action === 'help') {
                    showKbdHelp();
                }
            });
        });
    }

    function showWelcomeHint() {
        var welcomeBubble = document.getElementById('welcome-bubble');
        var shortcutCards = document.getElementById('shortcut-cards-row');
        if (welcomeBubble) welcomeBubble.style.display = '';
        if (shortcutCards) shortcutCards.style.display = '';
        var results = document.getElementById('results-section');
        if (results) results.hidden = true;
        var sa = document.getElementById('suggestions-area');
        if (sa) sa.hidden = true;
    }

    function restoreRecentBubbles() {
        var history = state.conversationHistory;
        if (!history || history.length === 0) return;
        var chatContent = document.getElementById('chat-content');
        if (!chatContent) return;
        // 有历史对话：隐藏欢迎引导
        hideWelcomeElements();
        history.forEach(function (msg) {
            if (msg.role === 'user') {
                showUserBubble(msg.content);
            } else {
                showChatBubble('', msg.content || '');
            }
        });
    }

    function restorePendingInteraction() {
        var pending = state.restoredPending;
        state.restoredPending = null;
        if (!pending || pending.taskId !== state.pendingServerTaskId
                || pending.revision !== state.pendingServerTaskRevision) return;
        if (Array.isArray(pending.candidates) && pending.candidates.length
                && (pending.pendingSlot === 'selection' || pending.responseKind === 'candidates')) {
            renderCandidateCards(pending.candidates, pending.taskId, pending.revision);
        } else if (pending.clarify && Array.isArray(pending.clarify.options)) {
            renderClarifyOptions(pending.clarify.options, pending.taskId, pending.revision);
        }
    }

    function recordRestoredAssistant(query, result, taskId, turnId) {
        var replyText = result.assistant_text || result.explanation || result.reply || result.message || '';
        var item = { role: 'assistant', content: replyText, _turnId: turnId, _taskId: taskId,
            task_type: result.task_type || null };
        // The worker commits its assistant message at completion time. Keep the
        // same append order as the server transcript, including parallel tasks.
        state.conversationHistory.push(item);
        saveContext();
    }

    function resumeRestoredRuns() {
        var pending = state.restoredActiveRuns.slice();
        state.restoredActiveRuns = [];
        pending.forEach(function (active) {
            if (!active || !active.run_id || !active.query || !state.serverConversationId) return;
            hideWelcomeElements();
            var queryAlreadyVisible = state.conversationHistory.some(function (message) {
                return message.role === 'user' && (active.message_seq != null
                    ? Number(message._seq) === Number(active.message_seq)
                    : !!active.task_id && message._taskId === active.task_id);
            });
            if (!queryAlreadyVisible) showUserBubble(active.query);
            var bubble = showChatBubble(active.query, '', { pending: true });
            var statusRow = createChatRunStatus(active.query);
            var conversationId = state.serverConversationId;
            var epoch = state.conversationEpoch;
            addRunCancelButton(statusRow, active.run_id, conversationId);
            startRunStatusRotation(statusRow);
            var userMessage = state.conversationHistory.find(function (message) {
                return message.role === 'user' && (active.message_seq != null
                    ? Number(message._seq) === Number(active.message_seq)
                    : !!active.task_id && message._taskId === active.task_id);
            });
            var turnId = userMessage ? userMessage._turnId : 0;
            var messageSequence = Number(active.message_seq) || (userMessage && userMessage._seq) || 0;
            pollRun(active.run_id, conversationId, epoch, statusRow).then(function (result) {
                if (!result || epoch !== state.conversationEpoch) return;
                var isAtLeastAsNewAsTranscript = !state.latestRouteSequence
                    || (messageSequence > 0 && messageSequence >= state.latestRouteSequence);
                var isAtLeastAsNewAsPending = !state.pendingServerTaskId || turnId >= state.pendingServerTaskTurnId;
                if (result.task_type === 'path_planning' && result.recommended && result.recommended.length
                        && isAtLeastAsNewAsTranscript && isAtLeastAsNewAsPending
                        && turnId >= state.latestRouteTurnId) {
                    if (turnId) state.latestRouteTurnId = turnId;
                    state.latestRouteSequence = Math.max(state.latestRouteSequence, messageSequence);
                    syncModeFromServer(result);
                    renderRoute(result);
                    showResults(result);
                    trackRouteShown();
                }
                var hasPendingSelection = result.response_kind === 'clarify'
                    || result.response_kind === 'candidates'
                    || (result.response_kind === 'route' && result.needs_input);
                if (hasPendingSelection && (!isAtLeastAsNewAsTranscript || !isAtLeastAsNewAsPending)) {
                    var staleRestoredMessage = '这项较早任务的选择已过期，请继续当前任务。';
                    updateChatBubble(bubble, staleRestoredMessage);
                    recordRestoredAssistant(active.query, { task_type: 'chat', reply: staleRestoredMessage },
                        active.task_id, turnId);
                    return;
                }
                if (result.response_kind === 'clarify') {
                    var acceptedPending = setPendingServerClarification(
                        result._task_id || active.task_id,
                        Number.isInteger(result._task_revision) ? result._task_revision : active.task_revision,
                        result.clarify && result.clarify.question, turnId
                    );
                    if (acceptedPending) {
                        saveContext();
                        renderClarifyOptions((result.clarify && result.clarify.options) || [],
                            state.pendingServerTaskId, state.pendingServerTaskRevision);
                    }
                } else if (result.response_kind === 'candidates' && result.candidates && result.candidates.length) {
                    var candidateTaskId = result._task_id || active.task_id;
                    var candidateRevision = Number.isInteger(result._task_revision)
                        ? result._task_revision : active.task_revision;
                    var acceptedCandidates = setPendingServerClarification(
                        candidateTaskId, candidateRevision,
                        '请选择一个地点继续规划路线。', turnId
                    );
                    if (acceptedCandidates) {
                        saveContext();
                        renderCandidateCards(result.candidates, candidateTaskId, candidateRevision);
                    }
                } else if (result.response_kind === 'route' && result.needs_input
                        && result.task_type === 'path_planning' && result.recommended && result.recommended.length
                        && isAtLeastAsNewAsTranscript && isAtLeastAsNewAsPending && turnId >= state.latestRouteTurnId) {
                    var routeTaskId = result._task_id || active.task_id;
                    var routeRevision = Number.isInteger(result._task_revision)
                        ? result._task_revision : active.task_revision;
                    var routeQuestion = (result.clarify && result.clarify.question) || '请选择一个地点继续规划路线。';
                    if (routeTaskId && Number.isInteger(routeRevision) && setPendingServerClarification(
                        routeTaskId, routeRevision, routeQuestion, turnId
                    )) {
                        saveContext();
                        if (Array.isArray(result.candidates) && result.candidates.length) {
                            renderCandidateCards(result.candidates, routeTaskId, routeRevision);
                        } else if (result.clarify && Array.isArray(result.clarify.options)) {
                            renderClarifyOptions(result.clarify.options, routeTaskId, routeRevision);
                        }
                    }
                } else if (result.task_type === 'poi_query' && result.poi && state.map) {
                    focusPoiOnMap(result.poi);
                }
                var restoredReply = result.assistant_text || result.explanation || result.reply || result.message || '任务已完成。';
                if (!result.assistant_text && result.response_kind === 'route' && result.needs_input && result.clarify
                        && typeof result.clarify.question === 'string' && result.clarify.question
                        && restoredReply.indexOf(result.clarify.question) === -1) {
                    restoredReply += '\n' + result.clarify.question;
                }
                updateChatBubble(bubble, restoredReply);
                recordRestoredAssistant(active.query, result, active.task_id, turnId);
            }).catch(function () {
                if (epoch !== state.conversationEpoch) return;
                updateChatBubble(bubble, '这次没完成，可以重试。');
                renderClarifyOptions([{ label: '重试刚才的请求', query: active.query }], null, null);
            }).finally(function () {
                removeChatRunStatus(statusRow);
                if (bubble && bubble.hidden && bubble.remove) bubble.remove();
            });
        });
    }

    async function init() {
        applyProductMode();
        state.sessionId = getOrCreateSessionId();
        state.serverConversationId = readServerConversationId();
        loadContext();
        loadTravelMode();  // 读取持久化的出行方式偏好（非法值回退 walk）
        bindEvents();
        syncTravelModeUI();  // 同步选择器选中态 / 图例 / 驾车隐藏平坦 chip
        syncRouteStrategyUI();
        showWelcomeHint();
        initMap();
        startRoadConditionVersionMonitor();
        // 暴露公开函数给欢迎卡片等模块调用
        window.submitNaturalLanguageQuery = handleNlSubmit;

        // 手机/App 才启动定位；电脑只做路线规划，不探测定位能力。
        if (state.productMode === 'navigation') setTimeout(autoLocateSilent, 1500);
        consumeMobileHandoff();
        if (state.serverConversationId) await restoreServerConversation();
        restoreRecentBubbles();
        restorePendingInteraction();
        resumeRestoredRuns();
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
/* ========================================================================
   珞珈智行 · 冷启动欢迎卡片（方案 1）交互逻辑
   · Append-only IIFE，命名空间：window.WelcomeColdStart
   · 不修改任何原有函数、不覆盖原有全局变量
   · 所有事件绑定使用事件委托 + once/debounce
   · Fail-soft：任何错误不影响原 app.js 核心功能
   ======================================================================== */
(function () {
    'use strict';

    // =============== 常量配置（对应 spec 所有硬编码数字，改一处全联动） ===============
    var LS_KEY_SEEN = 'whu_welcome_seen';
    var LS_KEY_FOREVER = 'whu_welcome_dont_show_forever';
    var DEBOUNCE_MS = 1500; // shortcut 连点防抖窗口（对应 T-017 14.11：1.5s 内连点只发第一次）
    var AUTO_SHOW_DELAY_MS = 150; // DOMContentLoaded 后延迟弹卡（不阻塞首屏 Leaflet 地图加载）
    var HIGHLIGHT_PULSE_CLASS = 'highlight';
    var SIDEBAR_HIGHLIGHT_CLASS = 'flash-highlight';
    var ANIM_OUT_DURATION_MS = 200; // 退场动画总时长（略长于 CSS 180ms，保险）
    var INPUT_ID = 'nl-input'; // 输入框 id（如果前几轮不是这个名字，JS 会自动降级找第一个 input[type=text]/textarea，不崩）

    // =============== 内部状态（闭包私有，不暴露） ===============
    var sessionWelcomeShown = false; // localStorage 不可用时的内存兜底（仅当前标签页）
    var lastShortcutAt = 0; // shortcut 防抖时间戳
    var animating = false; // 防止入场退场动画叠加 + 连续点 X 和 start 造成重复关

    // =============== DOM 引用（缓存一次，懒初始化） ===============
    var $overlay = null;
    var $card = null;
    var $helpBtn = null;
    var $shortcuts = null;
    var $input = null;
    var $resultArea = null;
    var $sidebar = null;
    var $dontShowCheckbox = null;

    function initDomRefs() {
        $overlay = document.getElementById('welcome-overlay');
        $card = $overlay ? $overlay.querySelector('.welcome-card') : null;
        $helpBtn = document.getElementById('help-btn');
        $shortcuts = $overlay ? $overlay.querySelector('.welcome-shortcuts') : null;
        // 输入框：先找 INPUT_ID，找不到就降级找 input[type=text]，再找不到找 textarea（fail-soft）
        $input = document.getElementById(INPUT_ID)
            || document.querySelector('input[type="text"]')
            || document.querySelector('textarea');
        // 结果区：先找 id=result-area，再找 id=route-result
        $resultArea = document.getElementById('result-area') || document.getElementById('route-result');
        // 侧边栏：先找 .poi-sidebar，再找 #poi-sidebar
        $sidebar = document.querySelector('.poi-sidebar') || document.getElementById('poi-sidebar');
        $dontShowCheckbox = document.getElementById('welcome_dont_show');
        // 只要 overlay/helpbtn/shortcuts 三大件在就继续，其他 DOM（input/sidebar/resultArea）找不到没关系，用降级分支
        return !!($overlay && $card && $helpBtn && $shortcuts);
    }

    // =============== localStorage 工具（安全封装，任何抛错自动降级，fail-soft 核心！） ===============
    function safeLsGet(key) {
        try { return window.localStorage.getItem(key); }
        catch (e) { return null; } // 隐私模式/QuotaExceededError 直接当没存
    }
    function safeLsSet(key, value) {
        try { window.localStorage.setItem(key, value); return true; }
        catch (e) { return false; } // 失败就当没写，用内存变量兜底
    }

    // =============== 公开方法：show / close / isOpen ===============
    function show(options) {
        options = options || {};
        var ignoreLs = !!options.ignoreLocalStorage;

        if (!$overlay) return; // DOM 不存在直接静默 fail-soft
        if (animating) return; // 动画中不响应，避免叠图

        // 若卡片已显示：？按钮唤回高亮脉冲（E-07：点了没反应的焦虑 → 给视觉反馈）
        if (isOpen()) {
            $overlay.classList.remove(HIGHLIGHT_PULSE_CLASS);
            // 强制 reflow 重启动画（防止浏览器把两次 class 操作合并）
            void $overlay.offsetWidth;
            $overlay.classList.add(HIGHLIGHT_PULSE_CLASS);
            setTimeout(function () {
                if ($overlay) $overlay.classList.remove(HIGHLIGHT_PULSE_CLASS);
            }, 650); // 动画 600ms + 50ms buffer
            return;
        }

        animating = true;

        // 显示（先移除 hidden 才能播动画）
        $overlay.classList.remove('hidden');
        $overlay.setAttribute('aria-hidden', 'false');

        // 触发入场动画（下一帧再加 .opening，确保 CSS transition 生效，老浏览器不会白屏）
        if (window.requestAnimationFrame) {
            window.requestAnimationFrame(function () {
                if ($overlay) $overlay.classList.add('opening');
            });
        } else {
            // 老浏览器无 rAF，直接加（fail-soft，无动画也能显示）
            setTimeout(function () { if ($overlay) $overlay.classList.add('opening'); }, 16);
        }

        // 动画结束清理（最长 400ms：卡片 280ms + stagger 300ms buffer）
        setTimeout(function () {
            animating = false;
            if ($overlay) $overlay.classList.remove('opening');
        }, 420);

        // 如果不是 ignoreLocalStorage 模式（= 非 ?按钮手动唤回），先标记内存兜底 seen，避免隐私模式闪弹
        if (!ignoreLs) {
            sessionWelcomeShown = true;
        }
    }

    function close(options) {
        options = options || {};
        var markSeen = options.markSeen !== false; // 默认 true：除了调试外都写 seen

        if (!$overlay) return;
        if (animating) return;
        if (!isOpen()) return;

        animating = true;

        // 1. 先写 localStorage（如果需要）
        if (markSeen) {
            safeLsSet(LS_KEY_SEEN, 'true');
            sessionWelcomeShown = true;
            // 如果勾选了"以后不再显示"，再写 forever 标记
            if ($dontShowCheckbox && $dontShowCheckbox.checked) {
                safeLsSet(LS_KEY_FOREVER, 'true');
            }
        }

        // 2. 触发退场动画
        $overlay.classList.add('closing');

        // 3. 动画结束切 .hidden（ANIM_OUT_DURATION_MS 200ms）
        setTimeout(function () {
            animating = false;
            if ($overlay) {
                $overlay.classList.remove('closing');
                $overlay.classList.add('hidden');
                $overlay.setAttribute('aria-hidden', 'true');
            }
        }, ANIM_OUT_DURATION_MS);
    }

    function isOpen() {
        return !!($overlay
            && !$overlay.classList.contains('hidden')
            && !$overlay.classList.contains('closing'));
    }

    // =============== Shortcut-card 数据流分发（3 种 action 走完全不同链路） ===============
    function handleShortcutClick(e) {
        var card = e.target.closest('.shortcut-card');
        if (!card || !($shortcuts && $shortcuts.contains(card))) return;

        // 防抖：DEBOUNCE_MS 1.5s 内只跑第一次（T-017 14.11）
        var now = Date.now();
        if (now - lastShortcutAt < DEBOUNCE_MS) {
            e.preventDefault();
            return;
        }
        lastShortcutAt = now;

        var action = card.getAttribute('data-action');
        var displayText = card.getAttribute('data-display-text') || '';

        // 先填输入框（模拟用户手输，占位 + 方便改 + 多轮上下文继承）
        if ($input && displayText) {
            $input.value = displayText;
        }

        // 分发：所有 action 统一走 Agent（自然语言 query → /api/chat）
        switch (action) {
            case 'path_planning':
            case 'poi_query':
            case 'recommend_poi':
                // 统一复用 handleNlSubmit（走 Agent 循环，含多轮上下文）
                close({ markSeen: true });
                setTimeout(function () {
                    if (typeof window.submitNaturalLanguageQuery === 'function') {
                        window.submitNaturalLanguageQuery(displayText);
                    } else if ($input) {
                        var ev;
                        if (typeof KeyboardEvent === 'function') {
                            ev = new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', which: 13, keyCode: 13, bubbles: true });
                        } else {
                            ev = document.createEvent('Event');
                            ev.initEvent('keydown', true, true);
                            ev.key = 'Enter'; ev.which = 13; ev.keyCode = 13;
                        }
                        $input.dispatchEvent(ev);
                    }
                    if ($resultArea && typeof $resultArea.scrollIntoView === 'function') {
                        try { $resultArea.scrollIntoView({ behavior: 'smooth', block: 'start' }); } catch (e) { $resultArea.scrollIntoView(); }
                    }
                }, ANIM_OUT_DURATION_MS + 20);
                break;

            default:
                close({ markSeen: true });
        }
    }

    // =============== 事件绑定（全部挂在 overlay 级别，防止 DOM 变更后失效） ===============
    function bindEvents() {
        // ① 关闭按钮统一事件委托（X / mask / 开始使用 —— 所有带 data-close-welcome 的）
        $overlay.addEventListener('click', function (e) {
            var closer = e.target.closest('[data-close-welcome="true"]');
            if (closer) {
                e.preventDefault();
                close({ markSeen: true });
            }
        });
        // ①+ 关键！点卡片内部区域必须阻止冒泡到 mask，否则点哪里都关（最常见 bug，Constraint 6）
        // 但 data-close-welcome 元素（X / 开始使用）在卡片内部，必须允许冒泡到 overlay 触发关闭
        $card.addEventListener('click', function (e) {
            if (e.target.closest('[data-close-welcome="true"]')) {
                return; // 关闭按钮不阻止冒泡，让 overlay 的委托监听器处理
            }
            e.stopPropagation();
        });

        // ② 键盘 Esc 关（仅在卡片显示时有效，不影响输入框；T-017 14.13：Esc 不关 input 内容 —— 这里只关卡，不动 input.value，所以天然满足）
        document.addEventListener('keydown', function (e) {
            if (e.key === 'Escape' && isOpen()) {
                close({ markSeen: true });
            }
        });

        // ③ ？帮助按钮唤回（强制 ignoreLocalStorage，不写任何 LS 标记）
        $helpBtn.addEventListener('click', function () {
            show({ ignoreLocalStorage: true });
        });

        // ④ shortcut-card 点击数据流分发（事件委托挂在 .welcome-shortcuts 上，后续加卡片只要加 HTML 不用改 JS）
        $shortcuts.addEventListener('click', handleShortcutClick);
    }

    // =============== 自动弹出判断（DOMContentLoaded 后调用，G-03 老用户不打扰） ===============
    function shouldAutoShow() {
        // 优先级：forever（用户明确不要）→ ls_seen（看过一次）→ session_seen（内存兜底）→ 默认弹
        if (safeLsGet(LS_KEY_FOREVER) === 'true') return false;
        if (safeLsGet(LS_KEY_SEEN) === 'true') return false;
        if (sessionWelcomeShown) return false;
        return true;
    }

    // =============== 初始化入口（fail-soft 第一关：三大件 DOM 找不到就静默 return，不影响原功能） ===============
    function init() {
        if (!initDomRefs()) {
            // DOM 没加（Task 2 没合并 / 或用户没加欢迎卡片 DOM）→ 直接 return，静默降级不报错
            return;
        }
        bindEvents();

        // 按判断结果决定是否自动弹卡
        if (shouldAutoShow()) {
            // 延迟 AUTO_SHOW_DELAY_MS 再弹：避免卡首屏 Leaflet 地图的加载（AUTO_SHOW_DELAY_MS = 150ms）
            setTimeout(function () { show({ ignoreLocalStorage: false }); }, AUTO_SHOW_DELAY_MS);
        }

        // 公开命名空间到 window（供 ?按钮调试 / 测试脚本用 / 后续多轮上下文用）
        window.WelcomeColdStart = {
            show: show,
            close: close,
            isOpen: isOpen,
            shouldAutoShow: shouldAutoShow,
            // 方便测试/调试的工具方法（清 localStorage，测试自动弹卡）
            _debugClearLs: function () {
                try {
                    window.localStorage.removeItem(LS_KEY_SEEN);
                    window.localStorage.removeItem(LS_KEY_FOREVER);
                } catch (e) { /* 忽略 */ }
                sessionWelcomeShown = false;
            }
        };
    }

    // =============== 挂载到 DOMContentLoaded 或立即执行（DOM 已就绪的情况） ===============
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        // DOM 已经解析完了（比如 app.js 被异步 defer/async 加载，或者动态插入）→ 等一帧再 init 稳一点
        if (window.requestAnimationFrame) {
            window.requestAnimationFrame(init);
        } else {
            setTimeout(init, 16);
        }
    }
})();
/* ========================================================================
   珞珈智行 · T-024 快捷按钮权重优先级（前端高亮 + 清除逻辑）
   · Append-only IIFE，不修改任何原有函数
   · 高亮类名：.shortcut-active
   · 清除触发：收到 /api/parse 或 /api/chat 返回 weights != null 且 input_method != shortcut 时
   ======================================================================== */
(function () {
    'use strict';

    var SHORTCUT_ACTIVE_CLASS = 'shortcut-active';
    var SHORTCUT_BTN_SELECTOR = '.shortcut-btn';

    // =============== 公开函数（挂 window，供测试/外部调用） ===============
    function addShortcutHighlight(btn) {
        if (!btn) return;
        // 先清除所有按钮高亮（单选行为）
        clearShortcutHighlight();
        btn.classList.add(SHORTCUT_ACTIVE_CLASS);
        // 兼容原代码同时也加 .active（防止其他逻辑依赖 .active）
        btn.classList.add('active');
    }

    function clearShortcutHighlight() {
        var btns = document.querySelectorAll(SHORTCUT_BTN_SELECTOR);
        btns.forEach(function (b) {
            b.classList.remove(SHORTCUT_ACTIVE_CLASS);
            b.classList.remove('active');
        });
    }

    window.addShortcutHighlight = addShortcutHighlight;
    window.clearShortcutHighlight = clearShortcutHighlight;

    // =============== 事件增强：点击快捷按钮即高亮（捕获阶段绑定，append-only 不影响原监听） ===============
    document.addEventListener('click', function (e) {
        var btn = e.target.closest(SHORTCUT_BTN_SELECTOR);
        if (btn) {
            addShortcutHighlight(btn);
        }
    }, true);

    // =============== Fetch 猴子补丁：拦截响应后判断是否清除高亮 ===============
    var _origFetch = window.fetch;
    if (typeof _origFetch === 'function') {
        window.fetch = function (url, options) {
            var promise = _origFetch.apply(this, arguments);
            // 只对本域 API 感兴趣
            var urlStr = String(url);
            var isParseApi = urlStr.indexOf('/api/parse') !== -1;
            var isChatApi = urlStr.indexOf('/api/chat') !== -1;
            if (!isParseApi && !isChatApi) {
                return promise;
            }
            // 克隆响应体，确保原逻辑也能拿到完整数据
            return promise.then(function (response) {
                var cloned = response.clone();
                cloned.json().then(function (payload) {
                    var data = payload && (payload.data || payload);
                    if (!data) return;
                    var weights = data.weights;
                    var inputMethod = data.input_method;
                    // 核心判断：weights != null 且 input_method !== shortcut → 清除高亮
                    // 含义：NL 解析出了显式偏好（LLM 解析权重），快捷按钮预设不再是当前偏好来源
                    if (weights !== null && weights !== undefined && inputMethod !== 'shortcut') {
                        clearShortcutHighlight();
                    }
                    // input_method=shortcut 时保留高亮（说明当前就是快捷按钮生效）
                }).catch(function () {
                    // JSON 解析失败静默忽略，不影响原逻辑
                });
                return response;
            });
        };
    }
})();
/* ========================================================================
   珞珈智行 · T-022 场景 3 候选 POI 交互卡片（候选点选择闭环）
   · Append-only IIFE，命名空间：window.showCandidateCards
   · 不修改任何原有函数、不覆盖原有全局变量
   · 卡片点击 → 自动触发路线规划（复用现有提交流程）
   · Fail-soft：任何错误不影响原 app.js 核心功能
   ======================================================================== */
(function () {
    'use strict';

    var CONTAINER_ID = 'candidates-panel';

    // =============== 内部状态 ===============
    var currentStartName = '';
    var $container = null;

    // =============== 创建容器 DOM ===============
    function ensureContainer() {
        var el = document.getElementById(CONTAINER_ID);
        if (el) {
            el.innerHTML = '';
            return el;
        }
        el = document.createElement('div');
        el.id = CONTAINER_ID;
        el.className = 'legacy-candidate-panel';

        var resultsSec = document.getElementById('results-section');
        if (resultsSec && resultsSec.parentNode) {
            resultsSec.parentNode.insertBefore(el, resultsSec);
        } else {
            var inputSec = document.querySelector('.input-section');
            if (inputSec && inputSec.parentNode) {
                inputSec.parentNode.insertBefore(el, inputSec.nextSibling);
            } else {
                var mainEl = document.querySelector('.app-main') || document.querySelector('main');
                if (mainEl) {
                    mainEl.appendChild(el);
                } else {
                    document.body.appendChild(el);
                }
            }
        }
        return el;
    }

    // =============== 候选 POI 点击处理 ===============
    function onCandidateClick(candidateName) {
        var query = '从' + currentStartName + '到' + candidateName;
        var input = document.getElementById('nl-input')
            || document.querySelector('input[type="text"]')
            || document.querySelector('textarea');

        if (input) {
            input.value = query;
        }

        var submitBtn = document.getElementById('submit-btn');
        if (submitBtn) {
            setTimeout(function () {
                submitBtn.click();
            }, 80);
        } else {
            if (input) {
                var ev;
                if (typeof KeyboardEvent === 'function') {
                    ev = new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', which: 13, keyCode: 13, bubbles: true });
                } else {
                    ev = document.createEvent('Event');
                    ev.initEvent('keydown', true, true);
                    ev.key = 'Enter'; ev.which = 13; ev.keyCode = 13;
                }
                input.dispatchEvent(ev);
            }
        }

        if ($container) $container.classList.add('is-routing');
    }

    // =============== 渲染候选卡片 ===============
    function renderCards(candidates, startName) {
        $container = ensureContainer();
        currentStartName = startName || '';

        $container.classList.remove('is-routing');
        if (!candidates || candidates.length === 0) {
            var empty = document.createElement('p');
            empty.className = 'legacy-candidate-empty';
            empty.textContent = '暂时没有可展示的地点，请调整关键词或范围后重试。';
            $container.appendChild(empty);
            return;
        }
        var heading = document.createElement('div');
        heading.className = 'legacy-candidate-heading';
        heading.textContent = '候选地点 · 点击后规划路线 · 搜索中心 ' + (currentStartName || '未说明');
        $container.appendChild(heading);
        var list = document.createElement('div');
        list.className = 'legacy-candidate-list';
        candidates.slice(0, 4).forEach(function (candidate) {
            var card = document.createElement('button');
            card.type = 'button';
            card.className = 'candidate-card legacy-candidate-card';
            card.setAttribute('data-candidate-name', String(candidate.name || ''));
            var name = document.createElement('span');
            name.className = 'candidate-name';
            name.textContent = candidate.name || '未命名地点';
            var meta = document.createElement('span');
            meta.className = 'candidate-meta';
            var category = document.createElement('span');
            category.className = 'candidate-cat';
            category.textContent = candidate.subcategory_label || candidate.category_label || candidate.type || '地点';
            meta.appendChild(category);
            var distance = document.createElement('span');
            distance.className = 'candidate-dist';
            distance.textContent = candidate.distance_m == null ? '距离暂无'
                : '约 ' + (candidate.distance_m >= 1000
                    ? (candidate.distance_m / 1000).toFixed(1) + ' km'
                    : Math.round(candidate.distance_m) + ' m');
            meta.appendChild(distance);
            card.append(name, meta);
            list.appendChild(card);
        });
        $container.appendChild(list);
        $container.onclick = function (e) {
            var card = e.target.closest('.candidate-card');
            if (!card) return;
            var name = card.getAttribute('data-candidate-name');
            if (name) {
                onCandidateClick(name);
            }
        };
    }

    // =============== 公开命名空间 ===============
    window.showCandidateCards = function (candidates, startName) {
        try {
            renderCards(candidates, startName);
        } catch (e) {
            console.warn('showCandidateCards 渲染失败:', e);
        }
    };

    window.hideCandidateCards = function () {
        try {
            var el = document.getElementById(CONTAINER_ID);
            if (el) {
                el.innerHTML = '';
            }
        } catch (e) { /* 静默忽略 */ }
    };
})();
/* =============== PWA 安装引导（独立模块） =============== */
(function () {
    // v2：横幅改版（APK 直下载）后重置历史"已关闭"记录，让被旧版关掉的用户重新看到
    var LS_DISMISS = 'whu_walker:install_dismissed_at_v2';
    var deferredPrompt = null;
    var banner = null, btn = null, sub = null;

    // 已在安卓壳应用（WebView UA 带 WHUWalkerApp）内：无需引导安装，整个模块关闭
    if (/WHUWalkerApp\//.test(navigator.userAgent)) return;

    function isStandalone() {
        return (window.matchMedia && window.matchMedia('(display-mode: standalone)').matches)
            || window.navigator.standalone === true;
    }
    function isIos() {
        return /iphone|ipad|ipod/i.test(navigator.userAgent)
            || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
    }
    function isWeChat() {
        return /MicroMessenger/i.test(navigator.userAgent);
    }
    function recentlyDismissed() {
        try {
            var t = parseInt(localStorage.getItem(LS_DISMISS) || '0', 10);
            return t && (Date.now() - t < 30 * 24 * 3600 * 1000); // 30 天内不再打扰
        } catch (e) { return false; }
    }
    function showBanner(text) {
        if (isStandalone() || recentlyDismissed() || !banner) return;
        if (text && sub) sub.textContent = text;
        banner.hidden = false;
    }
    function hideBanner(persist) {
        if (banner) banner.hidden = true;
        if (persist) {
            try { localStorage.setItem(LS_DISMISS, String(Date.now())); } catch (e) {}
        }
    }

    document.addEventListener('DOMContentLoaded', function () {
        banner = document.getElementById('install-banner');
        btn = document.getElementById('install-btn');
        sub = document.getElementById('install-banner-sub');
        if (!banner) return;

        document.getElementById('install-dismiss').addEventListener('click', function () {
            hideBanner(true);
        });
        btn.addEventListener('click', function () {
            if (deferredPrompt) {
                // Chrome / Edge / Android 浏览器：原生安装弹窗
                deferredPrompt.prompt();
                deferredPrompt.userChoice.then(function () {
                    deferredPrompt = null;
                    hideBanner(true);
                });
            } else if (isWeChat()) {
                // 微信内：引导跳转系统浏览器
                if (sub) sub.textContent = '点右上角「⋯」→「在浏览器打开」→ 再添加到桌面';
                btn.textContent = '知道了';
                btn.addEventListener('click', function () { hideBanner(true); }, { once: true });
            } else if (isIos()) {
                // iOS Safari 无原生弹窗：展开文字步骤
                if (sub) sub.textContent = '点底部分享图标「□↑」→ 选「添加到主屏幕」';
                btn.textContent = '知道了';
                btn.addEventListener('click', function () { hideBanner(true); }, { once: true });
            } else {
                // QQ/夸克/UC 等：无安装事件 → 按钮直接下载 APK 安装包
                window.location.href = '/app/whu-walker.apk';
                if (sub) sub.textContent = '已开始下载，完成后在通知栏点开即可安装';
                btn.textContent = '知道了';
                btn.addEventListener('click', function () { hideBanner(false); }, { once: true });
            }
        });

        // Android / Chrome / Edge：捕获系统安装事件
        window.addEventListener('beforeinstallprompt', function (e) {
            e.preventDefault();
            deferredPrompt = e;
            // 延迟一会儿，避免首屏就弹
            setTimeout(function () { showBanner(); }, 2500);
        });
        window.addEventListener('appinstalled', function () { hideBanner(true); });

        // 微信内：beforeinstallprompt 不触发，主动展示引导横幅
        if (isWeChat() && !isStandalone()) {
            setTimeout(function () {
                showBanner('微信不支持直接安装，点右上角「⋯」→ 在浏览器打开');
                if (btn) btn.textContent = '知道了';
            }, 3000);
        }

        // iOS Safari：手动引导（仅非 standalone 且首次）
        if (isIos() && !isStandalone() && !isWeChat()) {
            setTimeout(function () {
                showBanner('点底部分享图标「□↑」→「添加到主屏幕」');
            }, 3000);
        }

        // 安卓非 Chromium 浏览器（QQ/夸克/UC/华为/小米等）：无 PWA 安装能力，
        // 横幅直接提供 APK 下载入口（任何浏览器都能下载安装）
        if (!isIos() && !isWeChat() && !isStandalone()) {
            setTimeout(function () {
                if (deferredPrompt || isStandalone()) return;  // Chromium 内核已捕获安装事件
                var ua = navigator.userAgent;
                var isChromium = /Chrome\/|Edg\//.test(ua)
                    && !/QQBrowser|Quark|UCBrowser|HuaweiBrowser|HeyTapBrowser|VivoBrowser|MiuiBrowser|XiaoMi|OppoBrowser|baiduboxapp|BIDUBrowser/i.test(ua);
                if (!isChromium) {
                    var t = document.querySelector('.install-banner__title');
                    if (t) t.textContent = '下载珞珈智行 APP';
                    showBanner('安卓安装包仅 49KB · 下载后点开安装，无需应用商店');
                    if (btn) btn.textContent = '下载 APP';
                }
            }, 3500);
        }
    });
})();
