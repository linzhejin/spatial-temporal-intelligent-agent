const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const routeState = require('../../static/js/route-state.js');

// Run the real app control flow. Only DOM/map/network boundaries are replaced;
// exposing lexical functions here avoids shipping test hooks in the application.
function harness(storage = new Map(), nativeSession = null) {
    const bubbles = [], rendered = [], candidateRenders = [], clarifyRenders = [], comparisonRenders = [], requests = [], userBubbles = [];
    const documentListeners = new Map(), windowListeners = new Map();
    let clears = 0, stopped = 0, locationCalls = 0, reloads = 0;
    const localStorage = {
        getItem: k => storage.get(k) ?? null,
        setItem: (k,v) => storage.set(k,v),
        removeItem: k => storage.delete(k),
    };
    // Convert the older fixture shorthand into a current tab session. This is
    // test setup, not an application migration from old shared storage.
    const tabKey = 'test-tab:whu_walker:active_session';
    if (!nativeSession && !storage.has(tabKey) && storage.has('whu_walker:active_session')) {
        storage.set(tabKey, storage.get('whu_walker:active_session'));
    }
    if (!nativeSession && storage.has('whu_walker:server_conversation')) {
        const active = storage.get(tabKey) || 'sess_fixture';
        storage.set(tabKey, active);
        storage.set('whu_walker:server_conversation:' + active, storage.get('whu_walker:server_conversation'));
    }
    const sessionStorage = {
        getItem: k => storage.get('test-tab:' + k) ?? null,
        setItem: (k,v) => storage.set('test-tab:' + k,v),
        removeItem: k => storage.delete('test-tab:' + k),
    };
    const noop = () => {};
    const element = () => ({ parentNode: null, hidden: false, style: {}, children: [], innerHTML: '', scrollTop: 0, clientHeight: 100, scrollHeight: 100,
        scrollTo: noop, classList: { add: noop, remove: noop, toggle: noop },
        setAttribute: noop,
        querySelectorAll: () => [],
        querySelector(selector) { return this.children.find(child => selector.includes(child.dataset && child.dataset.action)) || null; },
        appendChild(child) { child.parentNode = this; this.children.push(child); return child; },
        removeChild(child) { const index = this.children.indexOf(child); if (index >= 0) this.children.splice(index, 1); child.parentNode = null; return child; } });
    const elements = new Map();
    const context = vm.createContext({
        console, AbortController, setTimeout, clearTimeout, setInterval, clearInterval,
        localStorage, navigator: { userAgent: 'desktop', platform: 'Win32' },
        window: { localStorage, sessionStorage, WHURouteState: routeState, location: { reload: () => { reloads++; } },
            addEventListener(name, fn) { const list = windowListeners.get(name) || []; list.push(fn); windowListeners.set(name, list); },
            removeEventListener(name, fn) { windowListeners.set(name, (windowListeners.get(name) || []).filter(item => item !== fn)); },
            WhuWalkerSession: nativeSession ? { getId: () => nativeSession } : undefined },
        document: { readyState: 'loading', visibilityState: 'visible', body: { classList: { add: noop, remove: noop, toggle: noop } },
            addEventListener(name, fn) { const list = documentListeners.get(name) || []; list.push(fn); documentListeners.set(name, list); },
            removeEventListener(name, fn) { documentListeners.set(name, (documentListeners.get(name) || []).filter(item => item !== fn)); },
            querySelectorAll: () => [],
            createElement: tag => ({ tagName: tag.toUpperCase(), parentNode: null, dataset: {}, children: [], textContent: '', disabled: false,
                setAttribute: noop,
                addEventListener(name, fn) { this['on' + name] = fn; },
                appendChild(child) { child.parentNode = this; this.children.push(child); return child; },
            querySelectorAll: () => [] }), getElementById: id => {
            if (id === 'nav-road-condition-update-notice' && !elements.has(id)) return null;
            if (!elements.has(id)) elements.set(id, element()); return elements.get(id);
        } },
        boundaries: {
            noop, showUserBubble: q => userBubbles.push(q),
            showChatBubble: (q,text,options) => { const b = { text, isStatus: !!(options && options.status),
                isPending: !!(options && options.pending), visible: !(options && options.pending) }; bubbles.push(b); return b; },
            updateChatBubble: (b,text) => { b.text = text; b.visible = true; b.isPending = false; },
            clearRouteResult: () => { clears++; stopped++; }, clearMap: () => { clears++; },
            stopNavigation: () => { stopped++; },
            renderRoute: r => { rendered.push(r); context.app.state.routeStore.replace(r.route_state || null); },
            renderCandidateCards: (candidates, taskId, revision) => candidateRenders.push({ candidates, taskId, revision }),
            renderClarifyOptions: (options, taskId, revision) => clarifyRenders.push({ options, taskId, revision }),
            renderRouteComparison: comparison => comparisonRenders.push(comparison),
            ensureUserLocation: async () => {
                locationCalls++;
                const fix = { lng: 114.3, lat: 30.5, accuracy: 35 };
                context.app.state.userLocation = fix;
                context.app.state._dispFix = {
                    lng: fix.lng, lat: fix.lat, acc: fix.accuracy, ts: Date.now(), provisional: false,
                };
                return fix;
            },
            apiRequest: async (url, body) => { requests.push({ url, body }); return context.reply; },
            logRequest: (url, body) => requests.push({ url, body }),
        },
        fetch: async () => ({ ok: true, json: async () => ({ data: {} }) }),
    });
    const source = fs.readFileSync(require.resolve('../../static/js/app.js'), 'utf8');
    const voiceHoldSource = fs.readFileSync(require.resolve('../../static/js/voice-hold.js'), 'utf8');
    const roadConditionSource = fs.readFileSync(require.resolve('../../static/js/road-condition-flow.js'), 'utf8');
    const candidateCardsSource = fs.readFileSync(require.resolve('../../static/js/candidate-cards.js'), 'utf8');
    const marker = "    if (document.readyState === 'loading') {";
    const end = source.indexOf(marker);
    assert.ok(end > 0);
    vm.runInContext(voiceHoldSource, context);
    vm.runInContext(roadConditionSource, context);
    vm.runInContext(candidateCardsSource, context);
    vm.runInContext(source.slice(0,end) + `
        var realApiRequest = apiRequest;
        var realRenderRoute = renderRoute;
        var realRenderClarifyOptions = renderClarifyOptions;
        var realShowSuggestions = showSuggestions;
        var realClearMap = clearMap;
        [${['hideError','hideWelcomeElements','hideLoading',
            'renderClarifyOptions','renderCandidateCards','renderRouteComparison','renderRouteComparisonCard','syncModeFromServer','showResults','trackRouteShown','showTopBanner',
            'applyProductMode','loadTravelMode','bindEvents','syncTravelModeUI','syncRouteStrategyUI',
            'startRoadConditionVersionMonitor',
            'showWelcomeHint','initMap','consumeMobileHandoff'].map(n => JSON.stringify(n)).join(',')}]
            .forEach(function (name) { eval(name + ' = boundaries.noop'); });
        showUserBubble = boundaries.showUserBubble;
        showChatBubble = boundaries.showChatBubble;
        updateChatBubble = boundaries.updateChatBubble;
        clearRouteResult = boundaries.clearRouteResult;
        clearMap = boundaries.clearMap;
        stopNavigation = boundaries.stopNavigation;
        renderRoute = boundaries.renderRoute;
        renderCandidateCards = boundaries.renderCandidateCards;
        renderClarifyOptions = boundaries.renderClarifyOptions;
        renderRouteComparisonCard = boundaries.renderRouteComparison;
        apiRequest = boundaries.apiRequest;
        var realSubmitQueuedMessage = submitQueuedMessage;
        globalThis.app = { state: state, init: init, submit: handleNlSubmit, reset: handleReset,
            candidateRouteQuery: candidateRouteQuery,
            repeatDiningSearchKey: repeatDiningSearchKey,
            buildRouteSummary: buildRouteSummary,
            routeEventsSummary: routeEventsSummary,
            routePanelSummary: routePanelSummary,
            updateConditionalRouteControls: updateConditionalRouteControls,
            conditionalRouteClick: handleConditionalRouteClick,
            restoreCompletedRouteFromRun: restoreCompletedRouteFromRun,
            renderRouteDirect: realRenderRoute,
            renderClarifyOptions: realRenderClarifyOptions,
            showSuggestions: realShowSuggestions,
            globalKeydown: handleGlobalKeydown,
            load: loadContext, save: saveContext, request: realApiRequest, queued: submitQueuedMessage,
            removeMapPoint: removeMapPoint,
            bindMapPointRemoval: bindMapPointRemoval,
            setMapPoint: setMapPoint,
            refreshPage: refreshPage,
            startRoadConditionVersionMonitor: roadConditionFlow.startRoadConditionVersionMonitor,
            stopRoadConditionVersionMonitor: roadConditionFlow.stopRoadConditionVersionMonitor,
            setTravelMode: setTravelMode,
            checkRoadConditionVersion: roadConditionFlow.checkRouteConditionVersion,
            loadRoadConditions: loadAndRenderRoadConditions,
            submitRoadReport: handleRoadReportSubmit,
            roadConditionEffect: getRoadConditionModeEffect,
            roadConditionEffectLabel: describeRoadConditionModeEffect,
            roadConditionDisplayStyle: getRoadConditionDisplayStyle,
            setApi: function (fn) {
                submitQueuedMessage = function (query, body, bubble, epoch) {
                    var payload = Object.assign({ query: query }, body || {});
                    boundaries.logRequest('/api/chat', payload);
                    return fn('/api/chat', payload, bubble, epoch);
                };
            },
            setQueuedApi: function (fn) { apiRequest = fn; submitQueuedMessage = realSubmitQueuedMessage; },
            setRawApi: function (fn) { apiRequest = fn; },
            setFocus: function (fn) { focusPoiOnMap = fn; },
            renderFailureActions: renderFailureActions,
            clearMap: realClearMap,
            focus: focusPoiOnMap };
    })();`, context);
    context.app.state.productMode = 'planning';
    return { ...context.app, context, bubbles, rendered, candidateRenders, clarifyRenders, comparisonRenders, requests, userBubbles, storage, elements,
        dispatchDocument: name => (documentListeners.get(name) || []).slice().forEach(fn => fn()),
        dispatchWindow: name => (windowListeners.get(name) || []).slice().forEach(fn => fn()),
        clearCount: () => clears, stopCount: () => stopped, locationCount: () => locationCalls,
        reloadCount: () => reloads };
}
const existingRoute = () => ({ route_id: 'existing', start: { name: '星湖园' }, end: { name: '科技门' }, travel_mode: 'walk' });
const routeResult = id => ({ task_type: 'path_planning', response_kind: 'route', recommended: [[1,2],[2,3]], route_state: { ...existingRoute(), route_id: id }, explanation: id });

test('model delivery text is displayed and saved without a client-side rewrite', async () => {
    const h = harness();
    const text = '路线已规划。提示：未实地确认道路当前可通行。';
    h.setApi(async () => ({...routeResult('server route'), assistant_text: text}));
    await h.submit('从这里去图书馆');
    assert.equal(h.bubbles[0].text, text);
    assert.equal(h.state.conversationHistory.at(-1).content, text);
});

test('native launch identity restores only the current app launch across page reload', async () => {
    const storage = new Map([['whu_walker:active_session', 'sess_old']]);
    const first = harness(storage, 'launch-A');
    await first.init();
    assert.notEqual(first.state.sessionId, 'sess_old');
    first.state.conversationHistory = [{role: 'user', content: '当前会话'}];
    first.save();
    const reload = harness(storage, 'launch-A');
    await reload.init();
    assert.equal(reload.state.sessionId, first.state.sessionId);
    assert.equal(reload.state.conversationHistory[0].content, '当前会话');
    const reopened = harness(storage, 'launch-B');
    await reopened.init();
    assert.notEqual(reopened.state.sessionId, first.state.sessionId);
    assert.equal(reopened.state.conversationHistory.length, 0);
});

test('page reload restores the current completed candidate selection', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            messages: [{seq: 1, role: 'user', task_id: 'task-1', content: '找吃饭地点'},
                {seq: 2, role: 'assistant', task_id: 'task-1', content: '请选择', metadata: {response_kind: 'candidates'}}],
            tasks: [{task_id: 'task-1', revision: 2, status: 'needs_input', state: {
                place_request: {candidate_places: [{poi_id: 'poi_001', name: '候选地点'}]}, pending_questions: ['请选择']}}],
            active_runs: [],
        };
        return {};
    });
    await h.init();
    assert.equal(h.candidateRenders.length, 1);
    assert.equal(h.candidateRenders[0].taskId, 'task-1');
    assert.equal(h.candidateRenders[0].revision, 2);
    assert.equal(h.candidateRenders[0].candidates[0].poi_id, 'poi_001');
});

test('page reload does not reactivate a candidate card superseded by a newer user message', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async url => url === '/api/conversations/server-c1' ? {
        messages: [{seq: 1, role: 'user', task_id: 'task-1', content: '找吃饭地点'},
            {seq: 2, role: 'assistant', task_id: 'task-1', content: '请选择', metadata: {response_kind: 'candidates'}},
            {seq: 3, role: 'user', task_id: null, content: '先查天气'}],
        tasks: [{task_id: 'task-1', revision: 2, status: 'needs_input', state: {
            place_request: {candidate_places: [{poi_id: 'poi_001', name: '候选地点'}]}}}], active_runs: [],
    } : {});
    await h.init();
    assert.equal(h.candidateRenders.length, 0);
});
function deferred() { let resolve, reject; const promise = new Promise((a,b) => { resolve=a; reject=b; }); return { promise, resolve, reject }; }

test('an over-time shortest reference is not drawn as a selectable comparison', () => {
    const h = harness();
    const lines = [];
    h.context.L = { polyline: (coords, style) => {
        const line = { coords, style, addTo: () => line,
            getBounds: () => ({ extend() {} }) };
        lines.push(line);
        return line;
    } };
    h.state.map = { fitBounds() {} };
    h.state.poiMarkers = [];
    h.renderRouteDirect({
        recommended: [{ lng: 114.3, lat: 30.5 }, { lng: 114.31, lat: 30.51 }],
        shortest: [{ lng: 114.3, lat: 30.5 }, { lng: 114.32, lat: 30.52 }],
        shortest_baseline_feasible: false, mode: 'walk', pois: [],
    });
    assert.equal(lines.length, 1);
    assert.equal(h.state.shortestLine, null);
});

test('R starts a clean conversation without reloading the page', () => {
    const h = harness();
    h.state.conversationHistory = [{ role: 'user', content: '去东湖' }];
    h.state.serverConversationId = 'server-c1';
    const removed = [];
    const startMarker = { id: 'start' }, viaMarker = { id: 'via' }, endMarker = { id: 'end' };
    h.state.map = { removeLayer: marker => removed.push(marker), getContainer: () => ({ style: {} }), setView() {} };
    h.state.mapPoints = { start: { lng: 114.3, lat: 30.5 }, via: [{ lng: 114.31, lat: 30.51 }], end: { lng: 114.32, lat: 30.52 } };
    h.state.pointMarkers = { start: startMarker, via: [viaMarker], end: endMarker };
    let prevented = false;

    h.globalKeydown({ key: 'r', target: { tagName: 'BODY' }, preventDefault() { prevented = true; } });

    assert.equal(h.reloadCount(), 0);
    assert.equal(h.clearCount(), 1);
    assert.equal(h.state.serverConversationId, null);
    assert.equal(h.state.conversationHistory.length, 0);
    assert.equal(h.storage.has('whu_walker:server_conversation'), false);
    assert.equal(h.storage.has('whu_walker:explicit_reset_session'), false);
    const activeSessionId = h.storage.get('test-tab:whu_walker:active_session');
    assert.ok(activeSessionId);
    const savedContext = JSON.parse(h.storage.get('whu_walker:context:' + activeSessionId));
    assert.deepEqual(savedContext.history, []);
    assert.equal(prevented, true);
    assert.equal(h.state.mapPoints.start, null);
    assert.equal(h.state.mapPoints.via.length, 0);
    assert.equal(h.state.mapPoints.end, null);
    assert.equal(h.state.pointMarkers.start, null);
    assert.equal(h.state.pointMarkers.via.length, 0);
    assert.equal(h.state.pointMarkers.end, null);
    assert.deepEqual(removed, [startMarker, viaMarker, endMarker]);
});

test('explicit refresh clears old history but later browser reload restores only the new conversation', async () => {
    const storage = new Map([
        ['whu_walker:active_session', 'sess_previous'],
        ['whu_walker:context:sess_previous', JSON.stringify({
            history: [{ role: 'user', content: '旧聊天' }], routeState: existingRoute(),
        })],
        ['whu_walker:server_conversation', 'server-previous'],
    ]);
    const first = harness(storage);
    first.setQueuedApi(async url => {
        if (url === '/api/conversations/server-previous') return {
            conversation_id: 'server-previous',
            messages: [{ task_id: 'old-task', role: 'user', content: '旧聊天', seq: 1 }],
            tasks: [], active_runs: [],
        };
        throw new Error('unexpected request ' + url);
    });
    await first.init();
    assert.equal(first.state.conversationHistory[0].content, '旧聊天');

    first.refreshPage();
    const freshSessionId = storage.get('test-tab:whu_walker:active_session');
    assert.ok(freshSessionId && freshSessionId !== 'sess_previous');
    assert.equal(storage.has('whu_walker:explicit_reset_session'), false);
    assert.equal(first.state.conversationHistory.length, 0);
    assert.equal(storage.has('whu_walker:server_conversation'), false);

    first.state.serverConversationId = 'server-new';
    storage.set('whu_walker:server_conversation:' + freshSessionId, 'server-new');
    first.state.conversationHistory = [
        { role: 'user', content: '新聊天' },
        { role: 'assistant', content: '新回复' },
    ];
    first.save();

    const afterReload = harness(storage);
    const restoreCalls = [];
    afterReload.setQueuedApi(async url => {
        restoreCalls.push(url);
        if (url === '/api/conversations/server-new') return {
            conversation_id: 'server-new',
            messages: [
                { task_id: 'new-task', role: 'user', content: '新聊天', seq: 1 },
                { task_id: 'new-task', role: 'assistant', content: '新回复', seq: 2 },
            ],
            tasks: [], active_runs: [],
        };
        throw new Error('unexpected request ' + url);
    });
    await afterReload.init();

    assert.deepEqual(Array.from(afterReload.state.conversationHistory, message => message.content), ['新聊天', '新回复']);
    assert.equal(afterReload.state.serverConversationId, 'server-new');
    assert.deepEqual(restoreCalls, ['/api/conversations/server-new']);
    assert.equal(storage.has('whu_walker:explicit_reset_session'), false);
});

test('explicit refresh removes the already-rendered chat bubbles from the current page', () => {
    const h = harness();
    const removed = [];
    const chatContent = h.context.document.getElementById('chat-content');
    chatContent.querySelectorAll = selector => {
        assert.equal(selector, '.chat-bubble-row');
        return [
            { remove() { removed.push('user'); } },
            { remove() { removed.push('assistant'); } },
        ];
    };

    h.refreshPage();

    assert.deepEqual(removed, ['user', 'assistant']);
    assert.equal(h.state.conversationHistory.length, 0);
    assert.equal(h.state.serverConversationId, null);
});

test('each selected map point can be removed independently, including a via point', () => {
    const h = harness();
    const removed = [];
    const markers = [{ id: 'via-1' }, { id: 'via-2' }, { id: 'via-3' }];
    const startMarker = { id: 'start' }, endMarker = { id: 'end' };
    h.state.map = { removeLayer: marker => removed.push(marker), closePopup() {} };
    h.state.mapPoints = {
        start: { lng: 114.3, lat: 30.5 },
        via: [{ lng: 1, lat: 1 }, { lng: 2, lat: 2 }, { lng: 3, lat: 3 }],
        end: { lng: 114.4, lat: 30.6 },
    };
    h.state.pointMarkers = { start: startMarker, via: markers.slice(), end: endMarker };

    assert.equal(h.removeMapPoint('via', 1), true);
    assert.deepEqual(Array.from(h.state.mapPoints.via, point => point.lng), [1, 3]);
    assert.deepEqual(Array.from(h.state.pointMarkers.via, marker => marker.id), ['via-1', 'via-3']);
    assert.deepEqual(removed, [markers[1]]);
    assert.equal(h.removeMapPoint('start'), true);
    assert.equal(h.removeMapPoint('end'), true);
    assert.equal(h.state.mapPoints.start, null);
    assert.equal(h.state.mapPoints.end, null);
    assert.deepEqual(removed, [markers[1], startMarker, endMarker]);
});

test('map marker popup wires its delete button to that exact selected point', () => {
    const h = harness();
    const removed = [];
    const marker = {
        bindPopup(html) { this.popupHtml = html; },
        on(eventName, handler) { this.popupOpen = handler; },
    };
    h.state.map = { removeLayer: item => removed.push(item), closePopup() {} };
    h.state.mapPoints.start = { lng: 114.3, lat: 30.5 };
    h.state.pointMarkers.start = marker;
    h.bindMapPointRemoval(marker, 'start', '起点');
    let onDelete;
    const button = { addEventListener: (_name, handler) => { onDelete = handler; } };

    assert.match(marker.popupHtml, /删除此起点/);
    marker.popupOpen({ popup: { getElement: () => ({ querySelector: () => button }) } });
    onDelete({ preventDefault() {}, stopPropagation() {} });

    assert.equal(h.state.mapPoints.start, null);
    assert.deepEqual(removed, [marker]);
});

test('manual map markers do not render tooltip label boxes', () => {
    const h = harness();
    const markers = [];
    h.state.map = { removeLayer() {}, closePopup() {} };
    h.context.L = {
        divIcon: options => options,
        marker: (position, options) => {
            const marker = {
                position,
                options,
                tooltipCalls: [],
                addTo() { return this; },
                bindTooltip(...args) { this.tooltipCalls.push(args); return this; },
                bindPopup(content) { this.popupContent = content; return this; },
                on() { return this; },
            };
            markers.push(marker);
            return marker;
        },
    };

    h.setMapPoint('start', 114.3, 30.5, 114.3, 30.5);
    h.setMapPoint('via', 114.31, 30.51, 114.31, 30.51);
    h.setMapPoint('end', 114.32, 30.52, 114.32, 30.52);

    assert.equal(markers.length, 3);
    assert.deepEqual(markers.map(marker => marker.tooltipCalls.length), [0, 0, 0]);
    assert.deepEqual(markers.map(marker => marker.options.icon.className), ['whu-div-icon', 'whu-div-icon', 'whu-div-icon']);
    assert.ok(markers.every(marker => /删除此/.test(marker.popupContent)));
    const css = fs.readFileSync(require.resolve('../../static/css/style.css'), 'utf8');
    assert.match(css, /\.leaflet-marker-icon\.whu-div-icon\s*\{[^}]*background:\s*transparent\s*!important;[^}]*border:\s*0\s*!important;/s);
});

test('deleting a via point replans with the remaining selected points', async () => {
    const h = harness();
    h.state.map = { removeLayer() {}, closePopup() {} };
    h.state.mapPoints = {
        start: { lng: 114.3, lat: 30.5 },
        via: [{ lng: 114.31, lat: 30.51 }, { lng: 114.32, lat: 30.52 }],
        end: { lng: 114.33, lat: 30.53 },
    };
    h.state.pointMarkers = { start: {}, via: [{}, {}], end: {} };
    h.state.mapPointRouteActive = true;
    let sent;
    h.setApi(async (_url, body) => { sent = body; return { task_type: 'chat', reply: '收到' }; });

    h.removeMapPoint('via', 0);
    await new Promise(resolve => setTimeout(resolve, 0));

    assert.deepEqual(Array.from(sent.coord_waypoints, point => [point.lng, point.lat]), [[114.32, 30.52]]);
});

test('removing a point while its route request is pending prevents the stale route from rendering', async () => {
    const h = harness();
    const pending = deferred();
    h.state.mapPoints.start = { lng: 114.31, lat: 30.51 };
    h.state.pointMarkers.start = {};
    h.state.map = { removeLayer() {}, closePopup() {} };
    h.setApi(() => pending.promise);

    const request = h.submit('去最近的食堂');
    await new Promise(resolve => setTimeout(resolve, 0));
    h.removeMapPoint('start');
    pending.resolve(routeResult('stale-manual-start'));
    await request;

    assert.equal(h.rendered.length, 0);
    assert.match(h.bubbles[0].text, /地图选点已更新/);
});

test('a natural-language route request receives manually selected start and via coordinates', async () => {
    const h = harness();
    h.state.userLocation = { lng: 114.39, lat: 30.59 };
    h.state.mapPoints.start = { lng: 114.31, lat: 30.51 };
    h.state.mapPoints.via = [{ lng: 114.32, lat: 30.52 }];
    let sent;
    h.setApi(async (_url, body) => { sent = body; return { task_type: 'chat', reply: '好的' }; });

    await h.submit('去最近的食堂');

    assert.deepEqual({ lng: sent.coord_start.lng, lat: sent.coord_start.lat, name: sent.coord_start.name },
        { lng: 114.31, lat: 30.51, name: '地图起点' });
    assert.deepEqual(Array.from(sent.coord_waypoints, point => [point.lng, point.lat]), [[114.32, 30.52]]);
});

test('nearby recommendation does not reuse stale, coarse, or provisional GPS as its origin', async () => {
    for (const fix of [
        { ts: Date.now() - 121000, acc: 20, provisional: false },
        { ts: Date.now(), acc: 101, provisional: false },
        { ts: Date.now(), acc: 20, provisional: true },
    ]) {
        const h = harness();
        h.state.userLocation = { lng: 114.3, lat: 30.5, accuracy: fix.acc };
        h.state._dispFix = { lat: 30.5, lng: 114.3, ...fix };
        let sent;
        h.setApi(async (_url, body) => {
            sent = body;
            return { task_type: 'chat', reply: '请先告诉我从哪里出发。' };
        });

        await h.submit('我想吃美食');

        assert.equal(sent.coord_start, undefined);
    }
});

test('a recent accurate GPS fix is sent as an observation rather than an assumed origin', async () => {
    const h = harness();
    h.state.userLocation = { lng: 114.3, lat: 30.5, accuracy: 35 };
    h.state._dispFix = { lat: 30.5, lng: 114.3, acc: 35, ts: Date.now(), provisional: false };
    let sent;
    h.setApi(async (_url, body) => {
        sent = body;
        return { task_type: 'chat', reply: '按附近地点为你推荐。' };
    });

    await h.submit('我想吃美食');

    assert.equal(sent.coord_start, undefined);
    assert.deepEqual({lng: sent.location_observation.lng, lat: sent.location_observation.lat,
        accuracy_m: sent.location_observation.accuracy_m, crs: sent.location_observation.crs},
        {lng: 114.3, lat: 30.5, accuracy_m: 35, crs: 'WGS84'});
    assert.ok(Date.parse(sent.location_observation.observed_at));
});

test('clicking a candidate keeps a typed origin while GPS and map origins stay attached by state', () => {
    const h = harness();
    assert.equal(h.candidateRouteQuery({ name: '工学部清真食堂', recommendation_start_name: '工学部' }),
        '从工学部到工学部清真食堂');
    assert.equal(h.candidateRouteQuery({ name: '附近食堂', recommendation_start_name: '我的位置' }),
        '去附近食堂');
    assert.equal(h.candidateRouteQuery({ name: '附近食堂' }), '去附近食堂');
});

test('R shortcut and header button both refresh the planning session', () => {
    const html = fs.readFileSync(require.resolve('../../static/index.html'), 'utf8');
    const app = fs.readFileSync(require.resolve('../../static/js/app.js'), 'utf8');

    assert.match(html, /data-kbd="refresh">R<\/kbd><span class="kbd-label">刷新规划<\/span>/);
    assert.match(html, /↻ 刷新规划<\/span><kbd>R<\/kbd>/);
    assert.match(html, /id="reset-btn"[^>]*aria-label="刷新规划"[^>]*>/);
    assert.match(app, /resetBtn\.addEventListener\('click', refreshPage\)/);
    assert.match(app, /function refreshPage\(\)\s*\{[\s\S]*?beginExplicitRefreshSession\(\);\s*handleReset\(\);\s*state\.restoredActiveRuns = \[\];\s*\}/);
    assert.doesNotMatch(app.match(/function refreshPage\(\)\s*\{[\s\S]*?\n    \}/)[0], /location\.reload/);
    assert.match(app, /删除此起点|删除此途经点|删除此终点/);
    assert.doesNotMatch(html, /data-kbd="reset"/);
});

test('browser reload can restore the same local session and route context', () => {
    const a = harness(); a.init(); a.state.conversationHistory = [{role:'user',content:'去科技门'}];
    a.state.routeStore.replace(existingRoute());
    a.state.mapPoints.start = { lng: 114.31, lat: 30.51 };
    a.state.mapPoints.via = [{ lng: 114.32, lat: 30.52 }];
    a.save();
    const b = harness(a.storage); b.init();
    assert.equal(b.state.sessionId, a.state.sessionId);
    assert.equal(b.state.routeStore.current().route_id, 'existing');
    assert.equal(b.state.conversationHistory[0].content, '去科技门');
    assert.equal(b.state.mapPoints.start, null);
    assert.equal(b.state.mapPoints.via.length, 0);
});
test('server transcript restores the trusted conversation after local messages are absent', async () => {
    const storage = new Map([['whu_walker:server_conversation', 'server-c1']]);
    const h = harness(storage);
    h.setQueuedApi(async (url, body, method) => {
        assert.equal(url, '/api/conversations/server-c1');
        assert.equal(method, 'GET');
        return { conversation_id: 'server-c1', messages: [
            { task_id: 't1', role: 'user', content: '去樱顶', seq: 1 },
            { task_id: 't1', role: 'assistant', content: '从珞珈门过去约十分钟。', seq: 2,
                metadata: { task_type: 'chat' } },
        ] };
    });
    await h.init();
    assert.deepEqual(Array.from(h.state.conversationHistory, m => [m.role, m.content]), [
        ['user', '去樱顶'], ['assistant', '从珞珈门过去约十分钟。'],
    ]);
    assert.equal(h.state.serverConversationId, 'server-c1');
});
for (const result of [
    {task_type:'chat',reply:'今天晴'}, {response_kind:'clarify',clarify:{question:'哪个图书馆？', options:[]}},
    {response_kind:'candidates',candidates:[],message:'查到了'}, {task_type:'help',message:'帮助'},
    {task_type:'poi_query',poi:null,message:'地点信息'}, {task_type:'path_planning', recommended:[]},
]) test('keeps displayed route and navigation for ' + JSON.stringify(result), async () => {
    const h=harness(); h.state.routeStore.replace(existingRoute()); h.context.reply=result;
    await h.submit('问题'); assert.equal(h.clearCount(),0); assert.equal(h.stopCount(),0);
    assert.equal(h.state.routeStore.current().route_id,'existing');
    assert.ok(!h.bubbles[0].text.includes('正在为你'));
});
test('no-route result clears an old route while retaining the requested endpoints', async () => {
    const h = harness();
    h.setApi(async () => h.context.reply);
    h.state.routeStore.replace(existingRoute());
    h.state.latestRoute = existingRoute();
    h.context.reply = {
        task_type: 'chat', response_kind: 'no_route',
        reply: '当前路网下没有可通行路线。',
        route_state: {
            start: { name: '梅园综合楼' }, end: { name: '武汉大学图书馆' },
            travel_mode: 'walk', hard_constraints: { avoid_steps: true },
        },
    };
    await h.submit('从梅园综合楼到武汉大学图书馆，避开台阶');
    assert.equal(h.bubbles.at(-1).text, '当前路网下没有可通行路线。');
    assert.equal(h.state.routeStore.current(), null);
    assert.equal(h.state.latestRoute, null);
    assert.ok(h.clearCount() > 0);
    assert.equal(h.state.pendingIntent.start.name, '梅园综合楼');
    assert.equal(h.state.pendingIntent.end.name, '武汉大学图书馆');
});

test('older no-route reply cannot clear a newer displayed route', async () => {
    const h = harness();
    h.setApi(async () => h.context.reply);
    h.state.routeStore.replace(existingRoute());
    h.state.latestRouteTurnId = 2;
    h.context.reply = { task_type: 'chat', response_kind: 'no_route',
        reply: '旧任务无路。', route_state: {
            start: { name: '旧起点' }, end: { name: '旧终点' }, travel_mode: 'walk',
        } };
    await h.submit('旧任务');
    assert.equal(h.state.routeStore.current().route_id, 'existing');
    assert.equal(h.clearCount(), 0);
});

test('failed request keeps route and settles its bubble', async () => {
    const h=harness(); h.state.routeStore.replace(existingRoute()); h.setApi(async () => { throw Error('断网'); });
    await h.submit('查天气');
    assert.equal(h.clearCount(),0);
    assert.equal(h.bubbles[0].text, '这次没完成，可以重试。');
    assert.doesNotMatch(h.bubbles[0].text, /断网/);
});
test('desktop route feedback gives one useful overview with endpoints, strategy, distance, time and stop count', async () => {
    const h = harness();
    h.setApi(async () => h.context.reply);
    h.context.reply = {
        task_type: 'path_planning', response_kind: 'route', recommended: [[1, 2], [3, 4]],
        route_kind: 'via', mode: 'walk', recommended_length_m: 5077, duration_min: 68,
        road_conditions_applied: 2,
        route_state: {
            ...existingRoute(), route_id: 'overview-route', route_kind: 'via',
            via: { type: 'multi', points: [{ name: '途经点一' }, { name: '途经点二' }, { name: '途经点三' }] },
            strategy: { name: 'shortest', source: 'button' },
        },
        pois: [{ name: '沿途地点一' }, { name: '沿途地点二' }, { name: '沿途地点三' }, { name: '沿途地点四' }],
        explanation: '已为你规划好步行路线，约 5.1 公里、68 分钟。',
    };

    await h.submit('从星湖园到科技门，经过三个地点');

    const reply = h.bubbles.at(-1).text;
    assert.match(reply, /星湖园.*科技门/);
    assert.match(reply, /步行/);
    assert.match(reply, /5\.1 公里/);
    assert.match(reply, /68 分钟/);
    assert.match(reply, /最短路径/);
    assert.match(reply, /3 个途经点/);
    assert.doesNotMatch(reply, /已核对 .*条当前生效路况信息/);
    assert.doesNotMatch(reply, /路况调整路线/);
    assert.match(reply, /4 处地点/);
    assert.doesNotMatch(reply, /沿途地点一|沿途地点二/);
    assert.doesNotMatch(reply, /已为你规划好步行路线/);
});
test('route overview preserves the verified detour distance while removing duplicate route boilerplate', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        start: { name: '桂园食堂' }, end: { name: '樱顶' }, mode: 'walk',
        recommended_length_m: 821, duration_min: 16, route_kind: 'via',
        via: { points: [{ name: '咖啡馆' }] },
        explanation: '已为你规划好从桂园食堂经咖啡馆到樱顶的步行路线，约 821 米、16 分钟。' +
            ' 相比同条件下不经途经点的路线，多走约 144 米；末端接驳距离未核实。',
    });
    assert.match(summary, /多走约\s*144\s*米/);
    assert.equal((summary.match(/821\s*米/g) || []).length, 1);
});
test('desktop route overview names the requested waypoints in their original order', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        start: { name: '总图' }, end: { name: '快餐店' }, mode: 'walk',
        recommended_length_m: 1500, duration_min: 23, route_kind: 'via',
        via: { points: [{ name: '樱顶' }, { name: '操场' }] },
        explanation: '已为你规划好从总图经樱顶、操场到快餐店的步行路线，约 1.5 公里、23 分钟。',
    });
    assert.match(summary, /总图.*樱顶.*操场.*快餐店/);
});
test('route overview explains the query cutoff and unknown-result fallback', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        start: { name: '桂园' }, end: { name: '教三' }, mode: 'walk',
        recommended_length_m: 800, duration_min: 10,
        conditional_execution_policy: {
            status: 'ready', query: '前方道路是否已核实开放？',
            shared_prefix_edge_count: 2,
            observation_cutoff_after_start_s: 120,
            arrival_deadline_epoch: Date.now() / 1000 + 600,
            fallback_label: '未知或超时备选',
            branches: [{ label: '确认开放路线', observation_outcome: 'verified_open' }],
        },
    });

    assert.match(summary, /共同路段前进，同时核实/);
    assert.match(summary, /导航开始后约 2 分钟内/);
    assert.match(summary, /收到现场“可通行”报告后采用“确认开放路线”路线/);
    assert.match(summary, /未知或超时备选/);
    assert.match(summary, /保底路线按当前估时可在/);
});

test('route overview discloses when an infeasible verified-open branch stays on fallback', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        start: { name: '桂园' }, end: { name: '教三' }, mode: 'walk',
        recommended_length_m: 800, duration_min: 10,
        conditional_execution_policy: {
            status: 'ready', query: '前方道路是否开放？',
            shared_prefix_edge_count: 1, observation_cutoff_after_start_s: 60,
            fallback_label: '安全绕行',
            evidence_basis: {
                status: 'unverified_hypothesis', road_name: 'East Road',
                source_lineage_ids: ['source-a', 'source-b'],
                source_relationships: [{ status: 'unknown' }],
            },
            branches: [{ label: '直行路线', observation_outcome: 'verified_open', action: 'follow_fallback' }],
        },
    });

    assert.match(summary, /收到现场“可通行”报告后仍沿“安全绕行”保底路线/);
    assert.match(summary, /该情景模型估时不满足到达时限/);
    assert.match(summary, /East Road.*待核实线索预先计算/);
    assert.match(summary, /来源审核不会自动确认封闭/);
    assert.match(summary, /来源关系尚未核实/);
    assert.match(summary, /道路状态仍待核实/);
});

test('conditional route copy reflects audited source relations without confirming road state', () => {
    const summarize = (source_relationships, source_lineage_ids) => {
        const h = harness();
        return h.buildRouteSummary({
            start: { name: '桂园' }, end: { name: '教三' }, mode: 'walk',
            recommended_length_m: 800, duration_min: 10,
            conditional_execution_policy: {
                status: 'ready', query: '前方道路是否开放？',
                shared_prefix_edge_count: 1, observation_cutoff_after_start_s: 60,
                fallback_label: '安全绕行',
                evidence_basis: {
                    status: 'unverified_hypothesis', road_name: 'East Road',
                    source_lineage_ids,
                    source_relationships,
                },
            },
        });
    };

    const unknown = summarize([{ status: 'unknown' }], ['source-a', 'source-b']);
    assert.match(unknown, /来源关系尚未核实/);
    assert.match(unknown, /道路状态仍待核实/);
    assert.doesNotMatch(unknown, /来源关系已核实为独立/);

    const sameSource = summarize([{ status: 'known_same_source' }], ['source-a']);
    assert.match(sameSource, /同一来源|同源/);
    assert.match(sameSource, /道路状态仍待核实/);

    const independent = summarize([{ status: 'independent_verified' }], ['source-a', 'source-b']);
    assert.match(independent, /来源关系已由人工核实为独立/);
    assert.match(independent, /道路状态仍待核实/);
    assert.doesNotMatch(independent, /来源独立性尚未核实/);
});

test('conditional route confirmation switches the visible and saved route to its precomputed branch', () => {
    const h = harness();
    const route = id => ({
        start: { name: '珞珈门' }, end: { name: '樱顶' }, mode: 'walk',
        route_state: { route_id: id, start: { name: '珞珈门' }, end: { name: '樱顶' } },
        recommended: [{ lng: 114, lat: 30 }, { lng: 114.001, lat: 30 }],
        steps: [], duration_min: 5, recommended_length_m: 500,
    });
    const fallback = route('fallback-route');
    const policy = {
        status: 'ready', query: '前方道路是否开放？', fallback_label: '安全绕行',
        evidence_basis: {
            status: 'unverified_hypothesis', road_name: 'East Road',
            time_window_assessment: {
                status: 'estimated_no_overlap', eta_is_estimate: true,
                field_truth_verified: false,
            },
        },
        shared_prefix_edge_count: 1, shared_prefix_distance_m: 90,
        observation_cutoff_after_start_s: 80,
        branches: [
            { label: '道路开放', observation_outcome: 'verified_open', action: 'select_route', route_label: '道路开放' },
            { label: '道路封闭', observation_outcome: 'verified_closed', action: 'select_route', route_label: '道路封闭' },
            { label: '安全绕行', observation_outcome: 'unknown', action: 'follow_fallback', route_label: '安全绕行' },
        ],
        route_options: {
            '道路开放': route('open-route'),
            '道路封闭': route('closed-route'),
            '安全绕行': fallback,
        },
    };
    fallback.conditional_execution_policy = policy;
    h.state.latestRoute = fallback;
    const outcomeButtons = ['verified_open', 'verified_closed', 'unknown'].map(outcome => ({
        disabled: false,
        getAttribute: () => outcome,
        removeAttribute() {},
    }));
    h.context.document.getElementById('conditional-route-card').querySelectorAll = () => outcomeButtons;
    h.updateConditionalRouteControls(fallback);
    assert.equal(h.elements.get('conditional-route-card').hidden, false);
    assert.match(h.elements.get('conditional-route-copy').textContent, /共同路段前进/);
    assert.match(h.elements.get('conditional-route-copy').textContent, /待核实线索生成/);
    assert.match(h.elements.get('conditional-route-copy').textContent, /来源审核不会自动确认封闭/);
    assert.match(h.elements.get('conditional-route-copy').textContent, /时间窗不重叠/);
    assert.match(h.elements.get('conditional-route-copy').textContent, /不代表道路已确认开放/);

    policy.evidence_basis.time_window_assessment.status = 'estimated_overlap';
    h.updateConditionalRouteControls(fallback);
    assert.match(h.elements.get('conditional-route-copy').textContent, /时间窗有重叠/);
    assert.match(h.elements.get('conditional-route-copy').textContent, /ETA 未校准/);

    h.conditionalRouteClick({
        target: { closest: () => ({ getAttribute: () => 'verified_open' }) },
        preventDefault() {},
    });

    assert.equal(h.state.latestRoute.route_state.route_id, 'open-route');
    assert.equal(h.state.latestRoute.conditional_execution_policy.selected_outcome, 'verified_open');
    assert.equal(
        h.state.latestRoute.conditional_execution_policy.observation_record.source,
        'manual_user_report',
    );
    assert.equal(
        h.state.latestRoute.conditional_execution_policy.observation_record.truth_status,
        'user_report_not_independently_verified',
    );
    assert.equal(h.state.routeStore.current().route_id, 'open-route');
    assert.equal(h.rendered.at(-1).route_state.route_id, 'open-route');
    h.updateConditionalRouteControls(h.state.latestRoute);
    assert.match(h.elements.get('conditional-route-copy').textContent, /目前只有一条线索/);
    assert.match(h.elements.get('conditional-route-copy').textContent, /道路状态仍待核实/);
    policy.evidence_basis.source_lineage_ids = ['source-a', 'source-b'];
    policy.evidence_basis.source_relationships = [{ status: 'independent_verified' }];
    h.updateConditionalRouteControls(h.state.latestRoute);
    assert.match(h.elements.get('conditional-route-copy').textContent, /来源关系已由人工核实为独立/);
    assert.match(h.elements.get('conditional-route-copy').textContent, /道路状态仍待核实/);
    assert.doesNotMatch(h.elements.get('conditional-route-copy').textContent, /尚未核实/);
    assert.deepEqual(outcomeButtons.map(button => button.disabled), [false, false, false]);
});

test('new road-condition version disables precomputed conditional branches until replanning', async () => {
    const h = harness();
    const route = id => ({
        route_state: { route_id: id, road_condition_version: 'roads-v1' },
        recommended: [{ lng: 114, lat: 30 }, { lng: 114.001, lat: 30 }],
        route_events: [],
    });
    const fallback = route('fallback-route');
    fallback.conditional_execution_policy = {
        status: 'ready', fallback_label: '安全绕行', shared_prefix_edge_count: 1,
        branches: [
            { observation_outcome: 'verified_open', action: 'select_route', route_label: '道路开放' },
            { observation_outcome: 'verified_closed', action: 'select_route', route_label: '道路封闭' },
            { observation_outcome: 'unknown', action: 'follow_fallback', route_label: '安全绕行' },
        ],
        route_options: {
            '安全绕行': fallback,
            '道路开放': route('open-route'),
            '道路封闭': route('closed-route'),
        },
    };
    h.state.latestRoute = fallback;
    h.state.routeStore.replace(fallback.route_state);
    const outcomeButtons = ['verified_open', 'verified_closed', 'unknown'].map(outcome => ({
        disabled: false,
        getAttribute: () => outcome,
        removeAttribute() {},
    }));
    h.context.document.getElementById('conditional-route-card').querySelectorAll = () => outcomeButtons;
    h.updateConditionalRouteControls(fallback);
    h.setRawApi(async url => {
        if (url === '/api/road-conditions?version_only=1') {
            return { active_event_version: 'roads-v2' };
        }
        if (url === '/api/route/replan') {
            const preview = route('preview-route');
            preview.route_state.road_condition_version = 'roads-v2';
            return preview;
        }
        throw new Error('Unexpected request: ' + url);
    });

    await h.checkRoadConditionVersion();

    assert.deepEqual(outcomeButtons.map(button => button.disabled), [true, true, true]);
    assert.match(h.elements.get('conditional-route-copy').textContent, /条件分支已过期/);
    assert.match(h.elements.get('conditional-route-status').textContent, /请重新规划/);
    h.conditionalRouteClick({
        target: { closest: () => ({ getAttribute: () => 'verified_open' }) },
        preventDefault() {},
    });
    assert.equal(h.state.routeStore.current().route_id, 'fallback-route');
});

test('a selected conditional branch survives page restore only for the same route versions', async () => {
    const first = harness();
    const route = id => ({
        route_state: {
            route_id: id, data_version: 'campus-v1', road_condition_version: 'roads-v1',
            start: { name: '珞珈门' }, end: { name: '樱顶' },
        },
        recommended: [{ lng: 114, lat: 30 }, { lng: 114.001, lat: 30 }],
        mode: 'walk', steps: [],
    });
    const fallback = route('fallback-route');
    const policy = {
        status: 'ready', fallback_label: '保底', selected_outcome: 'verified_open',
        selected_route_label: '开放',
        branches: [
            { observation_outcome: 'verified_open', action: 'select_route', route_label: '开放' },
            { observation_outcome: 'verified_closed', action: 'select_route', route_label: '封闭' },
            { observation_outcome: 'unknown', action: 'follow_fallback', route_label: '保底' },
        ],
        route_options: { '保底': fallback, '开放': route('open-route'), '封闭': route('closed-route') },
    };
    first.state.latestRoute = Object.assign({}, policy.route_options['开放'], {
        conditional_execution_policy: policy,
    });
    first.state.routeStore.replace(first.state.latestRoute.route_state);
    first.save();

    const savedContext = JSON.parse(first.storage.get('whu_walker:context:default'));
    assert.equal(savedContext.conditionalRouteSelection.outcome, 'verified_open');
    const restored = harness(first.storage);
    restored.load();
    restored.state.serverConversationId = 'restore-c1';
    restored.state.conversationEpoch = 4;
    restored.state.nextConversationTurnId = 5;
    restored.state.latestRouteTurnId = 1;
    restored.state.latestRouteSequence = 2;
    restored.state.routeStore.replace(fallback.route_state);
    restored.setRawApi(async url => url.startsWith('/api/runs/')
        ? { status: 'completed', result: Object.assign({}, fallback, { conditional_execution_policy: policy }) }
        : { data_version: 'campus-v1', active_event_version: 'roads-v1' });

    await restored.restoreCompletedRouteFromRun(
        'restore-run', fallback.route_state, 1, 2, 4, 'restore-c1', 5,
    );

    assert.equal(restored.state.routeStore.current().route_id, 'open-route');
    assert.equal(restored.rendered.at(-1).route_state.route_id, 'open-route');

    const staleStorage = new Map(first.storage);
    const staleContext = JSON.parse(staleStorage.get('whu_walker:context:default'));
    staleContext.conditionalRouteSelection.dataVersion = 'stale-campus';
    staleStorage.set('whu_walker:context:default', JSON.stringify(staleContext));
    const stale = harness(staleStorage);
    stale.load();
    stale.state.serverConversationId = 'restore-c1';
    stale.state.conversationEpoch = 4;
    stale.state.nextConversationTurnId = 5;
    stale.state.latestRouteTurnId = 1;
    stale.state.latestRouteSequence = 2;
    stale.state.routeStore.replace(fallback.route_state);
    stale.setRawApi(async url => url.startsWith('/api/runs/')
        ? { status: 'completed', result: Object.assign({}, fallback, { conditional_execution_policy: policy }) }
        : { data_version: 'campus-v1', active_event_version: 'roads-v1' });
    await stale.restoreCompletedRouteFromRun(
        'restore-run', fallback.route_state, 1, 2, 4, 'restore-c1', 5,
    );
    assert.equal(stale.state.routeStore.current().route_id, 'fallback-route');
    assert.equal(stale.state.conditionalRouteSelection, null);
});

test('route overview keeps other numerical facts that are not the route total', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        start: { name: '甲地' }, end: { name: '乙地' }, mode: 'walk',
        recommended_length_m: 600, duration_min: 8,
        explanation: '沿河边前行约 50 米，预计等待 3 分钟。',
    });
    assert.match(summary, /50\s*米/);
    assert.match(summary, /3\s*分钟/);
});
test('desktop tour feedback identifies the loop and omits generic filler', async () => {
    const h = harness();
    h.setApi(async () => h.context.reply);
    h.context.reply = {
        task_type: 'path_planning', response_kind: 'route', recommended: [[1, 2], [3, 4]],
        route_kind: 'tour', mode: 'walk', recommended_length_m: 6100, duration_min: 81,
        tour: { loop: true, ordered_pois: [{ name: '珞珈山' }, { name: '凌波门东湖观景点' }] },
        route_state: {
            ...existingRoute(), start: { name: '珞珈山' }, end: { name: '珞珈山' },
            route_id: 'tour-loop', route_kind: 'tour',
            tour: { loop: true, pois: [{ name: '珞珈山' }, { name: '凌波门东湖观景点' }] },
            strategy: { name: 'recommended' },
        },
        explanation: '已为你规划好从珞珈山到终点的步行路线。',
    };

    await h.submit('游览珞珈山和东湖');

    const reply = h.bubbles.at(-1).text;
    assert.match(reply, /环线/);
    assert.match(reply, /珞珈山/);
    assert.match(reply, /返回/);
    assert.doesNotMatch(reply, /路线特点：已为你规划好/);
});
test('a recommended nearest route does not repeat the shortlist in the chat reply', async () => {
    const h = harness();
    h.setApi(async () => h.context.reply);
    h.context.reply = {
        ...routeResult('nearest-canteen'),
        recommended_length_m: 210, duration_min: 3, mode: 'walk',
        recommendation_candidates: [
            { poi_id: 'canteen_a', name: '食堂甲', distance_m: 210 },
            { poi_id: 'canteen_b', name: '食堂乙', distance_m: 340 },
            { poi_id: 'canteen_c', name: '食堂丙', distance_m: 510 },
        ],
    };

    await h.submit('推荐附近3个食堂，并规划到最近的一个');

    const reply = h.bubbles.at(-1).text;
    assert.doesNotMatch(reply, /食堂乙|食堂丙|210.*340.*510/);
    assert.match(reply, /路线总览/);
});
test('route overview separates road-network length from estimated unverified endpoint connectors', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        start: { name: '武汉大学信息学部图书馆' },
        end: { name: '乒乓球馆' },
        mode: 'walk', recommended_length_m: 237, duration_min: 3,
        strategy: { name: 'shortest' },
        endpoint_access: {
            start: { snap_distance_m: 20.1 },
            end: { snap_distance_m: 16.8 },
        },
    });

    assert.match(summary, /路网段.*237/);
    assert.match(summary, /接驳.*直线.*37.*未核实/);
});

test('route chat summary leaves specific road notices to the route panel', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        start: { name: '总图' }, end: { name: '桂园操场' }, mode: 'walk',
        recommended_length_m: 640, duration_min: 9, road_conditions_applied: 3,
        route_events: [
            { action: 'slowdown', road_name: '科技路', name: '行人较多', direction: 'forward' },
            { action: 'notice', road_name: '樱园路', name: '施工提示' },
        ],
    });
    assert.doesNotMatch(summary, /沿途路况|科技路|樱园路|行人较多|施工提示/);
    const noRouteEvent = h.buildRouteSummary({mode: 'walk', road_conditions_applied: 1, route_events: []});
    assert.doesNotMatch(noRouteEvent, /沿途路况/);
    assert.doesNotMatch(noRouteEvent, /已核对 .*条当前生效路况信息/);
    const unknown = h.buildRouteSummary({mode: 'walk', route_events_status: 'unknown'});
    assert.doesNotMatch(unknown, /部分分段的沿途路况暂未核实/);
});
test('route panel explains fresh Amap coverage and which slowdowns can affect driving', () => {
    const h = harness();
    const summary = h.routeEventsSummary({
        route_events: [{ action: 'slowdown', road_name: '科技路', name: '施工缓行' }],
        live_traffic: {
            status: 'ok', freshness: 'fresh', source_label: '高德实时交通态势',
            fetched_at: '2026-12-20T17:52:43Z', roads_count: 33,
            matched_road_count: 15, slowdown_segments_available: 2,
        },
    });

    assert.match(summary, /高德当前路况（按需查询）/);
    assert.doesNotMatch(summary, /高德实时交通态势/);
    assert.match(summary, /沿途路况：科技路/);
    assert.match(summary, /\d{2}\/\d{2} \d{2}:\d{2}更新/);
    assert.match(summary, /返回33条道路/);
    assert.match(summary, /匹配15条校园驾车路段/);
    assert.match(summary, /2条缓行路段参与搜索/);
    assert.match(summary, /最终路线未必经过这些路段/);
    assert.match(summary, /未返回的道路不代表畅通/);
    assert.doesNotMatch(summary, /封闭|步行拥堵/);
});
test('route panel does not describe stale or unavailable Amap data as applied', () => {
    const h = harness();
    const stale = h.routeEventsSummary({
        live_traffic: { status: 'stale', freshness: 'stale', source_label: '高德实时交通态势' },
    });
    const unavailable = h.routeEventsSummary({
        live_traffic: { status: 'unavailable', source_label: '高德实时交通态势' },
    });

    assert.match(stale, /高德当前路况（按需查询）快照已过期/);
    assert.match(stale, /未使用过期数据/);
    assert.match(unavailable, /当前不可用/);
    assert.match(unavailable, /未使用该数据/);
});
test('route panel retains Amap provenance when the route explanation already names an event', () => {
    const h = harness();
    const data = {
        route_events: [{ action: 'slowdown', road_name: '科技路', name: '施工缓行' }],
        live_traffic: {
            status: 'ok', freshness: 'fresh', source_label: '高德实时交通态势',
            fetched_at: '2026-12-20T17:52:43Z', roads_count: 33,
            matched_road_count: 15, slowdown_segments_available: 2,
        },
    };

    const summary = h.routePanelSummary(data, '科技路施工缓行');

    assert.match(summary, /高德当前路况（按需查询）/);
    assert.doesNotMatch(summary, /沿途路况：科技路/);
});
test('route panel explains when a fresh Amap snapshot has no applicable slowdown', () => {
    const h = harness();
    const summary = h.routePanelSummary({
        live_traffic: {
            status: 'ok', freshness: 'fresh', roads_count: 33,
            matched_road_count: 15, slowdown_segments_available: 0,
        },
    });

    assert.match(summary, /当前未匹配到可纳入计算的缓行路段/);
});
test('route overview omits generic field passability disclaimer', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        start: { name: '信息学部' }, end: { name: '卓尔体育馆' },
        mode: 'walk', recommended_length_m: 640, duration_min: 9,
        strategy: { name: 'shortest' },
        route_verification: { status: 'pass', field_truth_verified: false },
    });

    assert.doesNotMatch(summary, /核对的是路网和路线约束/);
    assert.doesNotMatch(summary, /未实地确认道路当前可通行/);
});
test('route overview does not add an unverified-field caveat when field truth is confirmed', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        start: { name: '信息学部' }, end: { name: '卓尔体育馆' },
        mode: 'walk', recommended_length_m: 640, duration_min: 9,
        strategy: { name: 'shortest' },
        route_verification: { status: 'pass', field_truth_verified: true },
    });

    assert.doesNotMatch(summary, /未实地确认道路当前可通行/);
});
test('mobile route feedback keeps a short route explanation without generic field disclaimer', async () => {
    const h = harness();
    h.state.productMode = 'navigation';
    h.setApi(async () => ({
        ...routeResult('mobile-field-limit'),
        explanation: '路线约 800 米，预计步行 10 分钟。',
        route_verification: { status: 'pass', field_truth_verified: false },
    }));

    await h.submit('从信息学部到图书馆');

    const reply = h.bubbles.at(-1).text;
    assert.match(reply, /路线约 800 米，预计步行 10 分钟/);
    assert.doesNotMatch(reply, /未实地确认道路当前可通行/);
});
test('route overview identifies the unverified steps in a multi-leg route', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        mode: 'walk', recommended_length_m: 640, duration_min: 9,
        filter_status: 'no_outside+steps_avoid+steps_unverified;no_outside+steps_avoid+steps_unverified',
        route_state: { hard_constraints: { avoid_steps: true } },
    });

    assert.match(summary, /已排除.*标注.*台阶/);
    assert.match(summary, /台阶.*尚未核实/);
    assert.equal((summary.match(/台阶.*尚未核实/g) || []).length, 1);
});
test('missing step filter evidence does not claim that marked steps were excluded', () => {
    const h = harness();
    const summary = h.buildRouteSummary({
        mode: 'walk', route_state: { hard_constraints: { avoid_steps: true } },
    });

    assert.match(summary, /台阶.*尚未核实/);
    assert.doesNotMatch(summary, /已排除.*标注.*台阶/);
    assert.doesNotMatch(h.buildRouteSummary({ mode: 'walk' }), /台阶/);
});
test('mobile route feedback discloses unverified steps even when an explanation exists', async () => {
    const h = harness();
    h.state.productMode = 'navigation';
    h.setApi(async () => ({
        ...routeResult('mobile-step-limit'),
        route_state: { ...existingRoute(), route_id: 'mobile-step-limit', hard_constraints: { avoid_steps: true } },
        explanation: '已按当前数据重新规划全程。',
        filter_status: 'no_outside+steps_avoid+steps_unverified',
    }));

    await h.submit('从信息学部到图书馆，不走台阶');

    const reply = h.bubbles.at(-1).text;
    assert.match(reply, /已按当前数据重新规划全程/);
    assert.match(reply, /台阶.*尚未核实/);
});
test('desktop route details are compact and use collapsed disclosures for long lists', () => {
    const html = fs.readFileSync(require.resolve('../../static/index.html'), 'utf8');
    const css = fs.readFileSync(require.resolve('../../static/css/style.css'), 'utf8');

    assert.match(html, /class="route-summary navigation-only"/);
    assert.match(html, /<details class="desktop-route-details" id="desktop-route-details">/);
    assert.match(html, /<details class="poi-section" id="poi-disclosure" hidden>/);
    assert.doesNotMatch(html, /路线生成过程|desktop-route-checks/);
    assert.ok(css.includes('body.is-planning-mode .explanation-box'));
    assert.ok(/\.desktop-route-details\s+\.desktop-route-steps\s*\{[^}]*max-height:\s*18\dpx/s.test(css));
});
test('both concurrent informational responses finish even out of order', async () => {
    const h=harness(), a=deferred(), b=deferred(); let count=0;
    h.setApi(() => ++count===1 ? a.promise : b.promise);
    const pa=h.submit('天气'), pb=h.submit('学校介绍');
    b.resolve({task_type:'chat',reply:'介绍'}); await pb;
    a.resolve({task_type:'chat',reply:'晴'}); await pa;
    assert.equal(h.bubbles[0].text,'晴'); assert.equal(h.bubbles[1].text,'介绍');
    assert.deepEqual(Array.from(h.state.conversationHistory, m=>m.content), ['天气','晴','学校介绍','介绍']);
});
test('late route cannot replace a newer route but gets a terminal response', async () => {
    const h=harness(), a=deferred(), b=deferred(); let count=0; h.setApi(()=>++count===1?a.promise:b.promise);
    const pa=h.submit('路线A'), pb=h.submit('路线B');
    b.resolve(routeResult('B')); await pb; a.resolve(routeResult('A')); await pa;
    assert.equal(h.rendered.length,1); assert.equal(h.state.routeStore.current().route_id,'B');
    assert.ok(!h.bubbles[0].text.includes('正在为你'));
});
test('switching travel mode replans from the committed route without dropping via points or constraints', async () => {
    const h = harness();
    const committed = {
        route_id: 'walk-route', route_kind: 'via', original_query: '从牌坊经樱顶到图书馆',
        start: { name: '牌坊', poi_id: 'gate-main' },
        via: [{ name: '樱顶', poi_id: 'poi-cherry-top' }],
        end: { name: '图书馆', poi_id: 'library' }, travel_mode: 'walk',
        hard_constraints: { slope: 'avoid', scenery: 'high' },
        strategy: { name: 'scenery', weights: { distance: 0.15, slope: 0.1, scenery: 0.75 } },
    };
    h.state.routeStore.replace(committed);
    h.state.travelMode = 'walk';
    const response = deferred();
    let requestBody;
    h.setQueuedApi(async (url, body) => {
        assert.equal(url, '/api/route/replan');
        requestBody = body;
        return response.promise;
    });

    h.setTravelMode('bike');
    assert.deepEqual(h.state.routeStore.current(), committed);
    assert.equal(h.state.travelMode, 'walk');
    response.resolve({
        recommended: [[1, 2], [3, 4]],
        route_state: { ...committed, route_id: 'bike-route', travel_mode: 'bike' },
        mode: 'bike', recommended_length_m: 1400,
    });
    await new Promise(resolve => setTimeout(resolve, 0));

    assert.deepEqual(requestBody.route_state, committed);
    assert.equal(JSON.stringify(requestBody.change), JSON.stringify({ travel_mode: 'bike' }));
    assert.equal(h.state.routeStore.current().route_id, 'bike-route');
    assert.deepEqual(h.state.routeStore.current().via, committed.via);
    assert.deepEqual(h.state.routeStore.current().hard_constraints, committed.hard_constraints);
    assert.equal(h.state.travelMode, 'bike');
});
test('failed travel-mode replan keeps the previous mode and complete route context', async () => {
    const h = harness();
    const committed = {
        route_id: 'walk-route', route_kind: 'via',
        start: { name: '牌坊' }, via: [{ name: '樱顶' }], end: { name: '图书馆' },
        travel_mode: 'walk', hard_constraints: { slope: 'avoid' },
        strategy: { name: 'flat' },
    };
    h.state.routeStore.replace(committed);
    h.state.travelMode = 'walk';
    h.setQueuedApi(async () => { throw Error('骑行道路暂不可达'); });

    h.setTravelMode('bike');
    await new Promise(resolve => setTimeout(resolve, 0));

    assert.deepEqual(h.state.routeStore.current(), committed);
    assert.equal(h.state.travelMode, 'walk');
    assert.equal(h.bubbles.length, 0);
});
test('new weather query does not silently discard an independent route result', async () => {
    const h=harness(), a=deferred(), b=deferred(); let count=0; h.setApi(()=>++count===1?a.promise:b.promise);
    const pa=h.submit('路线A'), pb=h.submit('天气');
    b.resolve({task_type:'chat',reply:'晴'}); await pb; a.resolve(routeResult('A')); await pa;
    assert.equal(h.rendered.length,1); assert.equal(h.bubbles[1].text,'晴');
});
test('start clarification does not trigger a lexical GPS retry', async () => {
    const h=harness(); h.state.productMode='navigation'; let count=0;
    h.setApi(async()=> { if (++count>3) throw Error('recursion'); return { response_kind:'clarify', clarify:{question:'起点在哪？',options:[]} }; });
    await h.submit('去图书馆'); await new Promise(resolve=>setTimeout(resolve,10));
    assert.equal(count,1); assert.equal(h.locationCount(),0); assert.equal(h.bubbles.length,1); assert.equal(h.userBubbles.length,1);
});
test('a location clarification is shown without silently resubmitting', async () => {
    const h = harness(); h.state.productMode = 'navigation';
    const sent = [];
    h.setApi(async (_url, body) => {
        sent.push(body);
        return sent.length === 1
            ? { response_kind: 'clarify', _task_id: 'original-task', _task_revision: 1,
                clarify: { question: '起点在哪？', options: [] } }
            : routeResult('gps-continued');
    });
    await h.submit('帮我规划去樱顶，顺便查天气');
    assert.equal(sent.length, 1);
    assert.equal(h.state.pendingServerTaskId, 'original-task');
});
test('PC clarification never asks for device location', async () => {
    const h=harness(); h.context.reply={response_kind:'clarify',clarify:{question:'起点在哪？',options:[]}};
    await h.submit('去图书馆'); assert.equal(h.locationCount(),0);
});
test('free text leaves task selection to the model; an accepted result can close its clarification', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'pending-task';
    h.state.pendingServerTaskRevision = 4;
    h.state.pendingServerQuestion = '你想从哪里出发？';
    let sent;
    h.setApi(async (_url, body) => { sent = body; return {...routeResult('resumed'), _task_id:'pending-task'}; });
    await h.submit('从樱顶出发');
    assert.equal(sent.continuation_task_id, undefined);
    assert.equal(sent.base_revision, undefined);
    assert.equal(h.state.pendingServerTaskId, null);

    h.state.pendingServerTaskId = 'pending-task-2';
    h.state.pendingServerTaskRevision = 1;
    h.setApi(async (_url, body) => { sent = body; return { task_type: 'chat', reply: '今天晴' }; });
    await h.submit('查一下天气');
    assert.equal(sent.continuation_task_id, undefined);
    assert.equal(h.state.pendingServerTaskId, 'pending-task-2');
});

test('换一批 is sent as plain text for the model to choose the task', async () => {
    const h = harness();
    h.state.serverConversationId = 'candidate-session';
    h.state.pendingServerTaskId = 'candidate-task';
    h.state.pendingServerTaskRevision = 4;
    h.state.pendingServerQuestion = '请选择一个地点继续规划路线。';
    const submitted = [];
    h.setQueuedApi(async (url, body) => {
        if (url.endsWith('/messages')) {
            submitted.push(body);
            return { run_id: 'next-batch-run' };
        }
        if (url.includes('/api/runs/next-batch-run?')) {
            return { status: 'completed', task_id: 'candidate-task', current_task_revision: 5,
                result: { task_type: 'path_planning', response_kind: 'candidates',
                    message: '下一批候选。', candidates: [] } };
        }
        throw new Error('unexpected request ' + url);
    });

    await h.submit('换一批');

    assert.equal(submitted.length, 1);
    assert.equal(submitted[0].continuation_task_id, undefined);
    assert.equal(submitted[0].base_revision, undefined);
});
test('free-form location answer continues the original pending task', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'pending-route';
    h.state.pendingServerTaskRevision = 3;
    h.state.pendingServerQuestion = '你想从哪里出发？';
    let sent;
    h.setApi(async (_url, body) => { sent = body; return routeResult('continued'); });
    await h.submit('我在信息学部');
    assert.equal(sent.continuation_task_id, undefined);
    assert.equal(sent.base_revision, undefined);
});
test('origin plus weather and anaphoric destination continues the pending route task', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'pending-route';
    h.state.pendingServerTaskRevision = 3;
    h.state.pendingServerQuestion = '你想从哪里出发？';
    let sent;
    h.setApi(async (_url, body) => { sent = body; return routeResult('continued'); });

    await h.submit('我在武汉大学科技门，查天气后再带我过去');

    assert.equal(sent.continuation_task_id, undefined);
    assert.equal(sent.base_revision, undefined);
});
test('free-form ball type answer continues the pending activity task', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'sports-task';
    h.state.pendingServerTaskRevision = 3;
    h.state.pendingServerQuestion = '想打什么球？';
    let sent;
    h.setApi(async (_url, body) => { sent = body; return routeResult('continued'); });

    await h.submit('橄榄球');

    assert.equal(sent.query, '橄榄球');
    assert.equal(sent.continuation_task_id, undefined);
    assert.equal(sent.base_revision, undefined);
});
test('ball clarification renders all five choices and leaves other ball types for free input', () => {
    const h = harness();
    h.renderClarifyOptions(['篮球', '羽毛球', '乒乓球', '足球', '其他球类'], 'sports-task', 3);
    const chat = h.context.document.getElementById('chat-content');
    const buttons = chat.children[0].children[0].children;
    assert.deepEqual(Array.from(buttons, button => button.textContent),
        ['篮球', '羽毛球', '乒乓球', '足球', '其他球类']);

    const input = h.context.document.getElementById('nl-input');
    let focused = false;
    input.focus = () => { focused = true; };
    buttons[4].onclick();

    assert.equal(chat.children.length, 0, 'choosing custom input should remove the obsolete option row');
    assert.equal(focused, true);
    assert.match(input.placeholder, /补充球类/);
});
test('route retry button continues the pending task without choosing a POI', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'route-task';
    h.state.pendingServerTaskRevision = 7;
    h.state.pendingServerQuestion = '已保留你的行程，可以点击“重试”。';
    let sent;
    h.setApi(async (_url, body) => { sent = body; return routeResult('retried'); });
    h.renderClarifyOptions(['重试'], 'route-task', 7);
    const chat = h.context.document.getElementById('chat-content');
    const button = chat.children[0].children[0].children[0];
    button.onclick();
    assert.equal(chat.children.length, 0, 'submitting a choice should remove its option row immediately');
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(sent.query, '重试');
    assert.equal(sent.continuation_task_id, 'route-task');
    assert.equal(sent.base_revision, 7);
    assert.equal(sent.selected_poi_id, undefined);
    assert.equal(h.requests.filter(item => String(item.url).includes('/api/pois')).length, 0);
});
test('follow-up suggestions render from the agent result and submit the selected query', () => {
    const h = harness();
    let submitted = 0;
    const submitButton = h.context.document.getElementById('submit-btn');
    submitButton.click = () => { submitted++; };

    h.showSuggestions({ suggestions: [{ label: '附近的食堂', query: '找附近食堂' }] });

    const area = h.context.document.getElementById('suggestions-area');
    const chips = h.context.document.getElementById('suggestions-chips');
    assert.equal(area.hidden, false);
    assert.equal(chips.children.length, 1);
    assert.equal(chips.children[0].textContent, '附近的食堂');
    assert.equal(chips.children[0].title, '找附近食堂');
    chips.children[0].onclick();
    assert.equal(h.context.document.getElementById('nl-input').value, '找附近食堂');
    assert.equal(submitted, 1);
});
test('chat follow-up suggestions are placed directly after the reply bubble', () => {
    const h = harness();
    const replyBubble = { after(node) { this.nextNode = node; } };

    h.showSuggestions({ suggestions: [{ label: '查附近道路', query: '查看附近道路管制' }] }, replyBubble);

    assert.equal(replyBubble.nextNode, h.context.document.getElementById('suggestions-area'));
});
test('chat responses render tool-provided follow-up suggestions', async () => {
    const h = harness();
    h.setApi(async () => ({
        task_type: 'chat', reply: '有几处路况信息。',
        suggestions: [{ label: '查附近道路', query: '查看附近道路管制' }],
    }));

    await h.submit('附近有什么路况？');

    const chips = h.context.document.getElementById('suggestions-chips');
    assert.equal(chips.children.length, 1);
    assert.equal(chips.children[0].textContent, '查附近道路');
    assert.equal(chips.children[0].title, '查看附近道路管制');
});
test('route comparison responses render structured data without replacing the current route', async () => {
    const h = harness();
    h.state.routeStore.replace(existingRoute());
    const comparison = {
        alternatives: [{ strategy: 'shortest', label: '最短路径', distance_m: 500 }],
        unavailable: [{ strategy: 'scenery', label: '风景优先', reason: '缺少数据' }],
    };
    h.setApi(async () => ({ task_type: 'chat', response_kind: 'route_comparison',
        reply: '比较了可用路线。', route_comparison: comparison }));

    await h.submit('比较路线策略');

    assert.equal(h.comparisonRenders.length, 1);
    assert.equal(h.comparisonRenders[0], comparison);
    assert.equal(h.state.routeStore.current().route_id, 'existing');
    assert.equal(h.clearCount(), 0);
});
test('chat responses without suggestions hide stale route suggestion chips', async () => {
    const h = harness();
    h.showSuggestions({ suggestions: [{ label: '看风景路线', query: '规划风景优先路线' }] });
    h.setApi(async () => ({ task_type: 'chat', reply: '今天天气晴。' }));

    await h.submit('今天天气怎么样？');

    assert.equal(h.context.document.getElementById('suggestions-area').hidden, true);
});
test('independent POI search does not get attached to a pending route clarification', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'pending-route';
    h.state.pendingServerTaskRevision = 2;
    h.state.pendingServerQuestion = '你想从哪里出发？';
    let sent;
    h.setApi(async (_url, body) => { sent = body; return { task_type: 'chat', reply: '找到附近咖啡店' }; });
    await h.submit('找一下樱顶附近咖啡');
    assert.equal(sent.continuation_task_id, undefined);
    assert.equal(h.state.pendingServerTaskId, 'pending-route');
});
test('independent route request does not consume an earlier clarification', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'pending-route';
    h.state.pendingServerTaskRevision = 2;
    let sent;
    h.setApi(async (_url, body) => { sent = body; return routeResult('new-route'); });
    await h.submit('怎么去樱顶');
    assert.equal(sent.continuation_task_id, undefined);
    assert.equal(h.state.pendingServerTaskId, 'pending-route');
});
test('late older clarification cannot replace the newer pending clarification', async () => {
    const h = harness(), older = deferred(), newer = deferred();
    let count = 0;
    h.setApi(() => ++count === 1 ? older.promise : newer.promise);
    const first = h.submit('规划第一条路线');
    const second = h.submit('规划第二条路线');
    newer.resolve({ response_kind: 'clarify', _task_id: 'new-task', _task_revision: 3,
        clarify: { question: '第二条路线的终点是哪里？', options: [] } });
    await second;
    older.resolve({ response_kind: 'clarify', _task_id: 'old-task', _task_revision: 1,
        clarify: { question: '第一条路线的终点是哪里？', options: [] } });
    await first;
    assert.equal(h.state.pendingServerTaskId, 'new-task');
    assert.equal(h.state.pendingServerTaskRevision, 3);
    assert.equal(h.state.pendingServerQuestion, '第二条路线的终点是哪里？');
});
test('a short place-name answer continues a pending route clarification', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'pending-route';
    h.state.pendingServerTaskRevision = 2;
    h.state.pendingServerQuestion = '你想从哪里出发？';
    let sent;
    h.setRawApi(async url => url.startsWith('/api/pois?keyword=') ? { pois: [{ name: '樱顶', aliases: ['樱花顶'] }] } : {});
    h.setApi(async (_url, body) => { sent = body; return routeResult('resumed'); });
    await h.submit('樱顶');
    assert.equal(sent.continuation_task_id, undefined);
});
test('a short independent question does not continue a pending route clarification', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'pending-route';
    h.state.pendingServerTaskRevision = 2;
    let sent;
    h.setApi(async (_url, body) => { sent = body; return { task_type: 'chat', reply: '我来查活动信息。' }; });
    await h.submit('本周有哪些活动');
    assert.equal(sent.continuation_task_id, undefined);
    assert.equal(h.state.pendingServerTaskId, 'pending-route');
});
test('a known POI is not attached when the pending clarification asks for travel mode', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'pending-route';
    h.state.pendingServerTaskRevision = 2;
    h.state.pendingServerQuestion = '你想步行还是骑行？';
    let sent;
    h.setRawApi(async () => ({ pois: [{ name: '樱顶' }] }));
    h.setApi(async (_url, body) => { sent = body; return { task_type: 'chat', reply: '请说明出行方式。' }; });
    await h.submit('樱顶');
    assert.equal(sent.continuation_task_id, undefined);
});
test('reset during server conversation restore cannot restore old history or resume its runs', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    const restore = deferred();
    const calls = [];
    h.setQueuedApi(async (url) => {
        calls.push(url);
        return restore.promise;
    });
    const initializing = h.init();
    h.reset();
    restore.resolve({
        conversation_id: 'server-c1',
        messages: [{ task_id: 'old-task', role: 'assistant', content: '旧回复', seq: 2 }],
        tasks: [],
        active_runs: [{ run_id: 'old-run', task_id: 'old-task', query: '旧路线', message_seq: 1 }],
    });
    await initializing;
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.state.serverConversationId, null);
    assert.equal(h.state.conversationHistory.length, 0);
    assert.equal(h.state.routeStore.current(), null);
    assert.equal(calls.some(url => url.includes('/api/runs/old-run?')), false);
});
test('a new submission during restore is not overwritten by the restored transcript', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    const restore = deferred(), reply = deferred();
    h.setQueuedApi(async (url) => {
        if (url.startsWith('/api/conversations/')) return restore.promise;
        throw new Error('unexpected restore request ' + url);
    });
    h.setApi(() => reply.promise);
    const initializing = h.init();
    const submitting = h.submit('从玉兰二门去图书馆');
    restore.resolve({
        conversation_id: 'server-c1',
        messages: [{ task_id: 'old-task', role: 'assistant', content: '旧历史', seq: 2 }],
        tasks: [], active_runs: [],
    });
    await initializing;
    reply.resolve(routeResult('new-route'));
    await submitting;
    assert.ok(h.state.conversationHistory.some(message => message.content === '从玉兰二门去图书馆'));
    assert.equal(h.state.conversationHistory.some(message => message.content === '旧历史'), false);
});
test('reset invalidates an in-flight response before it can repopulate context', async () => {
    const h=harness(), a=deferred(); h.setApi(()=>a.promise); const p=h.submit('路线A');
    h.reset(); a.resolve(routeResult('A')); await p;
    assert.equal(h.rendered.length,0); assert.equal(h.state.conversationHistory.length,0);
});
test('reset cancels owned queued runs and starts a clean server conversation next time', () => {
    const h = harness(new Map());
    const calls = [];
    h.state.serverConversationId = 'server-c2';
    h.storage.set('whu_walker:server_conversation', 'server-c2');
    h.state.activeRuns.r2 = { conversationId: 'server-c2', epoch: 0 };
    h.setQueuedApi(async (url, body) => { calls.push({ url, body }); return {}; });
    h.reset();
    assert.equal(h.state.serverConversationId, null);
    assert.equal(h.storage.has('whu_walker:server_conversation'), false);
    assert.equal(calls[0].url, '/api/runs/r2/cancel');
    assert.equal(calls[0].body.conversation_id, 'server-c2');
});
test('request timeout aborts fetch and produces a specific terminal error', async () => {
    const h=harness(); let signal;
    h.context.fetch=(_url,opts)=>{signal=opts.signal; return new Promise(()=>{});};
    const result = await Promise.race([
        h.request('/api/chat',{},'POST',10).then(()=> 'unexpected', e=>e.code),
        new Promise(resolve=>setTimeout(()=>resolve('no-timeout'),100)),
    ]);
    assert.equal(result,'request_timeout'); assert.equal(signal.aborted,true);
});

test('durable submission stores the accepted query and polls independent progress to its result', async () => {
    const h = harness();
    const calls = [];
    let polls = 0;
    h.setQueuedApi(async (url, body, method) => {
        calls.push({ url, body, method });
        if (url === '/api/conversations') return { conversation_id: 'server-session-1' };
        if (url.endsWith('/messages')) return { run_id: 'run-1', status: 'queued' };
        if (url.includes('/api/runs/run-1?')) {
            polls++;
            if (polls === 1) return { status: 'running', events: [
                { seq: 1, event_type: 'node_started', payload: { label: '正在识别需求' } },
            ] };
            return { status: 'completed', events: [
                { seq: 2, event_type: 'node_completed', payload: { label: '完成' } },
            ], result: routeResult('durable') };
        }
        throw new Error('unexpected request ' + url);
    });
    const bubble = { text: 'waiting' };
    const result = await h.queued('从地图起点到地图终点', {
        travel_mode: 'bike', coord_start: { lng: 114.36, lat: 30.53, name: '地图起点' },
    }, bubble, 0);
    assert.equal(result.route_state.route_id, 'durable');
    assert.equal(bubble.text, 'waiting', 'run phase labels must not replace the short waiting status');
    assert.equal(calls[0].url, '/api/conversations');
    assert.equal(calls[1].body.travel_mode, 'bike');
    assert.equal(calls[1].body.coord_start.lng, 114.36);
    assert.ok(calls[1].body.request_id);
    assert.equal(calls[2].method, 'GET');
    assert.equal(h.state.activeRuns['run-1'], undefined);
});

test('polling recovers from a temporary network failure without losing the accepted task', async () => {
    const h = harness();
    let polls = 0;
    h.setQueuedApi(async url => {
        if (url === '/api/conversations') return { conversation_id: 'server-session-retry' };
        if (url.endsWith('/messages')) return { run_id: 'run-retry' };
        if (url.includes('/api/runs/run-retry?')) {
            polls++;
            if (polls === 1) throw new Error('网络请求失败，请检查网络连接');
            return { status: 'completed', events: [], result: routeResult('recovered') };
        }
        throw new Error('unexpected request ' + url);
    });
    const bubble = { text: 'waiting' };
    const result = await h.queued('经樱顶去图书馆', {}, bubble, 0);
    assert.equal(result.route_state.route_id, 'recovered');
    assert.equal(polls, 2);
    assert.equal(h.state.activeRuns['run-retry'], undefined);
});

test('a failed run reports failure rather than a semantic clarification and hides internal errors', async () => {
    const h = harness();
    h.setQueuedApi(async url => {
        if (url === '/api/conversations') return { conversation_id: 'recover-session' };
        if (url.endsWith('/messages')) return { run_id: 'run-failed', status: 'queued' };
        if (url.includes('/api/runs/run-failed?')) return {
            status: 'failed', task_id: 'task-failed', current_task_revision: 3,
            error: { code: 'provider_internal', message: 'private stack and provider response' },
        };
        throw new Error('unexpected request ' + url);
    });

    const result = await h.queued('换一批', {}, { text: 'waiting' }, 0);

    assert.equal(result.response_kind, 'chat');
    assert.equal(result._task_id, 'task-failed');
    assert.equal(result._task_revision, 3);
    assert.equal(result.execution_status, 'failed');
    assert.doesNotMatch(result.message, /任务没有完成|private stack|provider_internal/);
    assert.equal(h.state.activeRuns['run-failed'], undefined);
});

test('a failed run offers retry only for a known transient failure', async t => {
    for (const [code, retryable] of [['deadline_exceeded', true], ['provider_internal', false]]) {
        await t.test(code, async () => {
            const h = harness();
            h.setQueuedApi(async url => {
                if (url === '/api/conversations') return { conversation_id: 'retryability-session' };
                if (url.endsWith('/messages')) return { run_id: 'run-retryability', status: 'queued' };
                if (url.includes('/api/runs/run-retryability?')) {
                    return { status: 'failed', error: { code } };
                }
                throw new Error('unexpected request ' + url);
            });

            const result = await h.queued('找附近的地点', {}, { text: '' }, 0);
            const bubble = { children: [], appendChild(child) { this.children.push(child); } };
            h.renderFailureActions(bubble, '找附近的地点', {}, result);

            assert.equal(result.retryable, retryable);
            assert.deepEqual(bubble.children[0].children.map(child => child.textContent),
                retryable ? ['重试', '关闭'] : ['关闭']);
        });
    }
});

test('a submission failure stays conversational and offers to retry the original request', async () => {
    const h = harness();
    h.state.productMode = 'planning';
    h.setQueuedApi(async url => {
        if (url === '/api/conversations') return { conversation_id: 'submit-recovery-session' };
        if (url.endsWith('/messages')) {
            const error = new Error('private database exception');
            error.code = 'unexpected_server_error';
            throw error;
        }
        throw new Error('unexpected request ' + url);
    });

    await h.submit('我在信图，想去总图附近干饭');

    assert.equal(h.bubbles.at(-1).text, '这次没完成，可以重试。');
    assert.doesNotMatch(h.bubbles.at(-1).text, /private database exception|unexpected_server_error/);
});

test('a lost submit response retries the same request identity and recovers the original run', async () => {
    const h = harness();
    const submitted = [];
    h.setQueuedApi(async (url, body) => {
        if (url === '/api/conversations') return { conversation_id: 'same-session' };
        if (url.endsWith('/messages')) {
            submitted.push({ ...body });
            if (submitted.length === 1) throw new Error('网络请求失败，请检查网络连接');
            return { run_id: 'existing-run' };
        }
        if (url.includes('/api/runs/existing-run?')) return { status: 'completed', events: [], result: routeResult('recovered') };
        throw new Error('unexpected request ' + url);
    });
    const result = await h.queued('到图书馆', { travel_mode: 'walk' }, { text: '' }, 0);
    assert.equal(result.route_state.route_id, 'recovered');
    assert.equal(submitted.length, 2);
    assert.ok(submitted[0].request_id);
    assert.deepEqual(submitted[0], submitted[1]);
});

test('a reset during an uncertain submission does not retry the old message', async () => {
    const h = harness(), sending = deferred();
    let sends = 0;
    h.setQueuedApi(async url => {
        if (url === '/api/conversations') return { conversation_id: 'old-session' };
        if (url.endsWith('/messages')) { sends++; return sending.promise; }
        return {};
    });
    const pending = h.queued('旧请求', {}, { text: '' }, 0);
    while (!sends) await new Promise(resolve => setTimeout(resolve, 0));
    h.reset();
    sending.reject(new Error('网络请求失败，请检查网络连接'));
    assert.equal(await pending, null);
    assert.equal(sends, 1);
});

test('a late accepted submission is cancelled after the conversation resets', async () => {
    const h = harness(), sending = deferred();
    const cancelled = [];
    let sends = 0;
    h.setQueuedApi(async (url, body) => {
        if (url === '/api/conversations') return { conversation_id: 'old-session' };
        if (url.endsWith('/messages')) { sends++; return sending.promise; }
        if (url === '/api/runs/late-run/cancel') { cancelled.push(body); return {}; }
        throw new Error('unexpected request ' + url);
    });
    const pending = h.queued('旧请求', {}, { text: '' }, 0);
    while (!sends) await new Promise(resolve => setTimeout(resolve, 0));
    h.reset();
    sending.resolve({ run_id: 'late-run' });
    assert.equal(await pending, null);
    assert.equal(cancelled.length, 1);
    assert.equal(cancelled[0].conversation_id, 'old-session');
});

test('a definitive task conflict is not automatically retried', async () => {
    const h = harness();
    let sends = 0;
    h.setQueuedApi(async url => {
        if (url === '/api/conversations') return { conversation_id: 'same-session' };
        if (url.endsWith('/messages')) {
            sends++;
            const error = new Error('任务已变化'); error.code = 'task_revision_conflict'; throw error;
        }
    });
    await assert.rejects(h.queued('继续', {}, { text: '' }, 0), /任务已变化/);
    assert.equal(sends, 1);
});

test('a still-running task continues polling after ninety seconds without requiring refresh', async () => {
    const h = harness();
    let now = 0;
    h.context.Date = class extends Date { static now() { return now; } };
    let polls = 0;
    h.setQueuedApi(async url => {
        if (url === '/api/conversations') return { conversation_id: 'server-session-slow' };
        if (url.endsWith('/messages')) return { run_id: 'run-slow' };
        if (url.includes('/api/runs/run-slow?')) {
            polls++;
            if (polls === 1) { now = 90001; return { status: 'running', events: [] }; }
            return { status: 'completed', events: [], result: routeResult('slow-result') };
        }
        throw new Error('unexpected request ' + url);
    });
    const bubble = { text: 'waiting' };
    const result = await h.queued('从珞珈门去樱顶', {}, bubble, 0);
    assert.equal(result.route_state.route_id, 'slow-result');
    assert.equal(polls, 2);
});

test('simultaneous first messages share one conversation creation', async () => {
    const h = harness();
    const create = deferred();
    const postedConversations = [];
    let createCount = 0;
    h.setQueuedApi(async (url) => {
        if (url === '/api/conversations') { createCount++; return create.promise; }
        if (url.endsWith('/messages')) {
            postedConversations.push(url.split('/')[3]);
            return { run_id: 'run-' + postedConversations.length, status: 'queued' };
        }
        if (url.includes('/api/runs/'))
            return { status: 'completed', events: [], result: { task_type: 'chat', reply: '完成' } };
        throw new Error('unexpected request ' + url);
    });
    const first = h.queued('查天气', {}, { text: '' }, 0);
    const second = h.queued('介绍学校', {}, { text: '' }, 0);
    await Promise.resolve();
    assert.equal(createCount, 1);
    assert.equal(postedConversations.length, 0);
    create.resolve({ conversation_id: 'shared-conversation' });
    await Promise.all([first, second]);
    assert.equal(postedConversations.length, 2);
    assert.deepEqual(postedConversations, ['shared-conversation', 'shared-conversation']);
    assert.equal(h.state.serverConversationId, 'shared-conversation');
});

test('reset serializes a new conversation behind the old in-flight creation', async () => {
    const h = harness();
    const oldCreate = deferred(), newCreate = deferred();
    let createCount = 0;
    const posted = [];
    h.setQueuedApi(async (url) => {
        if (url === '/api/conversations') return ++createCount === 1 ? oldCreate.promise : newCreate.promise;
        if (url.endsWith('/messages')) {
            posted.push(url.split('/')[3]);
            return { run_id: 'fresh-run', status: 'queued' };
        }
        if (url.includes('/api/runs/'))
            return { status: 'completed', events: [], result: { task_type: 'chat', reply: '完成' } };
        throw new Error('unexpected request ' + url);
    });
    const stale = h.queued('旧会话请求', {}, { text: '' }, 0);
    await Promise.resolve();
    h.reset();
    const freshEpoch = h.state.conversationEpoch;
    const fresh = h.queued('新会话请求', {}, { text: '' }, freshEpoch);
    await Promise.resolve();
    assert.equal(createCount, 1);
    oldCreate.resolve({ conversation_id: 'old-conversation' });
    await stale;
    await Promise.resolve();
    assert.equal(createCount, 2);
    newCreate.resolve({ conversation_id: 'new-conversation' });
    await fresh;
    assert.deepEqual(posted, ['new-conversation']);
    assert.equal(h.state.serverConversationId, 'new-conversation');
});

test('failed conversation creation can be retried in the same epoch', async () => {
    const h = harness();
    let createCount = 0;
    h.setQueuedApi(async (url) => {
        if (url === '/api/conversations') {
            createCount++;
            if (createCount === 1) throw new Error('temporary create failure');
            return { conversation_id: 'retry-conversation' };
        }
        if (url.endsWith('/messages')) return { run_id: 'retry-run', status: 'queued' };
        if (url.includes('/api/runs/'))
            return { status: 'completed', events: [], result: { task_type: 'chat', reply: '完成' } };
        throw new Error('unexpected request ' + url);
    });
    await assert.rejects(h.queued('首次提交', {}, { text: '' }, 0), /temporary create failure/);
    await h.queued('重试提交', {}, { text: '' }, 0);
    assert.equal(createCount, 2);
    assert.equal(h.state.serverConversationId, 'retry-conversation');
});

test('expired server conversation is replaced after a rejected message', async () => {
    const h = harness();
    let createCount = 0, messageCount = 0;
    h.setQueuedApi(async (url) => {
        if (url === '/api/conversations') return { conversation_id: 'conversation-' + (++createCount) };
        if (url.endsWith('/messages')) {
            messageCount++;
            if (messageCount === 2) {
                const error = new Error('expired'); error.code = 'conversation_not_found'; throw error;
            }
            return { run_id: 'run-' + messageCount, status: 'queued' };
        }
        if (url.includes('/api/runs/'))
            return { status: 'completed', events: [], result: { task_type: 'chat', reply: '完成' } };
        throw new Error('unexpected request ' + url);
    });
    await h.queued('先发一条', {}, { text: '' }, 0);
    await h.queued('会话失效后重试', {}, { text: '' }, 0);
    assert.equal(createCount, 2);
    assert.equal(h.state.serverConversationId, 'conversation-2');
});

test('refresh resumes polling for an accepted active run', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    const calls = [];
    let runPolls = 0;
    h.setQueuedApi(async (url, body, method) => {
        calls.push({ url, method });
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [{ task_id: 'active-task', role: 'user', content: '从珞珈门到樱顶', seq: 1 }],
            tasks: [],
            active_runs: [{ run_id: 'active-run', task_id: 'active-task', query: '从珞珈门到樱顶', status: 'running' }],
        };
        if (url.includes('/api/runs/active-run?')) {
            runPolls++;
            if (runPolls === 1) return {
                status: 'running', events: [{ seq: 1, event_type: 'node_started',
                    payload: { label: '执行地点检索工具' } }],
            };
            return {
            status: 'completed', task_id: 'active-task', current_task_revision: 1,
            events: [], result: routeResult('restored-route'),
            };
        }
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(h.bubbles.at(-1).text, '');
    assert.equal(h.bubbles.at(-1).isStatus, false);
    assert.equal(h.bubbles.at(-1).isPending, true);
    assert.equal(h.elements.get('chat-run-statuses').hidden, false);
    assert.equal(h.elements.get('chat-run-statuses').children.length, 1);
    await new Promise(resolve => setTimeout(resolve, 950));
    assert.ok(calls.some(call => call.url.includes('/api/runs/active-run?')));
    assert.deepEqual(h.userBubbles, ['从珞珈门到樱顶']);
    assert.equal(h.state.routeStore.current().route_id, 'restored-route');
    assert.equal(h.bubbles.at(-1).text, 'restored-route');
    assert.equal(h.elements.get('chat-run-statuses').hidden, true);
    assert.equal(h.elements.get('chat-run-statuses').children.length, 0);
});

test('browser reload redraws the latest completed route only while its data and road versions match', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    const saved = { ...existingRoute(), route_id: 'route-1', data_version: 'data-v1',
        road_condition_version: 'roads-v1' };
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'route-task', role: 'user', content: '从星湖园到卓尔体育馆', seq: 1 },
                { task_id: 'route-task', role: 'assistant', content: '路线已生成', seq: 2,
                    metadata: { task_type: 'path_planning', source_message_seq: 1,
                        run_id: 'completed-run', route_state: saved } },
            ],
            tasks: [], active_runs: [],
        };
        if (url === '/api/runs/completed-run?conversation_id=server-c1') return {
            status: 'completed', result: { ...routeResult('route-1'), route_state: saved },
        };
        if (url === '/api/road-conditions?version_only=1&include_route_data_version=1') return {
            data_version: 'data-v1', active_event_version: 'roads-v1',
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.rendered.length, 1);
    assert.equal(h.rendered[0].route_state.route_id, 'route-1');
});

test('browser reload does not redraw a completed route after road conditions change', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    const saved = { ...existingRoute(), route_id: 'route-1', data_version: 'data-v1',
        road_condition_version: 'roads-v1' };
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'route-task', role: 'user', content: '从星湖园到卓尔体育馆', seq: 1 },
                { task_id: 'route-task', role: 'assistant', content: '路线已生成', seq: 2,
                    metadata: { task_type: 'path_planning', source_message_seq: 1,
                        run_id: 'completed-run', route_state: saved } },
            ],
            tasks: [], active_runs: [],
        };
        if (url === '/api/runs/completed-run?conversation_id=server-c1') return {
            status: 'completed', result: { ...routeResult('route-1'), route_state: saved },
        };
        if (url === '/api/road-conditions?version_only=1&include_route_data_version=1') return {
            data_version: 'data-v1', active_event_version: 'roads-v2',
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.rendered.length, 0);
    assert.equal(h.state.routeStore.current().route_id, 'route-1');
});

test('browser reload does not redraw a route after the campus data version changes', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    const saved = { ...existingRoute(), route_id: 'route-1', data_version: 'data-v1',
        road_condition_version: 'roads-v1' };
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'route-task', role: 'user', content: '旧路线', seq: 1 },
                { task_id: 'route-task', role: 'assistant', content: '路线已生成', seq: 2,
                    metadata: { task_type: 'path_planning', source_message_seq: 1,
                        run_id: 'completed-run', route_state: saved } },
            ],
            tasks: [], active_runs: [],
        };
        if (url === '/api/runs/completed-run?conversation_id=server-c1') return {
            status: 'completed', result: { ...routeResult('route-1'), route_state: saved },
        };
        if (url === '/api/road-conditions?version_only=1&include_route_data_version=1') return {
            data_version: 'data-v2', active_event_version: 'roads-v1',
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.rendered.length, 0);
});

test('reset while a saved route is loading cannot redraw the old route', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    const runRequest = deferred();
    const saved = { ...existingRoute(), route_id: 'route-1', data_version: 'data-v1',
        road_condition_version: 'roads-v1' };
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'route-task', role: 'user', content: '旧路线', seq: 1 },
                { task_id: 'route-task', role: 'assistant', content: '路线已生成', seq: 2,
                    metadata: { task_type: 'path_planning', source_message_seq: 1,
                        run_id: 'completed-run', route_state: saved } },
            ],
            tasks: [], active_runs: [],
        };
        if (url === '/api/runs/completed-run?conversation_id=server-c1') return runRequest.promise;
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    h.refreshPage();
    runRequest.resolve({ status: 'completed', result: { ...routeResult('route-1'), route_state: saved } });
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.rendered.length, 0);
    assert.equal(h.state.routeStore.current(), null);
});

test('a superseded route in the transcript is not restored as the current route', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'old-task', role: 'user', content: '旧路线', seq: 1 },
                { task_id: 'old-task', role: 'assistant', content: '已取消', seq: 2,
                    metadata: { task_type: 'path_planning', status: 'superseded',
                        run_id: 'old-run', route_state: { ...existingRoute(), route_id: 'old' } } },
            ],
            tasks: [], active_runs: [],
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    assert.equal(h.state.routeStore.current(), null);
    assert.equal(h.rendered.length, 0);
});

test('a restored older run cannot replace a newer route already in the transcript', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async (url) => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'older-task', role: 'user', content: '路线A', seq: 1 },
                { task_id: 'newer-task', role: 'user', content: '路线B', seq: 2 },
                { task_id: 'newer-task', role: 'assistant', content: '新路线', seq: 3,
                    metadata: { task_type: 'path_planning', route_state: { ...existingRoute(), route_id: 'newer-route' } } },
            ],
            tasks: [],
            active_runs: [{ run_id: 'older-run', task_id: 'older-task', query: '路线A', status: 'running' }],
        };
        if (url.includes('/api/runs/older-run?')) return {
            status: 'completed', task_id: 'older-task', current_task_revision: 1,
            events: [], result: routeResult('older-route'),
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.state.routeStore.current().route_id, 'newer-route');
    assert.equal(h.rendered.length, 0);
});

test('an older restored run absent from the capped transcript cannot replace a newer route', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async (url) => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'newer-task', role: 'user', content: '路线B', seq: 48 },
                { task_id: 'newer-task', role: 'assistant', content: '新路线', seq: 49,
                    metadata: { task_type: 'path_planning', route_state: { ...existingRoute(), route_id: 'newer-route' } } },
            ],
            tasks: [],
            active_runs: [{ run_id: 'older-run', task_id: 'older-task', query: '路线A', message_seq: 2, status: 'running' }],
        };
        if (url.includes('/api/runs/older-run?')) return {
            status: 'completed', task_id: 'older-task', current_task_revision: 1,
            events: [], result: routeResult('older-route'),
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.state.routeStore.current().route_id, 'newer-route');
    assert.equal(h.rendered.length, 0);
});

test('an old restored run with a missing transcript message cannot overwrite a route requested later', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    const oldRun = deferred();
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'newer-task', role: 'user', content: '路线B', seq: 48 },
                { task_id: 'newer-task', role: 'assistant', content: '新路线', seq: 49,
                    metadata: { task_type: 'path_planning', source_message_seq: 48,
                        route_state: { ...existingRoute(), route_id: 'newer-route' } } },
            ],
            tasks: [],
            active_runs: [{ run_id: 'older-run', task_id: 'older-task', query: '路线A', message_seq: 2 }],
        };
        if (url.includes('/api/runs/older-run?')) return oldRun.promise;
        throw new Error('unexpected request ' + url);
    });
    h.setApi(async () => routeResult('fresh-route'));
    await h.init();
    await h.submit('从珞珈门到图书馆');
    oldRun.resolve({ status: 'completed', task_id: 'older-task', current_task_revision: 1,
        events: [], result: routeResult('older-route') });
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.state.routeStore.current().route_id, 'fresh-route');
});

test('a late old route answer does not become the latest route after refresh', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'newer-task', role: 'user', content: '路线B', seq: 48 },
                { task_id: 'newer-task', role: 'assistant', content: '新路线', seq: 49,
                    metadata: { task_type: 'path_planning', source_message_seq: 48,
                        route_state: { ...existingRoute(), route_id: 'newer-route' } } },
                { task_id: 'older-task', role: 'assistant', content: '迟到的旧路线', seq: 50,
                    metadata: { task_type: 'path_planning', source_message_seq: 2,
                        route_state: { ...existingRoute(), route_id: 'older-route' } } },
            ],
            tasks: [], active_runs: [],
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    assert.equal(h.state.routeStore.current().route_id, 'newer-route');
    assert.equal(h.state.latestRouteSequence, 48);
});

test('resumed clarification continuation appends its result after the latest user answer', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async (url) => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'same-task', role: 'user', content: '带我去图书馆', seq: 1 },
                { task_id: 'same-task', role: 'assistant', content: '从哪里出发？', seq: 2 },
                { task_id: 'same-task', role: 'user', content: '从樱顶出发', seq: 3 },
            ],
            tasks: [],
            active_runs: [{ run_id: 'continuation-run', task_id: 'same-task', query: '从樱顶出发', status: 'running' }],
        };
        if (url.includes('/api/runs/continuation-run?')) return {
            status: 'completed', task_id: 'same-task', current_task_revision: 2,
            events: [], result: routeResult('continued-route'),
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.deepEqual(Array.from(h.state.conversationHistory, message => message.content), [
        '带我去图书馆', '从哪里出发？', '从樱顶出发', 'continued-route',
    ]);
});

test('restoring a route with a pending candidate selection restores its cards and task revision', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [{ task_id: 'same-task', role: 'user', content: '先去球场再吃饭', seq: 1 }],
            tasks: [], active_runs: [{ run_id: 'running-route', task_id: 'same-task',
                query: '先去球场再吃饭', message_seq: 1, status: 'running' }],
        };
        if (url.includes('/api/runs/running-route?')) return {
            status: 'needs_input', task_id: 'same-task', current_task_revision: 3, events: [],
            result: { ...routeResult('partial-route'), needs_input: true,
                candidates: [{ poi_id: 'poi_001', name: '食堂甲' }] },
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.state.routeStore.current().route_id, 'partial-route');
    assert.equal(h.state.pendingServerTaskId, 'same-task');
    assert.equal(h.state.pendingServerTaskRevision, 3);
    assert.equal(h.candidateRenders.length, 1);
    assert.equal(h.candidateRenders[0].taskId, 'same-task');
    assert.equal(h.candidateRenders[0].revision, 3);
});

test('restoring a route with a clarification restores the question and task revision', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [{ task_id: 'same-task', role: 'user', content: '先去球场再吃饭', seq: 1 }],
            tasks: [], active_runs: [{ run_id: 'running-route', task_id: 'same-task',
                query: '先去球场再吃饭', message_seq: 1, status: 'running' }],
        };
        if (url.includes('/api/runs/running-route?')) return {
            status: 'needs_input', task_id: 'same-task', current_task_revision: 3, events: [],
            result: { ...routeResult('partial-route'), needs_input: true,
                clarify: { question: '下一站怎么去？', options: ['重试', '修改地点'] }, candidates: [] },
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.state.pendingServerTaskId, 'same-task');
    assert.equal(h.state.pendingServerTaskRevision, 3);
    assert.equal(h.state.pendingServerQuestion, '下一站怎么去？');
    assert.equal(h.clarifyRenders.length, 1);
    assert.deepEqual(Array.from(h.clarifyRenders[0].options), ['重试', '修改地点']);
});

test('a restored older route cannot resurrect stale candidate cards after a newer route', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1',
            messages: [
                { task_id: 'newer-task', role: 'user', content: '新路线', seq: 48 },
                { task_id: 'newer-task', role: 'assistant', content: '新路线完成', seq: 49,
                    metadata: { task_type: 'path_planning', source_message_seq: 48,
                        route_state: { ...existingRoute(), route_id: 'newer-route' } } },
            ], tasks: [], active_runs: [{ run_id: 'older-run', task_id: 'older-task',
                query: '旧路线', message_seq: 2, status: 'running' }],
        };
        if (url.includes('/api/runs/older-run?')) return {
            status: 'needs_input', task_id: 'older-task', current_task_revision: 1, events: [],
            result: { ...routeResult('old-route'), needs_input: true,
                candidates: [{ poi_id: 'poi_001', name: '旧食堂' }] },
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(h.state.routeStore.current().route_id, 'newer-route');
    assert.equal(h.candidateRenders.length, 0);
    assert.notEqual(h.state.pendingServerTaskId, 'older-task');
});

for (const kind of ['clarify', 'candidates']) {
    test('a restored old ' + kind + ' cannot replace a newer route task', async () => {
        const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
        h.setQueuedApi(async url => {
            if (url === '/api/conversations/server-c1') return {
                conversation_id: 'server-c1', messages: [
                    { task_id: 'newer-task', role: 'user', content: '新路线', seq: 48 },
                    { task_id: 'newer-task', role: 'assistant', content: '新路线完成', seq: 49,
                        metadata: { task_type: 'path_planning', source_message_seq: 48,
                            route_state: { ...existingRoute(), route_id: 'newer-route' } } },
                ], tasks: [], active_runs: [{ run_id: 'older-run', task_id: 'older-task',
                    query: '旧任务', message_seq: 2, status: 'running' }],
            };
            if (url.includes('/api/runs/older-run?')) return {
                status: 'needs_input', task_id: 'older-task', current_task_revision: 1, events: [],
                result: kind === 'clarify'
                    ? { task_type: 'path_planning', response_kind: 'clarify',
                        clarify: { question: '旧问题？', options: ['旧选项'] } }
                    : { task_type: 'path_planning', response_kind: 'candidates',
                        candidates: [{ poi_id: 'poi_001', name: '旧地点' }] },
            };
            throw new Error('unexpected request ' + url);
        });
        await h.init();
        await new Promise(resolve => setTimeout(resolve, 5));
        assert.equal(h.state.routeStore.current().route_id, 'newer-route');
        assert.notEqual(h.state.pendingServerTaskId, 'older-task');
        assert.equal(h.clarifyRenders.length, 0);
        assert.equal(h.candidateRenders.length, 0);
    });
}

test('a restored selection without source ordering cannot supersede an existing route', async () => {
    const h = harness(new Map([['whu_walker:server_conversation', 'server-c1']]));
    h.setQueuedApi(async url => {
        if (url === '/api/conversations/server-c1') return {
            conversation_id: 'server-c1', messages: [
                { task_id: 'newer-task', role: 'user', content: '新路线', seq: 48 },
                { task_id: 'newer-task', role: 'assistant', content: '新路线完成', seq: 49,
                    metadata: { task_type: 'path_planning', source_message_seq: 48,
                        route_state: { ...existingRoute(), route_id: 'newer-route' } } },
            ], tasks: [], active_runs: [{ run_id: 'unknown-run', task_id: 'unknown-task',
                query: '待选地点', status: 'running' }],
        };
        if (url.includes('/api/runs/unknown-run?')) return {
            status: 'needs_input', task_id: 'unknown-task', current_task_revision: 1, events: [],
            result: { task_type: 'path_planning', response_kind: 'candidates',
                candidates: [{ poi_id: 'poi_001', name: '地点' }] },
        };
        throw new Error('unexpected request ' + url);
    });
    await h.init();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.notEqual(h.state.pendingServerTaskId, 'unknown-task');
    assert.equal(h.candidateRenders.length, 0);
});

test('road-condition popup follows the published action and affected travel modes', () => {
    const h = harness();
    const notice = { type: 'closure', action: 'notice', affected_modes: ['walk'] };
    const slowdown = { type: 'event', action: 'slowdown', affected_modes: ['walk'], cost_multiplier: 1.7 };
    const closure = { type: 'event', action: 'closure', affected_modes: ['bike'] };
    const incomplete = { type: 'event', action: 'closure' };
    const unsupported = { type: 'event', action: 'detour', affected_modes: ['walk'] };

    assert.equal(h.roadConditionEffect(notice, 'walk').status, 'notice');
    assert.equal(h.roadConditionEffect(notice, 'drive').status, 'unaffected');
    assert.equal(h.roadConditionEffect(slowdown, 'walk').costMultiplier, 1.7);
    assert.equal(h.roadConditionEffect(slowdown, 'drive').status, 'unaffected');
    assert.equal(h.roadConditionEffect(closure, 'bike').status, 'blocked');
    assert.equal(h.roadConditionEffect(incomplete, 'drive').status, 'unknown');
    assert.equal(h.roadConditionEffect(unsupported, 'drive').status, 'unknown');
    assert.match(h.roadConditionEffectLabel(notice, 'walk', '步行'), /仅提示，不改变路线/);
    assert.match(h.roadConditionEffectLabel(slowdown, 'walk', '步行'), /规划成本约 ×1\.7/);
    assert.match(h.roadConditionEffectLabel(closure, 'bike', '骑行'), /该路段.*禁止通行/);
    assert.doesNotMatch(h.roadConditionEffectLabel(closure, 'bike', '骑行'), /路线会绕行/);
});

test('road-condition marker style follows the effect on the current travel mode', () => {
    const h = harness();
    const info = h.roadConditionDisplayStyle(
        { type: 'closure', action: 'notice', affected_modes: ['walk'] }, 'walk');
    const closure = h.roadConditionDisplayStyle(
        { type: 'event', action: 'closure', affected_modes: ['bike'] }, 'bike');
    const unaffected = h.roadConditionDisplayStyle(
        { type: 'flooding', action: 'closure', affected_modes: ['drive'] }, 'walk');
    const unknown = h.roadConditionDisplayStyle(
        { type: 'event', action: 'closure' }, 'walk');
    const legacy = h.roadConditionDisplayStyle({ type: 'flooding' }, 'walk');

    assert.deepEqual({ icon: info.icon, color: info.color, label: info.label },
        { icon: 'ℹ️', color: '#2878A8', label: '仅提示' });
    assert.deepEqual({ icon: closure.icon, color: closure.color, label: closure.label },
        { icon: '🚫', color: '#C0392B', label: '封闭' });
    assert.equal(unaffected.label, '本方式不受影响');
    assert.equal(unaffected.color, '#2878A8');
    assert.equal(unknown.label, '影响待核实');
    assert.equal(unknown.color, '#6B7280');
    assert.equal(legacy.icon, '🌊');
    assert.equal(legacy.color, '#2980B9');
});

test('road-condition legend follows the published action and affected travel modes', async () => {
    const h = harness();
    h.state.map = {};
    h.state.travelMode = 'walk';
    h.setRawApi(async () => ({ conditions: [
        { type: 'closure', action: 'notice', affected_modes: ['walk'] },
        { type: 'event', action: 'closure' },
    ] }));

    h.loadRoadConditions(false);
    await Promise.resolve();

    assert.equal(h.context.document.getElementById('legend-closure-item').hidden, true);
    assert.equal(h.context.document.getElementById('legend-slow-item').hidden, true);
    assert.equal(h.context.document.getElementById('legend-info-item').hidden, false);
    assert.equal(h.context.document.getElementById('legend-unknown-item').hidden, false);
});

test('road report submits a deliberate action and only the selected travel modes', async () => {
    const h = harness();
    const get = id => h.context.document.getElementById(id);
    h.state._pickedLng = 114.36;
    h.state._pickedLat = 30.53;
    get('rr-type').value = 'event';
    get('rr-action').value = 'slowdown';
    get('rr-mode-walk').checked = true;
    get('rr-name').value = '步行缓行';
    get('rr-desc').value = '';
    get('rr-start-time').value = '';
    get('rr-end-time').value = '';
    get('rr-cost-multiplier').value = '1.7';
    const sent = [];
    h.setRawApi(async (url, body) => {
        sent.push({ url, body });
        throw new Error('测试中止响应，保留表单');
    });

    await h.submitRoadReport({ preventDefault() {} });

    assert.equal(sent[0].url, '/api/road-conditions');
    assert.equal(sent[0].body.action, 'slowdown');
    assert.deepEqual(Array.from(sent[0].body.affected_modes), ['walk']);
    assert.equal(sent[0].body.cost_multiplier, 1.7);
    assert.equal(Object.hasOwn(sent[0].body, 'blocked_modes'), false);
});

test('road report refuses to publish before the route effect and mode are selected', async () => {
    const h = harness();
    const get = id => h.context.document.getElementById(id);
    h.state._pickedLng = 114.36;
    h.state._pickedLat = 30.53;
    get('rr-name').value = '未选影响';
    get('rr-type').value = 'event';
    get('rr-desc').value = '';
    get('rr-start-time').value = '';
    get('rr-end-time').value = '';
    let requestCount = 0;
    h.setRawApi(async () => { requestCount += 1; return {}; });

    await h.submitRoadReport({ preventDefault() {} });

    assert.equal(requestCount, 0);
    assert.match(get('road-report-hint').textContent, /明确选择仅提示、缓行或封路/);
});

test('unrelated road changes update a server-rechecked route snapshot once without claiming route impact', async () => {
    const h = harness();
    const original = {
        ...existingRoute(), route_id: 'before-road-change',
        road_condition_version: 'roads-old',
        start: { name: '信息学部', lng: 114.35, lat: 30.53 },
        end: { name: '星湖园食堂', lng: 114.36, lat: 30.54 },
        waypoints: [{ name: '桂园操场', lng: 114.355, lat: 30.535 }],
        hard_constraints: { avoid_steps: true },
        strategy: { name: 'shortest', weights: [1, 0, 0] },
    };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original,
        recommended: [[114.35, 30.53], [114.36, 30.54]],
        recommended_edge_ids: [[1, 2, 0], [2, 3, 0]],
        recommended_length_m: 1400,
        route_events: [],
        road_condition_overview: [],
    };
    const notice = h.context.document.getElementById('road-condition-update-notice');
    notice.hidden = true;
    const calls = [];
    h.setRawApi(async (url, body) => {
        calls.push({ url, body });
        if (url === '/api/road-conditions?version_only=1') {
            return { active_event_version: 'roads-new' };
        }
        if (url === '/api/route/replan') {
            return {
                recommended: [[114.35, 30.53], [114.36, 30.54]],
                recommended_edge_ids: [[1, 2, 0], [2, 3, 0]],
                recommended_length_m: 1400,
                route_events: [],
                road_condition_overview: [{ id: 'off-route', road_name: '珞珈山北路', action: 'closure' }],
                route_state: { ...body.route_state, route_id: 'preview', road_condition_version: 'roads-new' },
            };
        }
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();
    await h.checkRoadConditionVersion();

    assert.equal(notice.hidden, false);
    assert.match(notice.textContent, /服务端重核后仍推荐沿用当前路线/);
    assert.doesNotMatch(notice.textContent, /珞珈山北路/);
    const update = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    assert.ok(update);
    assert.equal(update.textContent, '更新路线核验状态');
    assert.equal(calls.filter(call => call.url === '/api/route/replan').length, 1);
    assert.equal(h.state.routeStore.current().route_id, original.route_id);
    await update.onclick();
    assert.equal(h.state.routeStore.current().route_id, 'preview');
});

test('fresh drive-traffic changes produce a route preview that needs user acceptance', async () => {
    const h = harness();
    const original = {
        ...existingRoute(), route_id: 'drive-traffic-route', travel_mode: 'drive',
        road_condition_version: 'roads-same',
        start: { name: '信息学部', lng: 114.35, lat: 30.53 },
        end: { name: '星湖园食堂', lng: 114.36, lat: 30.54 },
    };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original,
        live_traffic: { status: 'ok', condition_version: 'traffic-before' },
        recommended: [[114.35, 30.53], [114.36, 30.54]],
        recommended_edge_ids: [[1, 2, 0]],
        route_events: [], road_condition_overview: [],
    };
    const preview = {
        recommended: [[114.35, 30.53], [114.355, 30.535], [114.36, 30.54]],
        recommended_edge_ids: [[1, 4, 0], [4, 2, 0]],
        recommended_length_m: 1600,
        route_events: [{ id: 'traffic-new', source_label: '高德实时交通态势' }],
        live_traffic: { status: 'ok', condition_version: 'traffic-after' },
        route_state: { ...original, route_id: 'drive-traffic-preview' },
    };
    const currentPreview = {
        ...preview,
        recommended: [[114.35, 30.53], [114.357, 30.538], [114.36, 30.54]],
        recommended_edge_ids: [[1, 5, 0], [5, 2, 0]],
        live_traffic: { status: 'ok', condition_version: 'traffic-latest' },
        route_state: { ...original, route_id: 'drive-traffic-latest-preview' },
    };
    const calls = [];
    let versionReads = 0;
    let routeReads = 0;
    h.setRawApi(async (url, body) => {
        calls.push({ url, body });
        if (url === '/api/road-conditions?version_only=1&include_live_traffic=1') {
            versionReads += 1;
            return {
                active_event_version: 'roads-same',
                live_traffic_status: 'ok',
                live_traffic_version: versionReads === 1 ? 'traffic-after' : 'traffic-latest',
            };
        }
        if (url === '/api/route/replan') {
            routeReads += 1;
            return routeReads === 1 ? preview : currentPreview;
        }
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();

    const notice = h.context.document.getElementById('road-condition-update-notice');
    assert.equal(notice.hidden, false);
    assert.equal(h.state.routeStore.current().route_id, original.route_id);
    assert.equal(routeReads, 1);
    const accept = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    assert.ok(accept);
    await accept.onclick();
    assert.equal(h.state.routeStore.current().route_id, original.route_id);
    assert.equal(routeReads, 2);
    const freshAccept = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    assert.ok(freshAccept);
    await freshAccept.onclick();
    assert.equal(h.state.routeStore.current().route_id, 'drive-traffic-latest-preview');
    assert.equal(h.state.latestRoute, currentPreview);
});

test('multimodal route polling includes traffic when a remaining leg uses driving', async () => {
    const h = harness();
    const route = {
        ...existingRoute(), route_id: 'multimodal-traffic-route',
        route_kind: 'multimodal', travel_mode: 'walk',
        legs: [
            { end: { name: '校门', type: 'poi' }, travel_mode: 'walk' },
            { end: { name: '目的地', type: 'poi' }, travel_mode: 'drive' },
        ],
        road_condition_version: 'roads-same',
    };
    h.state.routeStore.replace(route);
    h.state.latestRoute = {
        route_state: route, live_traffic: { condition_version: 'traffic-same' },
        recommended: [[1, 2]], route_events: [],
    };
    const calls = [];
    h.setRawApi(async url => {
        calls.push(url);
        if (url === '/api/road-conditions?version_only=1&include_live_traffic=1') {
            return {
                active_event_version: 'roads-same',
                live_traffic_status: 'ok', live_traffic_version: 'traffic-same',
            };
        }
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();

    assert.deepEqual(calls, ['/api/road-conditions?version_only=1&include_live_traffic=1']);
});

test('an unrelated event-version update refreshes server state without restoring old branch credentials', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'unrelated-event-source',
        road_condition_version: 'roads-old', data_version: 'graph-current' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original,
        recommended: [[114.35, 30.53], [114.36, 30.54]],
        recommended_edge_ids: [[1, 2, 0]],
        route_events: [],
        conditional_execution_policy: { status: 'ready', branch_tokens: { verified_open: 'old-token' } },
    };
    const refreshed = {
        route_state: { ...original, route_id: 'server-rechecked-route', road_condition_version: 'roads-new' },
        recommended: [[114.35, 30.53], [114.36, 30.54]],
        recommended_edge_ids: [[1, 2, 0]],
        route_events: [],
    };
    const calls = [];
    h.setRawApi(async (url, body) => {
        calls.push({ url, body });
        if (url === '/api/road-conditions?version_only=1&include_route_data_version=1') {
            return { active_event_version: 'roads-new', data_version: 'graph-current' };
        }
        if (url === '/api/route/replan') return refreshed;
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();
    await h.checkRoadConditionVersion();

    const notice = h.context.document.getElementById('road-condition-update-notice');
    assert.match(notice.textContent, /服务端重核后仍推荐沿用当前路线/);
    const update = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    assert.ok(update);
    assert.equal(update.textContent, '更新路线核验状态');
    assert.equal(h.state.routeStore.current().route_id, 'unrelated-event-source');
    assert.equal(calls.filter(call => call.url === '/api/route/replan').length, 1);

    await update.onclick();
    assert.equal(h.state.routeStore.current().route_id, 'server-rechecked-route');
    assert.equal(h.state.latestRoute.conditional_execution_policy, undefined);
    assert.equal(h.state.conditionalRouteStale, null);
});

test('route-data version changes disable old-snapshot reuse and request a new route from current position', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'old-graph-route',
        road_condition_version: 'roads-same', data_version: 'graph-old' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = { route_state: original, recommended: [[1, 2], [2, 3]],
        recommended_edge_ids: [[1, 2, 0]], route_events: [] };
    const calls = [];
    h.setRawApi(async url => {
        calls.push(url);
        if (url === '/api/road-conditions?version_only=1&include_route_data_version=1') {
            return { active_event_version: 'roads-same', data_version: 'graph-new' };
        }
        throw new Error('an old graph route must not be sent to replan');
    });

    await h.checkRoadConditionVersion();

    const notice = h.context.document.getElementById('road-condition-update-notice');
    assert.match(notice.textContent, /路网数据已更新/);
    assert.match(notice.textContent, /当前路线状态待确认/);
    assert.equal(notice.children.length, 0);
    assert.deepEqual(calls, ['/api/road-conditions?version_only=1&include_route_data_version=1']);
    assert.equal(h.state.routeStore.current().route_id, 'old-graph-route');
});

test('drive traffic soft-cost updates can refresh an unchanged route snapshot', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'drive-same-path', travel_mode: 'drive',
        road_condition_version: 'roads-same', data_version: 'graph-current' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = { route_state: original,
        live_traffic: { status: 'ok', condition_version: 'traffic-before' },
        recommended: [[114.35, 30.53], [114.36, 30.54]],
        recommended_edge_ids: [[1, 2, 0]], route_events: [] };
    let reads = 0;
    const refreshed = {
        route_state: { ...original, route_id: 'drive-rechecked-route' },
        live_traffic: { status: 'ok', condition_version: 'traffic-after' },
        recommended: [[114.35, 30.53], [114.36, 30.54]],
        recommended_edge_ids: [[1, 2, 0]], route_events: [],
    };
    h.setRawApi(async (url) => {
        if (url === '/api/road-conditions?version_only=1&include_route_data_version=1&include_live_traffic=1') {
            reads += 1;
            return { active_event_version: 'roads-same', data_version: 'graph-current',
                live_traffic_status: 'ok', live_traffic_version: 'traffic-after' };
        }
        if (url === '/api/route/replan') return refreshed;
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();
    const notice = h.context.document.getElementById('road-condition-update-notice');
    assert.match(notice.textContent, /服务端重核后仍推荐沿用当前路线/);
    const accept = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    await accept.onclick();
    assert.equal(reads, 2);
    assert.equal(h.state.routeStore.current().route_id, 'drive-rechecked-route');
    assert.equal(h.state.latestRoute.live_traffic.condition_version, 'traffic-after');
});

test('stale drive traffic data blocks cached conditional choices without treating it as a closure', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'drive-stale-soft-cost', travel_mode: 'drive',
        road_condition_version: 'roads-same', data_version: 'graph-current' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original,
        live_traffic: { status: 'ok', condition_version: 'traffic-before' },
        recommended: [[114.35, 30.53], [114.36, 30.54]], route_events: [],
        conditional_execution_policy: { status: 'ready', fallback_label: '保底路线',
            route_options: { '保底路线': {} }, branches: [] },
    };
    const calls = [];
    h.setRawApi(async url => {
        calls.push(url);
        if (url === '/api/road-conditions?version_only=1&include_route_data_version=1&include_live_traffic=1') {
            return { active_event_version: 'roads-same', data_version: 'graph-current',
                live_traffic_status: 'stale' };
        }
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();

    const notice = h.context.document.getElementById('road-condition-update-notice');
    assert.match(notice.textContent, /交通状态未知/);
    assert.match(notice.textContent, /不代表道路畅通或封闭/);
    assert.equal(h.state.roadConditionMonitorHadError, true);
    assert.equal(h.elements.get('conditional-route-card').hidden, true);
    assert.equal(h.state.roadConditionPendingPreview, null);
    assert.deepEqual(calls, [
        '/api/road-conditions?version_only=1&include_route_data_version=1&include_live_traffic=1',
    ]);
});

test('walking route checks do not request or inherit motor-traffic status', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'walking-no-traffic', travel_mode: 'walk',
        road_condition_version: 'roads-same', data_version: 'graph-current' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = { route_state: original, recommended: [[1, 2], [2, 3]], route_events: [] };
    const calls = [];
    h.setRawApi(async url => {
        calls.push(url);
        if (url === '/api/road-conditions?version_only=1&include_route_data_version=1') {
            return { active_event_version: 'roads-same', data_version: 'graph-current',
                live_traffic_status: 'stale' };
        }
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();

    assert.deepEqual(calls, ['/api/road-conditions?version_only=1&include_route_data_version=1']);
    assert.equal(h.state.conditionalRouteStale, null);
    assert.equal(h.context.document.getElementById('road-condition-update-notice').hidden, true);
});

test('a drive preview is discarded if the provider state changes during route search', async () => {
    const h = harness();
    const original = {
        ...existingRoute(), route_id: 'drive-traffic-race', travel_mode: 'drive',
        road_condition_version: 'roads-same',
    };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original,
        live_traffic: { condition_version: 'traffic-before' },
        recommended: [[1, 2]], recommended_edge_ids: [[1, 2, 0]], route_events: [],
    };
    h.context.document.getElementById('road-condition-update-notice').hidden = true;
    let versionReads = 0;
    let routeReads = 0;
    h.setRawApi(async url => {
        if (url === '/api/road-conditions?version_only=1&include_live_traffic=1') {
            versionReads += 1;
            return {
                active_event_version: 'roads-same',
                live_traffic_version: versionReads === 1 ? 'traffic-observed' : 'traffic-current',
            };
        }
        if (url === '/api/route/replan') {
            routeReads += 1;
            return {
                recommended: routeReads === 1 ? [[1, 3], [3, 2]] : [[1, 4], [4, 2]],
                recommended_edge_ids: routeReads === 1 ? [[1, 3, 0], [3, 2, 0]] : [[1, 4, 0], [4, 2, 0]],
                route_events: [{ id: 'traffic-' + routeReads, source_label: '高德实时交通态势' }],
                live_traffic: { condition_version: 'traffic-current' },
                route_state: { ...original, route_id: 'traffic-preview-' + routeReads },
            };
        }
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();

    assert.equal(versionReads, 1);
    assert.equal(routeReads, 1);
    assert.equal(h.state.roadConditionPendingPreview, null);
    assert.equal(h.context.document.getElementById('road-condition-update-notice').hidden, true,
        JSON.stringify({ versionReads, routeReads, pending: h.state.roadConditionPendingPreview }));

    await h.checkRoadConditionVersion();

    assert.equal(versionReads, 2);
    assert.equal(routeReads, 2);
    assert.equal(h.state.routeStore.current().route_id, original.route_id);
    assert.equal(h.state.roadConditionPendingPreview.result.route_state.route_id, 'traffic-preview-2');
    assert.equal(h.state.roadConditionPendingPreview.result.live_traffic.condition_version, 'traffic-current');
});

test('an affected route shows a preview and adopts it only after the user accepts', async () => {
    const h = harness();
    const original = {
        ...existingRoute(), route_id: 'before-road-change', road_condition_version: 'roads-old',
        start: { name: '信息学部', lng: 114.35, lat: 30.53 },
        end: { name: '星湖园食堂', lng: 114.36, lat: 30.54 },
        waypoints: [{ name: '桂园操场', lng: 114.355, lat: 30.535 }],
        hard_constraints: { avoid_steps: true },
        strategy: { name: 'shortest', weights: [1, 0, 0] },
    };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original,
        recommended: [[114.35, 30.53], [114.36, 30.54]],
        recommended_edge_ids: [[1, 2, 0], [2, 3, 0]],
        recommended_length_m: 1400,
        route_events: [],
        road_condition_overview: [],
    };
    const notice = h.context.document.getElementById('road-condition-update-notice');
    const preview = {
        recommended: [[1, 4], [4, 3]],
        recommended_edge_ids: [[1, 4, 0], [4, 3, 0]],
        recommended_length_m: 1220,
        distance_m: 1220,
        route_events: [],
        road_condition_overview: [{ id: 'closure-1', road_name: '樱花大道', action: 'closure' }],
        route_state: { ...original, route_id: 'preview', road_condition_version: 'roads-new' },
    };
    const calls = [];
    h.setRawApi(async (url, body) => {
        calls.push({ url, body });
        if (url === '/api/road-conditions?version_only=1') return { active_event_version: 'roads-new' };
        if (url === '/api/route/replan') return preview;
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();

    assert.equal(notice.hidden, false);
    assert.match(notice.textContent, /樱花大道/);
    assert.match(notice.textContent, /1\.2 公里/);
    assert.match(notice.textContent, /1\.4 公里/);
    assert.equal(h.state.routeStore.current().route_id, original.route_id);
    assert.deepEqual(h.state.latestRoute.recommended_edge_ids, [[1, 2, 0], [2, 3, 0]]);
    assert.deepEqual(calls[1].body.route_state.waypoints, original.waypoints);
    assert.deepEqual(calls[1].body.route_state.hard_constraints, original.hard_constraints);

    const accept = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    assert.ok(accept);
    await accept.onclick();

    assert.equal(h.state.routeStore.current().route_id, 'preview');
    assert.equal(h.state.latestRoute, preview);
    assert.equal(h.rendered.at(-1), preview);
    assert.equal(notice.hidden, true);
    assert.equal(calls.filter(call => call.url === '/api/route/replan').length, 1);
});

test('an active navigation previews from fresh GPS and keeps unvisited stops in the route state', async () => {
    const h = harness();
    const original = {
        ...existingRoute(), route_id: 'navigating-route', road_condition_version: 'roads-old',
        waypoints: [{ name: '未到途经点', poi_id: 'poi-via' }],
        hard_constraints: { avoid_steps: true },
    };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original,
        recommended: [[1, 2], [2, 3]],
        recommended_edge_ids: [[1, 2, 0], [2, 3, 0]],
        recommended_length_m: 1400,
        route_events: [], road_condition_overview: [],
    };
    const navigationProgress = {
        start: { type: 'coord', coordinates: { lng: 114.357, lat: 30.537 }, name: '我的位置' },
        completed_via_count: 0,
        current_leg_index: 0,
    };
    h.context.window.WhuWalkerNavigation = {
        isActive: () => true,
        getReplanProgress: () => navigationProgress,
    };
    const preview = {
        recommended: [[1.5, 2.5], [2.5, 3.5]],
        recommended_edge_ids: [[1, 4, 0], [4, 3, 0]],
        recommended_length_m: 1220, route_events: [],
        route_state: { ...original, route_id: 'nav-preview', road_condition_version: 'roads-new' },
    };
    const calls = [];
    h.setRawApi(async (url, body) => {
        calls.push({ url, body });
        if (url === '/api/road-conditions?version_only=1') return { active_event_version: 'roads-new' };
        if (url === '/api/route/replan') return preview;
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();

    const request = calls.find(call => call.url === '/api/route/replan').body;
    assert.deepEqual(request.change.navigation_progress.start.coordinates, { lng: 114.357, lat: 30.537 });
    assert.equal(request.change.navigation_progress.completed_via_count, 0);
    assert.deepEqual(request.route_state.waypoints, original.waypoints);
    assert.deepEqual(request.route_state.hard_constraints, original.hard_constraints);
    assert.equal(h.state.routeStore.current().route_id, 'navigating-route');

    const notice = h.context.document.getElementById('road-condition-update-notice');
    const oldAccept = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    navigationProgress.start.coordinates.lng += 0.0003; // 超过 20 米，预览起点已落后于导航位置。
    await oldAccept.onclick();

    assert.equal(h.state.routeStore.current().route_id, 'navigating-route');
    assert.equal(calls.filter(call => call.url === '/api/route/replan').length, 2);
    const freshAccept = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    await freshAccept.onclick();
    assert.equal(h.state.routeStore.current().route_id, 'nav-preview');
});

test('a preview from navigation progress refreshes as a full route if navigation ends before acceptance', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'navigation-ended-route', road_condition_version: 'roads-old' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original, recommended: [[1, 2], [2, 3]],
        recommended_edge_ids: [[1, 2, 0], [2, 3, 0]], route_events: [],
    };
    let active = true;
    const progress = {
        start: { type: 'coord', coordinates: { lng: 114.357, lat: 30.537 }, name: '我的位置' },
        completed_via_count: 0,
        current_leg_index: 0,
    };
    h.context.window.WhuWalkerNavigation = {
        isActive: () => active,
        getReplanProgress: () => progress,
    };
    const calls = [];
    h.setRawApi(async (url, body) => {
        if (url === '/api/road-conditions?version_only=1') return { active_event_version: 'roads-new' };
        if (url === '/api/route/replan') {
            calls.push(body);
            const number = calls.length;
            return {
                recommended: number === 1 ? [[4, 5], [5, 6]] : [[7, 8], [8, 9]],
                recommended_edge_ids: number === 1 ? [[1, 4, 0], [4, 3, 0]] : [[1, 5, 0], [5, 3, 0]],
                recommended_length_m: number === 1 ? 1200 : 1300,
                route_events: [{ id: 'closure-' + number, road_name: '樱花大道', action: 'closure' }],
                route_state: { ...body.route_state, route_id: 'navigation-preview-' + number,
                    road_condition_version: 'roads-new' },
            };
        }
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();
    const notice = h.context.document.getElementById('road-condition-update-notice');
    const accept = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    active = false;
    await accept.onclick();

    assert.equal(calls.length, 2);
    assert.ok(calls[0].change.navigation_progress);
    assert.equal(calls[1].change.refresh_road_conditions, true);
    assert.equal(Object.keys(calls[1].change).length, 1);
    assert.equal(h.state.routeStore.current().route_id, original.route_id);
    assert.equal(h.state.roadConditionPendingPreview.result.route_state.route_id, 'navigation-preview-2');
});

test('accepting a stale road preview refreshes it before changing the route', async () => {
    const h = harness();
    const original = {
        ...existingRoute(), route_id: 'stale-preview-source', road_condition_version: 'roads-old',
    };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original, recommended: [[114.35, 30.53], [114.36, 30.54]],
        recommended_edge_ids: [[1, 2, 0], [2, 3, 0]], route_events: [],
    };
    let version = 'roads-new';
    let previewCount = 0;
    h.setRawApi(async (url, body) => {
        if (url === '/api/road-conditions?version_only=1') return { active_event_version: version };
        if (url === '/api/route/replan') {
            previewCount += 1;
            return {
                recommended: [[previewCount, 1], [previewCount, 2]],
                recommended_edge_ids: [[previewCount, 4, 0], [4, 3, 0]],
                recommended_length_m: 1200 + previewCount * 10,
                route_events: [],
                road_condition_overview: [{ id: 'changed-road', road_name: '樱花大道', action: 'closure' }],
                route_state: {
                    ...body.route_state,
                    route_id: 'preview-' + previewCount,
                    road_condition_version: version,
                },
            };
        }
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();
    const notice = h.context.document.getElementById('road-condition-update-notice');
    const staleAccept = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    assert.ok(staleAccept);
    version = 'roads-newer';
    await staleAccept.onclick();

    assert.equal(h.state.routeStore.current().route_id, original.route_id);
    assert.equal(previewCount, 2);
    assert.equal(h.state.roadConditionPendingPreview.version, 'roads-newer');
    const freshAccept = notice.children.find(child => child.dataset.action === 'accept-road-condition-preview');
    await freshAccept.onclick();

    assert.equal(h.state.routeStore.current().route_id, 'preview-2');
    assert.equal(h.state.routeStore.current().road_condition_version, 'roads-newer');
});

test('a failed road-change replan keeps the current route and offers a retry', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'still-usable', road_condition_version: 'roads-old' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original, recommended: [[1, 2], [2, 3]],
        recommended_edge_ids: [[1, 2, 0], [2, 3, 0]], route_events: [],
    };
    h.setRawApi(async url => {
        if (url === '/api/road-conditions?version_only=1') return { active_event_version: 'roads-new' };
        if (url === '/api/route/replan') throw Object.assign(new Error('no path'), { code: 'route_not_found' });
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();

    const notice = h.context.document.getElementById('road-condition-update-notice');
    assert.equal(h.state.routeStore.current().route_id, 'still-usable');
    assert.match(notice.textContent, /当前路线状态待确认/);
    assert.match(notice.textContent, /请勿继续进入可能受影响的路段/);
    assert.equal(notice.children[0].dataset.action, 'retry-road-condition-preview');
});

test('a temporary road-change replan error tells the user and retry can produce a preview', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'temporary-error-route', road_condition_version: 'roads-old' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original, recommended: [[1, 2], [2, 3]],
        recommended_edge_ids: [[1, 2, 0], [2, 3, 0]], route_events: [],
    };
    const notice = h.context.document.getElementById('road-condition-update-notice');
    let replanCount = 0;
    const preview = {
        recommended: [[1, 4], [4, 3]],
        recommended_edge_ids: [[1, 4, 0], [4, 3, 0]],
        recommended_length_m: 1200,
        route_events: [{ id: 'new-closure', road_name: '樱花大道', action: 'closure' }],
        route_state: { ...original, route_id: 'temporary-preview', road_condition_version: 'roads-new' },
    };
    h.setRawApi(async url => {
        if (url === '/api/road-conditions?version_only=1') return { active_event_version: 'roads-new' };
        if (url === '/api/route/replan') {
            replanCount += 1;
            if (replanCount === 1) throw Object.assign(new Error('temporary server error'), { code: 'internal_error' });
            return preview;
        }
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();

    assert.equal(h.state.routeStore.current().route_id, original.route_id);
    assert.equal(notice.hidden, false);
    assert.match(notice.textContent, /暂时无法核验最新路况/);
    const retry = notice.children.find(child => child.dataset.action === 'retry-road-condition-preview');
    assert.ok(retry);
    await retry.onclick();

    assert.equal(replanCount, 2);
    assert.equal(h.state.routeStore.current().route_id, original.route_id);
    assert.match(notice.textContent, /樱花大道/);
    assert.ok(notice.children.find(child => child.dataset.action === 'accept-road-condition-preview'));
});

test('a road-condition version check error keeps the current route and offers a retry', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'version-check-error-route', road_condition_version: 'roads-old' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original, recommended: [[1, 2], [2, 3]],
        recommended_edge_ids: [[1, 2, 0], [2, 3, 0]], route_events: [],
    };
    const notice = h.context.document.getElementById('road-condition-update-notice');
    h.setRawApi(async url => {
        if (url === '/api/road-conditions?version_only=1') throw new Error('offline');
        throw new Error('unexpected request ' + url);
    });

    await h.checkRoadConditionVersion();

    assert.equal(h.state.routeStore.current().route_id, original.route_id);
    assert.equal(notice.hidden, false);
    assert.match(notice.textContent, /暂时无法查询最新路况/);
    assert.equal(notice.children[0].dataset.action, 'retry-road-condition-preview');
});

test('road version monitoring pauses while hidden and ignores a late response until visible again', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'monitor-route', road_condition_version: 'roads-old' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = {
        route_state: original,
        recommended: [[1, 2], [2, 3]],
        recommended_edge_ids: [[1, 2, 0]],
        route_events: [],
    };
    let resolveFirst;
    let signalFirstRead;
    let signalSecondRead;
    const firstRead = new Promise(resolve => { signalFirstRead = resolve; });
    const secondRead = new Promise(resolve => { signalSecondRead = resolve; });
    const calls = [];
    h.setRawApi(async url => {
        calls.push(url);
        if (url !== '/api/road-conditions?version_only=1') throw new Error('unexpected request ' + url);
        if (calls.length === 1) {
            signalFirstRead();
            return new Promise(resolve => { resolveFirst = resolve; });
        }
        signalSecondRead();
        return { active_event_version: 'roads-old' };
    });

    try {
        h.startRoadConditionVersionMonitor();
        await firstRead;
        assert.equal(calls.length, 1);
        h.context.document.visibilityState = 'hidden';
        h.dispatchDocument('visibilitychange');
        resolveFirst({ active_event_version: 'roads-new' });
        await new Promise(resolve => setImmediate(resolve));

        assert.equal(calls.filter(url => url === '/api/route/replan').length, 0);
        assert.equal(h.state.routeStore.current().route_id, 'monitor-route');

        h.context.document.visibilityState = 'visible';
        h.dispatchWindow('pageshow');
        await secondRead;
        assert.equal(calls.length, 2);
        assert.equal(h.state.routeStore.current().route_id, 'monitor-route');
    } finally {
        if (typeof h.stopRoadConditionVersionMonitor === 'function') h.stopRoadConditionVersionMonitor();
        else if (h.state.roadConditionMonitorTimer) clearInterval(h.state.roadConditionMonitorTimer);
    }
});

test('late route previews are discarded, retried after resume, and never overlap route requests', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'late-preview-route', road_condition_version: 'roads-old' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = { route_state: original, recommended: [[1, 2], [2, 3]],
        recommended_edge_ids: [[1, 2, 0]], route_events: [] };
    let resolveFirstPreview;
    let signalFirstRoute;
    let signalSecondRoute;
    let signalFirstVersion;
    let signalSecondVersion;
    const firstRouteStarted = new Promise(resolve => { signalFirstRoute = resolve; });
    const secondRouteStarted = new Promise(resolve => { signalSecondRoute = resolve; });
    const firstVersionRead = new Promise(resolve => { signalFirstVersion = resolve; });
    const secondVersionRead = new Promise(resolve => { signalSecondVersion = resolve; });
    let versionReads = 0, routeReads = 0, inFlight = 0, maxInFlight = 0;
    const preview = number => ({
        route_state: { ...original, route_id: 'late-preview-' + number, road_condition_version: 'roads-new' },
        recommended: [[1, number + 3], [number + 3, 3]],
        recommended_edge_ids: [[1, number + 3, 0], [number + 3, 3, 0]],
        route_events: [{ id: 'changed-' + number, road_name: '待核路段', action: 'notice' }],
    });
    h.setRawApi(async url => {
        if (url === '/api/road-conditions?version_only=1') {
            versionReads += 1;
            (versionReads === 1 ? signalFirstVersion : signalSecondVersion)();
            return { active_event_version: 'roads-new' };
        }
        if (url === '/api/route/replan') {
            routeReads += 1;
            (routeReads === 1 ? signalFirstRoute : signalSecondRoute)();
            inFlight += 1;
            maxInFlight = Math.max(maxInFlight, inFlight);
            if (routeReads === 1) {
                return new Promise(resolve => { resolveFirstPreview = value => { inFlight -= 1; resolve(value); }; });
            }
            inFlight -= 1;
            return preview(routeReads);
        }
        throw new Error('unexpected request ' + url);
    });

    try {
        h.startRoadConditionVersionMonitor();
        await firstVersionRead;
        await firstRouteStarted;
        assert.equal(routeReads, 1);
        h.context.document.visibilityState = 'hidden';
        h.dispatchDocument('visibilitychange');
        h.dispatchWindow('pagehide');
        resolveFirstPreview(preview(1));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(h.state.routeStore.current().route_id, 'late-preview-route');
        assert.equal(h.state.roadConditionPendingPreview, null);

        h.context.document.visibilityState = 'visible';
        h.dispatchWindow('pageshow');
        await secondVersionRead;
        await secondRouteStarted;
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(routeReads, 2, JSON.stringify({ routeReads, versionReads,
            inFlight: h.state.roadConditionMonitorInFlight,
            stale: h.state.conditionalRouteStale,
            previewKey: h.state.roadConditionMonitorLastPreviewKey,
            timerSet: h.state.roadConditionMonitorTimer != null }));
        assert.equal(versionReads, 2);
        assert.equal(maxInFlight, 1);
        assert.equal(h.state.routeStore.current().route_id, 'late-preview-route');
        assert.equal(h.state.roadConditionPendingPreview.result.route_state.route_id, 'late-preview-2');
    } finally {
        if (typeof h.stopRoadConditionVersionMonitor === 'function') h.stopRoadConditionVersionMonitor();
        else if (h.state.roadConditionMonitorTimer) clearInterval(h.state.roadConditionMonitorTimer);
    }
});

test('unreliable navigation position keeps route state unverified and deduplicates voice warning', async () => {
    const h = harness();
    const original = { ...existingRoute(), route_id: 'no-fix-route', road_condition_version: 'roads-old' };
    h.state.routeStore.replace(original);
    h.state.latestRoute = { route_state: original, recommended: [[1, 2], [2, 3]],
        recommended_edge_ids: [[1, 2, 0]], route_events: [] };
    h.context.window.WhuWalkerNavigation = { isActive: () => true, getReplanProgress: () => null };
    const spoken = [];
    h.context.window.WhuWalkerVoiceOutput = { speak: (message, options) => spoken.push({ message, options }) };
    let replans = 0;
    h.setRawApi(async url => {
        if (url === '/api/road-conditions?version_only=1') return { active_event_version: 'roads-new' };
        if (url === '/api/route/replan') replans += 1;
        throw new Error('unreliable GPS must block route replan');
    });

    await h.checkRoadConditionVersion();
    await h.checkRoadConditionVersion();

    const notice = h.context.document.getElementById('road-condition-update-notice');
    assert.match(notice.textContent, /定位不新鲜/);
    assert.match(notice.textContent, /当前路线状态待确认/);
    assert.match(notice.textContent, /请勿继续进入可能受影响的路段/);
    assert.equal(replans, 0);
    assert.equal(spoken.length, 1);
    assert.equal(spoken[0].options.priority, 'high');
    assert.equal(h.state.routeStore.current().route_id, 'no-fix-route');
});

test('route with next-stage place choices keeps the same task open', async () => {
    const h = harness();
    const reply = { ...routeResult('stage-one'), needs_input: true,
        _task_id: 'task-composite', _task_revision: 3,
        clarify: { question: 'Choose a meal place', options: [] },
        candidates: [{ poi_id: 'poi_310', name: 'Canteen' }],
    };
    h.setApi(async () => reply);
    await h.submit('first place');
    assert.equal(h.rendered.length, 1);
    assert.equal(h.candidateRenders.length, 1);
    assert.equal(h.candidateRenders[0].taskId, 'task-composite');
    assert.equal(h.state.pendingServerTaskId, 'task-composite');
    assert.equal(h.state.pendingServerTaskRevision, 3);
});

test('a rejected older pending route does not render its candidate cards', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'newer-task';
    h.state.pendingServerTaskRevision = 8;
    h.state.pendingServerTaskTurnId = 5;
    h.setApi(async () => ({ ...routeResult('older-partial'), needs_input: true,
        _task_id: 'older-task', _task_revision: 1,
        clarify: { question: '请选择地点', options: [] },
        candidates: [{ poi_id: 'poi_310', name: '旧候选' }],
    }));
    await h.submit('旧任务');
    assert.equal(h.candidateRenders.length, 0);
    assert.equal(h.rendered.length, 0);
    assert.equal(h.state.pendingServerTaskId, 'newer-task');
    assert.equal(h.state.pendingServerTaskRevision, 8);
});

test('a rejected older candidate result does not render stale cards', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'newer-task';
    h.state.pendingServerTaskRevision = 8;
    h.state.pendingServerTaskTurnId = 5;
    h.setApi(async () => ({ task_type: 'path_planning', response_kind: 'candidates',
        _task_id: 'older-task', _task_revision: 1,
        candidates: [{ poi_id: 'poi_310', name: '旧候选' }], message: '请选择地点' }));
    await h.submit('旧任务');
    assert.equal(h.candidateRenders.length, 0);
    assert.equal(h.state.pendingServerTaskId, 'newer-task');
    assert.match(h.bubbles.at(-1).text, /过期/);
});
test('local conversation history does not claim an unseen candidate list was displayed', async () => {
    const h = harness();
    h.setApi(async () => ({ task_type: 'path_planning', response_kind: 'candidates',
        _task_id: 'food-task', _task_revision: 1, message: '附近找到候选。', explanation: '未展示的解释。',
        candidates: Array.from({ length: 8 }, (_, i) => ({ poi_id: 'p' + i, name: '候选' + i })) }));

    await h.submit('总图附近吃饭');

    assert.equal(h.state.conversationHistory.at(-1).content, '附近找到候选。');
});
test('repeated dining rotation requires a new search with stable unique IDs', () => {
    const h = harness();
    const candidates = Array.from({ length: 5 }, (_, i) => ({
        poi_id: 'p' + i, subcategory: 'restaurant', distance_m: i * 100,
    }));
    const options = { query: '总图附近干饭', newSearch: true };
    assert.ok(h.repeatDiningSearchKey(candidates, options, 4));
    assert.equal(h.repeatDiningSearchKey(candidates, { ...options, newSearch: false }, 4), null);
    assert.equal(h.repeatDiningSearchKey(candidates, { ...options, query: '总图最近的餐厅' }, 4), null);
    for (const query of ['总图附近吃饭，按距离排序', '总图附近吃饭，从近到远',
                         '总图附近吃饭，距离优先', '总图附近吃饭，越近越好']) {
        assert.equal(h.repeatDiningSearchKey(candidates, { ...options, query }, 4), null);
    }
    assert.equal(h.repeatDiningSearchKey(candidates.map((p, i) => i ? p : { ...p, poi_id: '' }), options, 4), null);
    assert.equal(h.repeatDiningSearchKey(candidates.map((p, i) => i ? p : { ...p, poi_id: 'p1' }), options, 4), null);
    assert.equal(h.repeatDiningSearchKey(candidates.slice(0, 4), options, 4), null);
});

test('a rejected older clarification does not show stale options', async () => {
    const h = harness();
    h.state.pendingServerTaskId = 'newer-task';
    h.state.pendingServerTaskRevision = 8;
    h.state.pendingServerTaskTurnId = 5;
    h.setApi(async () => ({ task_type: 'path_planning', response_kind: 'clarify',
        _task_id: 'older-task', _task_revision: 1,
        clarify: { question: '旧问题？', options: ['旧选项'] } }));
    await h.submit('旧任务');
    assert.equal(h.clarifyRenders.length, 0);
    assert.equal(h.state.pendingServerTaskId, 'newer-task');
    assert.match(h.bubbles.at(-1).text, /过期/);
});

test('POI focus escapes the POI name in its map marker label', () => {
    const h = harness();
    // The harness document has no DOM, so give escapeHtml a minimal textContent→innerHTML
    // transform to verify the marker label in this VM environment.
    h.context.document.createElement = () => {
        const el = { _text: '' };
        Object.defineProperties(el, {
            textContent: {
                get() { return this._text; },
                set(value) { this._text = value; },
            },
            innerHTML: {
                get() {
                    return String(this._text).replace(/[&<>"']/g, c =>
                        ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
                },
            },
        });
        return el;
    };
    const htmls = [];
    h.state.map = { setView() {}, removeLayer() {} };
    h.context.L = {
        divIcon: options => options,
        marker: (latlng, options) => {
            const marker = { latlng, options, addTo() { return this; } };
            htmls.push(options.icon.html);
            return marker;
        },
    };

    h.focus({ name: '<img src=x onerror=alert(1)>', lng: 114.3, lat: 30.5 });

    assert.equal(htmls[0],
        '<div class="whu-map-pill whu-map-pill-poi">&lt;img src=x onerror=alert(1)&gt;</div>');
});

test('repeated POI focus replaces the previous marker instead of stacking', () => {
    const h = harness();
    const removed = [], markers = [];
    h.state.map = { setView() {}, removeLayer: marker => removed.push(marker) };
    h.context.L = {
        divIcon: options => options,
        marker: (latlng, options) => {
            const marker = { latlng, options, addTo() { return this; } };
            markers.push(marker);
            return marker;
        },
    };

    h.focus({ name: '图书馆', lng: 114.3, lat: 30.5 });
    h.focus({ name: '樱顶', lng: 114.32, lat: 30.52 });

    assert.equal(markers.length, 2);
    assert.deepEqual(removed, [markers[0]]);
    assert.equal(h.state.poiFocusMarker, markers[1]);
});

test('focusing a POI leaves route via-point and candidate pins intact', () => {
    const h = harness();
    const removed = [];
    const viaPin = { id: 'via' };
    const candidatePin = { id: 'candidate' };
    h.state.poiMarkers = [viaPin, candidatePin];
    h.state.map = { setView() {}, removeLayer: marker => removed.push(marker) };
    h.context.L = {
        divIcon: options => options,
        marker: () => ({ addTo() { return this; } }),
    };

    h.focus({ name: '图书馆', lng: 114.3, lat: 30.5 });

    assert.deepEqual(h.state.poiMarkers, [viaPin, candidatePin]);
    assert.equal(removed.length, 0);
    assert.ok(h.state.poiFocusMarker);
});

test('clearing the map removes the focused POI marker and nulls the state field', () => {
    const h = harness();
    const removed = [];
    h.state.map = { setView() {}, removeLayer: marker => removed.push(marker) };
    h.context.L = {
        divIcon: options => options,
        marker: (latlng, options) => ({ latlng, options, addTo() { return this; } }),
    };

    h.focus({ name: '图书馆', lng: 114.3, lat: 30.5 });
    const marker = h.state.poiFocusMarker;
    assert.ok(marker);

    h.clearMap();

    assert.deepEqual(removed, [marker]);
    assert.equal(h.state.poiFocusMarker, null);
});
