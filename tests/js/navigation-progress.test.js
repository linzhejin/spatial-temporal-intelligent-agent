const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function navigation(options = {}) {
  let now = 100000;
  const cards = [], paths = [], requests = [], toasts = [], conditionalChoices = [], conditionalExpirations = [], conditionalStates = [];
  const map = { on() {}, off() {}, removeLayer() {}, getZoom() { return 17; }, panTo() {} };
  const marker = { addTo() { return this; }, setLatLng() {}, getElement() { return null; } };
  const context = vm.createContext({
    window: options.window || {}, navigator: {}, document: { addEventListener() {}, removeEventListener() {} },
    L: { marker() { return marker; }, divIcon(o) { return o; } },
    Date: class extends Date { static now() { return now; } },
    setInterval() { return 1; }, clearInterval() {}, console,
    fetch(url, request) {
      requests.push({ url, body: JSON.parse(request.body) });
      return options.fetch ? options.fetch(url, request) : Promise.resolve({
        ok: false, json() { return Promise.resolve({}); },
      });
    },
  });
  vm.runInContext(fs.readFileSync(require.resolve('../../static/js/navigation.js'), 'utf8'), context);
  const nav = context.window.WhuWalkerNavigation;
  const routeData = options.routeData || { mode: 'walk', recommended: [
    { lat: 30, lng: 114 }, { lat: 30, lng: 114.001 }, { lat: 30, lng: 114.002 },
  ], steps: [{ type: 'depart', action: 'depart', cumulative_m: 0 },
    { type: 'arrive', action: 'arrive', cumulative_m: 193 }] };
  nav.start({ map, routeData, request: options.request || { end: routeData.end || null },
  onCard(card) { cards.push(card); }, onProgress(path) { paths.push(path); },
  onToast(message) { toasts.push(message); },
  onConditionalChoice(route, outcome, routeLabel, observation) {
    conditionalChoices.push({ route, outcome, routeLabel, observation });
    if (route && route.route_state && route.recommended) nav.update(route);
  },
  onConditionalExpired(selection) { conditionalExpirations.push(selection); },
  onConditionalStateChange(state) { conditionalStates.push(state); } });
  return {
    nav, cards, paths, requests, toasts, conditionalChoices, conditionalExpirations, conditionalStates,
    fix(lng, lat = 30, location = {}) {
      now += 1000;
      nav.onFix({ gcjLat: lat, gcjLng: lng, lng, lat, accuracy: 5,
        timestamp: location.timestamp == null ? now : location.timestamp, ...location });
    },
    elapse(ms) { now += ms; },
  };
}

function conditionalRouteData({ sharedPrefixEdgeCount = 1, cutoff = 300, distance = 100 } = {}) {
  const common = [{ lat: 30, lng: 114 }, { lat: 30, lng: 114.001 }];
  const option = (id, endLng) => ({
    mode: 'walk',
    recommended: [...common, { lat: 30, lng: endLng }],
    steps: [],
    route_state: {
      schema_version: 1, route_id: id, route_kind: 'direct',
      original_query: '前往终点', start: { name: '起点', type: 'poi' },
      end: { name: '终点', type: 'poi' }, via: null, itinerary: null,
      tour: null, legs: [], travel_mode: 'walk',
      hard_constraints: { excluded_edge_ids: id === 'open-route' ? [] : [[2, 3, 0]] },
      strategy: { name: 'shortest', source: 'button' },
      data_version: 'data-v1', road_condition_version: 'roads-v1',
    },
  });
  const fallback = option('safe-route', 114.002);
  fallback.conditional_execution_policy = {
    status: 'ready', fallback_label: '未知备选',
    branch_token_base_route_id: 'safe-route',
    branch_tokens: { verified_open: 'signed-open', verified_closed: 'signed-closed' },
    shared_prefix_edge_count: sharedPrefixEdgeCount,
    shared_prefix_distance_m: distance,
    observation_cutoff_after_start_s: cutoff,
    branches: [
      { label: '开放路线', observation_outcome: 'verified_open', action: 'select_route', route_label: '开放路线' },
      { label: '封闭路线', observation_outcome: 'verified_closed', action: 'select_route', route_label: '封闭路线' },
      { label: '未知备选', observation_outcome: 'unknown', action: 'follow_fallback', route_label: '未知备选' },
    ],
    route_options: {
      '开放路线': option('open-route', 114.003),
      '封闭路线': option('closed-route', 114.004),
      '未知备选': fallback,
    },
  };
  return fallback;
}

test('stationary fixes do not send the estimated time toward infinity', () => {
  const n = navigation();
  for (let i = 0; i < 60; i++) n.fix(114.0002);
  assert.ok(Number.isFinite(n.cards.at(-1).remainingMin));
  assert.ok(n.cards.at(-1).remainingMin <= 5, `remaining ${n.cards.at(-1).remainingMin} minutes`);
  n.nav.stop();
});

test('route progress starts at the projected position and advances along the remaining geometry', () => {
  const n = navigation();
  n.fix(114.0005);
  assert.equal(n.paths.length, 1);
  assert.ok(Math.abs(n.paths[0][0].lng - 114.0005) < 1e-8);
  assert.equal(n.paths[0].length, 3);
  n.fix(114.0015);
  assert.ok(Math.abs(n.paths[1][0].lng - 114.0015) < 1e-8);
  assert.equal(n.paths[1].length, 2);
  n.nav.stop();
});

test('verified result is replanned by the server from current location before navigation switches', async () => {
  const routeData = conditionalRouteData();
  const replanned = {
    mode: 'walk', route_state: {
      ...routeData.conditional_execution_policy.route_options['开放路线'].route_state,
      route_id: 'server-open-route', start: { name: '我的位置', type: 'coord' },
    },
    recommended: [{ lat: 30, lng: 114.00108 }, { lat: 30, lng: 114.0015 }, { lat: 30, lng: 114.002 }],
    steps: [],
  };
  const n = navigation({ routeData, fetch: async () => ({
    ok: true, json: async () => ({ data: replanned }),
  }) });
  n.fix(114.00045);

  const selection = n.nav.selectConditionalOutcome('verified_open');

  assert.deepEqual(JSON.parse(JSON.stringify(selection)), {
    ok: true, pending: true, outcome: 'verified_open', routeLabel: '开放路线',
  });
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(n.requests.length, 1);
  assert.equal(n.requests[0].url, '/api/route/replan');
  assert.equal(n.requests[0].body.route_state.route_id, 'open-route');
  assert.deepEqual(n.requests[0].body.conditional_branch, {
    outcome: 'verified_open', base_route_id: 'safe-route', token: 'signed-open',
  });
  assert.equal(n.requests[0].body.change.navigation_progress.start.name, '我的位置');
  assert.equal(n.conditionalChoices.length, 1);
  assert.equal(n.conditionalChoices[0].route.route_state.route_id, 'server-open-route');
  assert.equal(n.conditionalChoices[0].observation.source, 'manual_user_report');
  assert.equal(n.nav.getConditionalState().locked, true);
  n.fix(114.0014);
  assert.ok(Math.abs(n.paths.at(-1)[0].lng - 114.0014) < 1e-8);
  n.nav.stop();
});

test('failed conditional branch replan keeps the fallback route and records unknown', async () => {
  const n = navigation({ routeData: conditionalRouteData() });
  n.fix(114.00045);

  const selection = n.nav.selectConditionalOutcome('verified_open');
  assert.equal(selection.pending, true);
  await new Promise(resolve => setTimeout(resolve, 0));

  assert.equal(n.requests.length, 1);
  assert.equal(n.conditionalChoices.length, 0);
  assert.equal(n.conditionalExpirations.length, 1);
  assert.equal(n.conditionalExpirations[0].reason, 'verification_replan_failed');
  assert.equal(n.conditionalExpirations[0].attemptedOutcome, 'verified_open');
  assert.equal(n.nav.getConditionalState().outcome, 'unknown');
  n.nav.stop();
});

test('concurrent branch taps issue one request and a late response cannot leave the fallback', async () => {
  let finishRequest;
  const n = navigation({ routeData: conditionalRouteData(), fetch: () => new Promise(resolve => {
    finishRequest = resolve;
  }) });
  n.fix(114.00045);

  const first = n.nav.selectConditionalOutcome('verified_open');
  const second = n.nav.selectConditionalOutcome('verified_closed');
  assert.equal(first.pending, true);
  assert.equal(second.reason, 'already_resolved');
  assert.equal(n.requests.length, 1);

  n.fix(114.001);
  assert.equal(n.conditionalExpirations.length, 1);
  finishRequest({ ok: true, json: async () => ({ data: {
    mode: 'walk', route_state: { route_id: 'late-open', start: { name: '我的位置' } },
    recommended: [{ lng: 114.001, lat: 30 }, { lng: 114.002, lat: 30 }], steps: [],
  } }) });
  await new Promise(resolve => setTimeout(resolve, 0));

  assert.equal(n.conditionalChoices.length, 0);
  assert.equal(n.nav.getConditionalState().outcome, 'unknown');
  n.nav.stop();
});

test('an asynchronous branch result is rejected when GPS has gone stale', async () => {
  let finishRequest;
  const n = navigation({ routeData: conditionalRouteData(), fetch: () => new Promise(resolve => {
    finishRequest = resolve;
  }) });
  n.fix(114.00045);
  assert.equal(n.nav.selectConditionalOutcome('verified_open').pending, true);
  n.elapse(30000);
  finishRequest({ ok: true, json: async () => ({ data: {
    mode: 'walk', route_state: { route_id: 'stale-open', start: { name: '我的位置' } },
    recommended: [{ lng: 114.00045, lat: 30 }, { lng: 114.002, lat: 30 }], steps: [],
  } }) });
  await new Promise(resolve => setTimeout(resolve, 0));

  assert.equal(n.conditionalChoices.length, 0);
  assert.equal(n.conditionalExpirations.length, 1);
  assert.equal(n.nav.getConditionalState().outcome, 'unknown');
  n.nav.stop();
});

test('the navigator locks to fallback when GPS reaches the fork before confirmation', () => {
  const routeData = conditionalRouteData({ distance: 100 });
  const n = navigation({ routeData });
  n.fix(114.001);

  assert.equal(n.conditionalExpirations.length, 1);
  assert.equal(n.conditionalExpirations[0].routeLabel, '未知备选');
  assert.equal(n.nav.selectConditionalOutcome('verified_open').reason, 'already_resolved');
  assert.equal(n.nav.getConditionalState().outcome, 'unknown');
  n.nav.stop();
});

test('late or poorly matched location cannot authorize an open or closed branch', () => {
  const late = navigation({ routeData: conditionalRouteData() });
  late.elapse(300001);
  assert.equal(late.nav.selectConditionalOutcome('verified_open').reason, 'cutoff_reached');
  assert.equal(late.conditionalExpirations.length, 1);
  late.nav.stop();

  const inaccurate = navigation({ routeData: conditionalRouteData() });
  inaccurate.fix(114.0003, 30, { accuracy: 70 });
  assert.equal(inaccurate.nav.selectConditionalOutcome('verified_closed').reason, 'position_unreliable');
  assert.equal(inaccurate.conditionalChoices.length, 0);
  inaccurate.nav.stop();
});

test('a policy with no shared prefix expires at navigation start and requires a predeparture choice', () => {
  const routeData = conditionalRouteData({ sharedPrefixEdgeCount: 0, cutoff: 0, distance: 0 });
  const n = navigation({ routeData });

  assert.equal(n.conditionalExpirations.length, 1);
  assert.equal(n.nav.getConditionalState().requiresPredepartureCheck, true);
  assert.equal(n.nav.selectConditionalOutcome('verified_open').reason, 'already_resolved');
  n.nav.stop();
});

test('in-navigation clue-window estimate shifts after a delay', () => {
  const routeData = conditionalRouteData();
  routeData.conditional_execution_policy.evidence_basis = {
    status: 'unverified_hypothesis', road_name: '候选路段',
    time_window_assessment: {
      window_start: new Date(260000).toISOString(),
      window_end: new Date(330000).toISOString(),
      candidate_edge_windows: [{
        edge: [2, 3, 0], distance_from_route_start_m: 96, distance_m: 100,
      }],
    },
  };
  const n = navigation({ routeData });

  n.fix(114.0002);
  const beforeDelay = n.nav.getConditionalState().timeWindowAssessment;
  assert.equal(beforeDelay.status, 'estimated_no_overlap');

  n.elapse(30000);
  n.fix(114.0002);
  const afterDelay = n.nav.getConditionalState().timeWindowAssessment;
  assert.equal(afterDelay.status, 'estimated_overlap');
  assert.ok(Date.parse(afterDelay.candidate_edge_windows[0].estimated_exit)
    > Date.parse(beforeDelay.candidate_edge_windows[0].estimated_exit));
  n.nav.stop();
});

test('in-navigation clue-window estimate waits for reliable GPS', () => {
  const routeData = conditionalRouteData();
  routeData.conditional_execution_policy.evidence_basis = {
    status: 'unverified_hypothesis',
    time_window_assessment: {
      window_start: new Date(260000).toISOString(),
      window_end: new Date(330000).toISOString(),
      candidate_edge_windows: [{
        edge: [2, 3, 0], distance_from_route_start_m: 96, distance_m: 100,
      }],
    },
  };
  const n = navigation({ routeData });

  n.fix(114.0002, 30, { accuracy: 70 });
  const assessment = n.nav.getConditionalState().timeWindowAssessment;
  assert.equal(assessment.status, 'position_unavailable');
  assert.equal(assessment.field_truth_verified, false);
  assert.equal(assessment.candidate_edge_windows.length, 0);
  n.nav.stop();
});

test('temporal map matching keeps an eastbound fix on the lower leg of a close parallel return path', () => {
  const routeData = { mode: 'walk', recommended: [
    { lat: 30, lng: 114 }, { lat: 30, lng: 114.001 },
    { lat: 30.0001, lng: 114.001 }, { lat: 30.0001, lng: 114 },
  ], steps: [] };
  const n = navigation({ routeData });

  n.fix(114.0002, 30, { speed: 1.3, heading: 90 });
  n.fix(114.0007, 30.00008, { speed: 1.3, heading: 90 });

  assert.equal(n.paths.length, 2);
  assert.equal(n.paths[1].length, 4);
  assert.ok(Math.abs(n.paths[1][1].lat - 30) < 1e-8);
  n.nav.stop();
});

test('road-change replanning can read the current navigation position and remaining stops', () => {
  const routeData = { mode: 'walk', recommended: [
    { lat: 30, lng: 114 }, { lat: 30, lng: 114.001 }, { lat: 30, lng: 114.002 },
  ], steps: [{ type: 'depart', action: 'depart', cumulative_m: 0 },
    { type: 'via', action: 'via', cumulative_m: 193 },
    { type: 'arrive', action: 'arrive', cumulative_m: 386 }],
  route_state: { route_kind: 'via', via: { type: 'multi', points: [
    { name: '途中地点', type: 'poi' }, { name: '终点', type: 'poi' },
  ] } } };
  const n = navigation({ routeData, request: routeData.route_state });
  assert.equal(n.nav.getReplanProgress(), null);

  n.fix(114.0008, 30.0001, { gcjLng: 114.0011, gcjLat: 30.0003 });
  const progress = n.nav.getReplanProgress();

  assert.deepEqual(JSON.parse(JSON.stringify(progress)), {
    start: { type: 'coord', coordinates: { lng: 114.0008, lat: 30.0001 }, name: '我的位置' },
    completed_via_count: 0,
    current_leg_index: 0,
  });
  n.elapse(10001);
  assert.equal(n.nav.getReplanProgress(), null);
  n.nav.stop();
});

test('duplicate native location timestamps do not count as separate off-route fixes', async () => {
  const routeData = { mode: 'walk', recommended: [
    { lat: 30, lng: 114 }, { lat: 30, lng: 114.001 }, { lat: 30, lng: 114.002 },
  ], steps: [{ type: 'depart', action: 'depart', cumulative_m: 0 },
    { type: 'arrive', action: 'arrive', cumulative_m: 193 }],
  route_state: { schema_version: 1, route_id: 'route-1', end: { name: '终点' } } };
  const n = navigation({ routeData, request: routeData.route_state });

  n.fix(114.00098, 30.0005, { timestamp: 101000 });
  n.fix(114.00098, 30.0005, { timestamp: 101000 });
  assert.equal(n.requests.length, 0);

  n.fix(114.00105, 30.0005, { timestamp: 103000 });
  assert.equal(n.requests.length, 1);
  await Promise.resolve();
  n.nav.stop();
});

test('out-of-order location fixes cannot confirm an off-route event', async () => {
  const routeData = { mode: 'walk', recommended: [
    { lat: 30, lng: 114 }, { lat: 30, lng: 114.001 }, { lat: 30, lng: 114.002 },
  ], steps: [{ type: 'depart', action: 'depart', cumulative_m: 0 },
    { type: 'arrive', action: 'arrive', cumulative_m: 193 }],
  route_state: { schema_version: 1, route_id: 'route-1', end: { name: '终点' } } };
  const n = navigation({ routeData, request: routeData.route_state });

  n.fix(114.00098, 30.0005, { timestamp: 101000 });
  n.fix(114.00105, 30.0005, { timestamp: 100500 });
  assert.equal(n.requests.length, 0);
  n.fix(114.00105, 30.0005, { timestamp: 103000 });
  assert.equal(n.requests.length, 1);
  await Promise.resolve();
  n.nav.stop();
});

test('poor-accuracy GPS points do not trigger automatic rerouting', async () => {
  const routeData = { mode: 'walk', recommended: [
    { lat: 30, lng: 114 }, { lat: 30, lng: 114.001 }, { lat: 30, lng: 114.002 },
  ], steps: [{ type: 'depart', action: 'depart', cumulative_m: 0 },
    { type: 'arrive', action: 'arrive', cumulative_m: 193 }],
  route_state: { schema_version: 1, route_id: 'route-1', end: { name: '终点' } } };
  const n = navigation({ routeData, request: routeData.route_state });

  n.fix(114.00098, 30.0005, { accuracy: 80 });
  n.fix(114.00105, 30.0005, { accuracy: 80 });
  n.fix(114.00112, 30.0005, { accuracy: 80 });
  await Promise.resolve();
  assert.equal(n.requests.length, 0);
  n.nav.stop();
});

test('off-route detection announces reroute immediately and reports a failed recovery', async () => {
  const calls = [];
  const voice = {
    warmup() {}, stop() {}, isMuted() { return false; },
    speak(text, options) { calls.push({ text, priority: options && options.priority }); },
  };
  const routeData = { mode: 'walk', recommended: [
    { lat: 30, lng: 114 }, { lat: 30, lng: 114.001 }, { lat: 30, lng: 114.002 },
  ], steps: [{ type: 'depart', action: 'depart', cumulative_m: 0 },
    { type: 'arrive', action: 'arrive', cumulative_m: 193 }],
  route_state: { schema_version: 1, route_id: 'route-1', end: { name: '终点' } } };
  const n = navigation({ routeData, request: routeData.route_state, window: { WhuWalkerVoiceOutput: voice } });

  n.fix(114.00098, 30.0005);
  n.fix(114.00105, 30.0005);
  assert.ok(calls.some((call) => call.text === '已偏离路线，正在重新规划'
    && call.priority === 'critical'));
  await new Promise((resolve) => setImmediate(resolve));
  assert.ok(calls.some((call) => call.text === '路线重算失败，请按屏幕提示继续'
    && call.priority === 'high'));
  n.nav.stop();
});

test('location updates preserve the zoom level selected by the user', () => {
  let zoom = 14;
  const map = { on() {}, off() {}, removeLayer() {}, getZoom() { return zoom; },
    panTo() {}, setView(center, level) { zoom = level; } };
  const marker = { addTo() { return this; }, setLatLng() {}, getElement() { return null; } };
  const context = vm.createContext({ window: {}, navigator: {},
    document: { addEventListener() {}, removeEventListener() {} },
    L: { marker() { return marker; }, divIcon(o) { return o; } },
    setInterval() { return 1; }, clearInterval() {}, console });
  vm.runInContext(fs.readFileSync(require.resolve('../../static/js/navigation.js'), 'utf8'), context);
  const nav = context.window.WhuWalkerNavigation;
  nav.start({ map, routeData: { mode: 'walk', recommended: [{ lat: 30, lng: 114 },
    { lat: 30, lng: 114.002 }], steps: [] }, onCard() {} });
  nav.onFix({ gcjLat: 30, gcjLng: 114.0002, accuracy: 5 });
  assert.equal(zoom, 14);
  nav.stop();
});

test('multimodal transfer progress uses the current leg without counting it as a visited via', async () => {
  const routeState = {
    schema_version: 1, route_id: 'multimodal-route', route_kind: 'multimodal',
    original_query: '步行到樱顶再骑行到图书馆',
    start: { name: '牌坊', type: 'poi' },
    end: { name: '图书馆', type: 'poi' },
    via: null, itinerary: null, tour: null,
    legs: [
      { end: { name: '樱顶', type: 'poi' }, travel_mode: 'walk' },
      { end: { name: '图书馆', type: 'poi' }, travel_mode: 'bike' },
    ],
    travel_mode: 'walk', hard_constraints: {},
    strategy: { name: 'shortest', source: 'button' },
    data_version: 'data-v1', road_condition_version: 'roads-v1',
  };
  const routeData = {
    mode: 'walk', route_kind: 'multimodal', route_state: routeState,
    legs: [
      { mode: 'walk', end: { name: '樱顶', type: 'poi' } },
      { mode: 'bike', end: { name: '图书馆', type: 'poi' } },
    ],
    recommended: [{ lat: 30, lng: 114 }, { lat: 30, lng: 114.001 }, { lat: 30, lng: 114.002 }],
    steps: [
      { type: 'depart', action: 'depart', cumulative_m: 0 },
      { type: 'via', action: 'via', cumulative_m: 96, point: { lng: 114.001, lat: 30 } },
      { type: 'arrive', action: 'arrive', cumulative_m: 193 },
    ],
  };
  const n = navigation({
    routeData, request: routeState,
    fetch() {
      return Promise.resolve({ ok: false, json() { return Promise.resolve({}); } });
    },
  });

  n.fix(114.001);
  n.fix(114.001, 30.00035);
  n.fix(114.00108, 30.00035);
  await Promise.resolve();

  assert.equal(n.toasts.includes('已偏航，正在重新规划'), true);
  assert.equal(n.requests.length, 1);
  assert.equal(n.requests[0].url, '/api/route/replan');
  assert.equal(n.requests[0].body.change.navigation_progress.completed_via_count, 0);
  assert.equal(n.requests[0].body.change.navigation_progress.current_leg_index, 1);
  n.nav.stop();
});

test('off-route replanning carries the complete trip and confirmed visited stop count', async () => {
  const routeState = {
    schema_version: 1, route_id: 'route-with-vias', route_kind: 'via',
    original_query: '经樱顶和老图书馆到图书馆',
    start: { name: '牌坊', type: 'poi' },
    end: { name: '图书馆', type: 'poi' },
    via: { type: 'multi', points: [
      { name: '樱顶', type: 'poi' }, { name: '老图书馆', type: 'poi' },
    ] },
    itinerary: null, tour: null, legs: [], travel_mode: 'walk',
    hard_constraints: { avoid_steps: true },
    strategy: { name: 'shortest', source: 'button' },
    data_version: 'data-v1', road_condition_version: 'roads-v1',
  };
  const routeData = {
    mode: 'walk', route_state: routeState,
    recommended: [{ lat: 30, lng: 114 }, { lat: 30, lng: 114.001 }, { lat: 30, lng: 114.002 }],
    steps: [
      { type: 'depart', action: 'depart', cumulative_m: 0 },
      { type: 'via', action: 'via', cumulative_m: 96, point: { lng: 114.001, lat: 30 } },
      { type: 'arrive', action: 'arrive', cumulative_m: 193 },
    ],
  };
  const n = navigation({
    routeData, request: routeState,
    fetch() {
      return Promise.resolve({ ok: false, json() { return Promise.resolve({}); } });
    },
  });

  n.fix(114.001);
  n.fix(114.001);
  n.fix(114.001, 30.00035);
  n.fix(114.00108, 30.00035);
  await Promise.resolve();

  assert.equal(n.requests.length, 1);
  assert.equal(n.requests[0].url, '/api/route/replan');
  assert.deepEqual(n.requests[0].body.route_state, routeState);
  assert.deepEqual(n.requests[0].body.change, {
    navigation_progress: {
      start: { type: 'coord', coordinates: { lng: 114.00108, lat: 30.00035 }, name: '我的位置' },
      completed_via_count: 1,
      current_leg_index: 0,
    },
  });
  n.nav.stop();
});
