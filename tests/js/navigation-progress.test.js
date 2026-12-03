const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function navigation(options = {}) {
  let now = 100000;
  const cards = [], paths = [], requests = [], toasts = [];
  const map = { on() {}, off() {}, removeLayer() {}, getZoom() { return 17; }, panTo() {} };
  const marker = { addTo() { return this; }, setLatLng() {}, getElement() { return null; } };
  const context = vm.createContext({
    window: {}, navigator: {}, document: { addEventListener() {}, removeEventListener() {} },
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
  onToast(message) { toasts.push(message); } });
  return {
    nav, cards, paths, requests, toasts,
    fix(lng, lat = 30, location = {}) {
      now += 1000;
      nav.onFix({ gcjLat: lat, gcjLng: lng, lng, lat, accuracy: 5, ...location });
    },
    elapse(ms) { now += ms; },
  };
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

  n.fix(114.0008, 30.0001);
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
  n.fix(114.001, 30.00035);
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
  n.fix(114.001, 30.00035);
  await Promise.resolve();

  assert.equal(n.requests.length, 1);
  assert.equal(n.requests[0].url, '/api/route/replan');
  assert.deepEqual(n.requests[0].body.route_state, routeState);
  assert.deepEqual(n.requests[0].body.change, {
    navigation_progress: {
      start: { type: 'coord', coordinates: { lng: 114.001, lat: 30.00035 }, name: '我的位置' },
      completed_via_count: 1,
      current_leg_index: 0,
    },
  });
  n.nav.stop();
});
