const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const source = fs.readFileSync(path.join(__dirname, '../../static/sw.js'), 'utf8');
const indexSource = fs.readFileSync(path.join(__dirname, '../../static/index.html'), 'utf8');
const managerSource = fs.readFileSync(path.join(__dirname, '../../static/manager.html'), 'utf8');

test('deployed app bundle uses a fresh and consistent service-worker cache key', () => {
  const htmlAsset = indexSource.match(/<script\s+src="([^\"]*\/js\/app\.js\?v=([^\"]+))"/);
  const workerAsset = source.match(/'([^']*\/js\/app\.js\?v=([^']+))'/);
  const htmlStylesheet = indexSource.match(/<link\s+rel="stylesheet"\s+href="([^"]*\/css\/style\.css\?v=([^"]+))"/);
  const workerStylesheet = source.match(/'([^']*\/css\/style\.css\?v=([^']+))'/);
  const htmlVoice = indexSource.match(/<script\s+src="([^\"]*\/js\/voice-output\.js\?v=([^\"]+))"/);
  const workerVoice = source.match(/'([^']*\/js\/voice-output\.js\?v=([^']+))'/);
  const htmlNavigation = indexSource.match(/<script\s+src="([^\"]*\/js\/navigation\.js\?v=([^\"]+))"/);
  const workerNavigation = source.match(/'([^']*\/js\/navigation\.js\?v=([^']+))'/);
  const htmlVoiceHold = indexSource.match(/<script\s+src="([^\"]*\/js\/voice-hold\.js\?v=([^\"]+))"/);
  const workerVoiceHold = source.match(/'([^']*\/js\/voice-hold\.js\?v=([^']+))'/);
  const htmlInstallPrompt = indexSource.match(/<script\s+src="([^\"]*\/js\/install-prompt\.js\?v=([^\"]+))"/);
  const workerInstallPrompt = source.match(/'([^']*\/js\/install-prompt\.js\?v=([^']+))'/);
  const htmlRoadConditionFlow = indexSource.match(/<script\s+src="([^\"]*\/js\/road-condition-flow\.js\?v=([^\"]+))"/);
  const workerRoadConditionFlow = source.match(/'([^']*\/js\/road-condition-flow\.js\?v=([^']+))'/);
  const htmlCandidateCards = indexSource.match(/<script\s+src="([^\"]*\/js\/candidate-cards\.js\?v=([^\"]+))"/);
  const workerCandidateCards = source.match(/'([^']*\/js\/candidate-cards\.js\?v=([^']+))'/);
  const htmlShortcutHighlight = indexSource.match(/<script\s+src="([^\"]*\/js\/shortcut-highlight\.js\?v=([^\"]+))"/);
  const workerShortcutHighlight = source.match(/'([^']*\/js\/shortcut-highlight\.js\?v=([^']+))'/);
  const htmlLegacyCandidatePicker = indexSource.match(/<script\s+src="([^\"]*\/js\/legacy-candidate-picker\.js\?v=([^\"]+))"/);
  const workerLegacyCandidatePicker = source.match(/'([^']*\/js\/legacy-candidate-picker\.js\?v=([^']+))'/);
  const htmlWelcome = indexSource.match(/<script\s+src="([^\"]*\/js\/welcome-cold-start\.js\?v=([^\"]+))"/);
  const workerWelcome = source.match(/'([^']*\/js\/welcome-cold-start\.js\?v=([^']+))'/);
  const cacheVersion = source.match(/var CACHE_NAME = 'whu-walker-v(\d+)'/);
  const managerScript = managerSource.match(/<script\s+src="([^"]*\/js\/manager\.js\?v=([^"]+))"/);
  const managerTelemetry = managerSource.match(/<script\s+src="([^\"]*\/js\/dji-telemetry\.js\?v=([^\"]+))"/);
  const managerDjiPreview = managerSource.match(/<script\s+src="([^\"]*\/js\/manager-dji-preview\.js\?v=([^\"]+))"/);
  const managerClues = managerSource.match(/<script\s+src="([^\"]*\/js\/manager-clues\.js\?v=([^\"]+))"/);
  const managerVisionUpload = managerSource.match(/<script\s+src="([^\"]*\/js\/manager-vision-upload\.js\?v=([^\"]+))"/);
  const managerStylesheet = managerSource.match(/<link\s+rel="stylesheet"\s+href="([^"]*\/css\/manager\.css\?v=([^"]+))"/);

  assert.ok(htmlAsset, 'index.html must version app.js');
  assert.ok(workerAsset, 'the service worker must precache versioned app.js');
  assert.ok(htmlStylesheet, 'index.html must version style.css');
  assert.ok(workerStylesheet, 'the service worker must precache versioned style.css');
  assert.ok(htmlVoice, 'index.html must version voice-output.js');
  assert.ok(workerVoice, 'the service worker must precache versioned voice-output.js');
  assert.ok(htmlNavigation, 'index.html must version navigation.js');
  assert.ok(workerNavigation, 'the service worker must precache versioned navigation.js');
  assert.ok(htmlVoiceHold, 'index.html must version voice-hold.js');
  assert.ok(workerVoiceHold, 'the service worker must precache versioned voice-hold.js');
  assert.ok(htmlInstallPrompt, 'index.html must version install-prompt.js');
  assert.ok(workerInstallPrompt, 'the service worker must precache versioned install-prompt.js');
  assert.ok(htmlRoadConditionFlow, 'index.html must version road-condition-flow.js');
  assert.ok(workerRoadConditionFlow, 'the service worker must precache versioned road-condition-flow.js');
  assert.ok(htmlCandidateCards, 'index.html must version candidate-cards.js');
  assert.ok(workerCandidateCards, 'the service worker must precache versioned candidate-cards.js');
  assert.ok(htmlShortcutHighlight, 'index.html must version shortcut-highlight.js');
  assert.ok(workerShortcutHighlight, 'the service worker must precache versioned shortcut-highlight.js');
  assert.ok(htmlLegacyCandidatePicker, 'index.html must version legacy-candidate-picker.js');
  assert.ok(workerLegacyCandidatePicker, 'the service worker must precache versioned legacy-candidate-picker.js');
  assert.ok(htmlWelcome, 'index.html must version welcome-cold-start.js');
  assert.ok(workerWelcome, 'the service worker must precache versioned welcome-cold-start.js');
  assert.ok(cacheVersion, 'the service worker must declare its cache version');
  assert.ok(managerScript, 'manager.html must version manager.js');
  assert.ok(managerStylesheet, 'manager.html must version manager.css');
  assert.ok(managerTelemetry, 'manager.html must version dji-telemetry.js');
  assert.ok(managerDjiPreview, 'manager.html must version manager-dji-preview.js');
  assert.ok(managerClues, 'manager.html must version manager-clues.js');
  assert.ok(managerVisionUpload, 'manager.html must version manager-vision-upload.js');
  assert.ok(managerSource.indexOf(managerTelemetry[0]) < managerSource.indexOf(managerDjiPreview[0]));
  assert.ok(managerSource.indexOf(managerDjiPreview[0]) < managerSource.indexOf(managerScript[0]));
  assert.ok(managerSource.indexOf(managerTelemetry[0]) < managerSource.indexOf(managerClues[0]));
  assert.ok(managerSource.indexOf(managerTelemetry[0]) < managerSource.indexOf(managerVisionUpload[0]));
  assert.ok(managerSource.indexOf(managerClues[0]) < managerSource.indexOf(managerScript[0]));
  assert.ok(managerSource.indexOf(managerVisionUpload[0]) < managerSource.indexOf(managerScript[0]));
  assert.equal(managerScript[2], '20261221-manager-modules-v4');
  assert.equal(managerTelemetry[2], '20261221-dji-telemetry-v1');
  assert.equal(managerDjiPreview[2], '20261221-manager-dji-preview-v1');
  assert.equal(managerClues[2], '20261224-source-relationship-review-v1');
  assert.equal(managerVisionUpload[2], '20261221-manager-vision-upload-v1');
  assert.equal(managerStylesheet[2], '20261220-notice-local-ocr-v1');
  assert.equal(htmlAsset[1], workerAsset[1]);
  assert.equal(htmlStylesheet[1], workerStylesheet[1]);
  assert.notEqual(htmlAsset[2], '20261009c');
  assert.notEqual(htmlStylesheet[2], '20261009a');
  assert.notEqual(htmlAsset[2], '20261003a');
  assert.notEqual(htmlAsset[2], '20261007a');
  assert.notEqual(htmlAsset[2], '20261104-repeat-dining-v9');
  assert.notEqual(htmlAsset[2], '20261106-model-session-v1');
  assert.notEqual(htmlStylesheet[2], '20261104-legend-v4');
  assert.equal(htmlAsset[2], '20261224-source-relation-copy-v1');
  assert.equal(htmlStylesheet[2], '20261220-live-traffic-monitor-v1');
  assert.equal(htmlVoice[1], workerVoice[1]);
  assert.equal(htmlVoice[2], '20261205-priority-voice-v1');
  assert.equal(htmlNavigation[1], workerNavigation[1]);
  assert.equal(htmlNavigation[2], '20261224-conditional-window-recheck-v1');
  assert.equal(cacheVersion[1], '168');
  assert.equal(htmlVoiceHold[1], workerVoiceHold[1]);
  assert.equal(htmlVoiceHold[2], '20261221-quality-module-v1');
  assert.equal(htmlInstallPrompt[1], workerInstallPrompt[1]);
  assert.equal(htmlInstallPrompt[2], '20261221-quality-module-v1');
  assert.equal(htmlRoadConditionFlow[1], workerRoadConditionFlow[1]);
  assert.equal(htmlRoadConditionFlow[2], '20261224-road-version-monitor-v1');
  assert.equal(htmlCandidateCards[1], workerCandidateCards[1]);
  assert.equal(htmlCandidateCards[2], '20261221-candidate-cards-v1');
  assert.equal(htmlShortcutHighlight[1], workerShortcutHighlight[1]);
  assert.equal(htmlShortcutHighlight[2], '20261221-shortcut-highlight-v1');
  assert.equal(htmlLegacyCandidatePicker[1], workerLegacyCandidatePicker[1]);
  assert.equal(htmlLegacyCandidatePicker[2], '20261221-legacy-candidate-picker-v1');
  assert.equal(htmlWelcome[1], workerWelcome[1]);
  assert.equal(htmlWelcome[2], '20261221-welcome-cold-start-v1');
  assert.equal(cacheVersion[1], '168');
  assert.ok(Number(cacheVersion[1]) > 149);
});

test('route delta module is versioned and precached with the app shell', () => {
  const htmlAsset = indexSource.match(/<script\s+src="([^\"]*\/js\/route-delta\.js\?v=([^\"]+))"/);
  const workerAsset = source.match(/'([^']*\/js\/route-delta\.js\?v=([^']+))'/);

  assert.ok(htmlAsset, 'index.html must version route-delta.js');
  assert.ok(workerAsset, 'the service worker must precache route-delta.js');
  assert.equal(htmlAsset[1], workerAsset[1]);
  assert.equal(htmlAsset[2], '20261204-pareto-route-delta-v1');
});

test('voice and install modules load after their page dependencies', () => {
  const voiceInput = indexSource.indexOf('/js/voice-input.js?');
  const voiceHold = indexSource.indexOf('/js/voice-hold.js?');
  const app = indexSource.indexOf('/js/app.js?');
  const installPrompt = indexSource.indexOf('/js/install-prompt.js?');

  assert.ok(voiceInput >= 0 && voiceHold >= 0 && app >= 0 && installPrompt >= 0);
  assert.ok(voiceInput < voiceHold && voiceHold < app && app < installPrompt);
});

test('road-condition flow loads before app.js', () => {
  const roadConditionFlow = indexSource.indexOf('/js/road-condition-flow.js?');
  const app = indexSource.indexOf('/js/app.js?');

  assert.ok(roadConditionFlow >= 0 && app >= 0);
  assert.ok(roadConditionFlow < app);
});

test('candidate card module loads before app.js', () => {
  const candidateCards = indexSource.indexOf('/js/candidate-cards.js?');
  const app = indexSource.indexOf('/js/app.js?');

  assert.ok(candidateCards >= 0 && app >= 0);
  assert.ok(candidateCards < app);
});

test('welcome module loads after app.js has published the route submit handler', () => {
  const app = indexSource.indexOf('/js/app.js?');
  const welcome = indexSource.indexOf('/js/welcome-cold-start.js?');

  assert.ok(app >= 0 && welcome >= 0);
  assert.ok(app < welcome);
});

test('app compatibility modules load after app.js and before the welcome module', () => {
  const app = indexSource.indexOf('/js/app.js?');
  const shortcutHighlight = indexSource.indexOf('/js/shortcut-highlight.js?');
  const legacyCandidatePicker = indexSource.indexOf('/js/legacy-candidate-picker.js?');
  const welcome = indexSource.indexOf('/js/welcome-cold-start.js?');

  assert.ok(app >= 0 && shortcutHighlight >= 0 && legacyCandidatePicker >= 0 && welcome >= 0);
  assert.ok(app < shortcutHighlight && shortcutHighlight < legacyCandidatePicker && legacyCandidatePicker < welcome);
});

function loadWorker(overrides = {}) {
  const listeners = {};
  const skipWaitingCalls = [];
  const self = {
    addEventListener: (name, callback) => { listeners[name] = callback; },
    skipWaiting: () => { skipWaitingCalls.push(true); return Promise.resolve(); },
    clients: { claim: () => Promise.resolve() },
  };
  vm.runInNewContext(source, {
    self,
    URL,
    Response,
    Promise,
    location: { origin: 'https://campus.example' },
    caches: { keys: async () => [], open: async () => ({ put: async () => {} }), match: async () => undefined },
    fetch: async () => new Response('ok', { status: 200 }),
    ...overrides,
  });
  listeners.skipWaitingCalls = skipWaitingCalls;
  return listeners;
}

test('service worker activation deletes the previously deployed cache version', async () => {
  const deleted = [];
  const listeners = loadWorker({
    caches: {
      keys: async () => ['whu-walker-v60', 'unrelated-cache'],
      delete: async (key) => { deleted.push(key); return true; },
    },
  });
  const event = { waitUntil(promise) { this.promise = promise; } };
  listeners.activate(event);
  await event.promise;
  assert.deepEqual(deleted, ['whu-walker-v60']);
});

test('failed shell precache keeps the installed worker active and preserves old caches', async () => {
  const listeners = loadWorker({
    caches: {
      open: async () => ({ addAll: async () => { throw new Error('network unavailable'); } }),
      keys: async () => ['whu-walker-v61'],
      delete: async () => true,
    },
  });
  const event = { waitUntil(promise) { this.promise = promise; } };
  listeners.install(event);
  await assert.rejects(event.promise, /network unavailable/);
  assert.equal(listeners.skipWaitingCalls.length, 0);
});

test('private conversation, run and manager APIs bypass the Cache API', async () => {
  const requested = [];
  const listeners = loadWorker({
    caches: {
      open: async () => { throw new Error('private API must not open a cache'); },
      match: async () => { throw new Error('private API must not read a cache'); },
    },
    fetch: async request => {
      requested.push(new URL(request.url).pathname);
      return new Response('private', { status: 200 });
    },
  });

  for (const pathname of [
    '/api/conversations', '/api/conversations/c1', '/api/runs', '/api/runs/r1',
    '/api/manager/vision-jobs', '/api/manager/vision-jobs/j1',
    '/api/manager/clue-media/' + 'a'.repeat(64) + '.png',
  ]) {
    const event = {
      request: { url: 'https://campus.example' + pathname, method: 'GET', mode: 'cors' },
      respondWith(promise) { this.promise = promise; },
    };
    listeners.fetch(event);
    assert.equal(await (await event.promise).text(), 'private');
  }
  assert.equal(requested.length, 7);
});

test('manager navigation never overwrites the offline app-shell cache', async () => {
  const writes = [];
  const listeners = loadWorker({
    caches: {
      open: async () => ({ put: async (key) => { writes.push(key); } }),
      match: async () => undefined,
    },
  });
  const event = {
    request: { url: 'https://campus.example/manager', mode: 'navigate' },
    respondWith(promise) { this.promise = promise; },
  };
  listeners.fetch(event);
  const response = await event.promise;
  assert.equal(await response.text(), 'ok');
  assert.deepEqual(writes, []);
});

test('offline app-shell requests still use the cached home page', async () => {
  const listeners = loadWorker({
    fetch: async () => { throw new Error('offline'); },
    caches: { match: async (key) => key === '/index.html' ? new Response('cached home') : undefined },
  });
  const event = {
    request: { url: 'https://campus.example/', mode: 'navigate' },
    respondWith(promise) { this.promise = promise; },
  };
  listeners.fetch(event);
  assert.equal(await (await event.promise).text(), 'cached home');
});
