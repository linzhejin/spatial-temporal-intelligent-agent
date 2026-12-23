const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function installPrompt(options = {}) {
  const windowEvents = new Map();
  const documentEvents = new Map();
  const timers = [];
  const stored = new Map();
  const elements = new Map();
  const location = { href: '' };

  function createElement(id) {
    const listeners = new Map();
    return {
      id,
      hidden: true,
      textContent: '',
      listeners,
      addEventListener(name, callback, listenerOptions) {
        const entries = listeners.get(name) || [];
        entries.push({ callback, once: Boolean(listenerOptions && listenerOptions.once) });
        listeners.set(name, entries);
      },
      click() {
        const entries = listeners.get('click') || [];
        for (const entry of [...entries]) {
          entry.callback({ target: this });
          if (entry.once) listeners.set('click', (listeners.get('click') || []).filter((item) => item !== entry));
        }
      },
    };
  }

  for (const id of ['install-banner', 'install-btn', 'install-dismiss', 'install-banner-sub']) {
    elements.set(id, createElement(id));
  }
  const title = createElement('install-banner-title');
  const document = {
    addEventListener(name, callback) { documentEvents.set(name, callback); },
    getElementById(id) { return elements.get(id) || null; },
    querySelector(selector) { return selector === '.install-banner__title' ? title : null; },
  };
  const window = {
    navigator: { standalone: false },
    location,
    matchMedia: () => ({ matches: false }),
    addEventListener(name, callback) { windowEvents.set(name, callback); },
  };
  const navigator = {
    userAgent: options.userAgent || 'Mozilla/5.0 Chrome/130.0.0.0 Safari/537.36',
    platform: options.platform || 'Win32',
    maxTouchPoints: 0,
  };
  const context = vm.createContext({
    window,
    document,
    navigator,
    localStorage: {
      getItem(key) { return stored.get(key) || null; },
      setItem(key, value) { stored.set(key, value); },
    },
    setTimeout(callback, delay) {
      const timer = { callback, delay };
      timers.push(timer);
      return timer;
    },
    console,
  });

  const sourcePath = require.resolve('../../static/js/install-prompt.js');
  vm.runInContext(fs.readFileSync(sourcePath, 'utf8'), context);
  return {
    documentEvents, windowEvents, timers, stored, elements, title, location,
    ready() { documentEvents.get('DOMContentLoaded')(); },
    runTimer(delay) {
      const timer = timers.find((item) => item.delay === delay);
      assert.ok(timer, `expected a ${delay} ms timer`);
      timer.callback();
    },
  };
}

test('browser install event shows the banner and accepts the native prompt', async () => {
  const app = installPrompt();
  app.ready();
  let prevented = false;
  let prompted = false;
  app.windowEvents.get('beforeinstallprompt')({
    preventDefault() { prevented = true; },
    prompt() { prompted = true; },
    userChoice: Promise.resolve({ outcome: 'accepted' }),
  });

  app.runTimer(2500);
  assert.equal(prevented, true);
  assert.equal(app.elements.get('install-banner').hidden, false);
  app.elements.get('install-btn').click();
  await Promise.resolve();

  assert.equal(prompted, true);
  assert.equal(app.elements.get('install-banner').hidden, true);
  assert.ok(Number(app.stored.get('whu_walker:install_dismissed_at_v2')) > 0);
});

test('Android app shell skips the web install prompt module', () => {
  const app = installPrompt({ userAgent: 'WHUWalkerApp/1.0 Android' });

  assert.equal(app.documentEvents.has('DOMContentLoaded'), false);
  assert.equal(app.windowEvents.size, 0);
});

test('unsupported Android browser shows the APK guidance and download button', () => {
  const app = installPrompt({ userAgent: 'Mozilla/5.0 HuaweiBrowser/15 Android' });
  app.ready();
  app.runTimer(3500);

  assert.equal(app.title.textContent, '下载珞珈智行 APP');
  assert.equal(app.elements.get('install-banner-sub').textContent, '安卓安装包仅 49KB · 下载后点开安装，无需应用商店');
  assert.equal(app.elements.get('install-btn').textContent, '下载 APP');
  assert.equal(app.elements.get('install-banner').hidden, false);

  app.elements.get('install-btn').click();
  assert.equal(app.location.href, '/app/whu-walker.apk');
});
