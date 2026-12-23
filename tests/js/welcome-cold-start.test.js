const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const source = fs.readFileSync(path.join(__dirname, '../../static/js/welcome-cold-start.js'), 'utf8');

function createElement(initialClasses = []) {
  const listeners = {};
  const attributes = {};
  const classes = new Set(initialClasses);
  return {
    listeners,
    attributes,
    classList: {
      add(name) { classes.add(name); },
      remove(name) { classes.delete(name); },
      contains(name) { return classes.has(name); },
    },
    addEventListener(name, callback) { listeners[name] = callback; },
    setAttribute(name, value) { attributes[name] = value; },
    querySelector(selector) { return selector === '.welcome-card' ? this.card : this.shortcuts; },
    contains() { return true; },
    scrollIntoView() {},
  };
}

function createHarness(initialStorage = {}) {
  const storage = new Map(Object.entries(initialStorage));
  const timers = [];
  const domReady = {};
  const overlay = createElement(['hidden']);
  const card = createElement();
  const shortcuts = createElement();
  const help = createElement();
  overlay.card = card;
  overlay.shortcuts = shortcuts;
  const input = createElement();
  const elements = new Map([
    ['welcome-overlay', overlay], ['help-btn', help], ['nl-input', input],
  ]);
  const document = {
    readyState: 'loading',
    addEventListener(name, callback) { domReady[name] = callback; },
    getElementById(id) { return elements.get(id) || null; },
    querySelector() { return null; },
  };
  const window = {
    localStorage: {
      getItem(key) { return storage.get(key) ?? null; },
      setItem(key, value) { storage.set(key, String(value)); },
      removeItem(key) { storage.delete(key); },
    },
    requestAnimationFrame(callback) { callback(); },
  };
  const context = vm.createContext({
    window,
    document,
    console,
    setTimeout(callback, delay) { timers.push({ callback, delay }); return timers.length; },
  });
  vm.runInContext(source, context);
  return { domReady, overlay, timers, storage, window };
}

test('welcome module auto-opens once and closes with the saved preference', () => {
  const harness = createHarness();
  harness.domReady.DOMContentLoaded();

  assert.equal(harness.window.WelcomeColdStart.shouldAutoShow(), true);
  const autoOpen = harness.timers.find(timer => timer.delay === 150);
  assert.ok(autoOpen, 'initial open is delayed until after DOM readiness');
  autoOpen.callback();
  assert.equal(harness.window.WelcomeColdStart.isOpen(), true);
  assert.equal(harness.overlay.attributes['aria-hidden'], 'false');

  harness.timers.find(timer => timer.delay === 420).callback();
  harness.window.WelcomeColdStart.close();
  assert.equal(harness.window.WelcomeColdStart.isOpen(), false);
  assert.equal(harness.storage.get('whu_welcome_seen'), 'true');
  harness.timers.find(timer => timer.delay === 200).callback();
  assert.equal(harness.overlay.classList.contains('hidden'), true);
  assert.equal(harness.overlay.attributes['aria-hidden'], 'true');
});

test('welcome module respects a saved preference and does not schedule auto-open', () => {
  const harness = createHarness({ whu_welcome_seen: 'true' });
  harness.domReady.DOMContentLoaded();

  assert.equal(harness.window.WelcomeColdStart.shouldAutoShow(), false);
  assert.equal(harness.timers.some(timer => timer.delay === 150), false);
});
