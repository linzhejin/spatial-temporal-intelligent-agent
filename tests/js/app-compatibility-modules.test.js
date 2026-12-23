const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const shortcutSource = fs.readFileSync(path.join(__dirname, '../../static/js/shortcut-highlight.js'), 'utf8');
const pickerSource = fs.readFileSync(path.join(__dirname, '../../static/js/legacy-candidate-picker.js'), 'utf8');

function makeButton() {
  const classes = new Set();
  return {
    classes,
    classList: {
      add(name) { classes.add(name); },
      remove(name) { classes.delete(name); },
    },
  };
}

function loadShortcutModule(payload) {
  const button = makeButton();
  const documentListeners = {};
  let currentPayload = payload;
  const response = { clone: () => ({ json: async () => currentPayload }) };
  const window = { fetch: async () => response };
  const document = {
    querySelectorAll: () => [button],
    addEventListener(type, listener) { documentListeners[type] = listener; },
  };
  vm.runInNewContext(shortcutSource, vm.createContext({ window, document }));
  return { button, documentListeners, window, setPayload(value) { currentPayload = value; } };
}

test('shortcut compatibility module preserves its public highlight controls', () => {
  const env = loadShortcutModule({});
  assert.equal(typeof env.window.addShortcutHighlight, 'function');
  assert.equal(typeof env.window.clearShortcutHighlight, 'function');

  env.window.addShortcutHighlight(env.button);
  assert.ok(env.button.classes.has('shortcut-active'));
  assert.ok(env.button.classes.has('active'));
  env.window.clearShortcutHighlight();
  assert.equal(env.button.classes.size, 0);
});

test('shortcut compatibility module keeps shortcut results highlighted and clears explicit preferences', async () => {
  const env = loadShortcutModule({ data: { weights: { scenery: 1 }, input_method: 'shortcut' } });
  env.window.addShortcutHighlight(env.button);
  await env.window.fetch('/api/chat');
  await new Promise((resolve) => setImmediate(resolve));
  assert.ok(env.button.classes.has('shortcut-active'));

  env.setPayload({ data: { weights: { scenery: 1 }, input_method: 'natural_language' } });
  await env.window.fetch('/api/chat');
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(env.button.classes.size, 0);
});

function makeElement(tagName) {
  const classes = new Set();
  const children = [];
  let html = '';
  return {
    tagName,
    children,
    className: '',
    classList: {
      add(name) { classes.add(name); },
      remove(name) { classes.delete(name); },
    },
    appendChild(child) { children.push(child); child.parentNode = this; return child; },
    set innerHTML(value) { html = value; if (value === '') children.length = 0; },
    get innerHTML() { return html; },
    setAttribute() {},
  };
}

test('legacy candidate picker keeps its global show and hide API outside the main controller', () => {
  let container = null;
  const document = {
    getElementById(id) { return id === 'candidates-panel' ? container : null; },
    createElement(tagName) { return makeElement(tagName); },
    querySelector() { return null; },
    body: {
      appendChild(element) { container = element; element.parentNode = this; },
    },
  };
  const window = {};
  vm.runInNewContext(pickerSource, vm.createContext({ window, document, setTimeout }));

  assert.equal(typeof window.showCandidateCards, 'function');
  assert.equal(typeof window.hideCandidateCards, 'function');
  window.showCandidateCards([], '工学部');
  assert.equal(container.children[0].textContent, '暂时没有可展示的地点，请调整关键词或范围后重试。');
  window.hideCandidateCards();
  assert.equal(container.children.length, 0);
});
