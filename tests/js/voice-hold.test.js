const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function setup() {
  const calls = [];
  const element = () => ({ classList: { add() {}, remove() {}, toggle() {} }, style: {},
    setAttribute() {}, querySelector() { return element(); }, offsetWidth: 1, textContent: '' });
  const window = { WhuWalkerVoice: {
    press() { calls.push('press'); }, release() { calls.push('release'); }, cancel() { calls.push('cancel'); },
  } };
  const context = vm.createContext({ window, navigator: {}, document: { createElement: element,
    body: { appendChild() {} } }, console });
  vm.runInContext(fs.readFileSync(require.resolve('../../static/js/voice-input.js'), 'utf8'), context);
  const results = [];
  window.WhuWalkerVoiceInput.press({ onFinal(text) { results.push(text); } });
  return { window, calls, results };
}

test('native recognition waits for release even if a final result arrives early', () => {
  const t = setup();
  t.window.__whuWalkerVoiceCallback({ event: 'final', text: '去图书馆' });
  assert.deepEqual(t.results, []);
  assert.equal(t.window.WhuWalkerVoiceInput.isHolding(), true);
  t.window.WhuWalkerVoiceInput.release();
  t.window.__whuWalkerVoiceCallback({ event: 'end' });
  assert.deepEqual(t.results, ['去图书馆']);
});

test('native recognition appends final segments separated by pauses', () => {
  const t = setup();
  t.window.__whuWalkerVoiceCallback({ event: 'final', text: '去图书馆' });
  t.window.__whuWalkerVoiceCallback({ event: 'final', text: '再去樱顶' });
  assert.deepEqual(t.results, []);
  t.window.WhuWalkerVoiceInput.release();
  t.window.__whuWalkerVoiceCallback({ event: 'end' });
  assert.deepEqual(t.results, ['去图书馆再去樱顶']);
});

test('an early final result is discarded when the hold is cancelled', () => {
  const t = setup();
  t.window.__whuWalkerVoiceCallback({ event: 'final', text: '去图书馆' });
  t.window.WhuWalkerVoiceInput.cancel();
  assert.deepEqual(t.results, []);
});

test('browser recognition restarts after a pause and sends all final segments on release', () => {
  let recognition, starts = 0, nextTimer = 0;
  const timers = new Map();
  const element = () => ({ classList: { add() {}, remove() {}, toggle() {} }, style: {},
    setAttribute() {}, querySelector() { return element(); }, offsetWidth: 1 });
  function SpeechRecognition() { recognition = this; starts += 1; }
  SpeechRecognition.prototype.start = function () {};
  SpeechRecognition.prototype.stop = function () {};
  const window = {
    SpeechRecognition,
    setTimeout(callback) { const id = ++nextTimer; timers.set(id, callback); return id; },
    clearTimeout(id) { timers.delete(id); },
  };
  const context = vm.createContext({ window, navigator: {}, document: { createElement: element,
    body: { appendChild() {} } }, console });
  vm.runInContext(fs.readFileSync(require.resolve('../../static/js/voice-input.js'), 'utf8'), context);
  const results = [];
  window.WhuWalkerVoiceInput.press({ onFinal(text) { results.push(text); } });
  let first = recognition;
  first.onstart();
  const firstResult = [{ transcript: '去图书馆' }];
  firstResult.isFinal = true;
  first.onresult({ resultIndex: 0, results: [firstResult] });
  first.onend();
  const restart = timers.entries().next().value;
  timers.delete(restart[0]);
  restart[1]();
  assert.equal(starts, 2);
  assert.equal(window.WhuWalkerVoiceInput.isHolding(), true);

  const second = recognition;
  second.onstart();
  const secondResult = [{ transcript: '再去樱顶' }];
  secondResult.isFinal = true;
  second.onresult({ resultIndex: 0, results: [secondResult] });
  assert.deepEqual(results, []);
  window.WhuWalkerVoiceInput.release();
  second.onend();
  assert.deepEqual(results, ['去图书馆再去樱顶']);
});

test('browser no-speech pause restarts while the button remains held', () => {
  let recognition, starts = 0, nextTimer = 0;
  const timers = new Map();
  const element = () => ({ classList: { add() {}, remove() {}, toggle() {} }, style: {},
    setAttribute() {}, querySelector() { return element(); }, offsetWidth: 1 });
  function SpeechRecognition() { recognition = this; starts += 1; }
  SpeechRecognition.prototype.start = function () {};
  SpeechRecognition.prototype.stop = function () {};
  const window = {
    SpeechRecognition,
    setTimeout(callback) { const id = ++nextTimer; timers.set(id, callback); return id; },
    clearTimeout(id) { timers.delete(id); },
  };
  const context = vm.createContext({ window, navigator: {}, document: { createElement: element,
    body: { appendChild() {} } }, console });
  vm.runInContext(fs.readFileSync(require.resolve('../../static/js/voice-input.js'), 'utf8'), context);
  window.WhuWalkerVoiceInput.press({});
  const first = recognition;
  first.onstart();
  first.onerror({ error: 'no-speech' });
  first.onend();
  const restart = timers.entries().next().value;
  timers.delete(restart[0]);
  restart[1]();
  assert.equal(starts, 2);
  assert.equal(window.WhuWalkerVoiceInput.isHolding(), true);
  window.WhuWalkerVoiceInput.cancel();
});
