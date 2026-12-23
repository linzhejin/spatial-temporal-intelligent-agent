const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function controllerHarness(options = {}) {
  const calls = [];
  const inputEvents = [];
  const buttonClasses = new Set();
  const button = {
    classList: {
      add(name) { buttonClasses.add(name); },
      remove(...names) { for (const name of names) buttonClasses.delete(name); },
      toggle(name, enabled) {
        if (enabled) buttonClasses.add(name);
        else buttonClasses.delete(name);
      },
    },
    blur() { calls.push('blur'); },
  };
  const input = {
    value: options.initialText || '',
    dispatchEvent(event) { inputEvents.push(event.type); },
  };
  const submitButton = { click() { calls.push('submit'); } };
  const voice = {
    capability() { return options.capability || { ok: true }; },
    press(callbacks) { calls.push('press'); this.callbacks = callbacks; },
    release() { calls.push('release'); },
    cancel() { calls.push('cancel'); },
    setCancelHint(value) { calls.push(['cancel-hint', value]); },
  };
  const window = {};
  const document = {};
  const context = vm.createContext({ window, document, console });
  vm.runInContext(fs.readFileSync(require.resolve('../../static/js/voice-hold.js'), 'utf8'), context);
  const banners = [];
  const controller = window.WhuWalkerVoiceHold.createController({
    getVoiceInput: () => voice,
    getInput: () => input,
    getVoiceButton: () => button,
    getSubmitButton: () => submitButton,
    emitInput: (element) => element.dispatchEvent({ type: 'input' }),
    showUnsupported: (reason) => banners.push({ type: 'unsupported', reason }),
    showError: (message) => banners.push({ type: 'error', message }),
  });
  return { controller, calls, input, inputEvents, buttonClasses, voice, banners };
}

test('swiping beyond the cancel threshold cancels recognition and restores prior input', () => {
  const h = controllerHarness({ initialText: '  去图书馆  ' });
  h.controller.start(200, 8);
  assert.equal(typeof h.voice.callbacks.onFinal, 'function');
  h.voice.callbacks.onInterim('再去樱顶');
  assert.equal(h.input.value, '去图书馆 再去樱顶');

  h.controller.move(129, 8);
  assert.equal(h.controller.isCancelled(), true);
  h.controller.end(8, false);
  h.voice.callbacks.onStateChange('idle');

  assert.deepEqual(h.calls.filter((x) => typeof x === 'string'), ['press', 'blur', 'cancel', 'blur']);
  assert.deepEqual(h.calls.filter(Array.isArray), [['cancel-hint', true]]);
  assert.equal(h.input.value, '去图书馆');
  assert.deepEqual(h.inputEvents, ['input', 'input']);
  assert.equal(h.buttonClasses.has('listening'), false);
  assert.equal(h.buttonClasses.has('will-cancel'), false);
});

test('pointer mismatch is ignored and a valid release submits one final transcript', () => {
  const h = controllerHarness({ initialText: '去图书馆' });
  h.controller.start(100, 3);
  h.controller.move(10, 4);
  h.controller.end(4, false);
  assert.equal(h.controller.isCancelled(), false);
  assert.equal(h.controller.isActive(), true);

  h.voice.callbacks.onFinal('再去樱顶');
  assert.equal(h.input.value, '去图书馆 再去樱顶');
  assert.equal(h.calls.includes('submit'), true);
  h.controller.end(3, false);
  assert.equal(h.calls.includes('release'), true);
  h.voice.callbacks.onStateChange('idle');
  assert.equal(h.input.value, '去图书馆 再去樱顶');
});

test('unsupported voice capability is reported without starting recognition', () => {
  const h = controllerHarness({ capability: { ok: false, reason: 'permission' } });
  h.controller.start(100, 3);

  assert.deepEqual(h.banners, [{ type: 'unsupported', reason: 'permission' }]);
  assert.equal(h.calls.includes('press'), false);
  assert.equal(h.controller.isActive(), false);
});
