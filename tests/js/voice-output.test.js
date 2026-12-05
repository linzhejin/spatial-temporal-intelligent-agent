const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function voiceOutput(options = {}) {
  const spoken = [];
  const pendingTimeouts = [];
  let active = null;
  const synth = {
    paused: false,
    getVoices() { return [{ lang: 'zh-CN' }]; },
    cancel() {
      if (active && active.onend) active.onend();
      active = null;
      spoken.push({ type: 'cancel' });
    },
    resume() {},
    speak(utterance) {
      active = utterance;
      spoken.push({ type: 'speak', text: utterance.text });
    },
  };
  function SpeechSynthesisUtterance(text) {
    this.text = text;
  }
  const nativeCalls = [];
  const nativeBridge = options.native ? (options.legacyNative ? {
    speak(text) { nativeCalls.push({ text }); return true; },
    stop() { spoken.push({ type: 'native-stop' }); },
    setMuted() {},
  } : {
    speakWithId(text, id) { nativeCalls.push({ text, id }); return true; },
    stop() { spoken.push({ type: 'native-stop' }); },
    setMuted() {},
  }) : null;
  const window = {
    speechSynthesis: synth,
    localStorage: { getItem() { return null; }, setItem() {} },
    addEventListener() {},
    WhuWalkerTts: nativeBridge,
  };
  const context = vm.createContext({
    window, document: { addEventListener() {} }, SpeechSynthesisUtterance,
    setInterval() { return 1; }, clearInterval() {},
    setTimeout(callback, delay) {
      const timer = { callback, delay, cancelled: false };
      pendingTimeouts.push(timer);
      return timer;
    },
    clearTimeout(timer) { if (timer) timer.cancelled = true; }, console,
  });
  vm.runInContext(fs.readFileSync(require.resolve('../../static/js/voice-output.js'), 'utf8'), context);
  return { voice: window.WhuWalkerVoiceOutput, spoken, nativeCalls, window, finish() {
    if (active && active.onend) active.onend();
    active = null;
  }, advanceTimeout() {
    const timer = pendingTimeouts.shift();
    if (timer && !timer.cancelled) timer.callback();
  } };
}

test('ordinary navigation prompts queue without cutting off the current sentence', () => {
  const { voice, spoken, finish } = voiceOutput();
  voice.speak('前方右转', { priority: 'normal' });
  voice.speak('随后进入樱园路', { priority: 'normal' });
  assert.deepEqual(spoken.filter((x) => x.type === 'speak').map((x) => x.text), ['前方右转']);
  assert.equal(spoken.some((x) => x.type === 'cancel'), false);
  finish();
  assert.deepEqual(spoken.filter((x) => x.type === 'speak').map((x) => x.text), [
    '前方右转', '随后进入樱园路',
  ]);
});

test('a stalled browser speech callback cannot block all later guidance', () => {
  const { voice, spoken, advanceTimeout } = voiceOutput();
  voice.speak('当前语音没有返回完成事件');
  voice.speak('下一条指引');
  advanceTimeout();
  assert.deepEqual(spoken.filter((x) => x.type === 'speak').map((x) => x.text), [
    '当前语音没有返回完成事件', '下一条指引',
  ]);
});

test('urgent route changes preempt lower priority speech and are spoken next', () => {
  const { voice, spoken } = voiceOutput();
  voice.speak('前方右转', { priority: 'normal' });
  voice.speak('已偏航，正在重新规划', { priority: 'urgent' });
  assert.deepEqual(spoken.filter((x) => x.type === 'speak').map((x) => x.text), [
    '前方右转', '已偏航，正在重新规划',
  ]);
  assert.equal(spoken.filter((x) => x.type === 'cancel').length, 1);
});

test('critical reroute alerts replace queued stale guidance', () => {
  const { voice, spoken } = voiceOutput();
  voice.speak('前方右转', { priority: 'urgent' });
  voice.speak('随后进入樱园路', { priority: 'urgent' });
  voice.speak('已偏离路线，正在重新规划', { priority: 'critical' });
  assert.deepEqual(spoken.filter((x) => x.type === 'speak').map((x) => x.text), [
    '前方右转', '已偏离路线，正在重新规划',
  ]);
  assert.equal(spoken.filter((x) => x.type === 'cancel').length, 1);
});

test('repeated queued instruction text is deduplicated', () => {
  const { voice, spoken } = voiceOutput();
  voice.speak('前方右转', { priority: 'normal' });
  voice.speak('随后左转', { priority: 'normal' });
  voice.speak('随后左转', { priority: 'normal' });
  assert.deepEqual(spoken.filter((x) => x.type === 'speak').map((x) => x.text), ['前方右转']);
});

test('concise voice mode shortens guidance and cycles through standard, concise, and silent', () => {
  const { voice, spoken } = voiceOutput();
  assert.equal(voice.getMode(), 'standard');
  assert.equal(voice.cycleMode(), 'concise');
  voice.speak('50米后右转，进入樱园路');
  assert.equal(spoken.find((x) => x.type === 'speak').text, '50米后右转');
  assert.equal(voice.cycleMode(), 'silent');
  assert.equal(voice.speak('这条不应播出'), false);
  assert.equal(voice.cycleMode(), 'standard');
});

test('native TTS queue advances only after its matching utterance completion', () => {
  const { voice, nativeCalls, window } = voiceOutput({ native: true });
  voice.speak('前方右转');
  voice.speak('随后进入樱园路');
  assert.deepEqual(nativeCalls.map((x) => x.text), ['前方右转']);
  window.__whuWalkerTtsCallback({ event: 'complete', id: nativeCalls[0].id });
  assert.deepEqual(nativeCalls.map((x) => x.text), ['前方右转', '随后进入樱园路']);
});

test('older Android bridge without completion IDs remains compatible and queues safely', () => {
  const { voice, nativeCalls, advanceTimeout } = voiceOutput({ native: true, legacyNative: true });
  voice.speak('前方右转');
  voice.speak('随后进入樱园路');
  assert.deepEqual(nativeCalls.map((x) => x.text), ['前方右转']);
  advanceTimeout();
  assert.deepEqual(nativeCalls.map((x) => x.text), ['前方右转', '随后进入樱园路']);
});

test('native TTS error falls back to browser speech for the current instruction', () => {
  const { voice, spoken, nativeCalls, window } = voiceOutput({ native: true });
  voice.speak('前方右转');
  window.__whuWalkerTtsCallback({ event: 'error', id: nativeCalls[0].id });
  assert.deepEqual(spoken.filter((x) => x.type === 'speak').map((x) => x.text), ['前方右转']);
});

test('late native TTS error from a preempted phrase cannot disrupt the new alert', () => {
  const { voice, spoken, nativeCalls, window } = voiceOutput({ native: true });
  voice.speak('普通路线提示');
  const interruptedId = nativeCalls[0].id;
  voice.speak('紧急偏航提示', { priority: 'critical' });
  const alertId = nativeCalls[1].id;
  window.__whuWalkerTtsCallback({ event: 'error', id: interruptedId });
  assert.equal(nativeCalls.length, 2);
  assert.equal(spoken.some((x) => x.type === 'speak'), false);
  window.__whuWalkerTtsCallback({ event: 'complete', id: alertId });
});
