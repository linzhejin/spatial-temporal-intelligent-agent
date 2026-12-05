/* ========================================================================
   珞珈智行 · 语音播报（voice-output.js）
   · APK 内优先走 Android 原生 TextToSpeech（window.WhuWalkerTts 桥）
   · 浏览器/PWA 降级 Web Speech API（speechSynthesis，zh-CN）
   · 普通指令排队；只有偏航和路线变更等紧急提示可以抢播
   · 静音偏好持久化 localStorage；任何异常 fail-soft，绝不影响导航主流程
   ======================================================================== */
(function () {
    'use strict';

    var MUTE_KEY = 'whu_walker:voice_muted';
    var MODE_KEY = 'whu_walker:voice_mode';
    var synth = window.speechSynthesis || null;
    var zhVoice = null;
    var voicesTried = false;

    function safeLsGet(k) {
        try { return window.localStorage.getItem(k); } catch (e) { return null; }
    }
    function safeLsSet(k, v) {
        try { window.localStorage.setItem(k, v); } catch (e) { /* ignore */ }
    }

    var mode = safeLsGet(MODE_KEY) || (safeLsGet(MUTE_KEY) === '1' ? 'silent' : 'standard');
    if (['standard', 'concise', 'silent'].indexOf(mode) < 0) mode = 'standard';
    var muted = mode === 'silent';
    var nativeBroken = false;   // 原生 TTS 引擎确认不可用/连续失败后，不再走桥
    var warnedOnce = {};        // 各类提示每会话最多弹一次
    var queue = [];
    var active = null;
    var activeTimer = null;
    var nextId = 1;
    var recentText = {};

    // 提前挑一个中文语音（Chrome 语音表异步加载，需要 onvoiceschanged）
    function pickZhVoice() {
        if (!synth || voicesTried) return;
        try {
            var list = synth.getVoices() || [];
            if (!list.length) return;
            voicesTried = true;
            // 优先大陆普通话，其次任意中文
            zhVoice = list.filter(function (v) { return /zh(-|_)?(CN|Hans)/i.test(v.lang); })[0]
                || list.filter(function (v) { return /^zh/i.test(v.lang); })[0]
                || null;
        } catch (e) { /* ignore */ }
    }
    if (synth) {
        pickZhVoice();
        synth.onvoiceschanged = pickZhVoice;
        // iOS Safari：长会话中 synth 会卡死，周期性 resume
        setInterval(function () {
            try { if (synth.paused) synth.resume(); } catch (e) { /* ignore */ }
        }, 5000);
    }

    // Android 原生桥是否就绪（APK MainActivity 注入 WhuWalkerTts）
    function apkBridge() {
        try {
            if (window.WhuWalkerTts && (typeof window.WhuWalkerTts.speakWithId === 'function'
                    || typeof window.WhuWalkerTts.speak === 'function')) {
                return window.WhuWalkerTts;
            }
        } catch (e) { /* 跨域访问异常时视为不存在 */ }
        return null;
    }

    // 自绘轻提示（不依赖 app.js，避免循环耦合）：3.5s 自动消失，可点关
    function showVoiceHint(msg) {
        try {
            var el = document.createElement('div');
            el.textContent = msg;
            el.style.cssText = 'position:fixed;left:50%;bottom:118px;transform:translateX(-50%);z-index:1400;'
                + 'max-width:88%;padding:10px 14px;background:rgba(33,33,33,0.92);color:#fff;'
                + 'font-size:13px;line-height:1.5;border-radius:8px;box-shadow:0 4px 16px rgba(0,0,0,0.3);'
                + 'pointer-events:auto;cursor:pointer;text-align:center;';
            document.body.appendChild(el);
            var timer = setTimeout(function () { if (el.parentNode) el.parentNode.removeChild(el); }, 3500);
            el.addEventListener('click', function () {
                clearTimeout(timer);
                if (el.parentNode) el.parentNode.removeChild(el);
            });
        } catch (e) { /* ignore */ }
    }

    function notifyTtsProblem(kind) {
        if (warnedOnce[kind]) return;
        warnedOnce[kind] = true;
        if (kind === 'volume0') {
            showVoiceHint('手机媒体音量为 0，调高音量即可听到导航播报');
        } else {
            nativeBroken = true;
            showVoiceHint('系统语音引擎出现问题，正在切换备用播报；如仍无声音，可查看屏幕转向提示');
        }
    }

    function finishSpeech(id) {
        if (!active || String(active.id) !== String(id)) return;
        if (activeTimer) { clearTimeout(activeTimer); activeTimer = null; }
        active = null;
        playNext();
    }

    function clearActiveTimer() {
        if (!activeTimer) return;
        clearTimeout(activeTimer);
        activeTimer = null;
    }

    function failoverToBrowser(id) {
        if (!active || String(active.id) !== String(id)) return;
        clearActiveTimer();
        nativeBroken = true;
        active.backend = 'browser';
        if (!speakViaBrowser(active)) finishSpeech(id);
    }

    // 原生引擎状态回调（MainActivity.emitTtsStatus 注入）。
    window.__whuWalkerTtsCallback = function (d) {
        if (!d || !d.event) return;
        if (d.event === 'volume0') { notifyTtsProblem('volume0'); return; }
        if (d.event === 'complete') { finishSpeech(d.id); return; }
        if (d.event === 'unavailable' || d.event === 'error') {
            var nativeActive = active && (active.backend === 'native' || active.backend === 'native-legacy');
            var matchesActive = nativeActive && (d.id == null
                || (active.backend === 'native' && String(active.id) === String(d.id)));
            if (d.id != null && !matchesActive) return;
            console.warn('[TTS] 原生引擎状态:', d.event);
            notifyTtsProblem('engine');
            if (matchesActive) failoverToBrowser(active.id);
        }
    };

    function speakViaBrowser(item) {
        if (!synth) return false;
        try {
            var u = new SpeechSynthesisUtterance(item.text);
            u.lang = 'zh-CN';
            u.rate = mode === 'concise' ? 1.12 : 1.0;
            u.pitch = 1.0;
            u.volume = 1.0;
            if (zhVoice) u.voice = zhVoice;
            u.onend = function () { finishSpeech(item.id); };
            u.onerror = function () { finishSpeech(item.id); };
            synth.speak(u);
            var watchdogMs = Math.max(5000, Math.min(20000, item.text.length * 500 + 3000));
            activeTimer = setTimeout(function () { finishSpeech(item.id); }, watchdogMs);
            return true;
        } catch (e) {
            console.warn('[TTS] speechSynthesis 播报失败:', e);
            return false;
        }
    }

    function stopActiveBackend(item) {
        if (!item) return;
        if (item.backend === 'native' || item.backend === 'native-legacy') {
            var bridge = apkBridge();
            if (bridge && typeof bridge.stop === 'function') {
                try { bridge.stop(); } catch (e) { /* ignore */ }
            }
        } else if (synth) {
            try { synth.cancel(); } catch (e) { /* ignore */ }
        }
    }

    function playNext() {
        if (muted || active) return;
        var now = Date.now();
        queue = queue.filter(function (item) { return item.expiresAt > now; });
        if (!queue.length) return;
        var item = queue.shift();
        var bridge = nativeBroken ? null : apkBridge();
        active = item;
        if (bridge && typeof bridge.speakWithId === 'function') {
            item.backend = 'native';
            try {
                if (bridge.speakWithId(item.text, String(item.id)) !== false) return;
            } catch (e) { /* 桥异常降级浏览器 */ }
        }
        if (bridge && typeof bridge.speak === 'function') {
            item.backend = 'native-legacy';
            try {
                if (bridge.speak(item.text) !== false) {
                    // 旧 APK 没有播报完成回执，只能按中文语速估算结束时间并继续队列。
                    var estimatedMs = Math.max(1400, Math.min(10000, item.text.length * 420 + 600));
                    activeTimer = setTimeout(function () { finishSpeech(item.id); }, estimatedMs);
                    return;
                }
            } catch (e) { /* 兼容桥异常时转浏览器语音 */ }
        }
        item.backend = 'browser';
        if (!speakViaBrowser(item)) finishSpeech(item.id);
    }

    function simplify(text) {
        return text.replace(/^导航开始，/, '开始，')
            .replace(/^已为您重新规划路线$/, '路线已重算')
            .replace(/，进入[^，。]+$/, '');
    }

    function priorityValue(value) {
        if (value === 'critical' || value === 4) return 4;
        if (value === 'urgent' || value === 3) return 3;
        if (value === 'high' || value === 2) return 2;
        return 1;
    }

    var VoiceOutput = {
        /** 普通指令顺序播放；更重要的路线变化可抢播。 */
        speak: function (text, opts) {
            if (!text) return;
            if (muted) return false;
            var msg = mode === 'concise' ? simplify(String(text)) : String(text);
            var priority = priorityValue(opts && opts.priority);
            var now = Date.now();
            if ((active && active.text === msg)
                    || queue.some(function (item) { return item.text === msg; })
                    || (recentText[msg] && now - recentText[msg] < 1800)) return false;

            var item = {
                id: nextId++, text: msg, priority: priority,
                expiresAt: now + (priority >= 3 ? 12000 : 30000),
            };
            recentText[msg] = now;
            Object.keys(recentText).forEach(function (key) {
                if (now - recentText[key] > 10000) delete recentText[key];
            });

            if (active && priority > active.priority) {
                var interrupted = active;
                clearActiveTimer();
                active = null;
                queue = queue.filter(function (queued) { return queued.priority > priority; });
                stopActiveBackend(interrupted);
                queue.unshift(item);
            } else {
                queue.push(item);
                queue.sort(function (a, b) {
                    return b.priority - a.priority || a.id - b.id;
                });
            }
            playNext();
            return true;
        },

        stop: function () {
            queue = [];
            var current = active;
            clearActiveTimer();
            active = null;
            stopActiveBackend(current);
        },

        isMuted: function () { return muted; },
        getMode: function () { return mode; },

        setMode: function (nextMode) {
            if (['standard', 'concise', 'silent'].indexOf(nextMode) < 0) return mode;
            mode = nextMode;
            muted = mode === 'silent';
            safeLsSet(MODE_KEY, mode);
            safeLsSet(MUTE_KEY, muted ? '1' : '0');
            if (muted) this.stop();
            var bridge = apkBridge();
            if (bridge && typeof bridge.setMuted === 'function') {
                try { bridge.setMuted(muted); } catch (e) { /* ignore */ }
            }
            return mode;
        },

        cycleMode: function () {
            var modes = ['standard', 'concise', 'silent'];
            return this.setMode(modes[(modes.indexOf(mode) + 1) % modes.length]);
        },

        setMuted: function (v) {
            return this.setMode(v ? 'silent' : 'standard') === 'silent';
        },

        toggleMuted: function () {
            if (muted) this.setMode('standard');
            else this.setMode('silent');
            return muted;
        },

        /** 播报前预热（用户点「开始导航」时调用，解锁移动端语音自动播放限制） */
        warmup: function () {
            if (muted) return;
            var bridge = apkBridge();
            if (bridge) return;
            if (synth) {
                try {
                    var u = new SpeechSynthesisUtterance(' ');
                    u.volume = 0;
                    synth.speak(u);
                } catch (e) { /* ignore */ }
            }
        },

        supported: function () { return !!(apkBridge() || synth); },
    };

    // Android 前台导航服务运行时允许锁屏播报；普通网页隐藏后仍停止语音。
    function navigationServiceActive() {
        var bridge = window.WhuWalkerLocation;
        try { return !!(bridge && typeof bridge.isNavigationActive === 'function'
            && bridge.isNavigationActive()); } catch (e) { return false; }
    }
    document.addEventListener('visibilitychange', function () {
        if (document.visibilityState === 'hidden' && !navigationServiceActive()) VoiceOutput.stop();
    });
    window.addEventListener('pagehide', function () {
        if (!navigationServiceActive()) VoiceOutput.stop();
    });

    window.WhuWalkerVoiceOutput = VoiceOutput;
})();
