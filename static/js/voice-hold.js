/* 按住说话交互控制器。DOM 与语音识别能力通过回调注入，便于独立验证。 */
(function () {
    'use strict';

    function createController(options) {
        var active = false;
        var pointerId = null;
        var startY = 0;
        var cancelled = false;
        var committed = false;
        var baseText = '';
        var cancelDistance = 70;

        function getButton() {
            return options.getVoiceButton ? options.getVoiceButton() : null;
        }

        function setButtonState(listening) {
            var button = getButton();
            if (button) button.classList.toggle('listening', !!listening);
        }

        function resetButton() {
            var button = getButton();
            if (!button) return;
            button.classList.remove('listening', 'will-cancel');
            button.blur();
        }

        function emitInput(input) {
            if (options.emitInput) options.emitInput(input);
        }

        function start(clientY, id) {
            var voiceInput = options.getVoiceInput && options.getVoiceInput();
            var input = options.getInput && options.getInput();
            var button = getButton();
            if (!voiceInput || !input || active) return;

            var capability = voiceInput.capability();
            if (!capability.ok) {
                if (options.showUnsupported) options.showUnsupported(capability.reason);
                return;
            }

            active = true;
            pointerId = id;
            startY = clientY;
            cancelled = false;
            committed = false;
            baseText = input.value.trim();

            if (button) button.classList.add('listening');
            voiceInput.press({
                onStateChange: function (state) {
                    setButtonState(state === 'listening');
                    if (state === 'idle') {
                        active = false;
                        resetButton();
                        if (!committed) {
                            input.value = baseText;
                            emitInput(input);
                        }
                    }
                },
                onInterim: function (text) {
                    input.value = baseText ? (baseText + ' ' + text) : text;
                    emitInput(input);
                },
                onFinal: function (text) {
                    committed = true;
                    input.value = baseText ? (baseText + ' ' + text) : text;
                    emitInput(input);
                    setButtonState(false);
                    var submitButton = options.getSubmitButton && options.getSubmitButton();
                    if (submitButton && text.trim()) submitButton.click();
                },
                onUnsupported: function (reason) {
                    setButtonState(false);
                    if (options.showUnsupported) options.showUnsupported(reason);
                },
                onError: function (message) {
                    setButtonState(false);
                    if (options.showError) options.showError(message);
                },
            });
        }

        function move(clientY, id) {
            if (!active || id !== pointerId || cancelled) return;
            if (startY - clientY > cancelDistance) {
                cancelled = true;
                var button = getButton();
                var voiceInput = options.getVoiceInput && options.getVoiceInput();
                if (button) {
                    button.classList.add('will-cancel');
                    button.classList.remove('listening');
                }
                if (voiceInput) voiceInput.setCancelHint(true);
            }
        }

        function end(id, abort) {
            if (!active || (id != null && id !== pointerId)) return;
            var voiceInput = options.getVoiceInput && options.getVoiceInput();
            active = false;
            resetButton();
            if (!voiceInput) return;
            if (abort || cancelled) voiceInput.cancel();
            else voiceInput.release();
        }

        return {
            start: start,
            move: move,
            end: end,
            isActive: function () { return active; },
            isCancelled: function () { return cancelled; },
            getPointerId: function () { return pointerId; },
        };
    }

    window.WhuWalkerVoiceHold = { createController: createController };
})();
