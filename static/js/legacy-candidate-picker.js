/* ========================================================================
   珞珈智行 · T-022 场景 3 候选 POI 交互卡片（候选点选择闭环）
   · Append-only IIFE，命名空间：window.showCandidateCards
   · 不修改任何原有函数、不覆盖原有全局变量
   · 卡片点击 → 自动触发路线规划（复用现有提交流程）
   · Fail-soft：任何错误不影响原 app.js 核心功能
   ======================================================================== */
(function () {
    'use strict';

    var CONTAINER_ID = 'candidates-panel';

    // =============== 内部状态 ===============
    var currentStartName = '';
    var $container = null;

    // =============== 创建容器 DOM ===============
    function ensureContainer() {
        var el = document.getElementById(CONTAINER_ID);
        if (el) {
            el.innerHTML = '';
            return el;
        }
        el = document.createElement('div');
        el.id = CONTAINER_ID;
        el.className = 'legacy-candidate-panel';

        var resultsSec = document.getElementById('results-section');
        if (resultsSec && resultsSec.parentNode) {
            resultsSec.parentNode.insertBefore(el, resultsSec);
        } else {
            var inputSec = document.querySelector('.input-section');
            if (inputSec && inputSec.parentNode) {
                inputSec.parentNode.insertBefore(el, inputSec.nextSibling);
            } else {
                var mainEl = document.querySelector('.app-main') || document.querySelector('main');
                if (mainEl) {
                    mainEl.appendChild(el);
                } else {
                    document.body.appendChild(el);
                }
            }
        }
        return el;
    }

    // =============== 候选 POI 点击处理 ===============
    function onCandidateClick(candidateName) {
        var query = '从' + currentStartName + '到' + candidateName;
        var input = document.getElementById('nl-input')
            || document.querySelector('input[type="text"]')
            || document.querySelector('textarea');

        if (input) {
            input.value = query;
        }

        var submitBtn = document.getElementById('submit-btn');
        if (submitBtn) {
            setTimeout(function () {
                submitBtn.click();
            }, 80);
        } else {
            if (input) {
                var ev;
                if (typeof KeyboardEvent === 'function') {
                    ev = new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', which: 13, keyCode: 13, bubbles: true });
                } else {
                    ev = document.createEvent('Event');
                    ev.initEvent('keydown', true, true);
                    ev.key = 'Enter'; ev.which = 13; ev.keyCode = 13;
                }
                input.dispatchEvent(ev);
            }
        }

        if ($container) $container.classList.add('is-routing');
    }

    // =============== 渲染候选卡片 ===============
    function renderCards(candidates, startName) {
        $container = ensureContainer();
        currentStartName = startName || '';

        $container.classList.remove('is-routing');
        if (!candidates || candidates.length === 0) {
            var empty = document.createElement('p');
            empty.className = 'legacy-candidate-empty';
            empty.textContent = '暂时没有可展示的地点，请调整关键词或范围后重试。';
            $container.appendChild(empty);
            return;
        }
        var heading = document.createElement('div');
        heading.className = 'legacy-candidate-heading';
        heading.textContent = '候选地点 · 点击后规划路线 · 搜索中心 ' + (currentStartName || '未说明');
        $container.appendChild(heading);
        var list = document.createElement('div');
        list.className = 'legacy-candidate-list';
        candidates.slice(0, 4).forEach(function (candidate) {
            var card = document.createElement('button');
            card.type = 'button';
            card.className = 'candidate-card legacy-candidate-card';
            card.setAttribute('data-candidate-name', String(candidate.name || ''));
            var name = document.createElement('span');
            name.className = 'candidate-name';
            name.textContent = candidate.name || '未命名地点';
            var meta = document.createElement('span');
            meta.className = 'candidate-meta';
            var category = document.createElement('span');
            category.className = 'candidate-cat';
            category.textContent = candidate.subcategory_label || candidate.category_label || candidate.type || '地点';
            meta.appendChild(category);
            var distance = document.createElement('span');
            distance.className = 'candidate-dist';
            distance.textContent = candidate.distance_m == null ? '距离暂无'
                : '约 ' + (candidate.distance_m >= 1000
                    ? (candidate.distance_m / 1000).toFixed(1) + ' km'
                    : Math.round(candidate.distance_m) + ' m');
            meta.appendChild(distance);
            card.append(name, meta);
            list.appendChild(card);
        });
        $container.appendChild(list);
        $container.onclick = function (e) {
            var card = e.target.closest('.candidate-card');
            if (!card) return;
            var name = card.getAttribute('data-candidate-name');
            if (name) {
                onCandidateClick(name);
            }
        };
    }

    // =============== 公开命名空间 ===============
    window.showCandidateCards = function (candidates, startName) {
        try {
            renderCards(candidates, startName);
        } catch (e) {
            console.warn('showCandidateCards 渲染失败:', e);
        }
    };

    window.hideCandidateCards = function () {
        try {
            var el = document.getElementById(CONTAINER_ID);
            if (el) {
                el.innerHTML = '';
            }
        } catch (e) { /* 静默忽略 */ }
    };
})();
