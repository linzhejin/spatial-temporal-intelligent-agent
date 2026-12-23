(function () {
  'use strict';

  function create(dependencies) {
    var state = dependencies.state;
    var chatIsNearLatest = dependencies.chatIsNearLatest;
    var scrollChatToLatest = dependencies.scrollChatToLatest;
    var trackEvent = dependencies.trackEvent;
    var handleNlSubmit = dependencies.handleNlSubmit;
    var plainAssistantText = dependencies.plainAssistantText;
    var gcjToLatLng = dependencies.gcjToLatLng;
    var divMarker = dependencies.divMarker;
    var escapeHtml = dependencies.escapeHtml;
    var L = dependencies.L;

    function candidateRouteQuery(candidate) {
        var name = String(candidate && candidate.name || '').trim();
        var startName = String(candidate && candidate.recommendation_start_name || '').trim();
        return startName && startName !== '我的位置'
            ? '从' + startName + '到' + name
            : '去' + name;
    }

    function clearActiveCandidateMarkers() {
        var clear = state.activeCandidateMarkerClear;
        state.activeCandidateMarkerClear = null;
        if (typeof clear === 'function') clear();
    }

    function repeatDiningSearchKey(candidates, options, pageSize) {
        var query = options && options.newSearch && String(options.query || '').trim();
        if (!query || query.length > 200 || candidates.length <= pageSize
                || !/(餐|食|饭|吃|干饭|宵夜)/.test(query)
                || /(最近|最靠近|距离最短|就近|(?:按|依|按照).{0,6}距离|从近到远|距离优先|越近越好)/.test(query)) return null;
        var diningTypes = ['canteen', 'restaurant', 'fastfood'];
        if (!candidates.every(function (place) {
            return place && diningTypes.indexOf(place.subcategory) >= 0
                && typeof (place.poi_id || place.place_id) === 'string'
                && (place.poi_id || place.place_id).length > 0;
        })) return null;
        var ids = candidates.map(function (place) { return place.poi_id || place.place_id; });
        if (new Set(ids).size !== ids.length) return null;
        var ordered = candidates.map(function (place, index) {
            return [ids[index], Number.isFinite(place.distance_m) ? place.distance_m : null];
        });
        return JSON.stringify([query.replace(/\s+/g, '').toLowerCase(), ordered]);
    }

    // 候选 POI 卡片（response_kind=candidates）：点击时沿用文字起点或当前选定位置
    function renderCandidateCards(candidates, taskId, taskRevision, options) {
        options = options || {};
        var chatContent = document.getElementById('chat-content');
        if (!chatContent || !candidates.length) return;
        clearActiveCandidateMarkers();
        var followLatest = chatIsNearLatest(chatContent);

        var row = document.createElement('div');
        row.className = 'chat-bubble-row';
        var wrap = document.createElement('div');
        wrap.className = 'candidate-cards';
        if (taskId) wrap.setAttribute('data-candidate-task-id', taskId);
        if (Number.isInteger(taskRevision)) {
            wrap.setAttribute('data-candidate-task-revision', String(taskRevision));
        }
        var diningTypes = ['canteen', 'restaurant', 'fastfood'];
        if (candidates.every(function (place) { return diningTypes.indexOf(place.subcategory) >= 0; })) {
            wrap.setAttribute('data-dining-selection', 'true');
            wrap.setAttribute('data-task-id', taskId || '');
            wrap.setAttribute('data-task-revision', Number.isInteger(taskRevision) ? String(taskRevision) : '');
        }
        row.appendChild(wrap);
        chatContent.appendChild(row);

        var pageSize = 4;
        var browseKey = repeatDiningSearchKey(candidates, options, pageSize);
        var previousPage = browseKey ? state.diningCandidatePages.get(browseKey) : undefined;
        var pageIndex = Number.isInteger(previousPage)
            ? (previousPage + 1) % Math.ceil(candidates.length / pageSize) : 0;
        var groupMarkers = [];
        var mapZoomHandler = null;
        var locked = false;

        function isCurrentGroup() {
            return !taskId || !Number.isInteger(taskRevision) ||
                (state.pendingServerTaskId === taskId && state.pendingServerTaskRevision === taskRevision);
        }

        function removeGroupMarkers() {
            if (state.map) groupMarkers.forEach(function (marker) { state.map.removeLayer(marker); });
            state.poiMarkers = state.poiMarkers.filter(function (marker) { return groupMarkers.indexOf(marker) < 0; });
            groupMarkers = [];
        }
        function clearGroupMarkers() {
            if (state.map && mapZoomHandler) state.map.off('zoomend', mapZoomHandler);
            mapZoomHandler = null;
            removeGroupMarkers();
        }
        state.activeCandidateMarkerClear = clearGroupMarkers;

        function disableStaleGroup() {
            wrap.querySelectorAll('button').forEach(function (button) { button.disabled = true; });
            var status = wrap.querySelector('.candidate-page-status');
            if (status) status.textContent = '这组候选已过期，请继续最新任务。';
            clearGroupMarkers();
        }

        function choose(p, fromMap) {
            if (locked) return;
            if (!isCurrentGroup()) { disableStaleGroup(); return; }
            locked = true;
            wrap.querySelectorAll('button').forEach(function (button) { button.disabled = true; });
            clearGroupMarkers();
            trackEvent(fromMap ? 'candidate_click_map' : 'candidate_click',
                { name: p.name, subcategory: p.subcategory || null });
            var continuation = taskId && Number.isInteger(taskRevision)
                ? { continuation_task_id: taskId, base_revision: taskRevision,
                    selected_poi_id: p.poi_id || p.place_id || null,
                    ui_action: { type: 'candidate_selection', task_id: taskId, task_revision: taskRevision,
                        poi_id: p.poi_id || p.place_id || null } }
                : { selected_poi_id: p.poi_id || p.place_id || null };
            handleNlSubmit(candidateRouteQuery(p), false, null, continuation);
        }

        function renderPage() {
            if (!isCurrentGroup()) { disableStaleGroup(); return; }
            clearGroupMarkers();
            wrap.textContent = '';
            wrap.setAttribute('data-candidate-page', String(pageIndex));
            if (browseKey) {
                state.diningCandidatePages.delete(browseKey);
                state.diningCandidatePages.set(browseKey, pageIndex);
                if (state.diningCandidatePages.size > 32) {
                    state.diningCandidatePages.delete(state.diningCandidatePages.keys().next().value);
                }
            }
            var start = pageIndex * pageSize;
            var visible = candidates.slice(start, start + pageSize);
            visible.forEach(function (p) {
                var entry = document.createElement('div');
                entry.className = 'candidate-entry';
                var btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'candidate-card';
                var placeId = p.poi_id || p.place_id;
                if (typeof placeId === 'string' && placeId) btn.setAttribute('data-poi-id', placeId);
                btn.setAttribute('aria-label', '选择地点 ' + String(p.name || ''));
                var indexEl = document.createElement('span');
                indexEl.className = 'candidate-index';
                indexEl.textContent = String(start + visible.indexOf(p) + 1);
                btn.appendChild(indexEl);
                var nameEl = document.createElement('span');
                nameEl.className = 'candidate-name';
                nameEl.textContent = p.name || '';
                btn.appendChild(nameEl);
                var reasonText = typeof p.recommendation_reason === 'string'
                    ? plainAssistantText(p.recommendation_reason) : '';
                if (reasonText) {
                    btn.setAttribute('aria-label', '选择地点 ' + String(p.name || '') + '。' + reasonText);
                    var reasonEl = document.createElement('span');
                    reasonEl.className = 'candidate-reason';
                    reasonEl.textContent = reasonText;
                    btn.appendChild(reasonEl);
                }
                var metaEl = document.createElement('span');
                metaEl.className = 'candidate-meta';

                var placeName = String(p.name || '');
                var activityLabels = Array.isArray(p.activity_labels) ? p.activity_labels : [];
                var cat = activityLabels.length
                    ? activityLabels.filter(function (label) {
                        return label && !placeName.includes(String(label));
                    }).join('、')
                    : (p.category_label || p.subcategory_label || p.subcategory || '');
                if (cat && placeName.includes(String(cat))) cat = '';
                if (cat) {
                    var catEl = document.createElement('span');
                    catEl.className = 'candidate-cat';
                    catEl.textContent = cat;
                    metaEl.appendChild(catEl);
                }
                if (p.campus && !placeName.includes(String(p.campus))) {
                    var campusEl = document.createElement('span');
                    campusEl.className = 'candidate-campus';
                    campusEl.textContent = p.campus;
                    metaEl.appendChild(campusEl);
                }
                if (p.distance_m != null) {
                    var distEl = document.createElement('span');
                    distEl.className = 'candidate-dist';
                    var distanceText = p.distance_m >= 1000
                        ? '约 ' + (p.distance_m / 1000).toFixed(1) + ' 公里'
                        : '约 ' + Math.round(p.distance_m) + ' 米';
                    var reference = p.distance_reference_name || '';
                    distEl.textContent = reference ? '距' + reference + distanceText : distanceText;
                    metaEl.appendChild(distEl);
                }
                if (metaEl.childNodes.length) btn.appendChild(metaEl);
                btn.addEventListener('click', function () { choose(p, false); });
                entry.appendChild(btn);

                wrap.appendChild(entry);
            });
            if (candidates.length > pageSize) {
                var pager = document.createElement('div');
                pager.className = 'candidate-pager';
                var status = document.createElement('span');
                status.className = 'candidate-page-status';
                status.setAttribute('aria-live', 'polite');
                status.textContent = '地点 ' + (start + 1) + '–' + (start + visible.length);
                pager.appendChild(status);
                var previous = document.createElement('button');
                previous.type = 'button'; previous.className = 'candidate-page-btn'; previous.textContent = '上一批';
                previous.disabled = pageIndex === 0;
                previous.addEventListener('click', function () { pageIndex -= 1; renderPage(); });
                pager.appendChild(previous);
                var next = document.createElement('button');
                next.type = 'button'; next.className = 'candidate-page-btn'; next.textContent = '换一批';
                next.textContent = start + visible.length >= candidates.length ? '本批已看完' : '换一批';
                next.disabled = start + visible.length >= candidates.length;
                next.addEventListener('click', function () { pageIndex += 1; renderPage(); });
                pager.appendChild(next);
                wrap.appendChild(pager);
            }

            if (state.map) {
                var located = [];
                visible.forEach(function (p, i) {
                    var lng = p.lon != null ? p.lon : p.lng;
                    var lat = p.lat;
                    if (!Number.isFinite(Number(lng)) || !Number.isFinite(Number(lat)) || lng == null || lat == null) return;
                    located.push({ place: p, number: start + i + 1,
                        coordinates: { lng: Number(lng), lat: Number(lat) },
                        latlng: gcjToLatLng(Number(lng), Number(lat)) });
                });
                var bounds = located.map(function (item) { return item.latlng; });
                if (bounds.length > 1) state.map.fitBounds(bounds, { padding: [40, 40], maxZoom: 18, animate: false });
                else if (bounds.length === 1) state.map.setView(bounds[0], 17, { animate: false });

                function drawCandidateMarkers() {
                    removeGroupMarkers();
                    if (!isCurrentGroup() || locked) return;
                    var clusters = [];
                    located.forEach(function (item) {
                        var point = state.map.latLngToContainerPoint(item.latlng);
                        var matches = clusters.filter(function (candidate) {
                            return candidate.points.some(function (other) { return point.distanceTo(other) < 44; });
                        });
                        var cluster = matches[0];
                        if (!cluster) {
                            cluster = { latlng: item.latlng, entries: [], points: [] };
                            clusters.push(cluster);
                        }
                        matches.slice(1).forEach(function (other) {
                            cluster.entries = cluster.entries.concat(other.entries);
                            cluster.points = cluster.points.concat(other.points);
                            clusters.splice(clusters.indexOf(other), 1);
                        });
                        cluster.entries.push(item);
                        cluster.points.push(point);
                    });
                    clusters.forEach(function (cluster) {
                        cluster.entries.sort(function (left, right) { return left.number - right.number; });
                        var numbers = cluster.entries.map(function (item) { return item.number; });
                        var label = numbers.length === 1 ? String(numbers[0]) : numbers.join('·');
                        var title = cluster.entries.map(function (item) { return item.number + '. ' + (item.place.name || ''); }).join('、');
                        var html = '<div class="candidate-map-pin' + (numbers.length > 1 ? ' is-group' : '') + '">' +
                            escapeHtml(label) + '</div>';
                        var marker = divMarker(cluster.latlng, html, [40, 40], [20, 20], title).addTo(state.map);
                        var markerElement = marker.getElement ? marker.getElement() : marker._icon;
                        if (markerElement) {
                            markerElement.setAttribute('data-poi-identities', JSON.stringify(cluster.entries.map(function (item) {
                                return { poi_id: item.place.poi_id || item.place.place_id || null,
                                    lng: item.coordinates.lng, lat: item.coordinates.lat };
                            })));
                        }
                        if (cluster.entries.length === 1) {
                            marker.on('click', function () { choose(cluster.entries[0].place, true); });
                        } else {
                            var popup = document.createElement('div');
                            popup.className = 'candidate-map-popup';
                            var heading = document.createElement('div');
                            heading.className = 'candidate-map-popup-title';
                            heading.textContent = '附近有 ' + cluster.entries.length + ' 个地点';
                            popup.appendChild(heading);
                            cluster.entries.forEach(function (item) {
                                var choice = document.createElement('button');
                                choice.type = 'button';
                                choice.className = 'candidate-map-choice';
                                choice.textContent = item.number + '. ' + (item.place.name || '未命名地点');
                                choice.addEventListener('click', function () { choose(item.place, true); });
                                popup.appendChild(choice);
                            });
                            L.DomEvent.disableClickPropagation(popup);
                            marker.bindPopup(popup, { maxHeight: 125, autoPanPadding: [12, 12], keepInView: true });
                        }
                        groupMarkers.push(marker);
                        state.poiMarkers.push(marker);
                    });
                }
                drawCandidateMarkers();
                mapZoomHandler = drawCandidateMarkers;
                state.map.on('zoomend', mapZoomHandler);
            }
            scrollChatToLatest(chatContent, followLatest);
        }

        renderPage();
        return { initialPage: pageIndex };
    }

    // 澄清选项（response_kind=clarify）：点击选项 → 把选项文本作为新 query 提交
    function renderClarifyOptions(options, taskId, taskRevision) {
        var chatContent = document.getElementById('chat-content');
        if (!chatContent || !options.length) return;
        var followLatest = chatIsNearLatest(chatContent);

        var row = document.createElement('div');
        row.className = 'chat-bubble-row';
        var wrap = document.createElement('div');
        wrap.className = 'clarify-chips';
        row.appendChild(wrap);
        chatContent.appendChild(row);

        function dismissOptions() {
            var followLatest = chatIsNearLatest(chatContent);
            if (row.parentNode) row.parentNode.removeChild(row);
            scrollChatToLatest(chatContent, followLatest);
        }

        options.slice(0, 5).forEach(function (opt) {
            var label = typeof opt === 'string' ? opt : opt && opt.label;
            if (!label) return;
            var answer = typeof opt === 'string' ? opt : (opt.query || label);
            var btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'clarify-chip';
            btn.textContent = label;
            btn.addEventListener('click', function () {
                // “其他”不是一个地点。把输入焦点交还给用户，并保留
                // 当前澄清任务，避免把它提交成固定 POI 查询；选项行已回答，立即收起。
                if (/^其他(?:球类|运动)?$/.test(String(label || '').trim())) {
                    dismissOptions();
                    var input = document.getElementById('nl-input');
                    if (input) {
                        input.placeholder = /球/.test(label)
                            ? '请补充球类，例如排球、网球…'
                            : '请补充运动类型，例如游泳、瑜伽…';
                        input.focus();
                    }
                    trackEvent('clarify_custom_input', { answer: opt });
                    return;
                }
                dismissOptions();
                trackEvent('clarify_answer', { answer: label });
                var continuation = taskId && Number.isInteger(taskRevision)
                    ? { continuation_task_id: taskId, base_revision: taskRevision,
                        ui_action: { type: 'clarification_choice', task_id: taskId, task_revision: taskRevision, value: answer } }
                    : null;
                handleNlSubmit(answer, false, null, continuation);
            });
            wrap.appendChild(btn);
        });

        scrollChatToLatest(chatContent, followLatest);
    }

    return {
      candidateRouteQuery: candidateRouteQuery,
      clearActiveCandidateMarkers: clearActiveCandidateMarkers,
      repeatDiningSearchKey: repeatDiningSearchKey,
      renderCandidateCards: renderCandidateCards,
      renderClarifyOptions: renderClarifyOptions,
    };
  }

  window.WHUCandidateCards = { create: create };
})();
