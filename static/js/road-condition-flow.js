(function () {
  'use strict';

  function create(dependencies) {
    var state = dependencies.state;
    var TRAVEL_MODES = dependencies.TRAVEL_MODES;
    var divMarker = dependencies.divMarker;
    var gcjToLatLng = dependencies.gcjToLatLng;
    var renderRoute = dependencies.renderRoute;
    var trackRouteShown = dependencies.trackRouteShown;
    var apiRequest = dependencies.apiRequest;
    var showResults = dependencies.showResults;
    var updateConditionalRouteControls = dependencies.updateConditionalRouteControls;
    var escapeHTML = dependencies.escapeHTML;
    var versionMonitorRunning = false;
    var versionMonitorPaused = false;
    var versionMonitorGeneration = 0;
    var versionMonitorFailureCount = 0;
    var versionMonitorListenersBound = false;
    var VERSION_MONITOR_INTERVAL_MS = 30000;
    var VERSION_MONITOR_MAX_BACKOFF_MS = 300000;

    function isPageVisible() {
        return typeof document === 'undefined' || document.visibilityState !== 'hidden';
    }

    function monitorRunIsCurrent(generation) {
        if (!isPageVisible() || versionMonitorPaused) return false;
        return generation == null || (versionMonitorRunning && generation === versionMonitorGeneration);
    }

    function pauseRoadConditionVersionMonitor() {
        versionMonitorPaused = true;
        versionMonitorGeneration += 1;
        // A preview may have been in flight and will be discarded by its old
        // generation. Allow the current generation to recreate it on resume.
        state.roadConditionMonitorLastPreviewKey = null;
        if (state.roadConditionMonitorTimer != null) {
            clearTimeout(state.roadConditionMonitorTimer);
            state.roadConditionMonitorTimer = null;
        }
    }

    function scheduleRoadConditionVersionCheck(delay, generation) {
        if (!versionMonitorRunning || versionMonitorPaused || generation !== versionMonitorGeneration || !isPageVisible()
                || state.roadConditionMonitorTimer != null) return;
        state.roadConditionMonitorTimer = setTimeout(function () {
            state.roadConditionMonitorTimer = null;
            if (!monitorRunIsCurrent(generation)) return;
            state.roadConditionMonitorHadError = false;
            checkRouteConditionVersion(generation).finally(function () {
                if (!monitorRunIsCurrent(generation)) return;
                if (state.roadConditionMonitorHadError) {
                    versionMonitorFailureCount = Math.min(versionMonitorFailureCount + 1, 5);
                } else {
                    versionMonitorFailureCount = 0;
                }
                var waitMs = state.roadConditionMonitorHadError
                    ? Math.min(VERSION_MONITOR_INTERVAL_MS * Math.pow(2, versionMonitorFailureCount),
                        VERSION_MONITOR_MAX_BACKOFF_MS)
                    : VERSION_MONITOR_INTERVAL_MS;
                scheduleRoadConditionVersionCheck(waitMs, generation);
            });
        }, Math.max(0, Number(delay) || 0));
    }

    function onRoadConditionMonitorVisibilityChange() {
        if (isPageVisible()) {
            versionMonitorPaused = false;
            if (versionMonitorRunning && state.roadConditionMonitorTimer == null) {
                scheduleRoadConditionVersionCheck(0, versionMonitorGeneration);
            }
        } else {
            pauseRoadConditionVersionMonitor();
        }
    }

    function onRoadConditionMonitorPageHide() {
        pauseRoadConditionVersionMonitor();
    }

    function onRoadConditionMonitorPageShow() {
        versionMonitorPaused = !isPageVisible();
        if (versionMonitorRunning && !versionMonitorPaused && state.roadConditionMonitorTimer == null) {
            scheduleRoadConditionVersionCheck(0, versionMonitorGeneration);
        }
    }

      var ROAD_CONDITION_STYLES = {
          closure:     { icon: '🚫', color: '#C0392B', label: '封闭', dash: null },
          construction:{ icon: '🚧', color: '#E67E22', label: '施工', dash: '10 7' },
          event:       { icon: '🎉', color: '#9B59B6', label: '活动', dash: '4 7' },
          flooding:    { icon: '🌊', color: '#2980B9', label: '积水', dash: '7 5' },
          accident:    { icon: '⚠️', color: '#F39C12', label: '事故', dash: '12 7' },
      };
      // 仅供旧版事件记录兼容；新记录必须使用 action + affected_modes。
      var CONDITION_MODE_EFFECTS = {
          closure:      { walk: 'block', bike: 'block', drive: 'block' },
          construction: { walk: 1.5,     bike: 'block', drive: 'block' },
          flooding:     { walk: 'block', bike: 'block', drive: 1.5 },
          accident:     { walk: 1.3,     bike: 1.3,     drive: 'block' },
          event:        { walk: 1.2,     bike: 1.2,     drive: 'block' },
      };
      var COND_STATUS_LABELS = { active: '生效中', scheduled: '未开始', expired: '已结束' };

      function getRoadConditionModeEffect(cond, mode) {
          if (cond && cond.action != null) {
              var affected = Array.isArray(cond.affected_modes) ? cond.affected_modes : [];
              if (!['notice', 'slowdown', 'closure'].includes(cond.action)
                      || !affected.length
                      || affected.some(function (item) { return !['walk', 'bike', 'drive'].includes(item); })) {
                  return { status: 'unknown' };
              }
              if (!affected.includes(mode)) return { status: 'unaffected' };
              if (cond.action === 'closure') return { status: 'blocked' };
              if (cond.action === 'slowdown') {
                  var multiplier = Number(cond.cost_multiplier);
                  return Number.isFinite(multiplier) && multiplier >= 1
                      ? { status: 'slowdown', costMultiplier: multiplier }
                      : { status: 'unknown' };
              }
              if (cond.action === 'notice') return { status: 'notice' };
              return { status: 'unknown' };
          }
          if (cond && Object.prototype.hasOwnProperty.call(cond, 'blocked_modes')) {
              if (!Array.isArray(cond.blocked_modes) || !cond.blocked_modes.length
                      || cond.blocked_modes.some(function (item) { return !['walk', 'bike', 'drive'].includes(item); })) {
                  return { status: 'unknown' };
              }
              return { status: cond.blocked_modes.includes(mode) ? 'blocked' : 'unaffected' };
          }
          if (cond && (Object.prototype.hasOwnProperty.call(cond, 'action')
                  || Object.prototype.hasOwnProperty.call(cond, 'affected_modes'))) {
              return { status: 'unknown' };
          }
          var legacyEffect = (CONDITION_MODE_EFFECTS[(cond || {}).type] || {})[mode];
          if (legacyEffect === 'block') return { status: 'blocked' };
          if (typeof legacyEffect === 'number') {
              return { status: 'slowdown', costMultiplier: legacyEffect };
          }
          return { status: 'unknown' };
      }

      var ROAD_CONDITION_EFFECT_STYLES = {
          blocked:    { icon: '🚫', color: '#C0392B', label: '封闭', dash: null },
          slowdown:   { icon: '⚠️', color: '#D97706', label: '缓行', dash: '10 6' },
          notice:     { icon: 'ℹ️', color: '#2878A8', label: '仅提示', dash: '3 6' },
          unaffected: { icon: 'ℹ️', color: '#2878A8', label: '本方式不受影响', dash: '3 6' },
          unknown:    { icon: '⚠️', color: '#6B7280', label: '影响待核实', dash: '3 6' },
      };

      function getRoadConditionDisplayStyle(cond, mode) {
          var type = (cond || {}).type;
          var baseStyle = ROAD_CONDITION_STYLES[type]
              || { icon: '⚠️', color: '#999', label: type || '路况', dash: null };
          var hasExplicitEffect = !!cond && (
              cond.action != null
              || Object.prototype.hasOwnProperty.call(cond, 'affected_modes')
              || Object.prototype.hasOwnProperty.call(cond, 'blocked_modes')
          );
          if (!hasExplicitEffect) return baseStyle;
          var effect = getRoadConditionModeEffect(cond, mode);
          return ROAD_CONDITION_EFFECT_STYLES[effect.status] || ROAD_CONDITION_EFFECT_STYLES.unknown;
      }

      function describeRoadConditionModeEffect(cond, mode, modeName) {
          var effect = getRoadConditionModeEffect(cond, mode);
          if (effect.status === 'blocked') return '该路段当前方式（' + modeName + '）禁止通行';
          if (effect.status === 'slowdown') {
              return '当前方式（' + modeName + '）可通行，规划成本约 ×' + effect.costMultiplier;
          }
          if (effect.status === 'notice') return '当前方式（' + modeName + '）仅提示，不改变路线';
          if (effect.status === 'unaffected') return '当前方式（' + modeName + '）不受此事件影响';
          return '当前方式的路线影响未配置，请联系管理员核对';
      }

      // 清除路况标记（线段 + 胶囊）
      function clearRoadConditionMarkers() {
          state.roadConditionMarkers.forEach(function (m) {
              if (state.map) state.map.removeLayer(m);
          });
          state.roadConditionMarkers = [];
      }

      // 拉取并渲染路况。includeAll=true 为管理员视图（含未开始/已结束，灰显）
      function loadAndRenderRoadConditions(includeAll) {
          if (!state.map) return;
          var url = '/api/road-conditions' + (includeAll ? '?all=1' : '');
          apiRequest(url, null, 'GET').then(function (data) {
              clearRoadConditionMarkers();
              state.roadConditionAdminView = !!includeAll;
              var conditions = (data && data.conditions) || [];
              var hasClosure = false, hasSlow = false, hasInfo = false, hasUnknown = false;
              conditions.forEach(function (cond) {
                  var active = !includeAll || !cond.status || cond.status === 'active';
                  if (active) {
                      var effect = getRoadConditionModeEffect(cond, state.travelMode);
                      if (effect.status === 'blocked') hasClosure = true;
                      else if (effect.status === 'slowdown') hasSlow = true;
                      else if (effect.status === 'notice' || effect.status === 'unaffected') hasInfo = true;
                      else if (effect.status === 'unknown') hasUnknown = true;
                  }
                  try {
                      renderRoadCondition(cond, !!includeAll);
                  } catch (err) {
                      console.warn('[路况] 单条事件渲染失败，跳过:', err, cond && cond.id);
                  }
              });
              updateRoadConditionLegend(hasClosure, hasSlow, hasInfo, hasUnknown);
          }).catch(function (e) {
              console.warn('[路况] 加载失败:', e);
          });
      }

      function clearRoadConditionUpdateNotice() {
          var notice = getRoadConditionUpdateNotice();
          if (notice) {
              notice.hidden = true;
              notice.textContent = '';
              notice.classList.remove('is-urgent');
          }
          state.roadConditionPendingPreview = null;
      }

      function getRoadConditionUpdateNotice() {
          var navigation = window.WhuWalkerNavigation;
          if (navigation && navigation.isActive()) {
              var navNotice = document.getElementById('nav-road-condition-update-notice');
              if (navNotice) return navNotice;
          }
          return document.getElementById('road-condition-update-notice');
      }

      function transferRoadConditionNotice(from, to) {
          if (!from || !to || !from.childNodes || !to.removeChild || !to.appendChild) return;
          to.hidden = from.hidden;
          to.classList.toggle('is-urgent', from.classList.contains('is-urgent'));
          while (to.firstChild) to.removeChild(to.firstChild);
          Array.from(from.childNodes).forEach(function (child) { to.appendChild(child); });
          from.hidden = true;
          from.classList.remove('is-urgent');
      }

      function positionRoadConditionNotice(notice) {
          if (!notice || notice.id !== 'nav-road-condition-update-notice') return;
          var bottom = 0;
          ['nav-card', 'nav-gps-warn', 'nav-conditional-card'].forEach(function (id) {
              var item = document.getElementById(id);
              if (!item || item.hidden) return;
              bottom = Math.max(bottom, Number(item.offsetTop || 0) + Number(item.offsetHeight || 0));
          });
          var top = bottom + 10;
          notice.style.top = top + 'px';
          var viewportHeight = Number(window.innerHeight) || 700;
          var maxHeight = Math.round(viewportHeight * 0.28);
          var bottomBar = document.getElementById('nav-bottom');
          if (bottomBar && !bottomBar.hidden) {
              var available = Number(bottomBar.offsetTop || 0) - top - 12;
              maxHeight = Math.min(maxHeight, available);
          }
          notice.style.maxHeight = Math.max(64, maxHeight) + 'px';
      }

      function onRoadConditionNoticeResize() {
          positionRoadConditionNotice(getRoadConditionUpdateNotice());
      }

      function setNavigationActive(isActive) {
          var routeNotice = document.getElementById('road-condition-update-notice');
          var navNotice = document.getElementById('nav-road-condition-update-notice');
          if (isActive) transferRoadConditionNotice(routeNotice, navNotice);
          else transferRoadConditionNotice(navNotice, routeNotice);
      }

      function roadConditionEventKey(event) {
          if (event && event.id != null) return String(event.id);
          return [event && event.name, event && event.road_name, event && event.action,
              event && event.direction].map(function (value) { return String(value || ''); }).join('|');
      }

      function roadConditionEventSignature(event) {
          return JSON.stringify([
              event && event.name || '', event && event.road_name || '', event && event.action || '',
              event && event.direction || '', event && event.start_time || null,
              event && event.end_time || null, event && event.cost_multiplier || null,
          ]);
      }

      function routeConditionEventSignature(event) {
          return JSON.stringify([
              event && event.road_name || '', event && event.name || '', event && event.action || '',
              event && event.direction || '', event && event.start_time || null,
              event && event.end_time || null, event && event.cost_multiplier || null,
          ]);
      }

      function routeEventsDiffer(before, after) {
          function signatures(events) {
              return (Array.isArray(events) ? events : []).map(routeConditionEventSignature).sort();
          }
          return JSON.stringify(signatures(before)) !== JSON.stringify(signatures(after));
      }

      function routePathSignature(route) {
          if (Array.isArray(route && route.recommended_edge_ids)) {
              return JSON.stringify(route.recommended_edge_ids.map(function (edge) {
                  return Array.isArray(edge) ? edge.map(String) : edge;
              }));
          }
          if (Array.isArray(route && route.recommended)) {
              return JSON.stringify(route.recommended.map(function (point) {
                  if (Array.isArray(point)) return point.map(Number);
                  return [Number(point && (point.lng != null ? point.lng : point.lon)), Number(point && point.lat)];
              }));
          }
          return null;
      }

      function changedRoadConditionNames(before, after) {
          var oldEvents = Array.isArray(before && before.road_condition_overview)
              ? before.road_condition_overview : [];
          var newEvents = Array.isArray(after && after.road_condition_overview)
              ? after.road_condition_overview : [];
          var oldByKey = new Map(oldEvents.map(function (event) {
              return [roadConditionEventKey(event), roadConditionEventSignature(event)];
          }));
          var newByKey = new Map(newEvents.map(function (event) {
              return [roadConditionEventKey(event), roadConditionEventSignature(event)];
          }));
          var changed = [];
          oldEvents.concat(newEvents).forEach(function (event) {
              var key = roadConditionEventKey(event);
              if (oldByKey.get(key) === newByKey.get(key)) return;
              var name = String(event.road_name || event.name || '').trim();
              if (name && changed.indexOf(name) === -1) changed.push(name);
          });
          return changed.slice(0, 3);
      }

      function routeLengthMeters(route) {
          var value = Number(route && (route.recommended_length_m != null
              ? route.recommended_length_m : route.distance_m));
          return Number.isFinite(value) && value >= 0 ? value : null;
      }

      function formatRouteDistance(meters) {
          if (!Number.isFinite(meters)) return '距离待核算';
          if (meters >= 1000) return (meters / 1000).toFixed(1) + ' 公里';
          return Math.round(meters / 10) * 10 + ' 米';
      }

      function routeChangeSummary(before, after, roads, routeEventsChanged) {
          var oldLength = routeLengthMeters(before);
          var newLength = routeLengthMeters(after);
          var routeChanged = routePathSignature(before) !== null
              && routePathSignature(after) !== null
              && routePathSignature(before) !== routePathSignature(after);
          if (!routeChanged) {
              return {
                  routeChanged: false,
                  text: routeEventsChanged && roads.length
                      ? '路况更新影响沿途' + roads.join('、') + '。核算后仍推荐沿用当前路线。'
                      : '路线条件快照已更新。服务端重核后仍推荐沿用当前路线。',
              };
          }
          var summary = roads.length
              ? '路况变化后路线调整涉及' + roads.join('、') + '。新路线约 ' + formatRouteDistance(newLength)
              : '路线条件快照更新后，推荐新路线约 ' + formatRouteDistance(newLength);
          if (oldLength != null) {
              var delta = newLength - oldLength;
              if (Math.abs(delta) >= 10) {
                  summary += '，较原路线' + (delta > 0 ? '长 ' : '短 ')
                      + formatRouteDistance(Math.abs(delta));
              }
              summary += '（原路线约 ' + formatRouteDistance(oldLength) + '）';
          }
          return { routeChanged: true, text: summary + '。' };
      }

      function navigationProgressMoved(before, after) {
          if (!before || !after
                  || before.completed_via_count !== after.completed_via_count
                  || before.current_leg_index !== after.current_leg_index) return true;
          var oldPoint = before.start && before.start.coordinates;
          var newPoint = after.start && after.start.coordinates;
          if (!oldPoint || !newPoint) return true;
          var toRadians = Math.PI / 180;
          var lat1 = Number(oldPoint.lat) * toRadians;
          var lat2 = Number(newPoint.lat) * toRadians;
          var dLat = lat2 - lat1;
          var dLng = (Number(newPoint.lng) - Number(oldPoint.lng)) * toRadians;
          if (![lat1, lat2, dLng].every(Number.isFinite)) return true;
          var haversine = Math.sin(dLat / 2) * Math.sin(dLat / 2)
              + Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLng / 2) * Math.sin(dLng / 2);
          haversine = Math.max(0, Math.min(1, haversine));
          var distance = 6371000 * 2 * Math.atan2(Math.sqrt(haversine), Math.sqrt(1 - haversine));
          return distance > 20;
      }

      function appendRoadConditionNoticeButton(notice, label, action, onClick) {
          var button = document.createElement('button');
          button.type = 'button';
          button.dataset.action = action;
          button.textContent = label;
          button.addEventListener('click', onClick);
          notice.appendChild(button);
          return button;
      }

      function showRoadConditionPreviewNotice(sourceRouteId, version, before, preview,
                                              navigationProgress, dataVersion, trafficVersion) {
          var notice = getRoadConditionUpdateNotice();
          var roads = changedRoadConditionNames(before, preview);
          var routeEventsChanged = routeEventsDiffer(before && before.route_events, preview && preview.route_events);
          if (routeEventsChanged
                  && Array.isArray(preview.route_events)) {
              preview.route_events.forEach(function (event) {
                  var name = String(event.road_name || event.name || '').trim();
                  if (name && roads.indexOf(name) === -1 && roads.length < 3) roads.push(name);
              });
          }
          var comparison = routeChangeSummary(before, preview, roads, routeEventsChanged);
          notice.textContent = comparison.routeChanged
              ? comparison.text
              : comparison.text + ' 服务端已按新快照复核；更新核验状态后，旧条件分支凭据不会沿用。';
          notice.hidden = false;
          positionRoadConditionNotice(notice);
          if (comparison.routeChanged && navigationProgress) {
              notice.textContent += ' 请停下查看并确认新路线后再继续。';
              notice.classList.add('is-urgent');
              speakRoadConditionStatus('路况已更新，路线建议发生变化。请停下查看并确认新路线。',
                  sourceRouteId + ':' + version + ':' + String(dataVersion || '') + ':'
                      + String(trafficVersion || '') + ':route-preview');
          } else {
              notice.classList.remove('is-urgent');
          }
          state.roadConditionPendingPreview = {
              sourceRouteId: sourceRouteId,
              version: version,
              dataVersion: typeof dataVersion === 'string' ? dataVersion : null,
              trafficVersion: typeof trafficVersion === 'string' ? trafficVersion : null,
              result: preview,
              navigationProgress: navigationProgress
                  ? JSON.parse(JSON.stringify(navigationProgress)) : null,
          };
          var accept = appendRoadConditionNoticeButton(
              notice, comparison.routeChanged ? '采用新路线' : '更新路线核验状态',
              'accept-road-condition-preview', function () {
                  return acceptRoadConditionPreview(accept);
              }
          );
      }

      function showRoadConditionBlockedNotice(message, retryAction) {
          var notice = getRoadConditionUpdateNotice();
          notice.textContent = message;
          notice.hidden = false;
          positionRoadConditionNotice(notice);
          notice.classList.add('is-urgent');
          state.roadConditionPendingPreview = null;
          if (typeof retryAction === 'function') {
              appendRoadConditionNoticeButton(notice, '重试规划', 'retry-road-condition-preview', retryAction);
          }
      }

      function showDriveTrafficSnapshotUnavailable(status) {
          var notice = getRoadConditionUpdateNotice();
          var statusText = status ? '（状态：' + String(status) + '）' : '';
          notice.textContent = '当前无法取得新鲜的高德机动车交通代价快照' + statusText
              + '。未覆盖或过期路段的交通状态未知；这不代表道路畅通或封闭。'
              + '已采纳道路事件版本未发现变化。';
          notice.hidden = false;
          positionRoadConditionNotice(notice);
          notice.classList.remove('is-urgent');
          state.roadConditionPendingPreview = null;
      }

      function speakRoadConditionStatus(message, key) {
          var voice = window.WhuWalkerVoiceOutput;
          if (!voice || typeof voice.speak !== 'function') return;
          var route = state.routeStore && state.routeStore.current();
          var speechKey = String(key || '') || String((route && route.route_id) || 'no-route') + ':' + message;
          if (state.roadConditionMonitorLastSpokenKey === speechKey) return;
          state.roadConditionMonitorLastSpokenKey = speechKey;
          try { voice.speak(message, { priority: 'high' }); } catch (error) { /* speech cannot block route handling */ }
      }

      function showRouteStatusUnverified(message, retryAction) {
          showRoadConditionBlockedNotice(message + ' 当前路线状态待确认；请勿继续进入可能受影响的路段，停下确认后再重试。', retryAction);
          var navigation = window.WhuWalkerNavigation;
          if (navigation && navigation.isActive()) {
              var stale = state.conditionalRouteStale || {};
              var route = state.routeStore && state.routeStore.current();
              speakRoadConditionStatus('最新路况暂时无法确认，请停下核对路线后再继续。',
                  String(stale.routeId || (route && route.route_id) || '') + ':'
                      + String(stale.activeVersion || 'unknown') + ':'
                      + String(stale.dataVersion || '') + ':' + String(stale.trafficVersion || '') + ':unverified');
          }
      }

      function routeUsesLiveDriveTraffic(routeState) {
          if (!routeState || typeof routeState !== 'object') return false;
          if (routeState.travel_mode === 'drive') return true;
          return Array.isArray(routeState.legs) && routeState.legs.some(function (leg) {
              return leg && (leg.travel_mode === 'drive' || leg.mode === 'drive');
          });
      }

      function roadConditionVersionUrl(routeState) {
          var params = ['version_only=1'];
          if (routeState && typeof routeState.data_version === 'string' && routeState.data_version) {
              params.push('include_route_data_version=1');
          }
          if (routeUsesLiveDriveTraffic(routeState)) params.push('include_live_traffic=1');
          return '/api/road-conditions?' + params.join('&');
      }

      async function acceptRoadConditionPreview(button) {
          var pending = state.roadConditionPendingPreview;
          var current = state.routeStore && state.routeStore.current();
          if (!pending || !current || current.route_id !== pending.sourceRouteId) {
              clearRoadConditionUpdateNotice();
              return false;
          }
          button.disabled = true;
          try {
              var includeLiveTraffic = routeUsesLiveDriveTraffic(current);
              var versionUrl = roadConditionVersionUrl(current);
              var latest = await apiRequest(versionUrl, null, 'GET');
              var currentRoute = state.routeStore && state.routeStore.current();
              if (!currentRoute || currentRoute.route_id !== pending.sourceRouteId) {
                  clearRoadConditionUpdateNotice();
                  return false;
              }
              var trafficChanged = includeLiveTraffic && pending.trafficVersion
                  && latest && latest.live_traffic_version !== pending.trafficVersion;
              var dataChanged = pending.dataVersion && (!latest
                  || latest.data_version !== pending.dataVersion);
              if (!latest || latest.active_event_version !== pending.version || trafficChanged || dataChanged) {
                  state.roadConditionMonitorLastPreviewKey = null;
                  clearRoadConditionUpdateNotice();
                  await checkRouteConditionVersion();
                  return false;
              }
              var navigation = window.WhuWalkerNavigation;
              var navigationActive = navigation && navigation.isActive();
              if (pending.navigationProgress && !navigationActive) {
                  state.roadConditionMonitorLastPreviewKey = null;
                  clearRoadConditionUpdateNotice();
                  await checkRouteConditionVersion();
                  return false;
              }
              if (navigationActive) {
                  var progress = typeof navigation.getReplanProgress === 'function'
                      ? navigation.getReplanProgress() : null;
                  if (!progress) {
                      showRoadConditionBlockedNotice(
                          '无法取得新鲜定位，暂时没有更换路线。请确认定位后重试。',
                          function () {
                              state.roadConditionMonitorLastPreviewKey = null;
                              return checkRouteConditionVersion();
                          }
                      );
                      return false;
                  }
                  if (navigationProgressMoved(pending.navigationProgress, progress)) {
                      state.roadConditionMonitorLastPreviewKey = null;
                      clearRoadConditionUpdateNotice();
                      await checkRouteConditionVersion();
                      return false;
                  }
              }
              var result = pending.result;
              if (!result || !result.route_state
                      || result.route_state.road_condition_version !== pending.version
                      || !Array.isArray(result.recommended) || !result.recommended.length) {
                  clearRoadConditionUpdateNotice();
                  return false;
              }
              state.routeStore.replace(result.route_state);
              state.latestRoute = result;
              if (state.conditionalRouteStale
                      && state.conditionalRouteStale.routeId === pending.sourceRouteId) {
                  state.conditionalRouteStale = null;
              }
              if (state.map) loadAndRenderRoadConditions(state.roadConditionAdminView);
              renderRoute(result);
              showResults(result);
              trackRouteShown();
              clearRoadConditionUpdateNotice();
              return true;
          } catch (error) {
              console.warn('[路况] 重新确认路线预览失败:', error);
              var notice = getRoadConditionUpdateNotice();
              if (notice) notice.textContent = '无法确认最新路况，暂时没有更换路线。请稍后重试。';
              button.disabled = false;
              return false;
          }
      }

      function checkRouteConditionVersion(monitorGeneration) {
          if (monitorGeneration == null && versionMonitorRunning) {
              monitorGeneration = versionMonitorGeneration;
          }
          if (!monitorRunIsCurrent(monitorGeneration)) return Promise.resolve(false);
          if (state.roadConditionMonitorInFlight || !state.routeStore) return Promise.resolve(false);
          var current = state.routeStore.current();
          var notice = getRoadConditionUpdateNotice();
          if (!current || !current.road_condition_version || !notice) {
              clearRoadConditionUpdateNotice();
              return Promise.resolve(false);
          }
          state.roadConditionMonitorInFlight = true;
          state.roadConditionMonitorHadError = false;
          var routeId = current.route_id;
          var monitorRoute = state.latestRoute;
          var includeLiveTraffic = routeUsesLiveDriveTraffic(current);
          var versionUrl = roadConditionVersionUrl(current);
          return apiRequest(versionUrl, null, 'GET', 15000).then(function (data) {
              if (!monitorRunIsCurrent(monitorGeneration)) return false;
              var latest = state.routeStore && state.routeStore.current();
              if (!latest || latest.route_id !== routeId) {
                  clearRoadConditionUpdateNotice();
                  return false;
              }
              if (!data || !data.active_event_version) {
                  state.roadConditionMonitorHadError = true;
                  showRouteStatusUnverified(
                      '无法读取道路事件版本。',
                      function () { state.roadConditionMonitorLastPreviewKey = null; return checkRouteConditionVersion(); }
                  );
                  return false;
              }
              if (typeof latest.data_version === 'string' && !data.data_version) {
                  state.roadConditionMonitorHadError = true;
                  showRouteStatusUnverified(
                      '无法读取当前路网数据版本。',
                      function () { state.roadConditionMonitorLastPreviewKey = null; return checkRouteConditionVersion(); }
                  );
                  return false;
              }
              var currentTrafficVersion = monitorRoute && monitorRoute.live_traffic
                  && monitorRoute.live_traffic.condition_version;
              var trafficChanged = includeLiveTraffic
                  && typeof data.live_traffic_version === 'string'
                  && data.live_traffic_version !== currentTrafficVersion;
              var trafficUnavailable = includeLiveTraffic
                  && (data.live_traffic_status !== 'ok'
                      || typeof data.live_traffic_version !== 'string');
              var dataChanged = typeof latest.data_version === 'string'
                  && data.data_version !== latest.data_version;
              var eventsChanged = data.active_event_version !== latest.road_condition_version;
              if (!eventsChanged && !trafficChanged && !dataChanged) {
                  if (trafficUnavailable) {
                      state.roadConditionMonitorHadError = true;
                      state.conditionalRouteStale = {
                          routeId: routeId,
                          activeVersion: String(data.active_event_version),
                          routeVersion: String(latest.road_condition_version || ''),
                          dataVersion: null,
                          trafficVersion: null,
                          trafficStatus: String(data.live_traffic_status || 'unavailable'),
                      };
                      updateConditionalRouteControls(state.latestRoute);
                      showDriveTrafficSnapshotUnavailable(data.live_traffic_status);
                      return false;
                  }
                  if (state.conditionalRouteStale
                          && state.conditionalRouteStale.routeId === routeId) {
                      state.conditionalRouteStale = null;
                      updateConditionalRouteControls(state.latestRoute);
                  }
                  clearRoadConditionUpdateNotice();
                  return false;
              }
              state.conditionalRouteStale = {
                  routeId: routeId,
                  activeVersion: String(data.active_event_version),
                  routeVersion: String(latest.road_condition_version || ''),
                  dataVersion: dataChanged ? String(data.data_version || '') : null,
                  trafficVersion: trafficChanged ? String(data.live_traffic_version) : null,
                  trafficStatus: null,
              };
              updateConditionalRouteControls(state.latestRoute);
              var previewKey = routeId + ':' + data.active_event_version + ':'
                  + (dataChanged ? data.data_version : '') + ':'
                  + (trafficChanged ? data.live_traffic_version : '');
              if (state.roadConditionMonitorLastPreviewKey === previewKey) return false;
              state.roadConditionMonitorLastPreviewKey = previewKey;
              if (dataChanged) {
                  showRoadConditionBlockedNotice(
                      '路网数据已更新，旧路线快照无法用于安全重算。当前路线状态待确认；请勿继续进入可能受影响的路段，停下后按当前定位重新规划至目的地。',
                      null
                  );
                  speakRoadConditionStatus('路网数据已更新，当前路线无法复核。请停下并按当前定位重新规划。',
                      routeId + ':' + data.data_version + ':graph-update');
                  return false;
              }
              var route = state.latestRoute;
              if (!route || !Array.isArray(route.recommended) || !route.recommended.length) return false;
              var change = { refresh_road_conditions: true };
              var navigation = window.WhuWalkerNavigation;
              if (navigation && navigation.isActive()) {
                  if (typeof navigation.getReplanProgress !== 'function') return false;
                  var progress = navigation.getReplanProgress();
                  if (!progress) {
                      showRouteStatusUnverified(
                          '路况已更新，但当前定位不新鲜，无法核对剩余路线。',
                          function () {
                              state.roadConditionMonitorLastPreviewKey = null;
                              return checkRouteConditionVersion();
                          }
                      );
                      return false;
                  }
                  change = { navigation_progress: progress };
              }
              return apiRequest('/api/route/replan', {
                  route_state: latest,
                  change: change,
              }, 'POST', 20000).then(function (preview) {
                  if (!monitorRunIsCurrent(monitorGeneration)) return false;
                  var currentRoute = state.routeStore && state.routeStore.current();
                  if (!currentRoute || currentRoute.route_id !== routeId) return false;
                  if (!preview || !preview.route_state
                          || preview.route_state.road_condition_version !== data.active_event_version
                          || (typeof latest.data_version === 'string'
                              && preview.route_state.data_version !== data.data_version)
                          || !Array.isArray(preview.recommended) || !preview.recommended.length) return false;
                  if (includeLiveTraffic && typeof data.live_traffic_version === 'string'
                          && (!preview.live_traffic
                              || preview.live_traffic.condition_version !== data.live_traffic_version)) {
                      // The provider snapshot changed between version check and route search.
                      // Keep the current route and let the next monitor tick preview the newer state.
                      state.roadConditionMonitorLastPreviewKey = null;
                      return false;
                  }
                  var routeChanged = routePathSignature(route) !== null
                      && routePathSignature(preview) !== null
                      && routePathSignature(route) !== routePathSignature(preview);
                  var eventsChanged = routeEventsDiffer(route.route_events, preview.route_events);
                  showRoadConditionPreviewNotice(routeId, data.active_event_version, route, preview,
                      change.navigation_progress, dataChanged ? data.data_version : latest.data_version,
                      includeLiveTraffic ? data.live_traffic_version : null);
                  return true;
              }).catch(function (error) {
                  if (!monitorRunIsCurrent(monitorGeneration)) return false;
                  state.roadConditionMonitorHadError = true;
                  var currentRoute = state.routeStore && state.routeStore.current();
                  if (!currentRoute || currentRoute.route_id !== routeId) return false;
                  if (error && error.code === 'route_state_version_conflict') {
                      state.roadConditionMonitorLastPreviewKey = null;
                      return false;
                  }
                  if (error && error.code === 'route_not_found') {
                      showRouteStatusUnverified(
                          '最新路况下未找到可核验的替代路线。',
                          function () {
                              state.roadConditionMonitorLastPreviewKey = null;
                              return checkRouteConditionVersion();
                          }
                      );
                      return false;
                  }
                  console.warn('[路况] 重算路线失败，当前路线状态待核验:', error);
                  showRouteStatusUnverified(
                      '暂时无法核验最新路况。',
                      function () {
                          state.roadConditionMonitorLastPreviewKey = null;
                          return checkRouteConditionVersion();
                      }
                  );
                  return false;
              });
          }).catch(function (error) {
              if (!monitorRunIsCurrent(monitorGeneration)) return false;
              state.roadConditionMonitorHadError = true;
              console.warn('[路况] 检查路线版本失败:', error);
              var latest = state.routeStore && state.routeStore.current();
              if (latest && latest.route_id === routeId) {
                  showRouteStatusUnverified(
                      '暂时无法查询最新路况。',
                      function () {
                          state.roadConditionMonitorLastPreviewKey = null;
                          return checkRouteConditionVersion();
                      }
                  );
              }
              return false;
          }).finally(function () {
              state.roadConditionMonitorInFlight = false;
              if (monitorGeneration != null && versionMonitorRunning && !versionMonitorPaused
                      && isPageVisible() && monitorGeneration !== versionMonitorGeneration) {
                  var latestRoute = state.routeStore && state.routeStore.current();
                  if (latestRoute && latestRoute.route_id === routeId
                          && state.conditionalRouteStale
                          && state.conditionalRouteStale.routeId === routeId) {
                      state.roadConditionMonitorLastPreviewKey = null;
                  }
                  if (state.roadConditionMonitorTimer != null) {
                      clearTimeout(state.roadConditionMonitorTimer);
                      state.roadConditionMonitorTimer = null;
                  }
                  scheduleRoadConditionVersionCheck(0, versionMonitorGeneration);
              }
          });
      }

      function startRoadConditionVersionMonitor() {
          if (versionMonitorRunning) return;
          versionMonitorRunning = true;
          versionMonitorGeneration += 1;
          if (!versionMonitorListenersBound) {
              document.addEventListener('visibilitychange', onRoadConditionMonitorVisibilityChange);
              window.addEventListener('pagehide', onRoadConditionMonitorPageHide);
              window.addEventListener('pageshow', onRoadConditionMonitorPageShow);
              window.addEventListener('resize', onRoadConditionNoticeResize);
              versionMonitorListenersBound = true;
          }
          if (isPageVisible()) scheduleRoadConditionVersionCheck(0, versionMonitorGeneration);
      }

      function stopRoadConditionVersionMonitor() {
          versionMonitorRunning = false;
          pauseRoadConditionVersionMonitor();
          if (versionMonitorListenersBound) {
              document.removeEventListener('visibilitychange', onRoadConditionMonitorVisibilityChange);
              window.removeEventListener('pagehide', onRoadConditionMonitorPageHide);
              window.removeEventListener('pageshow', onRoadConditionMonitorPageShow);
              window.removeEventListener('resize', onRoadConditionNoticeResize);
              versionMonitorListenersBound = false;
          }
      }

      // 图例只显示当前出行方式下实际出现的路线影响状态。
      function updateRoadConditionLegend(hasClosure, hasSlow, hasInfo, hasUnknown) {
          var elClosure = document.getElementById('legend-closure-item');
          var elSlow = document.getElementById('legend-slow-item');
          var elInfo = document.getElementById('legend-info-item');
          var elUnknown = document.getElementById('legend-unknown-item');
          if (elClosure) elClosure.hidden = !hasClosure;
          if (elSlow) elSlow.hidden = !hasSlow;
          if (elInfo) elInfo.hidden = !hasInfo;
          if (elUnknown) elUnknown.hidden = !hasUnknown;
      }

      function renderRoadCondition(cond, adminView) {
          var style = getRoadConditionDisplayStyle(cond, state.travelMode);
          var inactive = adminView && cond.status && cond.status !== 'active';
          var color = inactive ? '#9AA5B1' : style.color;
          var edge = cond.edge || {};
          var anchor = edge.snap || cond.coordinates || null;
          if (!anchor) return;
          var latlng = gcjToLatLng(anchor.lng, anchor.lat);
          var layers = [];

          // 沿真实路段画高亮线：当前模式禁行画实线，其余影响画虚线区分
          var modeEffect = getRoadConditionModeEffect(cond, state.travelMode);
          var hardClosed = modeEffect.status === 'blocked';
          var geom = edge.geometry_gcj || [];
          if (geom.length >= 2) {
              var lineLatLngs = geom.map(function (p) { return gcjToLatLng(p[0], p[1]); });
              var lineOpt = { color: color, weight: 6, opacity: inactive ? 0.4 : 0.9, lineCap: 'round' };
              if (inactive) {
                  lineOpt.dashArray = '3 8';
              } else if (!hardClosed && style.dash) {
                  lineOpt.dashArray = style.dash;
              }
              var line = L.polyline(lineLatLngs, lineOpt);
              line.addTo(state.map);
              layers.push(line);
              if (cond.direction === 'forward' || cond.direction === 'reverse') {
                  [0, lineLatLngs.length - 1].forEach(function (index, number) {
                      var endpoint = number ? 'B' : 'A';
                      var point = divMarker(lineLatLngs[index],
                          '<div class="whu-road-direction-endpoint">' + endpoint + '</div>',
                          [24, 24], [12, 12], '道路端点 ' + endpoint);
                      point.addTo(state.map);
                      layers.push(point);
                  });
              }
          } else if (cond.radius_m) {
              // 兼容旧版半径圆数据
              var circle = L.circle(latlng, {
                  radius: cond.radius_m, color: color, weight: 1, opacity: 0.6,
                  fillColor: color, fillOpacity: 0.12,
              });
              circle.addTo(state.map);
              layers.push(circle);
          }

          // 吸附点胶囊（加大点击区域）
          var label = cond.name || style.label;
          if (inactive && cond.status) label = label + '（' + COND_STATUS_LABELS[cond.status] + '）';
          var pillHtml = '<div class="whu-map-pill" style="background:' + color + ';color:white;'
              + (inactive ? 'opacity:0.65;' : '') + '">'
              + style.icon + ' ' + escapeHTML(label) + '</div>';
          var marker = divMarker(latlng, pillHtml, [0, 0], [0, 0], label);
          marker.addTo(state.map);
          layers.push(marker);

          var onClick = function () { showConditionPopup(cond, style, color, inactive, layers); };
          layers.forEach(function (ly) { ly.on('click', onClick); });
          state.roadConditionMarkers = state.roadConditionMarkers.concat(layers);
      }

      // 路况事件信息窗
      function showConditionPopup(cond, style, color, inactive, layers) {
          try {
              var edge = cond.edge || {};
              var anchor = edge.snap || cond.coordinates;
              var fmt = function (ts) {
                  var d = new Date(ts * 1000);
                  var p = function (n) { return (n < 10 ? '0' : '') + n; };
                  return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) +
                      ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
              };
              var rows = [];
              if (edge.road_name) rows.push('<div style="font-size:12px;">📍 路段：<b>' + escapeHTML(edge.road_name) + '</b></div>');
              if (cond.direction === 'forward' || cond.direction === 'reverse') {
                  rows.push('<div style="font-size:12px;">影响方向：'
                      + (cond.direction === 'forward' ? 'A → B' : 'B → A') + '（见地图端点）</div>');
              }
              if (edge.chain_length_m) {
                  rows.push('<div style="color:#888;font-size:12px;">影响长度：约 '
                      + Math.round(edge.chain_length_m) + ' 米（两端路口之间整段）</div>');
              }
              if (!inactive) {
                  var modeName = (TRAVEL_MODES[state.travelMode] || {}).label || state.travelMode;
                  var effText = '🚦 ' + escapeHTML(describeRoadConditionModeEffect(cond, state.travelMode, modeName));
                  rows.push('<div style="font-size:12px;color:' + color + ';">' + effText + '</div>');
              }
              var start = cond.start_time || 0, end = cond.end_time || 0;
              if (start || end) {
                  rows.push('<div style="color:#888;font-size:12px;">⏱ '
                      + (start ? fmt(start) : '即时') + ' 至 ' + (end ? fmt(end) : '长期有效') + '</div>');
              }
              if (cond.status && cond.status !== 'active') {
                  rows.push('<div style="font-size:12px;color:#9AA5B1;">状态：'
                      + (COND_STATUS_LABELS[cond.status] || cond.status) + '</div>');
              }
              if (cond.description) {
                  rows.push('<div style="font-size:12px;color:#555;">' + escapeHTML(cond.description) + '</div>');
              }
              var info = '<div style="padding:4px 2px;font-size:13px;line-height:1.7;min-width:180px;max-width:240px;">' +
                  '<div style="font-weight:600;color:' + color + ';margin-bottom:4px;font-size:14px;">' +
                  style.icon + ' ' + escapeHTML(cond.name || style.label) + '</div>' +
                  rows.join('') +
                  '<div class="cond-actions" style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;"></div>' +
                  '</div>';

              var popup = L.popup({ offset: [0, -6], closeButton: true, autoPan: true })
                  .setContent(info)
                  .setLatLng(gcjToLatLng(anchor.lng, anchor.lat));
              layers.forEach(function (ly) { ly.bindPopup(popup); });
              popup.openOn(state.map);

              // 已登录管理员才注入操作按钮
              apiRequest('/api/admin/status', null, 'GET').then(function (data) {
                  if (!(data && data.is_admin)) return;
                  setTimeout(function () {
                      var area = popup.getElement()
                          ? popup.getElement().querySelector('.cond-actions')
                          : document.querySelector('.leaflet-popup .cond-actions');
                      if (!area) return;
                      var btnStyle = 'border:none;padding:7px 14px;border-radius:8px;font-size:13px;cursor:pointer;font-weight:600;color:white;';
                      if (!cond.end_time && !inactive) {
                          var endBtn = document.createElement('button');
                          endBtn.type = 'button';
                          endBtn.textContent = '⏹ 结束';
                          endBtn.style.cssText = btnStyle + 'background:#7F8C8D;';
                          endBtn.addEventListener('click', function () { endRoadCondition(cond.id, popup); });
                          area.appendChild(endBtn);
                      }
                      var delBtn = document.createElement('button');
                      delBtn.type = 'button';
                      delBtn.textContent = '🗑 删除';
                      delBtn.style.cssText = btnStyle + 'background:#e74c3c;';
                      delBtn.addEventListener('click', function () { deleteRoadCondition(cond.id, popup); });
                      area.appendChild(delBtn);
                  }, 80);
              }).catch(function () {});
          } catch (e) {
              console.error('[路况] 信息窗错误:', e);
          }
      }

      // 结束路况（保留记录，end_time=now）
      function endRoadCondition(id, popup) {
          apiRequest('/api/road-conditions/' + id, { action: 'end' }, 'PATCH').then(function () {
              if (popup) state.map.closePopup();
              loadAndRenderRoadConditions(state.roadConditionAdminView);
          }).catch(function (err) {
              alert('结束失败：' + (err && err.message ? err.message : '请重试'));
          });
      }

      // 删除路况事件
      function deleteRoadCondition(id, popup) {
          if (!window.confirm('确定删除这条路况？删除后不可恢复（若只需让它失效，建议用「结束」保留记录）。')) return;
          apiRequest('/api/road-conditions/' + id, null, 'DELETE').then(function () {
              if (popup) state.map.closePopup();
              loadAndRenderRoadConditions(state.roadConditionAdminView);
          }).catch(function (err) {
              alert('删除失败：' + (err && err.message ? err.message : '请重试'));
          });
      }

      // 天气图标映射
    return {
      clearRoadConditionUpdateNotice: clearRoadConditionUpdateNotice,
      checkRouteConditionVersion: checkRouteConditionVersion,
      describeRoadConditionModeEffect: describeRoadConditionModeEffect,
      getRoadConditionDisplayStyle: getRoadConditionDisplayStyle,
      getRoadConditionModeEffect: getRoadConditionModeEffect,
      loadAndRenderRoadConditions: loadAndRenderRoadConditions,
      routeChangeSummary: routeChangeSummary,
      startRoadConditionVersionMonitor: startRoadConditionVersionMonitor,
      stopRoadConditionVersionMonitor: stopRoadConditionVersionMonitor,
      setNavigationActive: setNavigationActive,
    };
  }

  window.WHURoadConditionFlow = { create: create };
})();
