(function () {
  'use strict';

  function create(dependencies) {
    var state = dependencies.state;
    var byId = dependencies.byId;
    var isVideoFile = dependencies.isVideoFile;
    var fileStem = dependencies.fileStem;
    var L = dependencies.L;
    var djiTelemetry = dependencies.telemetry;
    var MAX_DJI_TRACK_DISPLAY_POINTS = djiTelemetry.MAX_DJI_TRACK_DISPLAY_POINTS;
    var parseDjiSubtitle = djiTelemetry.parseDjiSubtitle;

    function clearDjiAutoCaptureTime() {
      var captureInput = byId('captured-at');
      if (!state.captureTimeEdited && state.captureTimeAutoValue
        && captureInput.value === state.captureTimeAutoValue) captureInput.value = '';
      state.captureTimeAutoValue = '';
    }

    function transformLatitude(x, y) {
      var result = -100 + 2 * x + 3 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * Math.sqrt(Math.abs(x));
      result += (20 * Math.sin(6 * x * Math.PI) + 20 * Math.sin(2 * x * Math.PI)) * 2 / 3;
      result += (20 * Math.sin(y * Math.PI) + 40 * Math.sin(y / 3 * Math.PI)) * 2 / 3;
      result += (160 * Math.sin(y / 12 * Math.PI) + 320 * Math.sin(y * Math.PI / 30)) * 2 / 3;
      return result;
    }

    function transformLongitude(x, y) {
      var result = 300 + x + 2 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * Math.sqrt(Math.abs(x));
      result += (20 * Math.sin(6 * x * Math.PI) + 20 * Math.sin(2 * x * Math.PI)) * 2 / 3;
      result += (20 * Math.sin(x * Math.PI) + 40 * Math.sin(x / 3 * Math.PI)) * 2 / 3;
      result += (150 * Math.sin(x / 12 * Math.PI) + 300 * Math.sin(x / 30 * Math.PI)) * 2 / 3;
      return result;
    }

    function wgs84ToGcj02(lng, lat) {
      if (lng < 73.66 || lng > 135.05 || lat < 3.86 || lat > 53.55) return [lng, lat];
      var a = 6378245.0;
      var ee = 0.006693421622965823;
      var dlat = transformLatitude(lng - 105, lat - 35);
      var dlng = transformLongitude(lng - 105, lat - 35);
      var radlat = lat / 180 * Math.PI;
      var magic = 1 - ee * Math.sin(radlat) * Math.sin(radlat);
      var sqrtmagic = Math.sqrt(magic);
      dlat = dlat * 180 / ((a * (1 - ee)) / (magic * sqrtmagic) * Math.PI);
      dlng = dlng * 180 / (a / sqrtmagic * Math.cos(radlat) * Math.PI);
      return [lng + dlng, lat + dlat];
    }

    function clearDjiTrackPreview() {
      if (state.map) state.djiTrackLayers.forEach(function (layer) { state.map.removeLayer(layer); });
      if (state.map && state.djiPlaybackLayer) state.map.removeLayer(state.djiPlaybackLayer);
      state.djiTrackLayers = [];
      state.djiTrackTimedCoordinates = [];
      state.djiPlaybackLayer = null;
      var button = byId('show-dji-track');
      if (button) button.textContent = '在地图上查看无人机航迹';
    }

    function clearDjiTrackData() {
      clearDjiTrackPreview();
      state.djiTrackPoints = [];
      state.djiSubtitleStatusBase = '';
      state.djiCameraPose = null;
      var button = byId('show-dji-track');
      if (button) button.hidden = true;
    }

    function updateDjiSubtitleTimelineStatus() {
      var status = byId('dji-subtitle-status');
      if (!status || !state.djiSubtitleStatusBase) return;
      var video = byId('observation-video');
      var timedPoints = state.djiTrackPoints.filter(function (point) { return Number.isFinite(point.seconds); });
      var duration = video && Number(video.duration);
      var mismatch = false;
      if (timedPoints.length && Number.isFinite(duration) && duration > 0) {
        var firstSecond = Infinity;
        var lastSecond = -Infinity;
        timedPoints.forEach(function (point) {
          firstSecond = Math.min(firstSecond, point.seconds);
          lastSecond = Math.max(lastSecond, point.seconds);
        });
        mismatch = firstSecond > duration + 3 || lastSecond < -3;
      }
      status.textContent = state.djiSubtitleStatusBase + (mismatch
        ? ' 字幕时间范围与视频时长不重叠，请核对视频和字幕是否配套；仍可查看整段航迹。'
        : '');
    }

    function toggleDjiTrackPreview() {
      if (state.djiTrackLayers.length) {
        clearDjiTrackPreview();
        return;
      }
      if (!state.map || !state.djiTrackPoints.length) return;
      var trackPoints = state.djiTrackPoints.map(function (point) {
        var gcj = wgs84ToGcj02(point.lng, point.lat);
        return { seconds: point.seconds, coordinate: [gcj[1], gcj[0]] };
      });
      var coordinates = trackPoints.map(function (point) { return point.coordinate; });
      state.djiTrackTimedCoordinates = trackPoints.filter(function (point) {
        return Number.isFinite(point.seconds);
      }).sort(function (left, right) { return left.seconds - right.seconds; });
      var step = Math.max(1, Math.ceil(coordinates.length / MAX_DJI_TRACK_DISPLAY_POINTS));
      var visibleCoordinates = coordinates.filter(function (_point, index) {
        return index % step === 0 || index === coordinates.length - 1;
      });
      if (visibleCoordinates.length > 1) {
        state.djiTrackLayers.push(L.polyline(visibleCoordinates, {
          color: '#426f68', weight: 3, opacity: 0.9, dashArray: '6 7', lineCap: 'round', interactive: false,
          className: 'dji-flight-track',
        }).addTo(state.map));
        var latitudes = visibleCoordinates.map(function (point) { return point[0]; });
        var longitudes = visibleCoordinates.map(function (point) { return point[1]; });
        state.map.fitBounds([
          [Math.min.apply(null, latitudes), Math.min.apply(null, longitudes)],
          [Math.max.apply(null, latitudes), Math.max.apply(null, longitudes)],
        ], { padding: [28, 28], maxZoom: 17 });
      } else {
        state.map.setView(visibleCoordinates[0], 17);
      }
      state.djiTrackLayers.push(L.circleMarker(visibleCoordinates[0], {
        radius: 4, color: '#fff', weight: 2, fillColor: '#426f68', fillOpacity: 1, interactive: false,
      }).addTo(state.map));
      if (visibleCoordinates.length > 1) {
        state.djiTrackLayers.push(L.circleMarker(visibleCoordinates[visibleCoordinates.length - 1], {
          radius: 5, color: '#fff', weight: 2, fillColor: '#c28b43', fillOpacity: 1, interactive: false,
        }).addTo(state.map));
      }
      byId('show-dji-track').textContent = '隐藏无人机航迹';
      updateDjiPlaybackMarker();
    }

    var MAX_DJI_PLAYBACK_TIME_GAP_SECONDS = 3;

    function nearestDjiTrackPoint(seconds) {
      var points = state.djiTrackTimedCoordinates;
      if (!points.length || !Number.isFinite(seconds)) return null;
      var low = 0;
      var high = points.length;
      while (low < high) {
        var middle = Math.floor((low + high) / 2);
        if (points[middle].seconds < seconds) low = middle + 1;
        else high = middle;
      }
      var before = low > 0 ? points[low - 1] : null;
      var after = low < points.length ? points[low] : null;
      var nearest = !before ? after : !after ? before
        : (seconds - before.seconds <= after.seconds - seconds ? before : after);
      return nearest && Math.abs(nearest.seconds - seconds) <= MAX_DJI_PLAYBACK_TIME_GAP_SECONDS ? nearest : null;
    }

    function updateDjiPlaybackMarker() {
      if (!state.djiTrackLayers.length || !state.map || !state.djiTrackTimedCoordinates.length) return;
      var video = byId('observation-video');
      var seconds = Number(video && video.currentTime);
      var point = nearestDjiTrackPoint(seconds);
      if (!point) {
        if (state.djiPlaybackLayer) state.map.removeLayer(state.djiPlaybackLayer);
        state.djiPlaybackLayer = null;
        return;
      }
      if (state.djiPlaybackLayer) {
        state.djiPlaybackLayer.setLatLng(point.coordinate);
        return;
      }
      state.djiPlaybackLayer = L.circleMarker(point.coordinate, {
        radius: 8, color: '#fff', weight: 3, fillColor: '#2f6b5f', fillOpacity: 1,
        interactive: false, className: 'dji-flight-current-position',
        title: '视频时间附近的无人机机身位置，不是地面位置',
      }).addTo(state.map);
    }

    async function readDjiSubtitle() {
      var subtitle = state.djiSubtitleFile;
      var status = byId('dji-subtitle-status');
      clearDjiTrackData();
      if (!subtitle) { status.textContent = ''; return; }
      var media = byId('media-file').files[0];
      if (!media || !isVideoFile(media)) {
        status.textContent = '先选择视频，再选择与视频同名的 DJI .SRT 字幕。'; return;
      }
      if (!/\.srt$/i.test(subtitle.name || '')) {
        status.textContent = '所选文件不是 .SRT 字幕；仍可手动填写拍摄时间。'; return;
      }
      if (fileStem(subtitle.name) !== fileStem(media.name)) {
        status.textContent = '字幕文件名与视频不一致，未使用字幕时间；仍可手动填写拍摄时间。'; return;
      }
      if (subtitle.size > 16 * 1024 * 1024) {
        status.textContent = '字幕文件超过 16 MB，未读取；仍可手动填写拍摄时间并上传影像。'; return;
      }
      var requestId = ++state.djiSubtitleReadId;
      status.textContent = '正在读取字幕时间…';
      try {
        var metadata = parseDjiSubtitle(await subtitle.text());
        if (requestId !== state.djiSubtitleReadId || subtitle !== state.djiSubtitleFile) return;
        if (!metadata) {
          status.textContent = '没有找到有效的拍摄时间，仍可手动填写后提交。'; return;
        }
        state.djiTrackPoints = metadata.gpsPoints;
        state.djiCameraPose = metadata.cameraPose.parsed ? metadata.cameraPose : null;
        byId('show-dji-track').hidden = !metadata.gpsPoints.length;
        var captureInput = byId('captured-at');
        var canApply = !state.captureTimeEdited
          && (!captureInput.value || captureInput.value === state.captureTimeAutoValue);
        if (metadata.captureTime && canApply) {
          captureInput.value = metadata.captureTime;
          state.captureTimeAutoValue = metadata.captureTime;
          status.textContent = '已带入字幕时间 ' + metadata.captureTime.replace('T', ' ')
            + '；按本机时区解释并记录来源。';
        } else if (!metadata.captureTime) {
          status.textContent = captureInput.value
            ? '字幕没有有效拍摄时间，保留已填写的时间。'
            : '未读取到有效拍摄时间，请手动填写。';
        } else {
          status.textContent = '字幕时间 ' + metadata.captureTime.replace('T', ' ')
            + '；保留手动填写的拍摄时间。';
        }
        if (metadata.gpsPoints.length) {
          status.textContent += ' 读到 ' + metadata.gpsPointCount + ' 个机身 GPS 位置点；可在地图查看虚线航迹。'
            + (metadata.gpsTrackSampled ? '航迹线是全程抽样预览。' : '')
            + (metadata.gpsTimedPointCount ? '字幕含视频时间码；如时间范围匹配，播放或拖动视频时会显示时间最近的机身位置。'
              : '字幕没有可用于视频对时的时间码，只显示整段航迹。')
            + '机身航迹仅供查看无人机飞行位置，不能表示镜头拍到的地面位置或道路通行情况。';
        }
        if (metadata.cameraPose && metadata.cameraPose.parsed) {
          var relAlts = metadata.cameraPose.points.map(function (point) { return point.rel_alt_m; })
            .filter(function (value) { return Number.isFinite(value); });
          var poseText = ' 读到 ' + metadata.cameraPose.pointCount + ' 个机身姿态点';
          if (relAlts.length) {
            poseText += '；高度约 ' + Math.round(Math.min.apply(null, relAlts)) + '–'
              + Math.round(Math.max.apply(null, relAlts)) + ' 米';
          }
          poseText += '。机身姿态仅用于影像地理配准研究，不代表镜头拍到的地面位置。';
          status.textContent += poseText;
        }
        state.djiSubtitleStatusBase = status.textContent;
        updateDjiSubtitleTimelineStatus();
      } catch (_) {
        if (requestId !== state.djiSubtitleReadId) return;
        status.textContent = '字幕文件无法读取，仍可手动填写拍摄时间并上传影像。';
      }
    }

    return {
      clearDjiAutoCaptureTime: clearDjiAutoCaptureTime,
      clearDjiTrackData: clearDjiTrackData,
      readDjiSubtitle: readDjiSubtitle,
      toggleDjiTrackPreview: toggleDjiTrackPreview,
      updateDjiPlaybackMarker: updateDjiPlaybackMarker,
      updateDjiSubtitleTimelineStatus: updateDjiSubtitleTimelineStatus,
    };
  }

  window.WHUManagerDjiPreview = { create: create };
})();
