(function () {
  'use strict';

  var legacyDismissedVisionStorageKey = 'managerDismissedVisionJobs';
  var state = { csrf: '', map: null, eventLayers: null, visionLayers: null, eventItems: [], preview: null, anchorMarker: null, pickFeedbackLayers: [], pickRequestId: 0, picked: null, anchor: null, sourceJobId: null, sourceCandidateIndex: null, reviewDrafts: {}, editingEventId: null, eventEditBusy: false, reviewingEventId: null, eventReviewBusy: false, legacyDismissedVisionJobs: loadLegacyDismissedVisionJobs(), deletedVisionJobs: new Set(), visionDeleteBusy: new Set(), legacyDeleteBusy: false, picking: false, pickPurpose: null, selectedRegionForRoad: null, maxImageBytes: 24 * 1024 * 1024, maxVideoBytes: 1024 * 1024 * 1024, uploadChunkBytes: 8 * 1024 * 1024, inferenceReady: false, floodAssistance: { ready: false }, visionCapabilities: {}, visionStatusBusy: false, visionUploadBusy: false, mediaPreviewUrl: '', mediaInvalidReason: '', impactPreviewRequestId: 0, observationRegions: [], observationScenes: [], observationSceneId: null, frameSignature: null, currentRegionPoints: [], drawingRegion: false, mediaObjectUrl: null, poll: null, djiTrackPoints: [], djiTrackLayers: [], djiTrackTimedCoordinates: [], djiPlaybackLayer: null, clues: [], clueDetail: null, selectedClueId: null, clueBusy: false, clueDetailBusy: false, clueMap: null, clueMapLayers: null, clueSelectedCandidate: -1, clueBinding: null, cluePickingCandidate: false, clueForm: null, cluePendingOpen: '', clueMergeIds: new Set() };
  var pendingVisionUploadKey = 'whu-walker-pending-vision-video-v1';
  var visionPreviewStates = new Map();
  var playingVisionVideos = new Set();
  var visionJobsRefreshDeferred = false;
  var floodOutlineClipSequence = 0;
  state.sourceMode = null;
  state.djiSubtitleFile = null;
  state.djiSubtitleReadId = 0;
  state.djiSubtitleStatusBase = '';
  state.djiCameraPose = null;
  state.captureTimeEdited = false;
  state.captureTimeAutoValue = '';
  state.eventPublishBusy = false;
  state.selectedRoadRebindId = null;
  state.roadRebindPick = null;
  state.roadRebindPreview = null;
  state.roadRebindReason = '';
  state.roadRebindBusy = false;
  state.suggestedEdgesCache = Object.create(null);
  state.footprintLayer = null;
  state.footprintJobId = null;
  state.visionActionBusy = new Set();
  var byId = function (id) { return document.getElementById(id); };
  var message = function (id, text, good) {
    var node = byId(id);
    if (!node) return;
    node.textContent = text || '';
    node.style.color = good ? '#397653' : '';
  };

  function loadLegacyDismissedVisionJobs() {
    try {
      var stored = JSON.parse(window.sessionStorage.getItem(legacyDismissedVisionStorageKey) || '[]');
      return new Set(Array.isArray(stored) ? stored.filter(function (id) { return typeof id === 'string'; }) : []);
    } catch (_) {
      return new Set();
    }
  }

  function persistLegacyDismissedVisionJobs() {
    try {
      if (state.legacyDismissedVisionJobs.size) {
        window.sessionStorage.setItem(legacyDismissedVisionStorageKey, JSON.stringify(Array.from(state.legacyDismissedVisionJobs)));
      } else {
        window.sessionStorage.removeItem(legacyDismissedVisionStorageKey);
      }
    } catch (_) {}
  }

  function isVisionJobHidden(jobId) {
    return state.deletedVisionJobs.has(jobId) || state.legacyDismissedVisionJobs.has(jobId);
  }

  async function migrateLegacyDismissedVisionJobs() {
    if (state.legacyDeleteBusy || !state.legacyDismissedVisionJobs.size) return;
    state.legacyDeleteBusy = true;
    var legacyIds = Array.from(state.legacyDismissedVisionJobs);
    for (var i = 0; i < legacyIds.length; i += 1) {
      var jobId = legacyIds[i];
      try {
        await request('/api/manager/vision-jobs/' + encodeURIComponent(jobId), 'DELETE');
        state.legacyDismissedVisionJobs.delete(jobId);
      } catch (_) {
        // Keep the old local hide marker and retry on the next manager poll.
      }
    }
    persistLegacyDismissedVisionJobs();
    state.legacyDeleteBusy = false;
  }

  function retryVisionSelection() {
    var uploadCard = byId('vision-upload-card');
    if (uploadCard && uploadCard.scrollIntoView) uploadCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
    byId('media-file').click();
  }

  async function deleteVisionJob(jobId) {
    if (state.visionDeleteBusy.has(jobId)) return;
    if (!window.confirm('永久删除这条影像记录及上传文件？删除后无法恢复。')) return;
    state.visionDeleteBusy.add(jobId);
    try {
      await request('/api/manager/vision-jobs/' + encodeURIComponent(jobId), 'DELETE');
      state.deletedVisionJobs.add(jobId);
      state.legacyDismissedVisionJobs.delete(jobId);
      persistLegacyDismissedVisionJobs();
      refreshVisionJobs(true);
    } catch (error) {
      window.alert(error.message || '影像记录删除失败，请重试。');
    } finally {
      state.visionDeleteBusy.delete(jobId);
    }
  }

  function isVideoFile(file) {
    return !!file && (/^video\//i.test(file.type || '') || /\.(mp4|mov|avi|webm)$/i.test(file.name || ''));
  }

  function isImageFile(file) {
    return !!file && (/^image\/(jpeg|png|webp)$/i.test(file.type || '') || /\.(jpe?g|png|webp)$/i.test(file.name || ''));
  }

  function fileStem(name) {
    return String(name || '').replace(/\.[^.]+$/, '').trim().toLowerCase();
  }

  function clearDjiAutoCaptureTime() {
    var captureInput = byId('captured-at');
    if (!state.captureTimeEdited && state.captureTimeAutoValue
      && captureInput.value === state.captureTimeAutoValue) captureInput.value = '';
    state.captureTimeAutoValue = '';
  }

  function parseDjiSubtitle(text) {
    var value = String(text || '');
    var match = /(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?/.exec(value);
    var captureTime = null;
    if (match) {
      var year = Number(match[1]); var month = Number(match[2]); var day = Number(match[3]);
      var hour = Number(match[4]); var minute = Number(match[5]); var second = Number(match[6]);
      var date = new Date(Date.UTC(year, month - 1, day));
      if (date.getUTCFullYear() === year && date.getUTCMonth() === month - 1 && date.getUTCDate() === day
        && hour <= 23 && minute <= 59 && second <= 59) {
        captureTime = match[1] + '-' + match[2] + '-' + match[3] + 'T' + match[4] + ':' + match[5] + ':' + match[6];
      }
    }
    var gps = parseDjiGpsTrack(value);
    var gpsPoints = gps.points;
    if (!captureTime && !gpsPoints.length) return null;
    return {
      captureTime: captureTime,
      gpsPoints: gpsPoints,
      gpsPointCount: gps.pointCount,
      gpsTimedPointCount: gps.timedPointCount,
      gpsTrackSampled: gps.pointCount > MAX_DJI_TRACK_DISPLAY_POINTS,
      cameraPose: parseDjiPoseTrack(value),
    };
  }

  var MAX_DJI_GPS_STORED_POINTS = 20000;
  var MAX_DJI_TRACK_DISPLAY_POINTS = 1200;

  function parseDjiGpsTrack(value) {
    var pointCount = 0;
    var timedPointCount = 0;
    var points = [];
    var stride = 1;
    var gpsFieldPattern = /\[(latitude|longitude)\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\]/gi;
    function scanGpsPoints(visit) {
      var linePattern = /[^\r\n]+/g;
      var lineMatch;
      var cueTimeSeconds = null;
      while ((lineMatch = linePattern.exec(value))) {
        var timecode = /^\s*(\d{2,}):([0-5]\d):([0-5]\d)[,.](\d{1,3})\s*-->/.exec(lineMatch[0]);
        if (timecode) {
          cueTimeSeconds = Number(timecode[1]) * 3600 + Number(timecode[2]) * 60
            + Number(timecode[3]) + Number((timecode[4] + '00').slice(0, 3)) / 1000;
        }
        var fields = {};
        var field;
        gpsFieldPattern.lastIndex = 0;
        while ((field = gpsFieldPattern.exec(lineMatch[0]))) fields[field[1].toLowerCase()] = Number(field[2]);
        var lat = fields.latitude;
        var lng = fields.longitude;
        if (Number.isFinite(lat) && Number.isFinite(lng) && Math.abs(lat) <= 90 && Math.abs(lng) <= 180
          && !(lat === 0 && lng === 0)) visit({ lat: lat, lng: lng, seconds: cueTimeSeconds });
      }
    }
    scanGpsPoints(function (point) {
      pointCount += 1;
      if (Number.isFinite(point.seconds)) timedPointCount += 1;
    });
    if (!pointCount) return { pointCount: 0, timedPointCount: 0, points: points };
    stride = Math.max(1, Math.ceil(pointCount / MAX_DJI_GPS_STORED_POINTS));
    var index = 0;
    var lastPoint = null;
    var lastStoredIndex = -1;
    scanGpsPoints(function (point) {
      if (index % stride === 0) {
        points.push(point);
        lastStoredIndex = index;
      }
      lastPoint = point;
      index += 1;
    });
    if (lastPoint && lastStoredIndex !== pointCount - 1) points.push(lastPoint);
    return { pointCount: pointCount, timedPointCount: timedPointCount, points: points };
  }

  function parseDjiPoseTrack(value) {
    var pointCount = 0;
    var points = [];
    var stride = 1;
    var poseFieldPattern = /\b(latitude|longitude|rel_alt|abs_alt|yaw|gb_yaw|gb_pitch|gb_roll|focal_len)\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))/gi;
    function poseFields(line) {
      var fields = {};
      var field;
      poseFieldPattern.lastIndex = 0;
      while ((field = poseFieldPattern.exec(line))) fields[field[1].toLowerCase()] = Number(field[2]);
      return fields;
    }
    function buildPosePoint(fields, cueTimeSeconds) {
      return {
        seconds: cueTimeSeconds,
        lng: fields.longitude,
        lat: fields.latitude,
        rel_alt_m: Number.isFinite(fields.rel_alt) ? fields.rel_alt : null,
        abs_alt_m: Number.isFinite(fields.abs_alt) ? fields.abs_alt : null,
        yaw_deg: Number.isFinite(fields.yaw) ? fields.yaw : null,
        gb_yaw_deg: Number.isFinite(fields.gb_yaw) ? fields.gb_yaw : null,
        gb_pitch_deg: Number.isFinite(fields.gb_pitch) ? fields.gb_pitch : null,
        gb_roll_deg: Number.isFinite(fields.gb_roll) ? fields.gb_roll : null,
        focal_len_35mm: Number.isFinite(fields.focal_len) ? fields.focal_len : null,
      };
    }
    function scanPosePoints(visit) {
      var linePattern = /[^\r\n]+/g;
      var lineMatch;
      var cueTimeSeconds = null;
      while ((lineMatch = linePattern.exec(value))) {
        var timecode = /^\s*(\d{2,}):([0-5]\d):([0-5]\d)[,.](\d{1,3})\s*-->/.exec(lineMatch[0]);
        if (timecode) {
          cueTimeSeconds = Number(timecode[1]) * 3600 + Number(timecode[2]) * 60
            + Number(timecode[3]) + Number((timecode[4] + '00').slice(0, 3)) / 1000;
        }
        var fields = poseFields(lineMatch[0]);
        var lat = fields.latitude;
        var lng = fields.longitude;
        if (Number.isFinite(lat) && Number.isFinite(lng) && Math.abs(lat) <= 90 && Math.abs(lng) <= 180
          && !(lat === 0 && lng === 0)) visit(buildPosePoint(fields, cueTimeSeconds));
      }
    }
    scanPosePoints(function (_point) { pointCount += 1; });
    if (!pointCount) return { parsed: false, pointCount: 0, sampled: false, points: [] };
    stride = Math.max(1, Math.ceil(pointCount / MAX_DJI_GPS_STORED_POINTS));
    var sampled = pointCount > MAX_DJI_GPS_STORED_POINTS;
    var index = 0;
    var lastPoint = null;
    var lastStoredIndex = -1;
    scanPosePoints(function (point) {
      if (index % stride === 0) {
        points.push(point);
        lastStoredIndex = index;
      }
      lastPoint = point;
      index += 1;
    });
    if (lastPoint && lastStoredIndex !== pointCount - 1) points.push(lastPoint);
    return { parsed: true, pointCount: pointCount, sampled: sampled, points: points };
  }

  function convertPoseForUpload(cameraPose) {
    return {
      crs: 'WGS84',
      parsed: !!cameraPose.parsed,
      point_count: cameraPose.pointCount,
      sampled: !!cameraPose.sampled,
      trajectory: cameraPose.points.map(function (point) {
        return {
          seconds: point.seconds,
          lng: point.lng,
          lat: point.lat,
          rel_alt_m: point.rel_alt_m,
          abs_alt_m: point.abs_alt_m,
          yaw_deg: point.yaw_deg,
          gb_yaw_deg: point.gb_yaw_deg,
          gb_pitch_deg: point.gb_pitch_deg,
          gb_roll_deg: point.gb_roll_deg,
          focal_len_35mm: point.focal_len_35mm,
        };
      }),
    };
  }

  function poseForUpload(cameraPose) {
    if (!cameraPose || !cameraPose.parsed) return null;
    return convertPoseForUpload(cameraPose);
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

  function formatBytes(value) {
    if (value < 1024) return value + ' B';
    if (value < 1024 * 1024) return (value / 1024).toFixed(1) + ' KB';
    return (value / (1024 * 1024)).toFixed(1) + ' MB';
  }

  function clearMediaPreview() {
    if (state.mediaPreviewUrl) URL.revokeObjectURL(state.mediaPreviewUrl);
    state.mediaPreviewUrl = '';
    var preview = byId('selected-media-preview');
    preview.removeAttribute('src');
    preview.hidden = true;
  }

  function clearSelectedMedia() {
    clearDjiTrackData();
    clearMediaPreview();
    state.mediaInvalidReason = '';
    byId('media-file').value = '';
    state.djiSubtitleFile = null;
    state.djiSubtitleReadId += 1;
    state.captureTimeAutoValue = '';
    byId('dji-subtitle-file').value = '';
    byId('dji-subtitle-status').textContent = '';
    byId('selected-media').hidden = true;
    byId('selected-media-name').textContent = '';
    byId('selected-media-meta').textContent = '';
  }

  function renderSelectedMedia(file) {
    clearMediaPreview();
    state.mediaInvalidReason = '';
    if (!file) {
      byId('selected-media').hidden = true;
      return;
    }
    var mediaKind = isImageFile(file) ? '图片' : isVideoFile(file) ? '视频' : '不支持的文件';
    if (mediaKind === '不支持的文件') {
      state.mediaInvalidReason = '文件格式不受支持，请选择 JPG、PNG、WebP 图片或 MP4、MOV、AVI、WebM 视频。';
    } else {
      var limit = isVideoFile(file) ? state.maxVideoBytes : state.maxImageBytes;
      if (file.size > limit) {
        state.mediaInvalidReason = '文件大小为 ' + formatBytes(file.size) + '，超过当前 ' + formatBytes(limit) + ' 上限。';
      }
    }
    byId('selected-media-name').textContent = file.name || '未命名影像';
    byId('selected-media-meta').textContent = formatBytes(file.size || 0) + ' · ' + mediaKind;
    byId('selected-media').hidden = false;
    if (isImageFile(file)) {
      var preview = byId('selected-media-preview');
      state.mediaPreviewUrl = URL.createObjectURL(file);
      preview.src = state.mediaPreviewUrl;
      preview.hidden = false;
      preview.onerror = function () {
        preview.hidden = true;
        if (!state.mediaInvalidReason) {
          message('vision-message', '图片已选择，但无法生成本地预览；仍可尝试识别。');
        }
      };
    }
  }

  function updateVisionGuidance() {
    var file = byId('media-file').files[0];
    var purposeReady = selectedVisionReady();
    if (!purposeReady) {
      message('vision-message', file ? '视觉服务暂未就绪，已保留所选文件，请等待服务恢复。' : '视觉服务暂未就绪，请等待服务恢复。');
    } else if (!file) {
      message('vision-message', '先选择一张图片或一段短视频。');
    } else if (state.mediaInvalidReason) {
      message('vision-message', state.mediaInvalidReason);
    } else if (isVisionFloodTrial() && isVideoFile(file)) {
      message('vision-message', '公开影像积水识别仅支持图片，请选择一张图片。');
    } else if (isVideoFile(file) && fileMatchesPending(file, readPendingVisionUpload())) {
      message('vision-message', '发现这段视频的未完成上传；提交后会从已上传位置继续。', true);
    } else if (state.djiCameraPose) {
      message('vision-message', '已读取 SRT 姿态，提交后可直接定位覆盖范围；位置不准时可再点“修正定位”。', true);
    } else {
      message('vision-message', isVisionTrafficTrial()
        ? '可自动识别画面中的行人和车辆，无需圈选。试用结果不会进入真实路况。'
        : isVisionTrial() ? '影像已准备好，试用结果不会进入真实路况。' :
        '影像已准备好，可开始识别；如有有效候选，复核后选择具体道路。', true);
    }
  }

  function canSubmitVision() {
    var file = byId('media-file').files[0];
    return !!(selectedVisionReady() && file && !(isVisionFloodTrial() && isVideoFile(file)) &&
      !state.visionUploadBusy && !state.mediaInvalidReason);
  }

  function isVisionTrafficTrial() { return byId('vision-purpose').value === 'trial_traffic'; }
  function isVisionFloodTrial() { return byId('vision-purpose').value === 'trial'; }
  function isVisionTrial() { return isVisionTrafficTrial() || isVisionFloodTrial(); }
  function selectedVisionReady() {
    if (isVisionTrafficTrial()) return !!(state.trialCapabilities && state.trialCapabilities.traffic);
    if (isVisionFloodTrial()) return !!(state.trialCapabilities && state.trialCapabilities.flood);
    return state.inferenceReady;
  }
  function automaticFloodAvailable(file) {
    if (!file || !isImageFile(file)) return false;
    return isVisionFloodTrial() && state.trialCapabilities && state.trialCapabilities.automatic_flood === true;
  }

  function updateVisionPurpose() {
    var trial = isVisionTrial();
    byId('captured-at').required = !trial;
    byId('vision-campus-metadata').hidden = trial;
    byId('vision-stabilization-fields').hidden = trial;
    byId('pick-anchor').disabled = trial;
    byId('pick-anchor').hidden = trial;
    byId('selected-anchor').hidden = trial;
    var file = byId('media-file').files[0];
    byId('observation-editor').hidden = !file || isVisionTrafficTrial();
    var trialLimits = state.trialCapabilities || {};
    var imageLimitNote = '影像不超过约 ' + Math.round(Number(trialLimits.max_frame_pixels || 2073600) / 10000) + ' 万像素。';
    var trafficLimitNote = '视频不超过 ' + Number(trialLimits.max_video_seconds || 45) + ' 秒，' + imageLimitNote;
    byId('vision-purpose-note').textContent = isVisionTrafficTrial()
      ? '自动识别画面中的行人和车辆，无需圈选。统计为抽样画面的检出数量。' + trafficLimitNote
      : trial
      ? (trialLimits.automatic_flood ? '仅支持图片；自动标出疑似积水，结果需人工核对。' :
        '仅支持图片；请圈选需要检查的路面。') + imageLimitNote
      : '校园巡查可在人工核实后登记路况。';
    updateVisionSubmitState();
    updateVisionGuidance();
  }

  function updateVisionSubmitState() {
    byId('submit-vision').disabled = !canSubmitVision();
  }

  function regionKindLabel(kind) {
    return { vehicle_lane: '机动车道', pedestrian: '人行区域', road_surface: '路面积水检查', parking: '停车区域', exclude: '忽略区域' }[kind] || '观察区域';
  }

  function drawObservationRegions() {
    var canvas = byId('observation-canvas');
    if (!canvas || !canvas.width || !canvas.height || !canvas.getContext) return;
    var context = canvas.getContext('2d');
    if (!context) return;
    context.clearRect(0, 0, canvas.width, canvas.height);
    function drawPolygon(points, color, close) {
      if (!points.length) return;
      context.beginPath();
      context.moveTo(points[0][0] * canvas.width, points[0][1] * canvas.height);
      points.slice(1).forEach(function (point) { context.lineTo(point[0] * canvas.width, point[1] * canvas.height); });
      if (close && points.length >= 3) context.closePath();
      context.strokeStyle = color; context.lineWidth = Math.max(2, canvas.width / 400);
      context.fillStyle = color.replace('1)', '0.16)');
      if (close && points.length >= 3) context.fill();
      context.stroke();
      points.forEach(function (point) {
        context.beginPath(); context.arc(point[0] * canvas.width, point[1] * canvas.height, Math.max(3, canvas.width / 250), 0, Math.PI * 2);
        context.fillStyle = '#fff'; context.fill(); context.stroke();
      });
    }
    state.observationRegions.forEach(function (region, index) {
      var colors = ['rgba(73,146,111,1)', 'rgba(223,151,62,1)', 'rgba(87,133,180,1)', 'rgba(186,84,84,1)'];
      drawPolygon(region.polygon, colors[index % colors.length], true);
    });
    if (state.currentRegionPoints.length) drawPolygon(state.currentRegionPoints, 'rgba(244,190,78,1)', false);
  }

  function setObservationCanvasSize() {
    var canvas = byId('observation-canvas');
    var image = byId('observation-image');
    var video = byId('observation-video');
    var width = video && !video.hidden && video.videoWidth ? video.videoWidth : image && image.naturalWidth;
    var height = video && !video.hidden && video.videoHeight ? video.videoHeight : image && image.naturalHeight;
    if (!canvas || !width || !height) return;
    var preview = byId('observation-editor');
    var stage = document.querySelector ? document.querySelector('.observation-preview') : null;
    var scale = Math.min(1, 8192 / width, 8192 / height);
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    if (stage && stage.style) stage.style.aspectRatio = width + ' / ' + height;
    if (preview) preview.hidden = isVisionTrafficTrial();
    drawObservationRegions();
  }

  function showObservationMedia(file) {
    var editor = byId('observation-editor');
    if (!editor) return;
    editor.open = !automaticFloodAvailable(file);
    if (state.mediaObjectUrl && window.URL && window.URL.revokeObjectURL) window.URL.revokeObjectURL(state.mediaObjectUrl);
    state.mediaObjectUrl = null;
    editor.hidden = true;
    var image = byId('observation-image');
    var video = byId('observation-video');
    var canvas = byId('observation-canvas');
    if (image) { image.hidden = true; image.src = ''; }
    if (video) {
      if (video.pause) video.pause();
      video.hidden = true; video.src = '';
      if (video.load) video.load();
    }
    if (!file || !window.URL || !window.URL.createObjectURL) return;
    state.mediaObjectUrl = window.URL.createObjectURL(file);
    if (isVideoFile(file)) {
      video.hidden = false; video.src = state.mediaObjectUrl;
      video.addEventListener('loadedmetadata', function () {
        setObservationCanvasSize();
        updateDjiSubtitleTimelineStatus();
      }, { once: true });
      video.addEventListener('loadeddata', function () {
        setObservationCanvasSize();
        try { state.frameSignature = observationFrameSignature(); } catch (_) {}
      }, { once: true });
      video.addEventListener('seeked', function () {
        drawObservationRegions();
        try { state.frameSignature = observationFrameSignature(); } catch (_) {}
      });
    } else {
      image.hidden = false; image.src = state.mediaObjectUrl;
      image.addEventListener('load', function () {
        setObservationCanvasSize();
        try { state.frameSignature = observationFrameSignature(); } catch (_) {}
      }, { once: true });
    }
    if (canvas) { canvas.width = 0; canvas.height = 0; }
    editor.hidden = isVisionTrafficTrial();
  }

  function renderObservationRegionList() {
    var root = byId('observation-region-list');
    if (!root) return;
    root.replaceChildren();
    if (!state.observationRegions.length) {
      root.textContent = '尚未圈选区域';
      return;
    }
    state.observationRegions.forEach(function (region, index) {
      var chip = document.createElement('span'); chip.className = 'observation-region-chip';
      chip.appendChild(document.createTextNode(regionKindLabel(region.kind) + ' ' + (index + 1)));
      if (region.road_link && region.road_link.road_name) {
        var roadName = document.createElement('span'); roadName.className = 'region-road-name';
        roadName.textContent = region.road_link.road_name;
        chip.appendChild(roadName);
      }
      if (region.kind !== 'exclude') {
        var bind = document.createElement('button'); bind.type = 'button'; bind.className = 'region-bind-road';
        bind.textContent = region.road_link ? '重选道路' : '绑定道路';
        bind.setAttribute('aria-label', '为' + regionKindLabel(region.kind) + '绑定道路');
        bind.addEventListener('click', function () {
          state.selectedRegionForRoad = region.id;
          setPicking(true, 'observation-region');
          message('vision-message', '请在地图上点击该观察区域对应的道路。');
        });
        chip.appendChild(bind);
        if (region.road_link) {
          var clearRoad = document.createElement('button'); clearRoad.type = 'button'; clearRoad.className = 'region-clear-road';
          clearRoad.textContent = '清除道路';
          clearRoad.addEventListener('click', function () {
            delete region.road_link; delete region.road_point_gcj;
            renderObservationRegionList();
          });
          chip.appendChild(clearRoad);
        }
      }
      var remove = document.createElement('button'); remove.type = 'button'; remove.textContent = '×';
      remove.setAttribute('aria-label', '移除' + regionKindLabel(region.kind));
      remove.addEventListener('click', function () {
        state.observationRegions.splice(index, 1);
        if (!state.observationRegions.length) state.observationSceneId = null;
        renderObservationRegionList(); drawObservationRegions();
      });
      chip.appendChild(remove); root.appendChild(chip);
    });
  }

  function finishObservationRegion() {
    if (state.currentRegionPoints.length < 3) {
      message('vision-message', '一个观察区域至少需要 3 个顶点。'); return false;
    }
    state.observationRegions.push({
      id: 'region-' + Date.now() + '-' + (state.observationRegions.length + 1),
      kind: byId('observation-kind').value,
      polygon: state.currentRegionPoints.slice(),
    });
    state.currentRegionPoints = []; state.drawingRegion = false;
    renderObservationRegionList(); drawObservationRegions();
    return true;
  }

  function signatureDistance(left, right) {
    if (!/^[0-9a-f]{16}$/i.test(left || '') || !/^[0-9a-f]{16}$/i.test(right || '')) return Infinity;
    var distance = 0;
    for (var index = 0; index < 16; index += 1) {
      var value = parseInt(left[index], 16) ^ parseInt(right[index], 16);
      while (value) { distance += value & 1; value >>= 1; }
    }
    return distance;
  }

  function observationFrameSignature() {
    var image = byId('observation-image');
    var video = byId('observation-video');
    var source = video && !video.hidden && video.videoWidth ? video : image && !image.hidden && image.naturalWidth ? image : null;
    if (!source) throw new Error('请先选择可读取的图片或视频画面。');
    if (source === video && Number.isFinite(Number(video.currentTime)) && Number(video.currentTime) > 0.5) {
      throw new Error('场景画面指纹使用视频首帧，请把视频拖回开头后再保存或载入。');
    }
    var canvas = document.createElement('canvas');
    canvas.width = 9; canvas.height = 8;
    var context = canvas.getContext && canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('浏览器暂时无法生成画面指纹，请重新载入影像。');
    try { context.drawImage(source, 0, 0, 9, 8); }
    catch (_) { throw new Error('当前画面还未解码完成，请稍等后重试。'); }
    var pixels = context.getImageData(0, 0, 9, 8).data;
    var gray = [];
    for (var pixel = 0; pixel < 72; pixel += 1) {
      var offset = pixel * 4;
      gray.push(0.299 * pixels[offset] + 0.587 * pixels[offset + 1] + 0.114 * pixels[offset + 2]);
    }
    var hex = '0123456789abcdef';
    var nibble = 0;
    var nibbleBits = 0;
    var signature = '';
    for (var y = 0; y < 8; y += 1) {
      for (var x = 0; x < 8; x += 1) {
        nibble = (nibble << 1) | (gray[y * 9 + x] > gray[y * 9 + x + 1] ? 1 : 0);
        nibbleBits += 1;
        if (nibbleBits === 4) {
          signature += hex[nibble]; nibble = 0; nibbleBits = 0;
        }
      }
    }
    return signature;
  }

  async function refreshVisionScenes() {
    var select = byId('vision-scene-select');
    if (!select) return;
    try {
      var data = await request('/api/manager/vision-scenes', 'GET');
      state.observationScenes = Array.isArray(data.scenes) ? data.scenes : [];
      var selected = state.observationSceneId || select.value;
      select.replaceChildren();
      var placeholder = document.createElement('option'); placeholder.value = ''; placeholder.textContent = '选择观察场景';
      select.appendChild(placeholder);
      state.observationScenes.forEach(function (scene) {
        var option = document.createElement('option'); option.value = scene.scene_id;
        option.textContent = scene.name + ' · ' + (scene.observation_regions || []).length + ' 个区域';
        select.appendChild(option);
      });
      select.value = selected;
    } catch (error) {
      message('vision-message', error.message || '观察场景列表暂时无法读取。');
    }
  }

  async function saveVisionScene() {
    var name = byId('vision-scene-name').value.trim();
    if (!name) { message('vision-message', '请先填写观察场景名称。'); return; }
    if (!state.anchor) { message('vision-message', '请先在地图标注影像所在区域。'); return; }
    if (!state.observationRegions.length) { message('vision-message', '请先圈选至少一个观察区域。'); return; }
    var unbound = state.observationRegions.find(function (region) {
      return ['vehicle_lane', 'pedestrian', 'road_surface'].includes(region.kind) && !region.road_link;
    });
    if (unbound) { message('vision-message', regionKindLabel(unbound.kind) + '尚未绑定对应道路。'); return; }
    try {
      state.frameSignature = observationFrameSignature();
      var scenePayload = {
        name: name, anchor_gcj: state.anchor,
        camera_stabilized: byId('camera-stabilized').checked,
        frame_signature: state.frameSignature,
        observation_regions: state.observationRegions,
      };
      if (state.observationSceneId) scenePayload.scene_id = state.observationSceneId;
      var data = await request('/api/manager/vision-scenes', 'POST', scenePayload);
      state.observationSceneId = data.scene.scene_id;
      byId('vision-scene-name').value = '';
      await refreshVisionScenes();
      byId('vision-scene-select').value = state.observationSceneId;
      message('vision-message', '观察场景已保存。画面指纹只能筛查明显变化，复用时仍要目视核对。', true);
    } catch (error) {
      message('vision-message', error.message || '观察场景保存失败。');
    }
  }

  async function loadVisionScene() {
    var scene = state.observationScenes.find(function (item) { return item.scene_id === byId('vision-scene-select').value; });
    if (!scene) { message('vision-message', '请先选择一个已保存的观察场景。'); return; }
    try {
      var signature = observationFrameSignature();
      var distance = signatureDistance(signature, scene.frame_signature);
      if (distance > 8) {
        message('vision-message', '当前画面和该场景视角差异较大（' + distance + '/64），请重新圈选区域。'); return;
      }
      state.frameSignature = signature;
      state.observationSceneId = scene.scene_id;
      state.anchor = { lng: Number(scene.anchor_gcj.lng), lat: Number(scene.anchor_gcj.lat) };
      if (state.anchorMarker) state.map.removeLayer(state.anchorMarker);
      state.anchorMarker = L.circleMarker([state.anchor.lat, state.anchor.lng], {
        radius: 8, color: '#fff', weight: 2, fillColor: '#52786e', fillOpacity: 1,
      }).addTo(state.visionLayers);
      byId('selected-anchor').textContent = '影像参考点 · ' + state.anchor.lat.toFixed(5) + ', ' + state.anchor.lng.toFixed(5);
      byId('selected-anchor').classList.add('is-set');
      byId('camera-stabilized').checked = !!scene.camera_stabilized;
      state.observationRegions = (scene.observation_regions || []).map(function (region) {
        return JSON.parse(JSON.stringify(region));
      });
      state.currentRegionPoints = []; state.drawingRegion = false;
      renderObservationRegionList(); drawObservationRegions();
      message('vision-message', '画面初筛匹配。请核对每个区域和绑定道路；提交时服务器还会再次检查。', true);
    } catch (error) {
      message('vision-message', error.message || '当前画面无法与场景匹配。');
    }
  }

  async function deleteVisionScene() {
    var sceneId = byId('vision-scene-select').value;
    if (!sceneId) { message('vision-message', '请先选择要删除的场景。'); return; }
    if (!window.confirm('删除这条常用观察场景？已提交的分析记录不受影响。')) return;
    try {
      await request('/api/manager/vision-scenes/' + encodeURIComponent(sceneId), 'DELETE');
      if (state.observationSceneId === sceneId) state.observationSceneId = null;
      await refreshVisionScenes();
      message('vision-message', '观察场景已删除。', true);
    } catch (error) { message('vision-message', error.message || '场景删除失败。'); }
  }

  function eventModeInputs() {
    return ['walk', 'bike', 'drive'].map(function (mode) { return byId('event-mode-' + mode); });
  }

  function selectedEventModes() {
    return ['walk', 'bike', 'drive'].filter(function (mode) { return byId('event-mode-' + mode).checked; });
  }

  function resetEventModes() {
    eventModeInputs().forEach(function (input) { input.checked = false; });
    byId('event-direction').value = 'both';
  }

  function directionLabel(direction) {
    return direction === 'forward' ? 'A → B' : direction === 'reverse' ? 'B → A' : '双向';
  }

  function roadBindingIdentity(snap) {
    if (!snap) return '';
    return JSON.stringify([snap.u, snap.v, snap.key, snap.edges, snap.geometry_gcj]);
  }

  function edgeRefFromSnap(snap) {
    if (!snap || !Number.isSafeInteger(snap.u) || !Number.isSafeInteger(snap.v) ||
        !Number.isSafeInteger(snap.key)) return null;
    return { u: snap.u, v: snap.v, key: snap.key };
  }

  function addRoadDirectionEndpoints(geometry, layer) {
    if (!geometry || geometry.length < 2) return [];
    return [0, geometry.length - 1].map(function (index, number) {
      return L.circleMarker(geometry[index], {
        radius: 5, color: '#fff', weight: 2, fillColor: '#365f50', fillOpacity: 1, interactive: false,
      }).bindTooltip(number ? 'B' : 'A', {
        permanent: true, direction: 'center', className: 'road-direction-marker', opacity: 1,
      }).addTo(layer);
    });
  }

  // Campus event times always use UTC+8, even when the browser is in another timezone.
  function beijingDateTime(epochMs) {
    return new Date(epochMs + 8 * 3600000).toISOString().slice(0, 16);
  }

  function readEventDateTime(prefix) {
    var date = byId(prefix + '-date').value;
    var clock = byId(prefix + '-clock').value;
    if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || !/^\d{2}:\d{2}$/.test(clock)) return NaN;
    var text = date + 'T' + clock;
    var epochMs = Date.parse(text + ':00+08:00');
    return Number.isFinite(epochMs) && beijingDateTime(epochMs) === text ? epochMs : NaN;
  }

  function resetEventValidity() {
    var now = Math.ceil(Date.now() / 60000) * 60000;
    var start = beijingDateTime(now);
    var end = beijingDateTime(now + 1800000);
    byId('event-start-mode').value = 'now';
    byId('event-duration').value = '30';
    byId('event-start-date').value = start.slice(0, 10);
    byId('event-start-clock').value = start.slice(11);
    byId('event-end-date').value = end.slice(0, 10);
    byId('event-end-clock').value = end.slice(11);
  }

  function readEventTimeRange() {
    var now = Date.now();
    var immediate = byId('event-start-mode').value === 'now';
    var start = immediate ? now : readEventDateTime('event-start');
    if (!Number.isFinite(start)) return { error: '请填写完整、有效的开始日期和时刻。' };
    var duration = byId('event-duration').value;
    var end;
    if (duration === 'ongoing') {
      if (state.sourceJobId) return { error: '影像来源事件必须设置结束时间，请选择有限时长。' };
      return { start: start, summary: (immediate ? '发布后立即生效' : beijingDateTime(start).replace('T', ' ')) + ' · 长期有效，需手动结束。' };
    }
    if (duration === 'custom') end = readEventDateTime('event-end');
    else if (duration === 'day') {
      var dayStart = Date.parse(beijingDateTime(start).slice(0, 10) + 'T00:00:00+08:00');
      end = dayStart + 86400000;
    } else if (['30', '60', '120'].includes(duration)) end = start + Number(duration) * 60000;
    if (!Number.isFinite(end)) return { error: '请填写完整、有效的结束日期和时刻。' };
    if (end <= start) return { error: '结束时间必须晚于开始时间。' };
    if (end <= now) return { error: '结束时间已过去，请设置未来的结束时间。' };
    var summary = immediate ? '发布后立即生效' : beijingDateTime(start).replace('T', ' ') + ' 开始';
    if (['30', '60', '120'].includes(duration)) summary += ' · 持续 ' + duration + ' 分钟';
    summary += ' · 至 ' + beijingDateTime(end).replace('T', ' ') + '（北京时间）。';
    return { start: start, end: end, summary: summary };
  }

  function publishBlocker(timeRange) {
    if (state.eventPublishBusy) return '正在发布，请稍候，勿重复提交。';
    if (!byId('event-type').value) return '请选择事件类型。';
    if (!byId('event-action').value) return '请选择对路线的处理方式。';
    if (!selectedEventModes().length) return '请至少勾选一种受影响的出行方式。';
    if (byId('event-action').value === 'slowdown') {
      var cost = Number(byId('event-cost').value);
      if (!Number.isFinite(cost) || cost < 1 || cost > 5 || Math.abs(cost * 10 - Math.round(cost * 10)) > 1e-8) {
        return '缓行成本倍数须为 1–5 之间的数值，最多一位小数。';
      }
    }
    if (timeRange.error) return timeRange.error;
    if (state.picking) return '请在地图上选择道路；不需要重选时可再次点击“选取路段”取消。';
    if (!state.picked) return '请点击“选取路段”，再在地图上点击实际受影响的道路。';
    if (!state.picked.confirmed) return '请核对高亮道路，并点击“确认路段”。';
    var direction = byId('event-direction').value;
    if ((state.picked.edgeRef || direction !== 'both') && (!state.picked.snap || !state.picked.snap.binding_token ||
        state.picked.bindingDirection !== direction)) return '请等待所选方向预览完成，再确认发布。';
    if (state.sourceJobId && state.sourceMode === 'candidate' && !Number.isInteger(state.sourceCandidateIndex)) {
      return '请先确认并选择影像候选。';
    }
    if (state.sourceJobId && byId('field-confirmation').value.trim().length < 8) return '请填写道路现场核实依据（至少 8 字）。';
    return '';
  }

  function generatedEventName() {
    var typeNames = {
      construction: '临时施工',
      event: '活动或人流密集',
      closure: '道路封闭',
      flooding: '积水',
      accident: '事故或临时障碍',
    };
    var roadName = state.picked && state.picked.snap && state.picked.snap.road_name;
    var subject = typeof roadName === 'string' && roadName.trim() && roadName !== '未命名道路'
      ? roadName.trim() : '校园道路';
    var suffix = ' · ' + (typeNames[byId('event-type').value] || '路况事件');
    var subjectLimit = Math.max(0, 30 - Array.from(suffix).length);
    var compactSubject = Array.from(subject).slice(0, subjectLimit).join('').trim();
    return (compactSubject || '校园道路') + suffix;
  }

  function updatePublishState() {
    var slowdown = byId('event-action').value === 'slowdown';
    byId('event-cost-wrap').hidden = !slowdown;
    byId('event-cost').disabled = !slowdown;
    byId('event-ongoing-option').disabled = !!state.sourceJobId;
    var scheduled = byId('event-start-mode').value === 'scheduled';
    var custom = byId('event-duration').value === 'custom';
    byId('event-start-fields').hidden = !scheduled;
    byId('event-end-fields').hidden = !custom;
    ['date', 'clock'].forEach(function (part) {
      byId('event-start-' + part).disabled = !scheduled;
      byId('event-start-' + part).required = scheduled;
      byId('event-end-' + part).disabled = !custom;
      byId('event-end-' + part).required = custom;
    });
    var timeRange = readEventTimeRange();
    byId('event-time-summary').textContent = timeRange.error || timeRange.summary;
    byId('event-time-summary').classList.toggle('is-error', !!timeRange.error);
    var blocker = publishBlocker(timeRange);
    byId('publish-event').disabled = !!blocker;
    byId('publish-guidance').textContent = blocker || '信息已齐全，可以发布。';
    byId('condition-form').setAttribute('aria-busy', String(state.eventPublishBusy));
  }

  function conditionPreviewQuery(picked) {
    var action = byId('event-action').value;
    var modes = selectedEventModes();
    // A road can be selected before its travel modes are known. Do not request
    // a default closure preview while the impact is still incomplete.
    var canPreview = !!(action && modes.length);
    var query = '?lng=' + encodeURIComponent(picked.lng) +
      '&lat=' + encodeURIComponent(picked.lat) +
      '&type=' + encodeURIComponent(canPreview ? byId('event-type').value : '') +
      '&direction=' + encodeURIComponent(byId('event-direction').value);
    if (picked.edgeRef) {
      query += '&u=' + encodeURIComponent(picked.edgeRef.u) + '&v=' + encodeURIComponent(picked.edgeRef.v) +
        '&key=' + encodeURIComponent(picked.edgeRef.key);
    }
    if (canPreview) {
      query += '&action=' + encodeURIComponent(action) +
        '&modes=' + encodeURIComponent(modes.join(','));
      if (action === 'slowdown') query += '&cost_multiplier=' + encodeURIComponent(byId('event-cost').value || '1.5');
    }
    return query;
  }

  function clearPickedRoad() {
    state.pickRequestId += 1;
    setPicking(false);
    state.picked = null;
    state.impactPreviewRequestId += 1;
    if (state.preview) state.map.removeLayer(state.preview);
    state.preview = null;
    state.pickFeedbackLayers.forEach(function (layer) { state.map.removeLayer(layer); });
    state.pickFeedbackLayers = [];
    byId('selected-road').textContent = '尚未选择道路';
    byId('selected-road').classList.remove('is-set');
    byId('confirm-picked-road').hidden = true;
    byId('clear-picked-road').hidden = true;
    byId('retry-direction-preview').hidden = true;
    renderImpactPreview(null);
    updatePublishState();
  }

  function clearVisionSource() {
    state.sourceJobId = null;
    state.sourceCandidateIndex = null;
    state.sourceMode = null;
    byId('vision-source-banner').hidden = true;
    byId('field-confirmation-wrap').hidden = true;
    byId('field-confirmation').required = false;
    byId('field-confirmation').value = '';
    updatePublishState();
  }

  function isConfirmedVisionCandidate(job, candidateIndex) {
    if (!Number.isInteger(candidateIndex) || !job || !job.result ||
        !Array.isArray(job.result.candidates) || !job.result.candidates[candidateIndex]) return false;
    var candidateReview = (job.candidate_reviews || {})[String(candidateIndex)];
    var legacyConfirmed = job.review_status === 'confirmed' &&
      (job.review_candidate_index === candidateIndex ||
        (job.review_candidate_index == null && (job.result.candidates || []).length === 1 && candidateIndex === 0));
    return !!((candidateReview && candidateReview.status === 'confirmed') || legacyConfirmed);
  }

  function prepareVisionEvent(job, candidateIndex) {
    if (!isConfirmedVisionCandidate(job, candidateIndex)) return;
    clearPickedRoad();
    state.sourceJobId = job.job_id;
    state.sourceCandidateIndex = candidateIndex;
    state.sourceMode = 'candidate';
    var candidate = (job.result.candidates || [])[candidateIndex] || {};
    var summary = candidate.evidence && candidate.evidence.summary || {};
    var regionId = typeof summary.region_id === 'string' ? summary.region_id : '';
    var region = (job.observation_regions || []).find(function (item) { return item && item.id === regionId; });
    var regionKinds = { vehicle_lane: '机动车道', pedestrian: '人行区域', road_surface: '路面', parking: '停车区', exclude: '排除区域' };
    var regionNote = region ? '观察区域：' + (region.name || region.id) + '（' + (regionKinds[region.kind] || '已标注区域') + '）。' : '';
    byId('vision-source-banner').hidden = false;
    byId('vision-source-label').textContent = '已复核影像候选 ' + (candidateIndex + 1) + '：' + (job.original_name || job.job_id) + '。' + regionNote + '请在地图上选择实际受影响道路、事件类型，并填写现场核实依据。';
    byId('field-confirmation-wrap').hidden = false;
    byId('field-confirmation').required = true;
    var floodAssistance = job.result && job.result.flood_assistance;
    byId('event-type').value = floodAssistance && floodAssistance.mode === 'assisted_review'
      ? 'flooding' : '';
    byId('event-action').value = floodAssistance && floodAssistance.mode === 'assisted_review'
      ? 'notice' : '';
    resetEventModes();
    resetEventValidity();
    byId('field-confirmation').value = '';
    if (job.anchor_gcj) state.map.setView([job.anchor_gcj.lat, job.anchor_gcj.lng], 17);
    setPicking(true, 'road');
    updatePublishState();
    var association = candidate.road_association;
    if (association && association.status === 'matched' && association.selected_edge) {
      pickSuggestedEdge(job, association.selected_edge, document.createElement('p'));
    }
    if (byId('road-workspace') && byId('road-workspace').scrollIntoView) {
      byId('road-workspace').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  function prepareManualVisionEvent(job) {
    clearPickedRoad();
    clearVisionSource();
    state.sourceJobId = job.job_id;
    state.sourceCandidateIndex = null;
    state.sourceMode = 'manual';
    byId('vision-source-banner').hidden = false;
    byId('vision-source-label').textContent = '人工登记来源：' + (job.original_name || job.job_id) +
      '。模型未生成路况候选；请先查看原片，再选择受影响道路并填写现场核实依据。';
    byId('field-confirmation-wrap').hidden = false;
    byId('field-confirmation').required = true;
    byId('event-type').value = '';
    byId('event-action').value = '';
    resetEventModes();
    resetEventValidity();
    byId('field-confirmation').value = '';
    if (job.anchor_gcj) state.map.setView([job.anchor_gcj.lat, job.anchor_gcj.lng], 17);
    setPicking(true, 'road');
    updatePublishState();
    if (byId('road-workspace') && byId('road-workspace').scrollIntoView) {
      byId('road-workspace').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  async function request(path, method, body, extraHeaders) {
    var headers = {};
    if (state.csrf && method !== 'GET') headers['X-CSRF-Token'] = state.csrf;
    Object.keys(extraHeaders || {}).forEach(function (key) { headers[key] = extraHeaders[key]; });
    var rawUploadChunk = body && typeof body.size === 'number' && typeof body.arrayBuffer === 'function';
    if (rawUploadChunk) headers['Content-Type'] = 'application/octet-stream';
    else if (body !== undefined && !(body instanceof FormData)) headers['Content-Type'] = 'application/json';
    var response = await fetch(path, {
      method: method || 'GET', headers: headers,
      body: body === undefined ? undefined : (body instanceof FormData || rawUploadChunk ? body : JSON.stringify(body)),
      credentials: 'same-origin',
    });
    var payload = await response.json().catch(function () { return {}; });
    if (!response.ok) {
      if (response.status === 401 && path !== '/api/admin/login') {
        setLoggedOut('管理登录已过期，请重新登录。');
      }
      var error = new Error(payload.message || '请求失败，请重试');
      error.status = response.status;
      error.code = payload.error;
      throw error;
    }
    return payload.data || payload;
  }

  function setLoggedIn(data) {
    state.csrf = data.csrf_token || state.csrf;
    byId('login-panel').hidden = true;
    byId('workspace').hidden = false;
    byId('logout').hidden = false;
    restoreVisionTab();
    if (!state.map) initMap();
    setTimeout(function () { state.map.invalidateSize(); }, 80);
    restoreWorkspaceSelection();
    refreshEvents();
    refreshVisionStatus();
    refreshVisionScenes();
    var clueHash = '';
    try { clueHash = decodeURIComponent(String(window.location.hash || '')); } catch (_) { clueHash = ''; }
    if (clueHash.indexOf('#clue/') === 0) state.cluePendingOpen = clueHash.slice(6);
    refreshClues();
    migrateLegacyDismissedVisionJobs().then(function () { refreshVisionJobs(true); });
    if (!state.poll) state.poll = window.setInterval(function () {
      if (!document.hidden) {
        refreshVisionStatus();
        migrateLegacyDismissedVisionJobs();
        refreshVisionJobs();
      }
    }, 5000);
  }

  function setLoggedOut(notice) {
    if (state.poll) { window.clearInterval(state.poll); state.poll = null; }
    visionJobsRefreshDeferred = false;
    playingVisionVideos.forEach(function (video) {
      if (typeof video.pause === 'function') video.pause();
    });
    playingVisionVideos.clear();
    visionPreviewStates.clear();
    state.csrf = '';
    state.reviewDrafts = {};
    state.clues = [];
    state.clueDetail = null;
    state.selectedClueId = null;
    state.clueSelectedCandidate = -1;
    state.clueBinding = null;
    state.cluePickingCandidate = false;
    state.clueForm = null;
    state.cluePendingOpen = '';
    state.clueMergeIds = new Set();
    if (state.clueMap) {
      try { state.clueMap.remove(); } catch (_) {}
      state.clueMap = null;
      state.clueMapLayers = null;
    }
    var clueList = byId('clue-list');
    if (clueList) clueList.replaceChildren();
    var clueDetail = byId('clue-detail');
    if (clueDetail) clueDetail.replaceChildren();
    clearRoadRebind(false);
    clearVisionSource();
    if (state.map) clearPickedRoad();
    byId('event-type').value = '';
    byId('event-action').value = '';
    resetEventModes();
    resetEventValidity();
    updatePublishState();
    clearSelectedMedia();
    byId('workspace').hidden = true;
    byId('logout').hidden = true;
    byId('login-panel').hidden = false;
    byId('password').value = '';
    message('login-message', notice || '已退出管理台。', true);
  }

  function initMap() {
    var cfg = window.WHU_WALKER_CONFIG || {};
    var center = cfg.mapCenter || [114.363, 30.5365];
    state.map = L.map('manager-map', { zoomControl: true, preferCanvas: true })
      .setView([center[1], center[0]], cfg.mapZoom || 15);
    state.baseLayer = L.tileLayer('https://webrd0{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}', {
      subdomains: ['1', '2', '3', '4'], maxZoom: 18,
      attribution: '© <a href="https://ditu.amap.com/" target="_blank" rel="noopener">高德地图</a>',
    }).addTo(state.map);
    state.satelliteLayer = L.tileLayer('https://webst0{s}.is.autonavi.com/appmaptile?style=6&x={x}&y={y}&z={z}', {
      subdomains: ['1', '2', '3', '4'], maxZoom: 18,
      attribution: '© <a href="https://ditu.amap.com/" target="_blank" rel="noopener">高德卫星</a>',
    });
    state.eventLayers = L.layerGroup().addTo(state.map);
    state.visionLayers = L.layerGroup().addTo(state.map);
    state.map.on('click', handleMapClick);
  }

  var activeWorkspaceStorageKey = 'whu-manager-active-workspace-v1';
  function workspaceLinks() {
    if (!document || typeof document.querySelectorAll !== 'function') return [];
    return Array.prototype.slice.call(document.querySelectorAll('.workflow-nav a[href^="#"]'));
  }
  function selectWorkspace(targetId, shouldScroll) {
    var target = byId(targetId);
    if (!target) return;
    workspaceLinks().forEach(function (link) {
      var active = link.getAttribute('href') === '#' + targetId;
      link.classList.toggle('is-active', active);
      if (active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
    try { window.sessionStorage.setItem(activeWorkspaceStorageKey, targetId); } catch (_) {}
    if (shouldScroll) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    if (targetId === 'road-workspace' && state.map) {
      window.setTimeout(function () { state.map.invalidateSize(); }, shouldScroll ? 350 : 80);
    }
    if (targetId === 'clue-workspace' && state.clueMap) {
      window.setTimeout(function () { state.clueMap.invalidateSize(); }, shouldScroll ? 350 : 80);
    }
  }
  function restoreWorkspaceSelection() {
    var hashTarget = String(window.location && window.location.hash || '').slice(1);
    if (hashTarget.indexOf('clue/') === 0) {
      state.cluePendingOpen = decodeURIComponent(hashTarget.slice(5));
      hashTarget = 'clue-workspace';
    }
    var stored = '';
    try { stored = window.sessionStorage.getItem(activeWorkspaceStorageKey) || ''; } catch (_) {}
    var target = byId(hashTarget) ? hashTarget : (byId(stored) ? stored : 'road-workspace');
    selectWorkspace(target, false);
    if (!hashTarget && target !== 'road-workspace') {
      window.setTimeout(function () {
        var element = byId(target);
        if (element && !byId('workspace').hidden) element.scrollIntoView({ behavior: 'instant', block: 'start' });
      }, 120);
    }
  }
  workspaceLinks().forEach(function (link) {
    link.addEventListener('click', function () {
      var targetId = String(link.getAttribute('href') || '').slice(1);
      selectWorkspace(targetId, false);
      if (targetId === 'event-history') {
        window.setTimeout(function () { byId('event-search').focus({ preventScroll: true }); }, 350);
      }
      if (targetId === 'clue-workspace') {
        window.setTimeout(function () { byId('clue-search').focus({ preventScroll: true }); }, 350);
      }
    });
  });

  function setPicking(active, purpose) {
    var nextPurpose = active ? (purpose || state.pickPurpose || 'road') : null;
    if (!active || nextPurpose !== state.pickPurpose) state.pickRequestId += 1;
    state.picking = active;
    state.pickPurpose = nextPurpose;
    byId('manager-map').classList.toggle('manager-map-picking', active);
    if (state.pickPurpose === 'road' || !active) {
      byId('pick-road').textContent = active && state.pickPurpose === 'road' ? '取消选路' : '⌖ 选取路段';
      byId('pick-state').textContent = active
        ? '请在地图道路上点选，系统会吸附到正式路网'
        : '选择路段后再设置影响和时效';
    }
    updatePublishState();
  }

  function clearRoadRebind(refresh) {
    state.pickRequestId += 1;
    if (state.picking && state.pickPurpose === 'event_rebind') setPicking(false);
    if (state.roadRebindPreview && state.map) state.map.removeLayer(state.roadRebindPreview);
    state.roadRebindPreview = null;
    state.selectedRoadRebindId = null;
    state.roadRebindPick = null;
    state.roadRebindReason = '';
    state.roadRebindBusy = false;
    if (refresh) refreshEvents();
  }

  function beginRoadRebind(item) {
    if (state.selectedRoadRebindId === item.id) {
      clearRoadRebind(true);
      return;
    }
    clearRoadRebind(false);
    state.selectedRoadRebindId = item.id;
    setPicking(true, 'event_rebind');
    message('form-message', '请在地图上点击该影像事件实际对应的道路。');
    refreshEvents();
  }

  async function submitRoadRebind(item) {
    if (state.roadRebindBusy || !state.roadRebindPick ||
        state.roadRebindPick.eventId !== item.id) return;
    var reason = String(state.roadRebindReason || '').trim();
    if (reason.length < 8 || reason.length > 300) {
      message('form-message', '请填写 8 到 300 字的道路更正依据。');
      return;
    }
    var picked = state.roadRebindPick;
    if (!window.confirm('将“' + (item.edge && item.edge.road_name || '原道路') + '”更正为“' +
        (picked.snap.road_name || '所选道路') + '”？这会更新该事件影响的路段。')) return;
    state.roadRebindBusy = true;
    try {
      await request('/api/road-conditions/' + encodeURIComponent(item.id), 'PATCH', {
        road_point: { lng: picked.lng, lat: picked.lat },
        field_confirmation: reason,
      });
      message('form-message', '道路绑定已更正，路线影响已同步更新。', true);
      clearRoadRebind(true);
    } catch (error) {
      state.roadRebindBusy = false;
      message('form-message', error.message || '道路更正失败，请重新核对后重试。');
      refreshEvents();
    }
  }

  function renderImpactPreview(preview) {
    var box = byId('impact-preview');
    box.textContent = '';
    if (!preview) { box.hidden = true; return; }
    box.hidden = false;
    var heading = document.createElement('strong');
    heading.textContent = '发布影响预览';
    box.appendChild(heading);
    var extent = document.createElement('p');
    extent.textContent = (preview.road_name || '所选道路') + ' · ' +
      (preview.affected_road_segments || 0) + ' 个路段 · 约 ' +
      (preview.affected_length_m || 0) + ' 米 · 影响方向：' + directionLabel(preview.direction);
    box.appendChild(extent);
    var modes = document.createElement('p');
    var labels = { walk: '步行', bike: '骑行', drive: '驾车' };
    modes.textContent = Object.keys(preview.effects_by_mode || {}).map(function (mode) {
      var effect = preview.effects_by_mode[mode] || {};
      return labels[mode] + '：' + (effect.label || '影响未知');
    }).join('；');
    box.appendChild(modes);
    var examples = Object.keys(preview.sample_routes || {}).map(function (mode) {
      var sample = preview.sample_routes[mode] || {};
      if (sample.status !== 'available') return null;
      return labels[mode] + '示例：' + sample.before_distance_m + ' 米 → ' +
        sample.after_distance_m + ' 米（' + (sample.detour_m >= 0 ? '+' : '') + sample.detour_m + ' 米）';
    }).filter(Boolean);
    if (examples.length) {
      var routeSamples = document.createElement('p');
      routeSamples.textContent = examples.join('；');
      box.appendChild(routeSamples);
    }
    var note = document.createElement('small');
    note.textContent = [
      preview.event_scope_note,
      typeof preview.active_event_count === 'number' ? '预览使用 ' + preview.active_event_count + ' 条当前生效路况' : '',
      preview.route_sample_scope || '示例路线只反映所选路段附近的局部影响，不代表全校总影响。',
    ].filter(Boolean).join('；');
    box.appendChild(note);
  }

  async function refreshImpactPreview() {
    if (!state.picked) return;
    byId('retry-direction-preview').hidden = true;
    var picked = state.picked;
    var type = byId('event-type').value;
    var requestId = ++state.impactPreviewRequestId;
    var query = conditionPreviewQuery(picked);
    var action = byId('event-action').value;
    var direction = byId('event-direction').value;
    if (picked.edgeRef || direction !== 'both') {
      picked.bindingDirection = null;
      updatePublishState();
    }
    try {
      var data = await request('/api/road-conditions/snap' + query, 'GET');
      if (requestId !== state.impactPreviewRequestId || state.picked !== picked ||
          byId('event-type').value !== type || byId('event-action').value !== action ||
          byId('event-direction').value !== direction) return;
      if (roadBindingIdentity(data.snap) !== roadBindingIdentity(picked.snap)) {
        clearPickedRoad();
        message('form-message', '道路匹配已变化，请重新选择并确认路段。');
        return;
      }
      picked.snap = data.snap;
      picked.bindingDirection = direction === 'both' ||
        (data.impact_preview && data.impact_preview.direction === direction) ? direction : null;
      picked.impactPreview = data.impact_preview;
      renderImpactPreview(data.impact_preview);
      updatePublishState();
    } catch (error) {
      if (requestId !== state.impactPreviewRequestId || state.picked !== picked ||
          byId('event-type').value !== type || byId('event-action').value !== action ||
          byId('event-direction').value !== direction) return;
      if (picked.edgeRef && error.code === 'road_binding_changed') {
        Object.keys(state.suggestedEdgesCache).forEach(function (key) {
          if (key.split(':')[0] === state.sourceJobId) delete state.suggestedEdgesCache[key];
        });
        clearPickedRoad();
        message('form-message', '道路已变化，请重新选择并确认。');
        refreshVisionJobs(true);
        return;
      }
      picked.bindingDirection = null;
      updatePublishState();
      byId('retry-direction-preview').hidden = !picked.edgeRef && direction === 'both';
      renderImpactPreview({
        road_name: picked.snap && picked.snap.road_name,
        affected_length_m: picked.snap && picked.snap.chain_length_m,
        affected_road_segments: picked.snap && picked.snap.edges && picked.snap.edges.length,
        direction: direction,
        effects_by_mode: {}, sample_routes: {},
        route_sample_scope: error.message || '路线影响预览暂时不可用，请核对所选路段和事件类型。',
      });
    }
  }

  async function handleMapClick(event) {
    if (!state.picking) return;
    if (state.pickPurpose === 'vision') {
      state.anchor = { lng: event.latlng.lng, lat: event.latlng.lat };
      if (state.anchorMarker) state.map.removeLayer(state.anchorMarker);
      state.anchorMarker = L.circleMarker([state.anchor.lat, state.anchor.lng], {
        radius: 8, color: '#fff', weight: 2, fillColor: '#52786e', fillOpacity: 1,
      }).addTo(state.visionLayers);
      byId('selected-anchor').textContent = '影像参考点 · ' + state.anchor.lat.toFixed(5) + ', ' + state.anchor.lng.toFixed(5);
      byId('selected-anchor').classList.add('is-set');
      updateVisionSubmitState();
      message('vision-message', '参考点已标记。识别框仍是画面坐标，发布路况时还需重新核对道路。', true);
      setPicking(false);
      return;
    }
    if (state.pickPurpose === 'observation-region') {
      var regionId = state.selectedRegionForRoad;
      var regionRequestId = ++state.pickRequestId;
      var regionLng = event.latlng.lng;
      var regionLat = event.latlng.lat;
      message('vision-message', '正在将观察区域匹配到校园路网…');
      try {
        var regionSnap = await request('/api/road-conditions/snap?lng=' + encodeURIComponent(regionLng) +
          '&lat=' + encodeURIComponent(regionLat), 'GET');
        if (regionRequestId !== state.pickRequestId || !state.picking ||
            state.pickPurpose !== 'observation-region') return;
        if (!regionSnap.snap) throw new Error('这个位置没有匹配到校园道路，请放大后重新选。');
        var targetRegion = state.observationRegions.find(function (item) { return item.id === regionId; });
        if (!targetRegion) throw new Error('观察区域已不存在，请重新选择。');
        targetRegion.road_point_gcj = { lng: regionLng, lat: regionLat };
        targetRegion.road_link = regionSnap.snap;
        state.selectedRegionForRoad = null;
        renderObservationRegionList();
        message('vision-message', '已绑定道路：' + (regionSnap.snap.road_name || '校园道路') +
          '，吸附偏移约 ' + Math.round(regionSnap.snap.dist_m || 0) + ' 米。保存场景前请核对。', true);
      } catch (error) {
        if (regionRequestId === state.pickRequestId) message('vision-message', error.message || '道路匹配失败。');
      } finally {
        if (regionRequestId === state.pickRequestId) setPicking(false);
      }
      return;
    }
    if (state.pickPurpose === 'event_rebind') {
      var eventRebindId = state.selectedRoadRebindId;
      var rebindRequestId = ++state.pickRequestId;
      var rebindLng = event.latlng.lng;
      var rebindLat = event.latlng.lat;
      message('form-message', '正在核对新道路与校园路网的距离…');
      try {
        var rebindData = await request('/api/road-conditions/snap?lng=' + encodeURIComponent(rebindLng) +
          '&lat=' + encodeURIComponent(rebindLat), 'GET');
        if (rebindRequestId !== state.pickRequestId || !state.picking ||
            state.pickPurpose !== 'event_rebind' || state.selectedRoadRebindId !== eventRebindId) return;
        var rebindSnap = rebindData.snap;
        if (!rebindSnap) throw new Error('这个位置没有匹配到校园道路，请放大后重新选择。');
        if (state.roadRebindPreview && state.map) state.map.removeLayer(state.roadRebindPreview);
        var rebindGeometry = (rebindSnap.geometry_gcj || []).map(function (point) { return [point[1], point[0]]; });
        state.roadRebindPreview = rebindGeometry.length >= 2
          ? L.polyline(rebindGeometry, { color: '#2878a8', weight: 8, opacity: .9, lineCap: 'round' }).addTo(state.map)
          : L.circleMarker([rebindSnap.snap_lat_gcj, rebindSnap.snap_lng_gcj], {
            radius: 8, color: '#fff', weight: 2, fillColor: '#2878a8', fillOpacity: 1,
          }).addTo(state.map);
        state.roadRebindPick = { eventId: eventRebindId, lng: rebindLng, lat: rebindLat, snap: rebindSnap };
        setPicking(false);
        message('form-message', '已选中“' + (rebindSnap.road_name || '未命名道路') + '”，吸附偏移 ' +
          Number(rebindSnap.dist_m || 0).toFixed(1) + ' 米。填写更正依据后确认。', true);
        refreshEvents();
      } catch (error) {
        if (rebindRequestId === state.pickRequestId) message('form-message', error.message || '新道路匹配失败，请重试。');
      }
      return;
    }
    var pickRequestId = ++state.pickRequestId;
    var lng = event.latlng.lng;
    var lat = event.latlng.lat;
    message('form-message', '正在将点位匹配到校园路网…');
    var requestedEventType = byId('event-type').value;
    var requestedAction = byId('event-action').value;
    var requestedModes = selectedEventModes();
    var requestedDirection = byId('event-direction').value;
    try {
      var snapData = await request('/api/road-conditions/snap' + conditionPreviewQuery({ lng: lng, lat: lat }), 'GET');
      if (pickRequestId !== state.pickRequestId || !state.picking || state.pickPurpose !== 'road') return;
      var snap = snapData.snap;
      if (!snap) throw new Error('这个位置没有匹配到校园道路，请放大后重选。');
      var edgeRef = edgeRefFromSnap(snap);
      if (!edgeRef) throw new Error('道路标识不可用，请重新选择。');
      var currentEventType = byId('event-type').value;
      var previewMatchesCurrentType = currentEventType === requestedEventType &&
        byId('event-action').value === requestedAction &&
        byId('event-direction').value === requestedDirection &&
        selectedEventModes().join(',') === requestedModes.join(',');
      state.picked = { lng: lng, lat: lat, snap: snap, edgeRef: edgeRef, impactPreview: previewMatchesCurrentType ? snapData.impact_preview : null,
        bindingDirection: previewMatchesCurrentType && (requestedDirection === 'both' ||
          (snapData.impact_preview && snapData.impact_preview.direction === requestedDirection)) ? requestedDirection : null,
        confirmed: false };
      renderImpactPreview(previewMatchesCurrentType ? snapData.impact_preview : null);
      if (state.preview) state.map.removeLayer(state.preview);
      state.pickFeedbackLayers.forEach(function (layer) { state.map.removeLayer(layer); });
      state.pickFeedbackLayers = [];
      var geometry = (snap.geometry_gcj || []).map(function (point) { return [point[1], point[0]]; });
      if (geometry.length >= 2) {
        state.preview = L.polyline(geometry, { color: '#d48943', weight: 8, opacity: .85, lineCap: 'round' }).addTo(state.map);
        state.pickFeedbackLayers = state.pickFeedbackLayers.concat(addRoadDirectionEndpoints(geometry, state.map));
      } else {
        state.preview = L.circleMarker([snap.snap_lat_gcj, snap.snap_lng_gcj], {
          radius: 8, color: '#fff', weight: 2, fillColor: '#d48943', fillOpacity: 1,
        }).addTo(state.map);
      }
      var snapLng = Number(snap.snap_lng_gcj);
      var snapLat = Number(snap.snap_lat_gcj);
      if (Number.isFinite(snapLng) && Number.isFinite(snapLat)) {
        if ((snap.dist_m || 0) > .5) {
          state.pickFeedbackLayers.push(L.polyline([[lat, lng], [snapLat, snapLng]], {
            color: '#365f50', weight: 2, opacity: .9, dashArray: '4 5', interactive: false,
          }).addTo(state.map));
        }
        state.pickFeedbackLayers.push(L.circleMarker([lat, lng], {
          radius: 5, color: '#fff', weight: 2, fillColor: '#365f50', fillOpacity: 1,
        }).addTo(state.map));
        state.pickFeedbackLayers.push(L.circleMarker([snapLat, snapLng], {
          radius: 6, color: '#fff', weight: 2, fillColor: '#d48943', fillOpacity: 1,
        }).addTo(state.map));
      }
      var road = snap.road_name || '未命名道路';
      var length = snap.chain_length_m ? Math.round(snap.chain_length_m) + ' 米路段' : '已吸附到一条道路';
      byId('selected-road').textContent = road + ' · 吸附距离 ' + Number(snap.dist_m || 0).toFixed(1) + ' 米 · ' + length;
      byId('selected-road').classList.add('is-set');
      byId('confirm-picked-road').hidden = false;
      byId('clear-picked-road').hidden = false;
      updatePublishState();
      message('form-message', '请核对地图高亮路段和吸附距离，确认后才能发布。');
      setPicking(false);
      if (!previewMatchesCurrentType && currentEventType) refreshImpactPreview();
    } catch (error) {
      if (pickRequestId !== state.pickRequestId) return;
      message('form-message', error.message || '路段匹配失败，请重试。');
    }
  }

  function eventStatus(item) {
    return item.status || 'active';
  }

  function formatBeijingDateTime(value, seconds) {
    var numeric = Number(value);
    var date = new Date(seconds ? numeric * 1000 : value);
    if (!Number.isFinite(date.getTime())) return '时间未知';
    return date.toLocaleString('zh-CN', {
      timeZone: 'Asia/Shanghai', year: 'numeric', month: '2-digit', day: '2-digit',
      hour: '2-digit', minute: '2-digit', hour12: false,
    });
  }

  function eventEditDateTime(epochSeconds) {
    if (!Number.isFinite(Number(epochSeconds))) return '';
    return new Date(Number(epochSeconds) * 1000 + 8 * 3600000).toISOString().slice(0, 19);
  }

  function eventEditTimestamp(value) {
    var text = String(value || '').trim();
    if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?$/.test(text)) return NaN;
    var normalized = text.length === 16 ? text + ':00' : text;
    var milliseconds = Date.parse(normalized + '+08:00');
    if (!Number.isFinite(milliseconds) || eventEditDateTime(milliseconds / 1000) !== normalized) return NaN;
    return milliseconds / 1000;
  }

  function eventEditField(labelText, className, type, value, attributes) {
    var label = document.createElement('label');
    label.textContent = labelText;
    var input = document.createElement(type === 'textarea' ? 'textarea' : 'input');
    input.className = className;
    if (type !== 'textarea') input.type = type;
    Object.keys(attributes || {}).forEach(function (key) { input.setAttribute(key, attributes[key]); });
    input.value = value;
    label.appendChild(input);
    return { label: label, input: input };
  }

  function renderEventEditPanel(item) {
    var panel = document.createElement('form');
    panel.className = 'event-edit-panel';
    var name = eventEditField('事件名称', 'event-edit-name', 'text', item.name || '', { maxlength: '200', required: 'required' });
    var description = eventEditField('情况说明', 'event-edit-description', 'textarea', item.description || '', { maxlength: '200', rows: '2' });
    var start = eventEditField('开始时间（北京时间）', 'event-edit-start', 'datetime-local',
      eventEditDateTime(item.start_time), { step: '1', required: 'required' });
    var end = eventEditField('结束时间（留空表示长期有效）', 'event-edit-end', 'datetime-local',
      Number(item.end_time || 0) > 0 ? eventEditDateTime(item.end_time) : '', { step: '1' });
    panel.append(name.label, description.label, start.label, end.label);
    var hint = document.createElement('p');
    hint.className = 'event-edit-message';
    hint.setAttribute('role', 'status');
    var actions = document.createElement('div');
    actions.className = 'event-edit-actions';
    var save = document.createElement('button');
    save.type = 'submit';
    save.className = 'event-edit-save';
    save.textContent = '保存修改';
    save.disabled = state.eventEditBusy;
    var cancel = document.createElement('button');
    cancel.type = 'button';
    cancel.className = 'event-edit-cancel';
    cancel.textContent = '取消';
    cancel.addEventListener('click', function () { state.editingEventId = null; refreshEvents(); });
    actions.append(save, cancel);
    panel.append(hint, actions);
    panel.addEventListener('submit', async function (event) {
      event.preventDefault();
      if (state.eventEditBusy) return;
      var startTime = eventEditTimestamp(start.input.value);
      var endTime = end.input.value ? eventEditTimestamp(end.input.value) : 0;
      if (!Number.isFinite(startTime) || (end.input.value && !Number.isFinite(endTime))) {
        hint.textContent = '请填写有效的开始和结束时间。';
        return;
      }
      if (endTime && endTime <= startTime) {
        hint.textContent = '结束时间必须晚于开始时间。';
        return;
      }
      state.eventEditBusy = true;
      save.disabled = true;
      try {
        await request('/api/road-conditions/' + encodeURIComponent(item.id), 'PATCH', {
          name: name.input.value.trim(),
          description: description.input.value.trim(),
          start_time: new Date(startTime * 1000).toISOString(),
          end_time: endTime ? new Date(endTime * 1000).toISOString() : null,
        });
        state.editingEventId = null;
        message('form-message', '事件信息已保存。', true);
        refreshEvents();
      } catch (error) {
        hint.textContent = error.message || '保存失败，请检查时间后重试。';
      } finally {
        state.eventEditBusy = false;
        save.disabled = false;
      }
    });
    return panel;
  }

  function renderEventReviewPanel(item) {
    var panel = document.createElement('form');
    panel.className = 'event-review-panel';
    var noteField = eventEditField('本次复核记录（8–300 字）', 'event-review-note', 'textarea', '', {
      maxlength: '300', minlength: '8', rows: '2', required: 'required',
      placeholder: '例如：现场确认该路段仍在施工，步行通行方式未变。',
    });
    var fallbackDue = Math.ceil(Date.now() / 60000) * 60 + 24 * 60 * 60;
    if (Number(item.end_time || 0) > Date.now() / 1000) {
      fallbackDue = Math.min(fallbackDue, Number(item.end_time));
    }
    var dueField = eventEditField('下次复核时间（北京时间）', 'event-review-due', 'datetime-local',
      eventEditDateTime(item.review_due_at || fallbackDue), { step: '1', required: 'required' });
    panel.append(noteField.label, dueField.label);
    var hint = document.createElement('p');
    hint.className = 'event-review-message';
    hint.setAttribute('role', 'status');
    var actions = document.createElement('div');
    actions.className = 'event-review-actions';
    var save = document.createElement('button');
    save.type = 'submit'; save.className = 'event-review-save';
    save.textContent = state.eventReviewBusy ? '正在记录…' : '记录复核并安排提醒';
    save.disabled = state.eventReviewBusy;
    var cancel = document.createElement('button');
    cancel.type = 'button'; cancel.textContent = '取消';
    cancel.addEventListener('click', function () { state.reviewingEventId = null; refreshEvents(); });
    actions.append(save, cancel);
    panel.append(hint, actions);
    panel.addEventListener('submit', async function (event) {
      event.preventDefault();
      if (state.eventReviewBusy) return;
      var reason = noteField.input.value.trim();
      var due = eventEditTimestamp(dueField.input.value);
      if (reason.length < 8 || reason.length > 300) {
        hint.textContent = '请填写 8–300 字的本次复核记录。'; return;
      }
      if (!Number.isFinite(due) || due <= Date.now() / 1000) {
        hint.textContent = '请设置一个未来的下次复核时间。'; return;
      }
      if (Number(item.end_time || 0) > 0 && due > Number(item.end_time)) {
        hint.textContent = '下次复核时间不能晚于事件结束时间。'; return;
      }
      state.eventReviewBusy = true; save.disabled = true;
      try {
        await request('/api/road-conditions/' + encodeURIComponent(item.id) + '/review', 'POST', {
          note: reason, review_due_at: new Date(due * 1000).toISOString(),
        });
        state.reviewingEventId = null;
        message('form-message', '复核记录已保存；到期只提醒管理员，不会自动解除道路限制。', true);
        refreshEvents();
      } catch (error) {
        hint.textContent = error.message || '复核记录保存失败，请重试。';
      } finally {
        state.eventReviewBusy = false; save.disabled = false;
      }
    });
    return panel;
  }

  function renderEventRow(item) {
    var row = document.createElement('article');
    row.className = 'event-row';
    var status = document.createElement('span');
    status.className = 'event-status ' + eventStatus(item);
    var dot = document.createElement('i'); status.appendChild(dot);
    status.appendChild(document.createTextNode({ active: '生效中', scheduled: '待生效', expired: '已结束', revoked: '已撤销' }[eventStatus(item)] || '已结束'));
    var name = document.createElement('div');
    var title = document.createElement('div'); title.className = 'event-name'; title.textContent = item.name || '未命名事件';
    var description = document.createElement('div'); description.className = 'event-sub'; description.textContent = item.description || '无补充说明';
    name.appendChild(title);
    var detail = document.createElement('details'); detail.className = 'event-details';
    var detailSummary = document.createElement('summary'); detailSummary.textContent = '查看说明与来源';
    var detailBody = document.createElement('div'); detailBody.className = 'event-details-body';
    detailBody.appendChild(description);
    if (item.source && item.source.kind === 'vision_job') {
      var source = document.createElement('div'); source.className = 'event-sub';
      var regionText = item.source.region_id ? ' · 观察区域 ' + item.source.region_id : '';
      var associatedRoad = item.source.associated_edge && item.source.associated_edge.road_name;
      var roadLinkText = associatedRoad ? ' → ' + associatedRoad : '';
      source.textContent = '影像来源 ' + String(item.source.job_id || '').slice(0, 8) + regionText + roadLinkText + ' · ' + (item.source.field_confirmation || '未记录核实依据');
      detailBody.appendChild(source);
    }
    if (item.source && item.source.kind === 'clue') {
      var clueSource = document.createElement('div'); clueSource.className = 'event-sub';
      var clueIds = Array.isArray(item.source.clue_ids) ? item.source.clue_ids : [];
      clueSource.textContent = '线索来源：' + (clueIds.length ? clueIds.join('、') : '未记录线索编号');
      if (item.source.primary_clue_id) {
        var openClue = document.createElement('button');
        openClue.type = 'button'; openClue.className = 'quiet-button'; openClue.textContent = '查看线索';
        openClue.addEventListener('click', function () {
          state.cluePendingOpen = item.source.primary_clue_id;
          selectWorkspace('clue-workspace', true);
          refreshClues();
        });
        clueSource.appendChild(document.createTextNode(' '));
        clueSource.appendChild(openClue);
      }
      detailBody.appendChild(clueSource);
    }
    if (item.audit && item.audit.length) {
      var last = item.audit[item.audit.length - 1];
      var audit = document.createElement('div'); audit.className = 'event-sub';
      audit.textContent = '最近操作：' + ({ created: '发布', updated: '修改', ended: '结束', revoked: '撤销', reviewed: '复核' }[last.action] || last.action) +
        ' · ' + (last.actor || '未知') + ' · ' + (last.at ? formatBeijingDateTime(last.at, true) : '时间未知');
      detailBody.appendChild(audit);
    }
    if (eventStatus(item) !== 'expired' && eventStatus(item) !== 'revoked') {
      var reviewStatus = document.createElement('div');
      reviewStatus.className = 'event-sub event-review-status' +
        (item.review_status === 'overdue' ? ' is-overdue' : '');
      var reviewLabel = {
        overdue: '复核已逾期',
        scheduled: '下次复核 ' + formatBeijingDateTime(item.review_due_at, true),
        unscheduled: '未安排复核',
      }[item.review_status] || '复核状态未知';
      reviewStatus.textContent = reviewLabel + '；到期不会自动解除道路限制。';
      if (item.last_review_note) reviewStatus.textContent += ' 最近记录：' + item.last_review_note;
      detailBody.appendChild(reviewStatus);
    }
    detail.append(detailSummary, detailBody);
    name.appendChild(detail);
    var isVisionEvent = item.source && item.source.kind === 'vision_job';
    if (isVisionEvent && eventStatus(item) !== 'revoked' && state.selectedRoadRebindId === item.id) {
      var rebindPanel = document.createElement('div'); rebindPanel.className = 'event-rebind-panel';
      var rebindHelp = document.createElement('p');
      rebindHelp.textContent = '如果影像事件绑错了路，在地图上重新选路并写明核对依据。';
      var rebindSelection = document.createElement('p'); rebindSelection.className = 'event-rebind-selection';
      var currentPick = state.roadRebindPick && state.roadRebindPick.eventId === item.id
        ? state.roadRebindPick : null;
      rebindSelection.textContent = currentPick
        ? (currentPick.snap.road_name || '未命名道路') + ' · 吸附 ' + Number(currentPick.snap.dist_m || 0).toFixed(1) + ' 米'
        : '尚未选择新道路';
      var rebindReason = document.createElement('textarea');
      rebindReason.rows = 2; rebindReason.maxLength = 300;
      rebindReason.placeholder = '填写现场或影像核对依据（8–300 字）';
      rebindReason.value = state.roadRebindReason;
      rebindReason.addEventListener('input', function () {
        state.roadRebindReason = rebindReason.value;
        rebindConfirm.disabled = !currentPick || state.roadRebindBusy ||
          rebindReason.value.trim().length < 8 || rebindReason.value.trim().length > 300;
      });
      var rebindActions = document.createElement('div'); rebindActions.className = 'event-rebind-actions';
      var rebindPickButton = document.createElement('button'); rebindPickButton.type = 'button';
      rebindPickButton.textContent = state.picking && state.pickPurpose === 'event_rebind' ? '取消地图选路' : '在地图选择道路';
      rebindPickButton.addEventListener('click', function () {
        var picking = !(state.picking && state.pickPurpose === 'event_rebind');
        setPicking(picking, 'event_rebind');
        message('form-message', picking ? '请在地图上点击事件实际对应的道路。' : '已取消地图选路。');
      });
      var rebindConfirm = document.createElement('button'); rebindConfirm.type = 'button';
      rebindConfirm.textContent = state.roadRebindBusy ? '正在保存…' : '确认更正';
      rebindConfirm.disabled = !currentPick || state.roadRebindBusy ||
        state.roadRebindReason.trim().length < 8 || state.roadRebindReason.trim().length > 300;
      rebindConfirm.addEventListener('click', function () { submitRoadRebind(item); });
      var rebindCancel = document.createElement('button'); rebindCancel.type = 'button';
      rebindCancel.textContent = '取消更正';
      rebindCancel.addEventListener('click', function () { clearRoadRebind(true); });
      rebindActions.append(rebindPickButton, rebindConfirm, rebindCancel);
      rebindPanel.append(rebindHelp, rebindSelection, rebindReason, rebindActions);
      name.appendChild(rebindPanel);
    }
    if (eventStatus(item) !== 'revoked' && state.editingEventId === item.id) {
      row.appendChild(renderEventEditPanel(item));
    }
    if (eventStatus(item) !== 'expired' && eventStatus(item) !== 'revoked'
        && state.reviewingEventId === item.id) {
      row.appendChild(renderEventReviewPanel(item));
    }
    var type = document.createElement('div'); type.className = 'event-type'; type.textContent = item.type_label || item.type || '管制';
    var road = document.createElement('div'); road.className = 'event-meta';
    var edge = item.edge || {};
    road.textContent = (edge.road_name || '未命名道路') + (edge.chain_length_m ? ' · ' + Math.round(edge.chain_length_m) + ' 米' : '') +
      ' · ' + directionLabel(item.direction);
    var times = document.createElement('div'); times.className = 'event-meta';
    var end = item.end_time ? formatBeijingDateTime(item.end_time, true) : '持续有效';
    times.textContent = eventStatus(item) === 'revoked' ? '撤销 ' + formatBeijingDateTime(item.revoked_at || item.updated_at, true) :
      (eventStatus(item) === 'scheduled' ? '计划开始 ' + formatBeijingDateTime(item.start_time, true) : '结束 ' + end);
    var actions = document.createElement('div'); actions.className = 'row-actions';
    if (isVisionEvent && eventStatus(item) !== 'revoked') {
      var rebindButton = document.createElement('button'); rebindButton.type = 'button';
      rebindButton.textContent = state.selectedRoadRebindId === item.id ? '收起更正' : '更正道路';
      rebindButton.addEventListener('click', function () { beginRoadRebind(item); });
      actions.appendChild(rebindButton);
    }
    if (eventStatus(item) === 'active') {
      var endButton = document.createElement('button'); endButton.type = 'button'; endButton.textContent = '结束事件';
      endButton.addEventListener('click', function () { endEvent(item.id); }); actions.appendChild(endButton);
    }
    if (eventStatus(item) !== 'revoked') {
      if (eventStatus(item) !== 'expired') {
        var reviewButton = document.createElement('button'); reviewButton.type = 'button';
        reviewButton.textContent = state.reviewingEventId === item.id ? '收起复核' :
          (item.review_status === 'overdue' ? '复核已逾期' : '记录复核');
        reviewButton.addEventListener('click', function () {
          state.reviewingEventId = state.reviewingEventId === item.id ? null : item.id;
          refreshEvents();
        });
        actions.appendChild(reviewButton);
      }
      var editButton = document.createElement('button'); editButton.type = 'button';
      editButton.textContent = state.editingEventId === item.id ? '收起修改' : '修改事件';
      editButton.addEventListener('click', function () {
        state.editingEventId = state.editingEventId === item.id ? null : item.id;
        refreshEvents();
      });
      actions.appendChild(editButton);
    }
    var deleteButton = document.createElement('button'); deleteButton.type = 'button'; deleteButton.textContent = '永久删除';
    deleteButton.addEventListener('click', function () { deleteEvent(item.id); }); actions.appendChild(deleteButton);
    row.append(status, name, type, road, times, actions);
    return row;
  }

  async function refreshEvents() {
    var list = byId('event-list');
    list.replaceChildren();
    var loading = document.createElement('div'); loading.className = 'empty-state'; loading.textContent = '正在读取事件记录…'; list.appendChild(loading);
    try {
      var result = await request('/api/road-conditions?all=1', 'GET');
      var items = result.conditions || [];
      state.eventItems = items;
      if (state.selectedRoadRebindId && !items.some(function (item) { return item.id === state.selectedRoadRebindId; })) {
        clearRoadRebind(false);
      }
      byId('active-count').textContent = items.filter(function (item) { return item.status === 'active'; }).length;
      state.eventLayers.clearLayers();
      items.forEach(function (item) {
        if (item.status === 'revoked' || item.status === 'expired') return;
        var edge = item.edge || {};
        var geometry = (edge.geometry_gcj || []).map(function (point) { return [point[1], point[0]]; });
        if (geometry.length >= 2) {
          L.polyline(geometry, { color: item.status === 'active' ? '#d48943' : '#9da79c', weight: 5, opacity: .76 }).addTo(state.eventLayers);
          if (item.direction === 'forward' || item.direction === 'reverse') addRoadDirectionEndpoints(geometry, state.eventLayers);
        } else if (edge.snap && edge.snap.lat && edge.snap.lng) {
          L.circleMarker([edge.snap.lat, edge.snap.lng], { radius: 6, color: '#fff', weight: 2, fillColor: '#d48943', fillOpacity: .95 }).addTo(state.eventLayers);
        }
      });
      renderFilteredEvents();
    } catch (error) {
      list.replaceChildren();
      var failed = document.createElement('div'); failed.className = 'empty-state'; failed.textContent = error.message || '事件记录暂时无法读取。'; list.appendChild(failed);
    }
  }

  function renderFilteredEvents() {
    var list = byId('event-list');
    if (!list) return;
    var query = String(byId('event-search').value || '').trim().toLocaleLowerCase();
    var status = byId('event-status-filter').value || 'all';
    var date = byId('event-date-filter').value || '';
    var items = (state.eventItems || []).filter(function (item) {
      if (status !== 'all' && eventStatus(item) !== status) return false;
      if (query) {
        var searchable = [item.name, item.description, item.type_label, item.type,
          item.edge && item.edge.road_name, directionLabel(item.direction)]
          .filter(Boolean).join(' ').toLocaleLowerCase();
        if (!searchable.includes(query)) return false;
      }
      if (date) {
        var time = Number(item.start_time || item.created_at || 0);
        var chinaDate = time ? new Date(time * 1000 + 8 * 3600000).toISOString().slice(0, 10) : '';
        if (chinaDate !== date) return false;
      }
      return true;
    });
    list.replaceChildren();
    if (!items.length) {
      var empty = document.createElement('div'); empty.className = 'empty-state';
      empty.textContent = state.eventItems.length
        ? '没有符合筛选条件的事件，试试清除筛选。'
        : '目前没有路况记录。可在上方地图选路后发布第一条事件。';
      list.appendChild(empty);
    } else {
      items.forEach(function (item) { list.appendChild(renderEventRow(item)); });
    }
  }

  function prepareRoadWorkflow() {
    var form = byId('condition-form');
    if (!form || !form.dataset || form.dataset.workflowPrepared === 'true') return;
    form.dataset.workflowPrepared = 'true';
    var banner = byId('vision-source-banner');
    var pick = byId('pick-road');
    var selected = form.querySelector('.selected-road-row');
    var eventType = byId('event-type');
    var preview = byId('impact-preview');
    function heading(number, title, hint) {
      var node = document.createElement('div');
      node.className = 'road-step-heading';
      var index = document.createElement('span'); index.textContent = number;
      var copy = document.createElement('div');
      var strong = document.createElement('strong'); strong.textContent = title;
      var small = document.createElement('small'); small.textContent = hint;
      copy.append(strong, small); node.append(index, copy);
      return node;
    }
    if (pick && selected && eventType) {
      var stepOne = heading('1', '选择道路', '先在地图上确认受影响路段');
      form.insertBefore(stepOne, banner || eventType.parentNode);
      form.insertBefore(pick, banner || eventType.parentNode);
      form.insertBefore(selected, banner || eventType.parentNode);
    }
    if (eventType) form.insertBefore(heading('2', '设置影响与时间', '选择方式、方向和北京时间有效期'), eventType.parentNode);
    if (preview) form.insertBefore(heading('3', '检查并发布', '核对道路和影响摘要后提交'), preview);
  }

  ['event-search', 'event-status-filter', 'event-date-filter'].forEach(function (id) {
    var control = byId(id);
    if (control) control.addEventListener(id === 'event-search' ? 'input' : 'change', renderFilteredEvents);
  });
  var clearEventFilters = byId('clear-event-filters');
  if (clearEventFilters) clearEventFilters.addEventListener('click', function () {
    byId('event-search').value = '';
    byId('event-status-filter').value = 'all';
    byId('event-date-filter').value = '';
    renderFilteredEvents();
  });

  prepareRoadWorkflow();

  function readPendingVisionUpload() {
    try { return JSON.parse(window.sessionStorage.getItem(pendingVisionUploadKey) || 'null'); }
    catch (_) { return null; }
  }

  function savePendingVisionUpload(value) {
    try {
      if (value) window.sessionStorage.setItem(pendingVisionUploadKey, JSON.stringify(value));
      else window.sessionStorage.removeItem(pendingVisionUploadKey);
    } catch (_) {}
  }

  function fileMatchesPending(file, pending) {
    return !!(file && pending && file.name === pending.filename && file.size === pending.size &&
      Number(file.lastModified || 0) === Number(pending.last_modified || 0));
  }

  function restorePendingVisionSettings(file) {
    var pending = readPendingVisionUpload();
    if (!fileMatchesPending(file, pending) || !isVideoFile(file)) return;
    byId('camera-stabilized').checked = pending.camera_stabilized === true;
    byId('vision-purpose').value = pending.purpose === 'trial'
      ? (pending.trial_mode === 'traffic' ? 'trial_traffic' : 'trial') : 'operational';
    byId('captured-at').value = pending.captured_at == null ? '' : localDateTimeValue(Number(pending.captured_at));
    state.observationRegions = Array.isArray(pending.observation_regions) ? pending.observation_regions : [];
    state.observationSceneId = pending.scene_id || null;
    renderObservationRegionList();
    updateVisionPurpose();
    message('vision-message', '已找到这段视频的未完成上传；提交时会核对字幕和设置。', true);
    if (pending.anchor && Number.isFinite(Number(pending.anchor.lng)) && Number.isFinite(Number(pending.anchor.lat))) {
      state.anchor = { lng: Number(pending.anchor.lng), lat: Number(pending.anchor.lat) };
      byId('selected-anchor').textContent = '已恢复影像参考点 · ' + state.anchor.lat.toFixed(5) + ', ' + state.anchor.lng.toFixed(5);
      byId('selected-anchor').classList.add('is-set');
    }
  }

  function localDateTimeValue(epochSeconds) {
    var date = new Date(epochSeconds * 1000);
    if (!Number.isFinite(date.getTime())) return '';
    return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
  }

  function captureTimeEpoch() {
    var value = byId('captured-at').value;
    if (!value) return null;
    var timestamp = new Date(value).getTime();
    return Number.isFinite(timestamp) ? timestamp / 1000 : null;
  }

  function captureTimeProvenance() {
    var timezone = 'UTC';
    try { timezone = Intl.DateTimeFormat().resolvedOptions().timeZone || timezone; } catch (_) {}
    var input = byId('captured-at');
    var fromDjiSubtitle = !state.captureTimeEdited && state.captureTimeAutoValue
      && input.value === state.captureTimeAutoValue;
    return {
      capture_time_source: fromDjiSubtitle ? 'dji_srt' : 'manual',
      capture_timezone: timezone,
    };
  }

  function showVisionUploadProgress(offset, total) {
    var box = byId('vision-upload-progress');
    var bar = byId('vision-upload-bar');
    var label = byId('vision-upload-label');
    if (!box || !bar || !label) return;
    var percent = total > 0 ? Math.min(100, Math.floor(offset * 100 / total)) : 0;
    box.hidden = false;
    bar.value = percent;
    label.textContent = '已上传 ' + formatVisionBytes(offset) + ' / ' + formatVisionBytes(total) + '（' + percent + '%）';
  }

  function formatVisionBytes(bytes) {
    if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  }

  async function uploadVideoInChunks(file, cameraStabilized, capturedAt, captureProvenance, observationRegions, sceneId, cameraPose, purpose, trialMode) {
    purpose = purpose || 'operational';
    var pose = poseForUpload(cameraPose);
    var poseDigest = null;
    try {
      if (window.crypto && window.crypto.subtle && typeof TextEncoder !== 'undefined') {
        var digestBytes = new TextEncoder().encode(JSON.stringify(pose));
        var digest = await window.crypto.subtle.digest('SHA-256', digestBytes);
        poseDigest = Array.from(new Uint8Array(digest)).map(function (byte) {
          return byte.toString(16).padStart(2, '0');
        }).join('');
      }
    } catch (_) { /* Without a digest, start a fresh upload rather than reuse stale metadata. */ }
    var pending = readPendingVisionUpload();
    var matchingPending = fileMatchesPending(file, pending) &&
      !!poseDigest && pending.camera_pose_sha256 === poseDigest &&
      pending.camera_stabilized === cameraStabilized &&
      (pending.purpose || 'operational') === purpose &&
      (pending.trial_mode || null) === (trialMode || null) &&
      ((pending.captured_at == null && capturedAt == null) ||
        (pending.captured_at != null && capturedAt != null && Math.abs(Number(pending.captured_at) - Number(capturedAt)) < 1)) &&
      JSON.stringify(pending.observation_regions || []) === JSON.stringify(observationRegions || []) &&
      (pending.scene_id || null) === (sceneId || null) &&
      ((purpose === 'trial' && !pending.anchor) || (!pending.anchor && !state.anchor) || (pending.anchor && state.anchor &&
        Math.abs(Number(pending.anchor.lng) - state.anchor.lng) < 0.000001 &&
        Math.abs(Number(pending.anchor.lat) - state.anchor.lat) < 0.000001));
    var uploadId = matchingPending ? pending.upload_id : null;
    var offset = 0;
    if (uploadId) {
      try {
        var resumed = await request('/api/manager/vision-uploads/' + encodeURIComponent(uploadId), 'GET');
        if (resumed.completed && resumed.job) {
          savePendingVisionUpload(null);
          return { job: resumed.job };
        }
        if (resumed.size !== file.size) throw new Error('续传文件与当前选择不一致。');
        offset = resumed.offset;
      } catch (error) {
        if (error.status !== 404 && error.status !== 410) throw error;
        savePendingVisionUpload(null);
        uploadId = null;
      }
    }
    if (!uploadId) {
      var uploadMetadata = {
        filename: file.name, size: file.size, camera_stabilized: cameraStabilized,
        purpose: purpose,
        captured_at: capturedAt,
        capture_time_source: captureProvenance.capture_time_source,
        capture_timezone: captureProvenance.capture_timezone,
        observation_regions: observationRegions || [],
      };
      if (trialMode) uploadMetadata.trial_mode = trialMode;
      if (sceneId) uploadMetadata.scene_id = sceneId;
      if (pose) uploadMetadata.camera_pose = JSON.stringify(pose);
      if (state.anchor && purpose !== 'trial') {
        uploadMetadata.lng = state.anchor.lng;
        uploadMetadata.lat = state.anchor.lat;
      }
      var started = await request('/api/manager/vision-uploads', 'POST', uploadMetadata);
      uploadId = started.upload_id;
      offset = started.offset || 0;
      pending = {
        upload_id: uploadId, filename: file.name, size: file.size,
        last_modified: Number(file.lastModified || 0),
        anchor: state.anchor && purpose !== 'trial' ? { lng: state.anchor.lng, lat: state.anchor.lat } : null,
        purpose: purpose,
        trial_mode: trialMode || null,
        camera_stabilized: cameraStabilized,
        captured_at: capturedAt,
        camera_pose_sha256: poseDigest,
        observation_regions: observationRegions || [],
        scene_id: sceneId || null,
      };
      savePendingVisionUpload(pending);
      if (started.chunk_size) state.uploadChunkBytes = started.chunk_size;
    }

    showVisionUploadProgress(offset, file.size);
    while (offset < file.size) {
      var end = Math.min(file.size, offset + state.uploadChunkBytes);
      var chunk = file.slice(offset, end);
      var expectedOffset = end;
      var attempts = 0;
      while (true) {
        try {
          var uploaded = await request(
            '/api/manager/vision-uploads/' + encodeURIComponent(uploadId) + '/chunks', 'PUT', chunk,
            { 'Upload-Offset': String(offset) },
          );
          if (uploaded.offset !== expectedOffset) throw new Error('服务器确认的上传位置不一致。');
          offset = uploaded.offset;
          break;
        } catch (error) {
          attempts += 1;
          var remote;
          try { remote = await request('/api/manager/vision-uploads/' + encodeURIComponent(uploadId), 'GET'); }
          catch (_) { remote = null; }
          if (remote && remote.offset === expectedOffset) { offset = remote.offset; break; }
          if (remote && remote.offset !== offset) throw new Error('续传进度发生变化，请重新选择视频后继续。');
          if (attempts >= 3) throw error;
          await new Promise(function (resolve) { window.setTimeout(resolve, 300 * attempts); });
        }
      }
      showVisionUploadProgress(offset, file.size);
    }
    var complete = await request('/api/manager/vision-uploads/' + encodeURIComponent(uploadId) + '/complete', 'POST', {});
    savePendingVisionUpload(null);
    showVisionUploadProgress(file.size, file.size);
    return complete;
  }

  async function refreshVisionStatus() {
    if (state.visionStatusBusy) return;
    state.visionStatusBusy = true;
    try {
      var data = await request('/api/manager/vision-status', 'GET');
      state.visionCapabilities = data.capabilities || {};
      state.trialCapabilities = data.trial || {};
      state.floodAssistance = data.flood_assistance || { ready: false };
      state.trialReady = !!(data.trial && data.trial.enabled);
      var trafficReady = !!state.trialCapabilities.traffic;
      var floodReady = !!state.trialCapabilities.flood;
      byId('vision-traffic-trial-option').disabled = !trafficReady;
      byId('vision-traffic-trial-option').textContent = trafficReady
        ? '公开影像（行人车流）' : '公开影像（行人车流，未就绪）';
      byId('vision-trial-option').disabled = !floodReady;
      byId('vision-trial-option').textContent = floodReady
        ? '公开影像（积水）' : '公开影像（积水，未就绪）';
      var statusText = String(data.notice || '').trim();
      byId('vision-status').textContent = statusText || '视觉分析暂不可用。';
      state.maxImageBytes = data.max_image_bytes || data.max_media_bytes || state.maxImageBytes;
      state.maxVideoBytes = data.max_video_bytes || state.maxVideoBytes;
      var sizeHint = byId('media-size-hint');
      if (sizeHint && state.maxImageBytes) {
        function formatLimit(bytes) {
          return bytes >= 1024 * 1024
            ? Math.round(bytes / (1024 * 1024)) + ' MB'
            : Math.max(1, Math.round(bytes / 1024)) + ' KB';
        }
        sizeHint.textContent = '；图片 ≤' + formatLimit(state.maxImageBytes)
          + '，视频 ≤' + formatLimit(state.maxVideoBytes || 0);
      }
      state.uploadChunkBytes = data.upload_chunk_bytes || state.uploadChunkBytes;
      state.inferenceReady = !!data.inference_ready;
      updateVisionPurpose();
      byId('vision-status').classList.toggle('is-ready', !!(
        data.inference_ready || state.trialReady || state.floodAssistance.ready
      ));
    } catch (error) {
      state.inferenceReady = false;
      state.trialCapabilities = {};
      updateVisionSubmitState();
      updateVisionGuidance();
      byId('vision-status').classList.toggle('is-ready', false);
      byId('vision-status').textContent = error.message || '视觉任务状态暂不可用。';
    } finally { state.visionStatusBusy = false; }
  }

  function candidateName(kind, item) {
    var summary = item && item.evidence && item.evidence.summary || {};
    if (kind === 'possible_flooding' && summary.water_evidence_type === 'visible_water') {
      return '路面区域可见水体线索';
    }
    return {
      possible_congestion: '可能存在车辆排队/低速聚集',
      possible_crowding: '人行区域人群聚集候选',
      possible_accident: '疑似事故场景（位置待复核）',
      possible_flooding: '疑似道路积水',
      possible_construction: '疑似施工物体',
      vehicle_cluster_review: '车辆密集观察',
    }[kind] || '影像候选';
  }

  function appendVisionPreview(card, job, result) {
    if (job.media_kind === 'video') {
      var video = document.createElement('video');
      video.controls = true; video.preload = 'metadata'; video.className = 'vision-preview'; video.src = job.media_url;
      if (result.trial_specialized_only === true) {
        card.appendChild(video);
        return video;
      }
      var previewState = getVisionPreviewState(job.job_id, result);
      var stage = appendVideoDetectionOverlay(video, previewState, 0);
      card.appendChild(stage);
      var note = document.createElement('small'); note.className = 'video-overlay-note';
      note.textContent = videoOverlayNote(previewState);
      previewState.notes.add(note);
      card.appendChild(note);
      return video;
    }
    var imageInfo = result.media || {};
    var width = Number(imageInfo.width), height = Number(imageInfo.height);
    var detections = Array.isArray(result.preview_detections) ? result.preview_detections.slice(0, 250) : [];
    var stage = document.createElement('div'); stage.className = 'vision-image-stage';
    var image = document.createElement('img');
    image.alt = Object.prototype.hasOwnProperty.call(result, 'research_replay')
      ? '公开素材历史回放影像' : '管理员上传的校园巡查影像';
    image.className = 'vision-preview'; image.src = job.media_url;
    stage.appendChild(image);
    if (width > 0 && height > 0 && width * height <= 12500000 && detections.length) {
      var svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
      svg.setAttribute('preserveAspectRatio', 'none');
      svg.setAttribute('aria-label', '车辆检测框');
      var allowedLabels = {
        car: 'car', van: 'van', truck: 'truck', bus: 'bus', motor: 'motor',
        tricycle: 'tricycle', 'awning-tricycle': 'awning-tricycle', bicycle: 'bicycle',
      };
      detections.forEach(function (item) {
        if (!item || !Array.isArray(item.box) || item.box.length !== 4) return;
        var sourceLabel = String(item.label || '').trim().toLowerCase();
        if (!Object.prototype.hasOwnProperty.call(allowedLabels, sourceLabel)) return;
        var values = item.box.map(Number);
        if (!values.every(Number.isFinite)) return;
        var x1 = Math.max(0, Math.min(width, values[0]));
        var y1 = Math.max(0, Math.min(height, values[1]));
        var x2 = Math.max(0, Math.min(width, values[2]));
        var y2 = Math.max(0, Math.min(height, values[3]));
        if (x2 <= x1 || y2 <= y1) return;
        var rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', x1); rect.setAttribute('y', y1);
        rect.setAttribute('width', x2 - x1); rect.setAttribute('height', y2 - y1);
        svg.appendChild(rect);
        var label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        label.setAttribute('x', x1); label.setAttribute('y', Math.max(13, y1 - 3));
        var confidence = Number(item.confidence);
        confidence = Number.isFinite(confidence) ? Math.max(0, Math.min(1, confidence)) : 0;
        label.textContent = allowedLabels[sourceLabel] + ' ' + Math.round(confidence * 100) + '%';
        svg.appendChild(label);
      });
      stage.appendChild(svg);
    }
    var floodOutlines = [];
    (Array.isArray(result.candidates) ? result.candidates : []).forEach(function (item, index) {
      if (!item || item.kind !== 'possible_flooding') return;
      var summary = item.evidence && item.evidence.summary || {};
      if (Array.isArray(summary.outline_polygons) && summary.outline_polygons.length) {
        floodOutlines.push({ outlines: summary.outline_polygons,
          number: summary.region_origin === 'automatic_model' ? index + 1 : null,
          holes: summary.outline_holes, holesComplete: summary.outline_holes_complete === true });
      }
    });
    (Array.isArray(result.flood_review) ? result.flood_review : []).forEach(function (item) {
      if (item && Array.isArray(item.outline_polygons) && item.outline_polygons.length) {
        floodOutlines.push({ outlines: item.outline_polygons, number: null });
      }
    });
    if (floodOutlines.length && width > 0 && height > 0) {
      var overlay = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      var automaticGroups = [];
      overlay.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
      overlay.setAttribute('preserveAspectRatio', 'none');
      overlay.setAttribute('aria-label', '疑似积水像素轮廓，仅供管理员复核');
      floodOutlines.slice(0, 24).forEach(function (entry) {
        var labelPosition = null;
        var outlineTarget = entry.number === null ? overlay : document.createElementNS('http://www.w3.org/2000/svg', 'g');
        entry.outlines.slice(0, 8).forEach(function (polygon) {
          if (!Array.isArray(polygon) || polygon.length < 3) return;
          var points = polygon.map(function (point) {
            if (!Array.isArray(point) || point.length !== 2) return null;
            var x = Number(point[0]), y = Number(point[1]);
            if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x > 1 || y < 0 || y > 1) return null;
            return (x * width) + ',' + (y * height);
          });
          if (points.some(function (point) { return point === null; })) return;
          var shape;
          if (entry.number !== null) {
            shape = document.createElementNS('http://www.w3.org/2000/svg', 'path');
            var paths = ['M' + points.join(' L') + ' Z'];
            var holePoints = 0;
            var safeHoles = entry.holesComplete && Array.isArray(entry.holes) && entry.holes.length <= 128;
            if (safeHoles) {
              entry.holes.forEach(function (hole) {
                if (!Array.isArray(hole) || hole.length < 3) { safeHoles = false; return; }
                holePoints += hole.length;
                if (holePoints > 4096) { safeHoles = false; return; }
                var holePath = hole.map(function (point) {
                  if (!Array.isArray(point) || point.length !== 2 ||
                      typeof point[0] !== 'number' || typeof point[1] !== 'number' ||
                      !Number.isFinite(point[0]) || !Number.isFinite(point[1]) ||
                      point[0] < 0 || point[0] > 1 || point[1] < 0 || point[1] > 1) return null;
                  return (point[0] * width) + ',' + (point[1] * height);
                });
                if (holePath.some(function (point) { return point === null; })) { safeHoles = false; return; }
                paths.push('M' + holePath.join(' L') + ' Z');
              });
            }
            shape.setAttribute('d', (safeHoles ? paths : paths.slice(0, 1)).join(' '));
            shape.setAttribute('fill-rule', 'evenodd');
            // Hole rings can cross the simplified exterior: SVG's even-odd
            // rule alone would paint those outside pieces as new islands.
            var clip = document.createElementNS('http://www.w3.org/2000/svg', 'clipPath');
            var clipId = 'flood-outline-clip-' + (++floodOutlineClipSequence);
            clip.setAttribute('id', clipId);
            var clipShape = document.createElementNS('http://www.w3.org/2000/svg', 'path');
            clipShape.setAttribute('d', paths[0]);
            clip.appendChild(clipShape);
            outlineTarget.appendChild(clip);
            shape.setAttribute('clip-path', 'url(#' + clipId + ')');
            if (!safeHoles) shape.style.fill = 'none';
          } else {
            shape = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
            shape.setAttribute('points', points.join(' '));
          }
          shape.setAttribute('class', 'flood-mask-outline');
          outlineTarget.appendChild(shape);
          if (!labelPosition) {
            labelPosition = polygon.reduce(function (sum, point) {
              return [sum[0] + Number(point[0]) * width / polygon.length,
                sum[1] + Number(point[1]) * height / polygon.length];
            }, [0, 0]);
          }
        });
        if (entry.number !== null && labelPosition) {
          var label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
          label.setAttribute('x', labelPosition[0]); label.setAttribute('y', labelPosition[1]);
          label.textContent = String(entry.number);
          outlineTarget.appendChild(label);
          automaticGroups.push({ number: entry.number, node: outlineTarget });
          overlay.appendChild(outlineTarget);
        }
      });
      if (automaticGroups.length) {
        stage._focusFloodCandidate = function (number) {
          automaticGroups.forEach(function (group) {
            group.node.style.display = group.number === number ? '' : 'none';
          });
        };
        stage._focusFloodCandidate(automaticGroups[0].number);
      }
      if (overlay.childNodes && overlay.childNodes.length) stage.appendChild(overlay);
    }
    var construction = (Array.isArray(result.candidates) ? result.candidates : [])
      .map(function (item, index) { return { item: item, number: index + 1 }; })
      .filter(function (entry) { return entry.item && entry.item.kind === 'possible_construction'; });
    if (construction.length && width > 0 && height > 0) {
      var constructionOverlay = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      constructionOverlay.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
      constructionOverlay.setAttribute('preserveAspectRatio', 'none');
      constructionOverlay.setAttribute('aria-label', '疑似施工物体位置，仅供复核');
      construction.slice(0, 12).forEach(function (entry) {
        var summary = entry.item.evidence && entry.item.evidence.summary || {};
        var polygon = summary.region_polygon;
        if (!Array.isArray(polygon) || polygon.length !== 4 || polygon.some(function (point) {
          return !Array.isArray(point) || point.length !== 2 || point.some(function (value) {
            return typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1;
          });
        })) return;
        var x1 = polygon[0][0] * width, y1 = polygon[0][1] * height;
        var x2 = polygon[2][0] * width, y2 = polygon[2][1] * height;
        if (x2 <= x1 || y2 <= y1) return;
        var rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', x1); rect.setAttribute('y', y1);
        rect.setAttribute('width', x2 - x1); rect.setAttribute('height', y2 - y1);
        var label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        label.setAttribute('x', x1); label.setAttribute('y', Math.max(18, y1 - 3));
        label.textContent = '施工候选 ' + entry.number;
        constructionOverlay.append(rect, label);
      });
      if (constructionOverlay.childNodes.length) stage.appendChild(constructionOverlay);
    }
    card.appendChild(stage);
    return stage;
  }

  function getVisionPreviewState(jobId, result) {
    var id = String(jobId || '');
    var previewState = visionPreviewStates.get(id);
    if (!previewState) {
      previewState = {
        jobId: id, frames: [], interval: 1, media: {}, status: 'idle',
        videos: new Set(), notes: new Set(),
      };
      visionPreviewStates.set(id, previewState);
    }
    previewState.videos.forEach(function (video) { if (video.isConnected === false) previewState.videos.delete(video); });
    previewState.notes.forEach(function (note) { if (note.isConnected === false) previewState.notes.delete(note); });
    if (!previewState.frames.length && result && Array.isArray(result.preview_frames)) {
      previewState.frames = result.preview_frames.slice(0, 180);
      previewState.interval = Number(result.preview_frame_interval_seconds) || 1;
      previewState.media = result.media || {};
      previewState.status = 'loaded';
    }
    return previewState;
  }

  function videoOverlayNote(previewState) {
    var limitation = '检测框只显示已分析的抽样画面和像素位置，不是地面坐标；没有框不代表该时刻没有目标。';
    if (previewState.status === 'loading') return '正在读取本视频的抽样检测框。' + limitation;
    if (previewState.status === 'error') return '检测框暂时读取失败；再次播放或拖动视频可重试。' + limitation;
    if (previewState.status === 'loaded' && !previewState.frames.length) {
      return '此任务没有保存可显示的抽样检测框；原视频仍可查看。' + limitation;
    }
    if (previewState.status === 'loaded') return '检测框仅在已分析的抽样画面显示，位置是画面像素，不是地面坐标。没有框不代表该时刻没有目标。';
    return '播放或拖动视频时读取抽样检测框。' + limitation;
  }

  function updateVideoPreviewState(previewState) {
    previewState.videos.forEach(function (video) {
      if (video.isConnected === false) { previewState.videos.delete(video); return; }
      if (typeof video._renderVisionOverlay === 'function') video._renderVisionOverlay();
    });
    previewState.notes.forEach(function (note) {
      if (note.isConnected === false) { previewState.notes.delete(note); return; }
      note.textContent = videoOverlayNote(previewState);
    });
  }

  async function loadVisionPreviewFrames(previewState, allowRetry) {
    if (previewState.status === 'loaded' || previewState.status === 'loading') return;
    if (previewState.status === 'error' && !allowRetry) return;
    previewState.status = 'loading';
    updateVideoPreviewState(previewState);
    try {
      var data = await request('/api/manager/vision-jobs/' + encodeURIComponent(previewState.jobId) + '/preview-frames', 'GET');
      previewState.frames = Array.isArray(data.preview_frames) ? data.preview_frames.slice(0, 180) : [];
      previewState.interval = Number(data.preview_frame_interval_seconds) || 1;
      previewState.media = data.media || {};
      previewState.status = 'loaded';
    } catch (_) {
      previewState.status = 'error';
    }
    updateVideoPreviewState(previewState);
  }

  function appendVideoDetectionOverlay(video, previewState, sourceOffsetSeconds) {
    var stage = document.createElement('div'); stage.className = 'video-overlay-stage';
    stage.appendChild(video);
    var overlay = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    overlay.setAttribute('class', 'video-detection-overlay');
    overlay.setAttribute('aria-label', '视频抽样帧中的模型检测框和跟踪编号');
    overlay.setAttribute('preserveAspectRatio', 'none');
    var media = previewState.media || {};
    var width = Number(media.width), height = Number(media.height);
    if (!Number.isFinite(width) || width <= 0) width = 1000;
    if (!Number.isFinite(height) || height <= 0) height = 1000;
    overlay.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
    stage.appendChild(overlay);

    var interval = Number(previewState.interval);
    if (!Number.isFinite(interval) || interval <= 0) interval = 1;
    var tolerance = Math.min(2, Math.max(0.35, interval * 0.45));
    var labels = {
      car: '汽车', van: '面包车', truck: '货车', bus: '公交车', vehicle: '车辆',
      motor: '摩托车', motorcycle: '摩托车', motorbike: '摩托车', tricycle: '三轮车',
      'awning-tricycle': '三轮车', bicycle: '自行车', pedestrian: '行人',
      person: '行人', people: '行人',
    };
    function render() {
      overlay.replaceChildren();
      var currentMedia = previewState.media || {};
      var currentWidth = Number(currentMedia.width), currentHeight = Number(currentMedia.height);
      if (!Number.isFinite(currentWidth) || currentWidth <= 0) currentWidth = 1000;
      if (!Number.isFinite(currentHeight) || currentHeight <= 0) currentHeight = 1000;
      overlay.setAttribute('viewBox', '0 0 ' + currentWidth + ' ' + currentHeight);
      var sourceTime = Number(video.currentTime) + Number(sourceOffsetSeconds || 0);
      if (!Number.isFinite(sourceTime)) return;
      var nearest = null, nearestDistance = Infinity;
      previewState.frames.forEach(function (frame) {
        var time = Number(frame && frame.time_seconds);
        if (!Number.isFinite(time)) return;
        var distance = Math.abs(time - sourceTime);
        if (distance < nearestDistance) { nearest = frame; nearestDistance = distance; }
      });
      if (!nearest || nearestDistance > tolerance) return;
      var detections = Array.isArray(nearest.detections) ? nearest.detections.slice(0, 80) : [];
      detections.forEach(function (item) {
        if (!item || !Array.isArray(item.box) || item.box.length !== 4) return;
        var label = String(item.label || '').trim().toLowerCase();
        if (!Object.prototype.hasOwnProperty.call(labels, label)) return;
        var box = item.box.map(Number);
        if (!box.every(Number.isFinite)
            || box.some(function (value) { return value < 0 || value > 1; })
            || box[2] <= box[0] || box[3] <= box[1]) return;
        var x = box[0] * currentWidth, y = box[1] * currentHeight;
        var rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', x); rect.setAttribute('y', y);
        rect.setAttribute('width', (box[2] - box[0]) * currentWidth);
        rect.setAttribute('height', (box[3] - box[1]) * currentHeight);
        overlay.appendChild(rect);
        var text = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        text.setAttribute('x', x);
        text.setAttribute('y', Math.max(currentWidth / 100, y - currentHeight / 100));
        var confidence = Number(item.confidence);
        confidence = Number.isFinite(confidence) ? Math.max(0, Math.min(1, confidence)) : 0;
        var trackId = item.track_id == null ? '' : ' #' + String(item.track_id).slice(0, 16);
        text.textContent = labels[label] + ' ' + Math.round(confidence * 100) + '%' + trackId;
        overlay.appendChild(text);
      });
    }
    video._renderVisionOverlay = render;
    video._visionPreviewState = previewState;
    video._visionJobId = previewState.jobId;
    previewState.videos.add(video);
    video.addEventListener('timeupdate', function () { render(); loadVisionPreviewFrames(previewState, false); });
    video.addEventListener('play', function () {
      playingVisionVideos.add(video);
      loadVisionPreviewFrames(previewState, true);
    });
    function resumeDeferredVisionRefresh() {
      playingVisionVideos.delete(video);
      if (visionJobsRefreshDeferred && playingVisionVideos.size === 0) {
        visionJobsRefreshDeferred = false;
        refreshVisionJobs(true);
      }
    }
    video.addEventListener('pause', resumeDeferredVisionRefresh);
    video.addEventListener('ended', resumeDeferredVisionRefresh);
    video.addEventListener('seeking', function () { render(); loadVisionPreviewFrames(previewState, true); });
    video.addEventListener('loadedmetadata', render);
    render();
    return stage;
  }

  function appendCandidateEvidence(candidate, mediaElement, mediaKind, target, result) {
    var evidence = candidate && candidate.evidence || {};
    var segments = Array.isArray(evidence.segments) ? evidence.segments : [];
    var clips = Array.isArray(evidence.clips) ? evidence.clips.slice(0, 3) : [];
    if (mediaKind !== 'video' || (!mediaElement && !clips.length) || (!segments.length && !clips.length)) return;
    var details = document.createElement('details'); details.className = 'candidate-evidence';
    var summary = document.createElement('summary');
    summary.textContent = clips.length
      ? '查看证据（' + segments.length + ' 个时段 · ' + clips.length + ' 段可播放片段）'
      : '查看证据时段（' + segments.length + ' 段）';
    details.appendChild(summary);
    var list = document.createElement('div'); list.className = 'candidate-evidence-list';
    segments.forEach(function (segment, index) {
      var start = Number(segment && segment.start_seconds);
      var end = Number(segment && segment.end_seconds);
      if (!Number.isFinite(start) || start < 0 || !Number.isFinite(end) || end < start) return;
      var jump = document.createElement('button'); jump.type = 'button';
      jump.className = 'outline-button candidate-evidence-jump';
      jump.textContent = '片段 ' + (index + 1) + ' · ' + start.toFixed(1) + '–' + end.toFixed(1) + ' 秒';
      jump.addEventListener('click', function () {
        mediaElement.currentTime = start;
        if (typeof mediaElement.play === 'function') {
          var playback = mediaElement.play();
          if (playback && typeof playback.catch === 'function') playback.catch(function () {});
        }
      });
      list.appendChild(jump);
    });
    clips.forEach(function (clip, index) {
      var url = String(clip && clip.media_url || '');
      if (!/^\/api\/manager\/vision-jobs\/[a-f0-9-]+\/media\?clip=\d{1,4}:\d{1,2}$/i.test(url)) return;
      var start = Number(clip.start_seconds), end = Number(clip.end_seconds);
      var video = document.createElement('video');
      video.controls = true; video.preload = 'metadata'; video.playsInline = true;
      video.className = 'candidate-evidence-clip'; video.src = url;
      video.setAttribute('aria-label', '识别证据片段 ' + (index + 1));
      var previewState = mediaElement && mediaElement._visionPreviewState
        ? mediaElement._visionPreviewState : getVisionPreviewState(result && result.job_id, result);
      list.appendChild(appendVideoDetectionOverlay(video, previewState, Number.isFinite(start) ? start : 0));
      var caption = document.createElement('small'); caption.className = 'candidate-evidence-caption';
      caption.textContent = Number.isFinite(start) && Number.isFinite(end) && end >= start
        ? '证据片段 ' + (index + 1) + ' · 原片 ' + start.toFixed(1) + '–' + end.toFixed(1) + ' 秒'
        : '证据片段 ' + (index + 1);
      list.appendChild(caption);
    });
    if (list.children.length) {
      details.appendChild(list);
      target.appendChild(details);
    }
  }

  function appendCandidateSummary(candidate, mediaKind, target) {
    var evidence = candidate && candidate.evidence || {};
    var summary = evidence.summary || {};
    var regionId = summary.region_id || evidence.region_id;
    var automatic = summary.region_origin === 'automatic_model';
    var line = !automatic && typeof regionId === 'string' && regionId ? '观察区域：' + regionId + '。' : '';
    if (candidate.kind === 'possible_accident' && summary.model_scope === 'temporal_window') {
      line += '每段抽取 16 帧筛查，不能定位事故时刻或位置；请查看原视频。';
    } else if (candidate.kind === 'possible_accident') {
      var accidentScore = Number(summary.peak_traffic_accident_probability);
      line += '模型在 ' + Number(summary.supporting_frames || 0) + ' 帧中给出事故场景线索' +
        (Number.isFinite(accidentScore) ? '，最高分 ' + Math.round(accidentScore * 100) + '%' : '') +
        '；此模型不能定位事故车辆。';
    } else if (candidate.kind === 'possible_construction') {
      line = '框内为疑似施工物体，不能直接判断封路、方向或时段，请核对现场。';
    } else if (candidate.kind === 'possible_flooding') {
      if (automatic) {
        line = '轮廓只表示画面位置，请确认是否为道路积水。';
        if (summary.outline_holes_complete !== true) line += ' 内部形状未完整显示，仅显示外边界。';
      } else {
      var visibleWaterOnly = summary.water_evidence_type === 'visible_water';
      var ratio = Number(visibleWaterOnly ? summary.max_visible_water_area_ratio : summary.max_flooded_road_area_ratio);
      line += (visibleWaterOnly ? '圈选路面画面内可见水体像素约占 ' : '圈选路面中疑似淹水像素约占 ') +
        (Number.isFinite(ratio) ? Math.round(ratio * 100) + '%' : '未计算') +
        (visibleWaterOnly
          ? '；模型无法区分路面积水与其他可见水体，须人工核对。'
          : '；这是画面比例，不是水深或实际淹水面积。') +
        (mediaKind === 'image' && summary.outline_polygons && summary.outline_polygons.length ? ' 原图已叠加疑似轮廓。' : '');
      }
    } else if (candidate.kind === 'possible_congestion') {
      var observedSeconds = Number(summary.observed_duration_seconds);
      var meanVehicles = Number(summary.mean_vehicle_count);
      var stationaryRatio = Number(summary.stationary_track_ratio);
      line += '稳定画面连续观察 ' + (Number.isFinite(observedSeconds) ? observedSeconds.toFixed(1) : '未知') +
        ' 秒；车道平均检出 ' + (Number.isFinite(meanVehicles) ? meanVehicles.toFixed(1) : '未知') +
        ' 辆，低位移车辆轨迹占 ' + (Number.isFinite(stationaryRatio) ? Math.round(stationaryRatio * 100) + '%' : '未知') +
        '。这只是拥堵候选，仍需排除信号灯停车并核对现场。';
    } else if (candidate.kind === 'possible_crowding') {
      var peakPeople = Number(evidence.peak_person_count);
      var groupedPeople = Number(evidence.peak_people_with_nearby_peer_count);
      var observedCrowdSeconds = Number(evidence.observed_duration_seconds);
      var sustainedClusterSeconds = Number(evidence.sustained_cluster_duration_seconds);
      var sustainedClusterPeak = Number(evidence.sustained_cluster_peak_size);
      var minimumClusterSize = Number(evidence.minimum_cluster_size);
      var movement = {
        mostly_moving_in_image: '多数轨迹有画面位移',
        mostly_stationary_in_image: '多数轨迹在画面内变化较少',
        camera_motion_uncompensated: '镜头运动未校正',
        insufficient_track_data: '轨迹不足，无法判断移动情况',
      }[evidence.movement_assessment] || '移动情况未知';
      line += '稳定画面连续观察 ' + (Number.isFinite(observedCrowdSeconds) ? observedCrowdSeconds.toFixed(1) : '未知') +
        ' 秒；区域内峰值 ' + (Number.isFinite(peakPeople) ? peakPeople : '未知') +
        ' 人；画面内有邻近同伴的检测数 ' + (Number.isFinite(groupedPeople) ? groupedPeople : '未知') +
        ' 人；' + movement + '。';
      if ([sustainedClusterSeconds, sustainedClusterPeak, minimumClusterSize].every(Number.isFinite)) {
        line += '最大画面相邻组 ' + sustainedClusterPeak + ' 人，最长连续 ' +
          sustainedClusterSeconds.toFixed(1) + ' 秒（筛查门槛 ' + minimumClusterSize + ' 人）。';
      }
      line += '画面邻近关系和位移不代表地面密度或实际速度。';
    }
    if (!line) return;
    var note = document.createElement('small'); note.className = 'candidate-evidence-caption';
    note.textContent = line;
    target.appendChild(note);
  }

  function appendCandidateRoadAssociation(candidate, target) {
    var association = candidate && candidate.road_association;
    if (!association || typeof association !== 'object') return;
    var ranked = Array.isArray(association.ranked_edges) ? association.ranked_edges : [];
    var selected = association.selected_edge;
    var names = ranked.slice(0, 2).map(function (edge) { return edge && edge.road_name; })
      .filter(function (name) { return typeof name === 'string' && name; });
    var line = document.createElement('p'); line.className = 'vision-job-meta candidate-road-association';
    if (association.status === 'matched' && selected) {
      var overlap = Number(selected.score);
      var contactFirst = association.basis === 'candidate_ground_contact_projection';
      line.textContent = contactFirst
        ? '系统先将疑似物体框的下沿投到地面，再把该位置关联到 ' + (selected.road_name || '未命名道路')
          + (Number.isFinite(overlap) ? '（接触区域与道路缓冲区重合约 ' + Math.round(overlap * 100) + '%）' : '')
          + '。整框结果只作补充，仍需核对原图和地图。'
        : '系统根据候选区域与道路的几何重合情况，将其关联到 ' + (selected.road_name || '未命名道路') +
          (Number.isFinite(overlap) ? '（道路缓冲区重合约 ' + Math.round(overlap * 100) + '%）' : '') +
          '。转入道路事件时会自动预选此路段；请核对地图高亮和现场依据，再确认发布。';
    } else if (association.status === 'ambiguous') {
      line.textContent = '候选区域覆盖不止一条可能道路' + (names.length ? '（' + names.join('、') + '）' : '') +
        '；系统不自动选路，请在地图上确认。';
    } else if (association.status === 'no_match') {
      line.textContent = '候选区域没有形成清晰的道路匹配，请结合地图和原片选择。';
    } else if (association.status === 'insufficient_pose') {
      var reasonCode = String(association.reason_code || '');
      if (reasonCode === 'height_agl_missing') {
        line.textContent = '影像缺少可靠离地高度，暂时不能投影候选区域；请补充高度信息或人工选路。';
      } else if (/^gb_(yaw|pitch|roll)_deg_/.test(reasonCode)) {
        line.textContent = '影像云台方向信息不完整，暂时不能可靠投影候选区域；请核对照片元数据或 SRT。';
      } else if (reasonCode === 'candidate_time_missing') {
        line.textContent = '候选区域没有可用的拍摄时刻，暂时不能匹配对应帧姿态。';
      } else {
        line.textContent = '影像定位或候选时刻不足，暂时不能把该候选关联到道路。';
      }
    } else if (association.status === 'unavailable') {
      line.textContent = '本机道路数据或投影条件不可用，暂时不能计算候选道路匹配。';
    } else {
      line.textContent = '候选区域缺少可用于道路投影的位置范围；当前结果仅供人工核对。';
    }
    target.appendChild(line);
  }

  function appendFloodReviewSummary(result, target) {
    var items = Array.isArray(result && result.flood_review) ? result.flood_review : [];
    if (!items.length) return;
    var box = document.createElement('div'); box.className = 'candidate-card flood-small-review';
    var title = document.createElement('strong'); title.textContent = '小范围积水线索';
    var note = document.createElement('p');
    note.textContent = '这些像素低于候选提示线，仅保留轮廓供查看，请结合原图和现场判断。';
    box.append(title, note);
    items.slice(0, 24).forEach(function (item) {
      var line = document.createElement('small'); line.className = 'candidate-evidence-caption';
      var ratio = Number(item && item.flooded_road_area_ratio);
      var region = String(item && item.region_id || '圈选路面');
      line.textContent = region + '：画面区域占比约 ' +
        (Number.isFinite(ratio) ? Math.round(ratio * 100) + '%' : '未计算');
      box.appendChild(line);
    });
    target.appendChild(box);
  }

  function appendObservationRegionDiagnostics(summary, result, mediaKind, job) {
    var metrics = result.metrics || {};
    var ratios = metrics.observation_region_mapping_valid_ratios || {};
    var regionList = Array.isArray(job.observation_regions) ? job.observation_regions : [];
    var regionIds = Object.keys(ratios);
    var validRatios = regionIds.map(function (regionId) {
      return { id: regionId, ratio: Number(ratios[regionId]) };
    }).filter(function (item) {
      return Number.isFinite(item.ratio) && item.ratio >= 0 && item.ratio <= 1;
    });
    var mappingBlocked = result.safety && result.safety.observation_region_reassociation_required === true;
    if (!validRatios.length && !mappingBlocked) return false;

    var panel = document.createElement('div'); panel.className = 'vision-region-mapping';
    var heading = document.createElement('strong');
    heading.textContent = '观察区域映射诊断'; panel.appendChild(heading);
    var note = document.createElement('small');
    note.textContent = '比例表示抽样帧中区域映射成功的占比，不是地面坐标或地图定位精度。';
    panel.appendChild(note);
    validRatios.forEach(function (item) {
      var region = regionList.find(function (candidate) { return candidate && candidate.id === item.id; });
      var label = region
        ? regionKindLabel(region.kind) + '（' + item.id + '）'
        : '观察区域（' + item.id + '）';
      var row = document.createElement('small');
      row.textContent = label + '：' + (item.ratio * 100).toFixed(1) + '% 抽样帧映射成功' +
        (item.ratio < 0.8
          ? '，低于 80% 安全门槛；该区域不会生成拥堵/人流候选。'
          : '；仍需人工核对对应道路。');
      panel.appendChild(row);
    });
    if (!validRatios.length && mappingBlocked) {
      var unavailable = document.createElement('small');
      unavailable.textContent = '至少一个观察区域未达到 80% 映射安全门槛；对应区域不会生成拥堵/人流候选。';
      panel.appendChild(unavailable);
    }
    if (mappingBlocked && mediaKind === 'video') {
      var action = document.createElement('button'); action.type = 'button';
      action.className = 'outline-button vision-remap-action';
      action.textContent = '重新圈选并重新分析';
      action.addEventListener('click', retryVisionSelection);
      panel.appendChild(action);
      var actionNote = document.createElement('small');
      actionNote.textContent = '重新选择同一视频后，在首帧重画观察区并检查道路绑定。';
      panel.appendChild(actionNote);
    }
    summary.appendChild(panel);
  }

  function appendVisionMetrics(card, result, mediaKind, job) {
    var metrics = result.metrics || {};
    var safety = result.safety || {};
    var modelNote = null;
    function ensureModelNote() {
      if (!modelNote) {
        modelNote = document.createElement('details');
        modelNote.className = 'vision-job-note';
        var noteSummary = document.createElement('summary');
        noteSummary.textContent = '模型与检出信息';
        modelNote.appendChild(noteSummary);
      }
      return modelNote;
    }
    var summary = document.createElement('div'); summary.className = 'vision-metrics';
    if (result.trial_specialized_only === true) {
      var trialOnly = document.createElement('small');
      trialOnly.textContent = '本次只运行事故或积水试用模型，没有统计人车数量。';
      ensureModelNote().appendChild(trialOnly);
      summary.appendChild(modelNote); card.appendChild(summary); return;
    }
    var count = document.createElement('strong');
    count.textContent = mediaKind === 'video'
      ? '每帧平均检出车辆 ' + Number(metrics.mean_vehicle_count || 0)
      : '检出车辆 ' + Number(metrics.peak_vehicle_count || 0);
    summary.appendChild(count);
    var people = document.createElement('span');
    people.textContent = mediaKind === 'video'
      ? '每帧平均检出行人 ' + Number(metrics.mean_pedestrian_count || 0)
      : '检出行人 ' + Number(metrics.peak_pedestrian_count || 0);
    summary.appendChild(people);
    if (mediaKind === 'video') {
      var peak = document.createElement('span'); peak.textContent = '抽样帧 ' + Number(metrics.frames_analyzed || 0) + ' · 单帧最多 ' + Number(metrics.peak_vehicle_count || 0);
      summary.appendChild(peak);
      var motion = document.createElement('span');
      motion.textContent = {
        camera_motion_compensated: '轨迹运动补偿通过，道路区域仍需核对',
        operator_declared_stabilized: '按管理员声明使用固定/已稳像视角',
        camera_motion_uncompensated: '镜头运动校正不足，仅供查看车辆数量',
        insufficient_single_frame: '画面数量不足',
      }[metrics.motion_assessment] || '镜头运动状态未知';
      summary.appendChild(motion);
      if (safety.observation_region_reassociation_required === true) {
        var regionReview = document.createElement('small');
        regionReview.textContent = '镜头移动后仍需人工核对观察区域与道路的对应关系；画面跟踪不等于地图定位。';
        summary.appendChild(regionReview);
      }
    }
    appendObservationRegionDiagnostics(summary, result, mediaKind, job || {});
    var counts = metrics.peak_class_counts || {};
    var classes = Object.keys(counts).filter(function (label) { return Number(counts[label]) > 0; }).slice(0, 8);
    if (classes.length) {
      var list = document.createElement('span');
      list.textContent = '类别峰值：' + classes.map(function (label) { return label + ' ' + counts[label]; }).join('、');
      summary.appendChild(list);
    }
    if (mediaKind === 'video') {
      var countCaveat = document.createElement('div');
      countCaveat.className = 'vision-count-caveat';
      countCaveat.textContent = '人车数是抽样画面的模型检出数；远景、遮挡或人群密集时可能漏检，不等于实际人数或人流密度，车辆检出数也不等于车流量。';
      ensureModelNote().appendChild(countCaveat);
    }
    var model = result.model || {};
    var accident = model.accident_model;
    var flood = model.flood_model;
    var optionalErrors = Array.isArray(result.optional_model_errors) ? result.optional_model_errors : [];
    function optionalModelLabel(name, record, enabled) {
      if (optionalErrors.some(function (item) { return item && item.model === name; }) ||
          record && record.runtime_status === 'inference_failed') return '推理失败';
      if (!enabled) return '未启用';
      return String(record && record.version || '已加载');
    }
    if (!job || job.purpose !== 'trial') {
      var version = document.createElement('small');
      version.textContent = '人车模型 ' + String(model.id || '未记录') + ' · ' + String(model.version || '未记录') +
        '；事故场景模型 ' + optionalModelLabel('accident', accident, safety.accident_recognition_supported) +
        '；路面积水分割模型 ' + optionalModelLabel('flood', flood, safety.flood_segmentation_supported) +
        '。识别框不是地面坐标，事故分类不能定位事故车辆。';
      ensureModelNote().appendChild(version);
    }
    if (modelNote) summary.appendChild(modelNote);
    card.appendChild(summary);
  }

  function reviewJob(job, status, candidateIndex, noteField, feedback) {
    var busyKey = job.job_id + ':review';
    if (state.visionActionBusy.has(busyKey)) return;
    var note = noteField.value.trim();
    if (note.length < 8) {
      feedback.textContent = '请先填写至少 8 字的影像复核依据。';
      return;
    }
    state.visionActionBusy.add(busyKey);
    feedback.textContent = '正在保存复核…';
    var body = { status: status, note: note };
    request('/api/manager/vision-jobs/' + encodeURIComponent(job.job_id) + '/candidates/' + candidateIndex + '/review', 'POST', body)
      .then(function () {
        state.reviewDrafts[job.job_id] = '';
        return refreshVisionJobs(true);
      })
      .catch(function (error) { feedback.textContent = error.message || '复核保存失败。'; })
      .finally(function () { state.visionActionBusy.delete(busyKey); });
  }

  async function recoverVisionJob(job, action) {
    var busyKey = job.job_id + ':' + action;
    if (state.visionActionBusy.has(busyKey)) return;
    var label = action === 'cancel' ? '取消该影像任务？' : '从最近完成的视频分段重新排队？';
    if (!window.confirm(label)) return;
    state.visionActionBusy.add(busyKey);
    try {
      await request('/api/manager/vision-jobs/' + encodeURIComponent(job.job_id) + '/' + action, 'POST', {});
      await refreshVisionJobs(true);
    } catch (error) { window.alert(error.message || '影像任务操作失败。'); }
    finally { state.visionActionBusy.delete(busyKey); }
  }

  function noCandidateFeedback(result, mediaKind) {
    var metrics = result.metrics || {};
    if (mediaKind === 'image') {
      return '静态图片无法判断车辆是否持续缓行或人群是否持续聚集，检测数量只是画面线索。若查看原片并现场核实后确认道路受影响，可按下方按钮手工登记路况。';
    }
    var coverage = result.video_coverage || {};
    var duration = Number(coverage.duration_seconds || metrics.observed_duration_seconds);
    var congestionMinimum = Number(metrics.minimum_congestion_duration_seconds) || 15;
    var crowdingMinimum = Number(metrics.minimum_crowding_duration_seconds) || 5;
    if (Number.isFinite(duration) && duration > 0) {
      var insufficient = [];
      var durationKinds = [];
      if (duration < congestionMinimum) {
        insufficient.push('缓行判断至少需要 ' + congestionMinimum + ' 秒连续证据');
        durationKinds.push('持续缓行');
      }
      if (duration < crowdingMinimum) {
        insufficient.push('人群聚集判断至少需要 ' + crowdingMinimum + ' 秒连续证据');
        durationKinds.push('持续人群聚集');
      }
      if (insufficient.length) {
        var shownDuration = Math.round(duration * 10) / 10;
        return '本段视频约 ' + shownDuration + ' 秒，' + insufficient.join('；') + '，时长不足以判断'
          + durationKinds.join('或') + '。画面车辆数只是抽样帧检测数量，不等于道路流量或拥堵。'
          + '建议上传至少 ' + congestionMinimum + ' 秒、尽量固定角度的视频；若查看原片后确认道路受影响，'
          + '可按下方“依据原片手工登记路况”，并填写现场核实依据。';
      }
    }
    return '模型未生成可复核的路况候选。请查看原片和观察区域；抽样帧里的车辆数不能单独说明道路流量或拥堵。'
      + '若现场核实后确认道路受影响，可按下方按钮手工登记路况，并填写核实依据。';
  }

  function renderVisionJob(job) {
    var card = document.createElement('article'); card.className = 'vision-job';
    var result = job.result && typeof job.result === 'object' ? job.result : {};
    var isTrial = job.purpose === 'trial';
    var isReplay = Object.prototype.hasOwnProperty.call(result, 'research_replay') && !isTrial;
    var isolated = isReplay || isTrial;
    var replay = isReplay && result.research_replay && typeof result.research_replay === 'object'
      ? result.research_replay : {};
    var head = document.createElement('div'); head.className = 'vision-job-head';
    var title = document.createElement('div'); title.className = 'vision-job-title'; title.textContent = job.original_name || '巡查影像';
    var meta = document.createElement('div'); meta.className = 'vision-job-meta';
    if (isTrial) {
      var trialName = result.trial_mode === 'traffic' ? '公开影像 · 行人车流'
        : result.trial_mode === 'flood' ? '公开影像 · 积水' : '试用影像';
      meta.textContent = trialName + (job.captured_at ? ' · 拍摄时间 ' + formatBeijingDateTime(job.captured_at, false) : '');
    } else if (isReplay) {
      var originalLocation = typeof replay.original_location === 'string' && replay.original_location.trim()
        ? replay.original_location.trim().slice(0, 120) : '未知';
      var originalTime = typeof replay.original_capture_time === 'string' && replay.original_capture_time.trim()
        ? replay.original_capture_time.trim().slice(0, 120) : '未知';
      var simulatedLocation = typeof replay.simulated_location === 'string' && replay.simulated_location.trim()
        ? replay.simulated_location.trim().slice(0, 120) : '未指定';
      var simulatedClock = typeof replay.simulated_clock === 'string' && replay.simulated_clock.trim()
        ? replay.simulated_clock.trim().slice(0, 120) : '未指定';
      meta.textContent = '原素材地点：' + originalLocation + ' · 原拍摄时间：' + originalTime
        + ' · 模拟校园道路：' + simulatedLocation + ' · 实验时钟（模拟）：' + simulatedClock;
    } else {
    var captured = job.captured_at ? formatBeijingDateTime(job.captured_at, false) : '拍摄时间未记录';
      meta.textContent = '拍摄 ' + captured + (job.anchor_gcj ? ' · 校园位置已标注' : '')
        + (job.media_kind === 'video' ? (job.camera_stabilized ? ' · 管理员声明固定/已稳像' : ' · 自动检查镜头运动') : '');
      var captureSource = { dji_srt: 'DJI 字幕', manual: '人工填写' }[job.capture_time_source];
      if (captureSource) {
        meta.textContent += ' · 时间来自 ' + captureSource
          + (job.capture_timezone ? ' · 时区 ' + job.capture_timezone : '');
      }
      var pose = job.camera_pose;
      if (pose && Array.isArray(pose.trajectory) && pose.trajectory.length) {
        var poseSource = pose.source === 'srt' ? 'DJI SRT'
          : String(pose.source || '').indexOf('image') === 0 ? '照片定位信息' : '影像姿态';
        meta.textContent += ' · ' + poseSource + (pose.pose_quality === 'no_yaw' ? '（无航向）' : '');
      } else if (!job.anchor_gcj) {
        meta.textContent += ' · 无姿态/位置';
      }
    }
    title.appendChild(meta);
    var stateLabel = document.createElement('span'); stateLabel.className = 'vision-job-state ' + job.status;
    var reviewCandidates = Array.isArray(result.candidates) ? result.candidates : [];
    var candidateReviews = job.candidate_reviews || {};
    var allCandidatesReviewed = reviewCandidates.length > 0 && reviewCandidates.every(function (_item, index) {
      var review = candidateReviews[String(index)];
      return review && (review.status === 'confirmed' || review.status === 'dismissed');
    });
    stateLabel.textContent = {
      queued: '排队中', running: job.cancel_requested ? '等待取消' : '分析中',
      needs_review: job.review_status ? '已复核' : (allCandidatesReviewed ? '候选已复核' : '待复核'),
      completed: '完成', failed: '分析失败', cancelled: '已取消',
    }[job.status] || job.status;
    if (isReplay && replay.review_origin === 'scripted' &&
        (job.review_status || Object.keys(job.candidate_reviews || {}).length)) stateLabel.textContent = '脚本模拟复核';
    head.append(title, stateLabel); card.appendChild(head);
    if (isTrial) {
      var trialNotice = document.createElement('p'); trialNotice.className = 'vision-replay-notice';
      trialNotice.textContent = '这是试用影像，结果不能发布为校园路况。';
      card.appendChild(trialNotice);
      if (result.trial_coverage) {
        var coverageLabels = { checked: '已检查', not_configured: '模型未配置',
          region_required: '缺少对应观察区域', no_observation: '没有可用的观察帧',
          video_required: '此模型仅支持视频', video_not_supported: '视频未检查积水', failed: '分析失败' };
        var coverage = document.createElement('p'); coverage.className = 'vision-job-meta';
        coverage.textContent = result.trial_mode === 'flood'
          ? '积水：' + (coverageLabels[result.trial_coverage.flood] || '未知')
          : '事故：' + (coverageLabels[result.trial_coverage.accident] || '未知') +
            ' · 积水：' + (coverageLabels[result.trial_coverage.flood] || '未知');
        card.appendChild(coverage);
      }
    } else if (isReplay) {
      var replayNotice = document.createElement('p'); replayNotice.className = 'vision-replay-notice';
      replayNotice.textContent = '公开素材历史回放；校园道路和实验时钟均为模拟，不能发布为当前路况。'
        + (replay.review_origin === 'scripted' ? '脚本模拟复核，非人工复核。' : '复核来源请以记录为准。');
      card.appendChild(replayNotice);
    }
    if (job.status === 'running' || job.status === 'queued') {
      var progressInfo = job.progress || {};
      var progressLine = document.createElement('p'); progressLine.className = 'vision-job-meta';
      var parts = [];
      if (progressInfo.percent != null && Number.isFinite(Number(progressInfo.percent))) parts.push(Number(progressInfo.percent) + '%');
      if (progressInfo.frames_analyzed != null) {
        var sampledTotal = Number(progressInfo.total_sampled_frames);
        parts.push(Number(progressInfo.frames_analyzed) + (Number.isFinite(sampledTotal) && sampledTotal > 0
          ? ' / ' + sampledTotal + ' 个抽样帧' : ' 个抽样帧'));
      }
      if (progressInfo.analyzed_through_seconds != null) parts.push('已分析到 ' + Number(progressInfo.analyzed_through_seconds).toFixed(1) + ' 秒');
      progressLine.textContent = parts.length ? parts.join(' · ') : '等待视觉工作进程';
      card.appendChild(progressLine);
      if (progressInfo.percent != null && Number.isFinite(Number(progressInfo.percent))) {
        var progressBar = document.createElement('progress'); progressBar.max = 100; progressBar.value = Number(progressInfo.percent);
        progressBar.className = 'vision-job-progress'; card.appendChild(progressBar);
      }
      var cancelButton = document.createElement('button'); cancelButton.type = 'button'; cancelButton.className = 'outline-button';
      cancelButton.textContent = job.cancel_requested ? '正在等待分段结束' : '取消分析';
      cancelButton.disabled = !!job.cancel_requested;
      cancelButton.addEventListener('click', function () { recoverVisionJob(job, 'cancel'); });
      card.appendChild(cancelButton);
    }
    if (job.status === 'failed' || job.status === 'cancelled') {
      var retryButton = document.createElement('button'); retryButton.type = 'button'; retryButton.className = 'outline-button';
      retryButton.textContent = '从断点重试'; retryButton.addEventListener('click', function () { recoverVisionJob(job, 'retry'); });
      card.appendChild(retryButton);
    }
    if (job.status === 'failed' && job.error) {
      var failure = document.createElement('p'); failure.className = 'vision-job-meta';
      failure.textContent = job.error.message || '分析失败'; card.appendChild(failure);
    }
    if (job.review_status) {
      var reviewed = document.createElement('p'); reviewed.className = 'vision-job-meta';
      reviewed.textContent = (job.review_status === 'confirmed' ? '已确认' : '已排除') +
        ' · ' + (job.reviewed_by || '管理者') +
        (job.reviewed_at ? ' · ' + formatBeijingDateTime(job.reviewed_at, false) : '') +
        (job.review_note ? ' · ' + job.review_note : '');
      card.appendChild(reviewed);
    }
    if (job.result && (job.status === 'needs_review' || job.status === 'completed' || job.review_status)) {
      var previewMedia = appendVisionPreview(card, job, result);
      appendVisionMetrics(card, result, job.media_kind, job);
      if (result.construction_assistance && result.construction_assistance.status === 'failed') {
        var constructionFailure = document.createElement('p');
        constructionFailure.className = 'vision-job-meta';
        constructionFailure.textContent = '施工辅助识别未完成，请重试或人工核对原图。';
        card.appendChild(constructionFailure);
      }
      var reviewNote = null;
      var reviewFeedback = null;
      if (job.status === 'needs_review' && !job.review_status && (result.candidates || []).length) {
        var noteLabel = document.createElement('label'); noteLabel.className = 'vision-review-label';
        noteLabel.textContent = '影像复核依据';
        reviewNote = document.createElement('textarea'); reviewNote.maxLength = 1000;
        reviewNote.className = 'vision-review-note';
        reviewNote.value = state.reviewDrafts[job.job_id] || '';
        reviewNote.addEventListener('input', function () {
          state.reviewDrafts[job.job_id] = reviewNote.value;
        });
        reviewNote.placeholder = '写明查看了哪些影像证据、确认或排除的理由（至少 8 字）';
        noteLabel.appendChild(reviewNote); card.appendChild(noteLabel);
        reviewFeedback = document.createElement('p'); reviewFeedback.className = 'form-message';
        card.appendChild(reviewFeedback);
      }
      var candidates = document.createElement('div'); candidates.className = 'candidate-list';
      var automaticCount = (result.candidates || []).filter(function (item) {
        return item && item.evidence && item.evidence.summary &&
          item.evidence.summary.region_origin === 'automatic_model';
      }).length;
      if (automaticCount) {
        var automaticNotice = document.createElement('p'); automaticNotice.className = 'vision-job-meta';
        automaticNotice.textContent = '水面可能被误识别为道路；未标出的位置也可能积水。';
        card.appendChild(automaticNotice);
      }
      if ((result.candidates || []).some(function (item) {
        return item && item.evidence && item.evidence.summary &&
          item.evidence.summary.automatic_candidates_truncated === true;
      })) {
        var omitted = document.createElement('p'); omitted.className = 'vision-job-meta';
        omitted.textContent = '还有零散疑似区域未列出，请结合原图核查。';
        card.appendChild(omitted);
      }
      var automaticSeen = 0, moreAutomatic = null;
      (result.candidates || []).forEach(function (item, index) {
        var candidateReview = (job.candidate_reviews || {})[String(index)] || null;
        var legacyReview = job.review_status && (job.review_candidate_index === index || ((result.candidates || []).length === 1 && job.review_candidate_index == null));
        var candidate = document.createElement('div'); candidate.className = 'candidate-card';
        var titleNode = document.createElement('strong');
        var titleStatus;
        if (item.kind === 'possible_accident' && item.evidence && item.evidence.summary &&
            item.evidence.summary.model_scope === 'temporal_window') {
          titleStatus = ' · 视频筛查 · 需复核';
        } else if (item.kind === 'possible_flooding' || item.kind === 'possible_construction') {
          titleStatus = ' · 需人工核对';
        } else if (['vehicle_cluster_review', 'possible_congestion', 'possible_crowding'].indexOf(item.kind) >= 0) {
          titleStatus = ' · 规则筛查 · 需复核';
        } else {
          titleStatus = ' · 模型分数 ' + Math.round((item.confidence || 0) * 100) + '% · 需复核';
        }
        var automaticSummary = item.evidence && item.evidence.summary || {};
        titleNode.textContent = (item.kind === 'possible_construction' ? '施工候选 ' + (index + 1) + ' · ' :
          automaticSummary.region_origin === 'automatic_model' ? '候选 ' + (index + 1) + ' · ' : '') +
          candidateName(item.kind, item) + titleStatus;
        if (candidateReview) titleNode.textContent += candidateReview.status === 'confirmed' ? ' · 已确认' : ' · 已排除';
        else if (legacyReview) titleNode.textContent += job.review_status === 'confirmed' ? ' · 已确认' : ' · 已排除';
        var why = document.createElement('p'); why.textContent = item.reason || '请结合原始影像复核。';
        candidate.append(titleNode, why);
        appendCandidateSummary(item, job.media_kind, candidate);
        appendCandidateRoadAssociation(item, candidate);
        appendCandidateEvidence(item, previewMedia, job.media_kind, candidate, result);
        if (automaticSummary.region_origin === 'automatic_model' && previewMedia &&
            typeof previewMedia._focusFloodCandidate === 'function') {
          var showLocation = document.createElement('button');
          showLocation.type = 'button'; showLocation.className = 'outline-button';
          showLocation.textContent = '查看位置';
          showLocation.addEventListener('click', function () {
            previewMedia._focusFloodCandidate(index + 1);
            if (previewMedia.scrollIntoView) previewMedia.scrollIntoView({ behavior: 'smooth', block: 'center' });
          });
          candidate.appendChild(showLocation);
        }
        if (candidateReview) {
          var reviewText = document.createElement('p'); reviewText.className = 'vision-job-meta';
          var reviewParts = [candidateReview.status === 'confirmed' ? '已确认' : '已排除'];
          if (candidateReview.reviewed_by) reviewParts.push(candidateReview.reviewed_by);
          if (candidateReview.reviewed_at) {
            var reviewDate = new Date(candidateReview.reviewed_at);
            if (Number.isFinite(reviewDate.getTime())) reviewParts.push(formatBeijingDateTime(reviewDate, false));
          }
          if (candidateReview.note) reviewParts.push(candidateReview.note);
          reviewText.textContent = '单项复核：' + reviewParts.join(' · ');
          candidate.appendChild(reviewText);
        }
        if (job.status === 'needs_review' && !job.review_status && !candidateReview && !legacyReview) {
          var actions = document.createElement('div'); actions.className = 'candidate-actions';
          var confirmButton = document.createElement('button'); confirmButton.type = 'button'; confirmButton.textContent = '确认此候选';
          confirmButton.addEventListener('click', function () {
            reviewJob(job, 'confirmed', index, reviewNote, reviewFeedback);
          });
          var dismissCandidate = document.createElement('button'); dismissCandidate.type = 'button'; dismissCandidate.textContent = '排除此候选';
          dismissCandidate.addEventListener('click', function () {
            reviewJob(job, 'dismissed', index, reviewNote, reviewFeedback);
          });
          actions.append(confirmButton, dismissCandidate); candidate.appendChild(actions);
        }
        if (!isolated && ((candidateReview && candidateReview.status === 'confirmed') ||
            (legacyReview && job.review_status === 'confirmed'))) {
          var transfer = document.createElement('button'); transfer.type = 'button';
          transfer.className = 'outline-button transfer-button'; transfer.textContent = '将此候选转入道路事件';
          transfer.addEventListener('click', function () { prepareVisionEvent(job, index); });
          candidate.appendChild(transfer);
        }
        if (!isolated) {
          var clueButton = document.createElement('button'); clueButton.type = 'button';
          clueButton.className = 'outline-button clue-from-vision';
          clueButton.textContent = '登记为待复核线索';
          clueButton.addEventListener('click', function () {
            registerVisionClue(job, index, clueButton);
          });
          candidate.appendChild(clueButton);
        }
        if (automaticSummary.region_origin === 'automatic_model' && ++automaticSeen > 5) {
          if (!moreAutomatic) {
            moreAutomatic = document.createElement('details'); moreAutomatic.className = 'candidate-more';
            var moreSummary = document.createElement('summary');
            moreSummary.textContent = '查看其余 ' + (automaticCount - 5) + ' 个候选';
            moreAutomatic.appendChild(moreSummary); candidates.appendChild(moreAutomatic);
          }
          moreAutomatic.appendChild(candidate);
        } else {
          candidates.appendChild(candidate);
        }
      });
      if (candidates.children.length) {
        card.appendChild(candidates);
      }
      appendFloodReviewSummary(result, card);
      if (!candidates.children.length && job.status === 'needs_review' && !job.review_status &&
          !(result.candidates || []).length && !(result.flood_review || []).length) {
        var noCandidates = document.createElement('p'); noCandidates.className = 'vision-job-meta';
        noCandidates.textContent = '该任务没有生成候选；未检出可复核迹象时不会产生候选，请结合原片与现场判断。';
        card.appendChild(noCandidates);
      }
      if (job.status === 'needs_review' && job.anchor_gcj) {
        var cacheKey = job.job_id + ':' + job.status + ':' + (job.review_status || '');
        loadSuggestedEdges(card, job, cacheKey);
      }
      if (reviewNote) {
        var dismissButton = document.createElement('button'); dismissButton.type = 'button';
        dismissButton.className = 'outline-button dismiss-vision';
        dismissButton.textContent = '排除整条影像任务';
        dismissButton.addEventListener('click', function () {
          reviewJob(job, 'dismissed', null, reviewNote, reviewFeedback);
        });
        card.appendChild(dismissButton);
      }
      if (!isolated && job.review_status === 'confirmed') {
        var next = document.createElement('p'); next.className = 'vision-job-meta';
        next.textContent = '已确认影像迹象。若需影响导航，请在上方路况表单中手工选定具体道路并发布事件。';
        card.appendChild(next);
        if (Number.isInteger(job.review_candidate_index) || (result.candidates || []).length === 1) {
          var transfer = document.createElement('button'); transfer.type = 'button';
          transfer.className = 'outline-button transfer-button'; transfer.textContent = '转入道路事件';
          transfer.addEventListener('click', function () {
            prepareVisionEvent(job, Number.isInteger(job.review_candidate_index) ? job.review_candidate_index : 0);
          });
          card.appendChild(transfer);
        } else {
          var ambiguous = document.createElement('p'); ambiguous.className = 'vision-job-meta';
          ambiguous.textContent = '旧复核未记录具体候选，无法直接作为道路事件来源。';
          card.appendChild(ambiguous);
        }
      }
      if (job.status === 'completed' && !(result.candidates || []).length &&
          !(Array.isArray(result.flood_review) && result.flood_review.length)) {
        var terminal = document.createElement('details'); terminal.className = 'vision-terminal';
        var terminalTitle = document.createElement('summary'); terminalTitle.textContent = '分析已结束 · 结果';
        var terminalCopy = document.createElement('p');
        if (result.trial_mode === 'traffic') {
          terminal.open = true;
          terminalCopy.textContent = '已完成画面人车识别；抽样画面的检出数量不等于通过量。';
        } else if (result.automatic_flood === true) {
          terminal.open = true;
          terminalCopy.textContent = '未发现疑似积水；请结合原图核对，未检出不代表没有积水。';
        } else if (isTrial) {
          terminalCopy.textContent = '没有生成候选。请查看原片；发现漏检可在下方记录。';
        } else if (isReplay) {
          terminalCopy.textContent = '历史分析没有可复核候选；是否存在道路异常未知，不能据此发布当前路况。';
        } else {
          terminalCopy.textContent = result.safety && result.safety.observation_region_reassociation_required === true
            ? '观察区域映射成功率低于 80%，系统不会基于相关区域生成拥堵或人群候选。请重新圈选观察区、核对道路绑定后重新分析；画面映射不等于地图地理配准。'
            : noCandidateFeedback(result, job.media_kind);
        }
        terminal.append(terminalTitle, terminalCopy); card.appendChild(terminal);
        if (!isolated) {
          var manual = document.createElement('button'); manual.type = 'button';
          manual.className = 'outline-button transfer-button';
          manual.textContent = '依据原片手工登记路况';
          manual.addEventListener('click', function () { prepareManualVisionEvent(job); });
          card.appendChild(manual);
        }
        if (!(result.safety && result.safety.observation_region_reassociation_required === true)) {
          appendVisionRecoveryActions(card, job);
        }
      }
    }
    if (isTrial && result.trial_mode !== 'traffic' && (job.status === 'completed' || job.status === 'needs_review')) {
      appendTrialFeedback(card, job);
    }
    if (job.status === 'failed') appendVisionRecoveryActions(card, job);
    appendVisionDeleteAction(card, job);
    return card;
  }

  function appendTrialFeedback(card, job) {
    var box = document.createElement('div'); box.className = 'vision-trial-feedback';
    var heading = document.createElement('strong'); heading.textContent = '补充漏检';
    var kind = document.createElement('select'); kind.setAttribute('aria-label', '漏检类型');
    var feedbackKinds = job.result && job.result.trial_mode === 'flood'
      ? [['possible_flooding', '疑似积水']]
      : [['possible_accident', '疑似事故'], ['possible_flooding', '疑似积水']];
    feedbackKinds.forEach(function (entry) {
      var option = document.createElement('option'); option.value = entry[0]; option.textContent = entry[1];
      kind.appendChild(option);
    });
    var note = document.createElement('textarea'); note.maxLength = 1000;
    note.placeholder = '说明画面中遗漏了什么（至少 8 字）'; note.setAttribute('aria-label', '漏检说明');
    var seconds = document.createElement('input'); seconds.type = 'number'; seconds.min = '0'; seconds.step = '0.1';
    seconds.placeholder = '视频中的时间（秒，可选）'; seconds.setAttribute('aria-label', '漏检时间（秒，可选）');
    var feedback = document.createElement('p'); feedback.className = 'form-message'; feedback.setAttribute('role', 'status');
    var save = document.createElement('button'); save.type = 'button'; save.className = 'outline-button';
    save.textContent = '保存漏检';
    save.addEventListener('click', async function () {
      var body = { kind: kind.value, note: note.value.trim() };
      if (seconds.value !== '') body.time_seconds = Number(seconds.value);
      save.disabled = true;
      try {
        await request('/api/manager/vision-jobs/' + encodeURIComponent(job.job_id) + '/trial-feedback', 'POST', body);
        await refreshVisionJobs(true);
      } catch (error) { feedback.textContent = error.message || '漏检记录保存失败。'; }
      finally { save.disabled = false; }
    });
    box.append(heading, kind, note);
    if (job.media_kind === 'video') box.appendChild(seconds);
    box.append(save, feedback);
    (job.trial_feedback || []).forEach(function (item) {
      var line = document.createElement('p'); line.className = 'vision-job-meta';
      line.textContent = (item.kind === 'possible_accident' ? '事故' : '积水') + '漏检：' + (item.note || '') +
        (item.time_seconds == null ? '' : ' · ' + item.time_seconds + ' 秒');
      box.appendChild(line);
    });
    card.appendChild(box);
  }

  function appendVisionRecoveryActions(card, job) {
    var actions = document.createElement('div'); actions.className = 'vision-recovery-actions';
    var retry = document.createElement('button'); retry.type = 'button'; retry.textContent = '重新选择影像';
    retry.addEventListener('click', retryVisionSelection);
    actions.appendChild(retry); card.appendChild(actions);
  }

  function appendVisionDeleteAction(card, job) {
    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'outline-button delete-vision';
    button.textContent = '删除影像记录';
    button.disabled = state.visionDeleteBusy.has(job.job_id);
    button.addEventListener('click', function () { deleteVisionJob(job.job_id); });
    card.appendChild(button);
  }

  function suggestedBasisLabel(basis) {
    if (basis === 'mask_projection') return '按影像轮廓投影排序';
    if (basis === 'pose_footprint') return '按拍摄范围排序';
    return '邻近路段参考';
  }

  function clearFootprint() {
    if (state.footprintLayer && state.map) state.map.removeLayer(state.footprintLayer);
    state.footprintLayer = null;
    state.footprintJobId = null;
  }

  function drawFootprint(job, payload) {
    var points = payload && payload.footprint;
    if (!state.map || !Array.isArray(points) || points.length < 4) return;
    var toggle = byId('vision-show-footprint');
    if (toggle && !toggle.checked) { clearFootprint(); return; }
    if (state.footprintJobId === job.job_id && state.footprintLayer) return;
    var latlngs = points.map(function (point) {
      var lng = Number(point && point[0]);
      var lat = Number(point && point[1]);
      return [lat, lng];
    }).filter(function (pair) {
      return Number.isFinite(pair[0]) && Number.isFinite(pair[1]);
    });
    if (latlngs.length < 4) return;
    clearFootprint();
    state.footprintLayer = L.polygon(latlngs, {
      color: '#2b7bba', weight: 2, dashArray: '7 6', opacity: .9,
      fillColor: '#2b7bba', fillOpacity: .08,
    }).addTo(state.map);
    state.footprintLayer.bindTooltip('影像覆盖范围');
    state.footprintJobId = job.job_id;
    var bounds = state.footprintLayer.getBounds && state.footprintLayer.getBounds();
    if (bounds && typeof bounds.isValid === 'function' && bounds.isValid()) {
      state.map.fitBounds(bounds, { padding: [30, 30], maxZoom: 18 });
    }
  }

  function appendSuggestedEdges(card, job, payload) {
    var list = Array.isArray(payload) ? payload : (payload && payload.suggested_edges);
    list = Array.isArray(list) ? list : [];
    if (!list.length) {
      var empty = document.createElement('p'); empty.className = 'vision-job-meta';
      empty.textContent = payload && payload.basis === 'radius_only'
        ? '没有姿态定位结果，附近也没有可参考的道路，请在地图上选路。'
        : '附近没有可参考的道路，请在地图上选路。';
      card.appendChild(empty);
      return;
    }
    var section = document.createElement('div');
    section.className = 'candidate-list suggested-edges';
    var heading = document.createElement('strong');
    heading.textContent = '疑似受影响路段';
    section.appendChild(heading);
    if (!Array.isArray(payload) && payload && payload.calibration_status) {
      var metaLine = document.createElement('p');
      metaLine.className = 'vision-job-meta suggested-calibration';
      if (payload.calibration_status === 'calibrated') {
        var residual = Number(payload.calibration_residual_m);
        metaLine.textContent = '相机已标定' + (Number.isFinite(residual) ? '（残差约 ' + residual.toFixed(1) + ' 米）' : '')
          + '；路段按影像覆盖范围排序，仍需现场确认。';
      } else {
        metaLine.textContent = '相机未标定，以下仅是姿态参考；请在地图上核对覆盖范围后再选路。';
      }
      section.appendChild(metaLine);
    }
    list.forEach(function (edge, index) {
      if (!edge || !Number.isFinite(Number(edge.snap_lng_gcj)) || !Number.isFinite(Number(edge.snap_lat_gcj))) return;
      var item = document.createElement('div');
      item.className = 'candidate-card';
      var summary = document.createElement('p');
      summary.textContent = (edge.road_name || '未命名道路') + ' · 吸附偏移约 ' +
        Math.round(Number(edge.dist_m) || 0) + ' 米' +
        (edge.chain_length_m ? ' · ' + Math.round(Number(edge.chain_length_m)) + ' 米路段' : '');
      if (!Array.isArray(payload) && payload && payload.calibration_status === 'calibrated' && index === 0) {
        var badge = document.createElement('span');
        badge.className = 'suggested-recommended';
        badge.textContent = '推荐';
        summary.appendChild(badge);
      }
      var basisLine = document.createElement('p');
      basisLine.className = 'suggested-basis';
      basisLine.textContent = suggestedBasisLabel(edge.basis);
      var feedback = document.createElement('p');
      feedback.className = 'vision-job-meta';
      feedback.setAttribute('aria-live', 'polite');
      var locateButton = document.createElement('button');
      locateButton.type = 'button';
      locateButton.className = 'outline-button';
      locateButton.textContent = '在地图定位并预填发布落点';
      locateButton.addEventListener('click', function () { pickSuggestedEdge(job, edge, feedback); });
      item.append(summary, basisLine, locateButton, feedback);
      section.appendChild(item);
    });
    if (section.children.length > 1) card.appendChild(section);
  }

  function maybeAutoPickRecommended(job) {
    if (state.sourceJobId !== job.job_id || state.sourceMode !== 'candidate') return;
    if (!isConfirmedVisionCandidate(job, state.sourceCandidateIndex)) return;
    if (state.picked) return;
    var candidate = job.result && job.result.candidates && job.result.candidates[state.sourceCandidateIndex];
    var association = candidate && candidate.road_association;
    if (association) {
      if (association.status === 'matched' && association.selected_edge &&
          association.calibration_status === 'calibrated') {
        var associationFeedback = document.createElement('p');
        associationFeedback.className = 'vision-job-meta';
        pickSuggestedEdge(job, association.selected_edge, associationFeedback);
      }
      return;
    }
    // Older jobs may have only a whole-image footprint or proximity list.
    // Those suggestions remain available for manual review, but do not belong
    // to a specific candidate and must not be preselected for it.
  }

  function loadSuggestedEdges(card, job, cacheKey) {
    var host = document.createElement('div');
    card.appendChild(host);
    function show(payload) {
      host.replaceChildren();
      drawFootprint(job, payload);
      appendSuggestedEdges(host, job, payload);
      maybeAutoPickRecommended(job, payload);
    }
    function load() {
      host.replaceChildren();
      var feedback = document.createElement('p'); feedback.className = 'vision-job-meta';
      feedback.textContent = '正在查询附近道路…';
      host.appendChild(feedback);
      request('/api/manager/vision-jobs/' + encodeURIComponent(job.job_id) + '/suggested-edges', 'GET')
        .then(function (data) {
          var payload = data && typeof data === 'object' ? data : { suggested_edges: [] };
          state.suggestedEdgesCache[cacheKey] = payload;
          show(payload);
        })
        .catch(function () {
          feedback.textContent = '附近道路暂时不可用。';
          var retry = document.createElement('button'); retry.type = 'button';
          retry.className = 'outline-button'; retry.textContent = '重试道路查询';
          retry.addEventListener('click', load);
          host.appendChild(retry);
        });
    }
    if (state.suggestedEdgesCache[cacheKey]) show(state.suggestedEdgesCache[cacheKey]);
    else load();
  }

  function pickSuggestedEdge(job, edge, feedback) {
    var lng = Number(edge.snap_lng_gcj);
    var lat = Number(edge.snap_lat_gcj);
    if (!state.map || !Number.isFinite(lng) || !Number.isFinite(lat)) return;
    if (state.sourceJobId !== job.job_id || state.sourceMode !== 'candidate' ||
        !isConfirmedVisionCandidate(job, state.sourceCandidateIndex)) {
      feedback.textContent = '请先确认影像候选，再选择“将此候选转入道路事件”。';
      return;
    }
    var edgeRef = edgeRefFromSnap(edge);
    if (!edgeRef) {
      feedback.textContent = '道路标识不可用，请刷新后重新选择。';
      return;
    }
    feedback.textContent = '';
    clearPickedRoad();
    state.picked = { lng: lng, lat: lat, snap: edge, edgeRef: edgeRef,
      impactPreview: null, bindingDirection: null, confirmed: false };
    state.map.setView([lat, lng], 18);
    var geometry = Array.isArray(edge.geometry_gcj)
      ? edge.geometry_gcj.map(function (point) { return [point[1], point[0]]; }) : [];
    if (geometry.length >= 2) {
      state.preview = L.polyline(geometry, { color: '#d48943', weight: 8, opacity: .85, lineCap: 'round' }).addTo(state.map);
      state.pickFeedbackLayers = state.pickFeedbackLayers.concat(addRoadDirectionEndpoints(geometry, state.map));
    } else {
      state.preview = L.circleMarker([lat, lng], {
        radius: 8, color: '#fff', weight: 2, fillColor: '#d48943', fillOpacity: 1,
      }).addTo(state.map);
    }
    var road = edge.road_name || '未命名道路';
    var length = Number(edge.chain_length_m) ? Math.round(Number(edge.chain_length_m)) + ' 米路段' : '已吸附到一条道路';
    byId('selected-road').textContent = road + ' · 吸附距离 ' + Number(edge.dist_m || 0).toFixed(1) + ' 米 · ' + length;
    byId('selected-road').classList.add('is-set');
    byId('confirm-picked-road').hidden = false;
    byId('clear-picked-road').hidden = false;
    updatePublishState();
    if (byId('road-workspace') && byId('road-workspace').scrollIntoView) {
      byId('road-workspace').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
    refreshImpactPreview();
  }

  function visionJobsInteractionActive(root) {
    if (!root || !document.activeElement) return false;
    if (typeof root.contains !== 'function' || !root.contains(document.activeElement)) return false;
    var active = document.activeElement;
    var tag = String(active.tagName || active.nodeName || '').toUpperCase();
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
    var node = active;
    while (node && node !== root) {
      if (node.classList && typeof node.classList.contains === 'function' &&
          node.classList.contains('candidate-card')) return true;
      var cls = node.className;
      if (typeof cls === 'string' && /(^|\s)vision-review-/.test(cls)) return true;
      node = node.parentNode;
    }
    return false;
  }

  var visionTabStorageKey = 'whu-manager-vision-tab-v1';

  function setVisionTab(tab) {
    var jobsActive = tab === 'jobs';
    if (byId('vision-upload-card')) byId('vision-upload-card').hidden = jobsActive;
    if (byId('vision-jobs')) byId('vision-jobs').hidden = !jobsActive;
    [[byId('vision-tab-upload'), !jobsActive], [byId('vision-tab-jobs'), jobsActive]].forEach(function (pair) {
      if (!pair[0]) return;
      pair[0].classList.toggle('is-active', pair[1]);
      pair[0].setAttribute('aria-selected', pair[1] ? 'true' : 'false');
      pair[0].setAttribute('tabindex', pair[1] ? '0' : '-1');
    });
    try { window.sessionStorage.setItem(visionTabStorageKey, jobsActive ? 'jobs' : 'upload'); } catch (_) {}
  }

  function restoreVisionTab() {
    var saved = '';
    try { saved = window.sessionStorage.getItem(visionTabStorageKey) || ''; } catch (_) {}
    setVisionTab(saved === 'jobs' ? 'jobs' : 'upload');
  }

  function updateVisionJobsCount(jobs) {
    var pending = (jobs || []).filter(function (job) {
      return job && job.status === 'needs_review' && !job.review_status;
    }).length;
    var badge = byId('vision-jobs-count');
    if (!badge) return;
    badge.textContent = pending ? String(pending) : '';
    badge.hidden = !pending;
    var tab = byId('vision-tab-jobs');
    if (tab) tab.setAttribute('aria-label', pending ? '分析结果，' + pending + ' 条待复核' : '分析结果');
  }

  function visionTabKeydown(event) {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    var next = event.currentTarget === byId('vision-tab-jobs') ? 'upload' : 'jobs';
    setVisionTab(next);
    var target = byId(next === 'jobs' ? 'vision-tab-jobs' : 'vision-tab-upload');
    if (target && typeof target.focus === 'function') target.focus();
  }

  async function refreshVisionJobs(force) {
    if (!byId('workspace') || byId('workspace').hidden) return;
    if (!force && playingVisionVideos.size) { visionJobsRefreshDeferred = true; return; }
    var root = byId('vision-jobs');
    if (!force && visionJobsInteractionActive(root)) { visionJobsRefreshDeferred = true; return; }
    try {
      var data = await request('/api/manager/vision-jobs?limit=20', 'GET');
      if (!force && visionJobsInteractionActive(root)) { visionJobsRefreshDeferred = true; return; }
      if (!force && playingVisionVideos.size) { visionJobsRefreshDeferred = true; return; }
      var jobs = (data.jobs || []).filter(function (job) { return !isVisionJobHidden(job.job_id); });
      updateVisionJobsCount(jobs);
      if (force) {
        playingVisionVideos.forEach(function (video) {
          if (typeof video.pause === 'function') video.pause();
        });
        playingVisionVideos.clear();
        visionJobsRefreshDeferred = false;
      }
      var activePreviewJobIds = new Set(jobs.map(function (job) { return String(job.job_id || ''); }));
      visionPreviewStates.forEach(function (_previewState, jobId) {
        if (!activePreviewJobIds.has(jobId)) visionPreviewStates.delete(jobId);
      });
      Object.keys(state.suggestedEdgesCache).forEach(function (key) {
        if (!activePreviewJobIds.has(String(key).split(':')[0])) delete state.suggestedEdgesCache[key];
      });
      if (state.footprintJobId && !activePreviewJobIds.has(String(state.footprintJobId))) clearFootprint();
      var jobScrollTop = root.scrollTop;
      root.replaceChildren();
      if (!jobs.length) {
        var empty = document.createElement('div'); empty.className = 'empty-state';
        empty.textContent = state.legacyDismissedVisionJobs.size
          ? '正在清理旧版标记为已清除的影像记录。'
          : '尚无巡查任务。提交影像后，分析进度和候选都会显示在这里。';
        root.appendChild(empty);
      } else { jobs.forEach(function (job) { root.appendChild(renderVisionJob(job)); }); }
      root.scrollTop = jobScrollTop;
    } catch (error) {
      updateVisionJobsCount([]);
      root.replaceChildren(); var failed = document.createElement('div'); failed.className = 'empty-state';
      failed.textContent = error.message || '视觉任务记录暂时无法读取。'; root.appendChild(failed);
    }
  }

  async function submitVision(event) {
    event.preventDefault();
    if (state.visionUploadBusy) return;
    var trafficTrial = isVisionTrafficTrial();
    var floodTrial = isVisionFloodTrial();
    if (!selectedVisionReady()) {
      message('vision-message', '视觉分析当前尚未就绪，请稍后重试。'); return;
    }
    var file = byId('media-file').files[0];
    if (!file) { message('vision-message', '请先选择一张图片或一段视频。'); return; }
    var video = isVideoFile(file);
    var capturedAt = isVisionTrial() ? null : captureTimeEpoch();
    var purpose = isVisionTrial() ? 'trial' : 'operational';
    var trialMode = trafficTrial ? 'traffic' : floodTrial ? 'flood' : null;
    if (floodTrial && video) { message('vision-message', '公开影像积水识别仅支持图片。'); return; }
    if (capturedAt === null && purpose !== 'trial') {
      message('vision-message', '请填写影像实际拍摄时间。'); return;
    }
    var maxBytes = video ? state.maxVideoBytes : state.maxImageBytes;
    if (file.size > maxBytes) {
      message('vision-message', '文件超过当前上限：' + (video ? '视频 ' : '图片 ') + Math.round(maxBytes / (1024 * 1024)) + ' MB。'); return;
    }
    if (!video && !isImageFile(file)) {
      message('vision-message', '只支持 JPG、PNG、WebP 图片和 MP4、MOV、AVI、WebM 视频。'); return;
    }
    var cameraStabilized = video && !isVisionTrial() && byId('camera-stabilized').checked;
    var captureProvenance = capturedAt === null ? { capture_time_source: 'unknown', capture_timezone: null } : captureTimeProvenance();
    var observationRegions = trafficTrial ? [] : state.observationRegions.slice();
    var trialModels = state.trialCapabilities || {};
    var roadRegion = observationRegions.some(function (region) { return region.kind === 'road_surface'; });
    var automaticFlood = automaticFloodAvailable(file);
    var floodRegion = trialModels.flood && (roadRegion || automaticFlood);
    if (floodTrial && !floodRegion) {
      message('vision-message', '请先圈选需要检查的路面。'); return;
    }
    var button = byId('submit-vision');
    state.visionUploadBusy = true;
    updateVisionSubmitState();
    button.textContent = video ? '正在上传视频…' : '正在提交…';
    try {
      var data;
      if (video) {
        data = await uploadVideoInChunks(file, cameraStabilized, capturedAt, captureProvenance,
          observationRegions, purpose === 'trial' ? null : state.observationSceneId,
          purpose === 'trial' ? null : state.djiCameraPose || null, purpose, trialMode);
      } else {
        var form = new FormData(); form.append('media', file);
        form.append('camera_stabilized', String(cameraStabilized));
        form.append('purpose', purpose);
        if (trialMode) form.append('trial_mode', trialMode);
        if (capturedAt !== null) form.append('captured_at', new Date(capturedAt * 1000).toISOString());
        form.append('capture_time_source', captureProvenance.capture_time_source);
        if (captureProvenance.capture_timezone) form.append('capture_timezone', captureProvenance.capture_timezone);
        form.append('observation_regions', JSON.stringify(observationRegions));
        if (state.observationSceneId && purpose !== 'trial') form.append('scene_id', state.observationSceneId);
        if (state.anchor && purpose !== 'trial') {
          form.append('lng', String(state.anchor.lng));
          form.append('lat', String(state.anchor.lat));
        }
        data = await request('/api/manager/vision-jobs', 'POST', form);
      }
      message('vision-message', '影像任务已入队。分析服务独立运行，不会阻塞路线规划。', true);
      clearSelectedMedia(); setVisionTab('jobs'); refreshVisionJobs();
      state.observationRegions = []; state.currentRegionPoints = []; state.drawingRegion = false;
      state.observationSceneId = null;
      renderObservationRegionList();
      byId('observation-editor').hidden = true;
      var progress = byId('vision-upload-progress');
      if (progress) progress.hidden = true;
    } catch (error) {
      var resumable = video && readPendingVisionUpload();
      message('vision-message', resumable
        ? (error.message || '视频上传中断。') + ' 已保存上传进度，重新选择同一视频即可继续。'
        : error.message || '任务提交失败。');
    }
    finally {
      state.visionUploadBusy = false;
      button.innerHTML = '提交分析任务 <span>→</span>';
      updateVisionSubmitState();
    }
  }

  async function endEvent(id) {
    if (!window.confirm('结束这条管制事件？记录会保留在历史中。')) return;
    try { await request('/api/road-conditions/' + encodeURIComponent(id), 'PATCH', { action: 'end' }); refreshEvents(); }
    catch (error) { window.alert(error.message); }
  }

  async function deleteEvent(id) {
    if (!window.confirm('永久删除这条路段管制记录？删除后无法恢复。')) return;
    try { await request('/api/road-conditions/' + encodeURIComponent(id), 'DELETE'); refreshEvents(); }
    catch (error) { window.alert(error.message); }
  }

  async function submitEvent(event) {
    event.preventDefault();
    if (state.eventPublishBusy) return;
    var timeRange = readEventTimeRange();
    var blocker = publishBlocker(timeRange);
    if (blocker) { updatePublishState(); message('form-message', blocker); return; }
    var fieldConfirmation = byId('field-confirmation').value.trim();
    state.eventPublishBusy = true;
    updatePublishState();
    var button = byId('publish-event'); button.textContent = '正在发布…';
    var body = {
      type: byId('event-type').value,
      action: byId('event-action').value,
      affected_modes: selectedEventModes(),
      direction: byId('event-direction').value,
      name: generatedEventName(),
      description: '',
      lng: state.picked.lng, lat: state.picked.lat,
    };
    if (state.picked.edgeRef) body.edge_ref = state.picked.edgeRef;
    if (body.direction !== 'both' || state.picked.edgeRef) body.binding_token = state.picked.snap.binding_token;
    if (body.action === 'slowdown') body.cost_multiplier = Number(byId('event-cost').value);
    body.start_time = new Date(timeRange.start).toISOString();
    if (timeRange.end !== undefined) body.end_time = new Date(timeRange.end).toISOString();
    if (state.sourceJobId) {
      body.source_vision_job_id = state.sourceJobId;
      body.source_vision_candidate_index = state.sourceCandidateIndex;
      body.field_confirmation = fieldConfirmation;
    }
    try {
      var publication = await request('/api/road-conditions', 'POST', body);
      message('form-message', publication && publication.already_published
        ? '这个影像候选已经关联到路况，没有重复新增事件。'
        : '事件已发布，路线规划会按该路段状态处理；复核提醒到期只通知管理员，不会自动解除道路限制。', true);
      resetEventValidity();
      resetEventModes();
      byId('event-action').value = '';
      clearPickedRoad(); clearVisionSource();
      refreshEvents();
    } catch (error) {
      if (error.code === 'road_binding_changed') {
        Object.keys(state.suggestedEdgesCache).forEach(function (key) {
          if (key.split(':')[0] === state.sourceJobId) delete state.suggestedEdgesCache[key];
        });
        clearPickedRoad();
        refreshVisionJobs(true);
      }
      message('form-message', error.message || '事件发布失败。');
    }
    finally { state.eventPublishBusy = false; button.innerHTML = '发布事件 <span>→</span>'; updatePublishState(); }
  }

  byId('login-form').addEventListener('submit', async function (event) {
    event.preventDefault();
    message('login-message', '正在验证…');
    try {
      var data = await request('/api/admin/login', 'POST', { password: byId('password').value });
      state.csrf = data.csrf_token || '';
      setLoggedIn(data);
    } catch (error) { message('login-message', error.message || '无法登录管理台。'); }
  });
  byId('pick-road').addEventListener('click', function () { setPicking(!(state.picking && state.pickPurpose === 'road'), 'road'); });
  byId('confirm-picked-road').addEventListener('click', function () {
    if (!state.picked) return;
    state.picked.confirmed = true;
    byId('confirm-picked-road').hidden = true;
    message('form-message', '已确认高亮路段，可以填写并发布事件。', true);
    updatePublishState();
  });
  byId('clear-picked-road').addEventListener('click', function () {
    clearPickedRoad();
    message('form-message', '已清除所选路段。');
  });
  byId('retry-direction-preview').addEventListener('click', refreshImpactPreview);
  byId('event-type').addEventListener('change', function () { updatePublishState(); return refreshImpactPreview(); });
  byId('event-action').addEventListener('change', function () { updatePublishState(); return refreshImpactPreview(); });
  byId('event-direction').addEventListener('change', function () {
    if (state.picked) state.picked.bindingDirection = null;
    renderImpactPreview(null);
    updatePublishState();
    return refreshImpactPreview();
  });
  eventModeInputs().forEach(function (input) {
    input.addEventListener('change', function () { updatePublishState(); return refreshImpactPreview(); });
  });
  ['event-start-mode', 'event-duration', 'event-start-date', 'event-start-clock', 'event-end-date', 'event-end-clock'].forEach(function (id) {
    byId(id).addEventListener('input', updatePublishState);
    byId(id).addEventListener('change', updatePublishState);
  });
  byId('event-cost').addEventListener('input', function () { updatePublishState(); return refreshImpactPreview(); });
  byId('field-confirmation').addEventListener('input', updatePublishState);
  byId('clear-vision-source').addEventListener('click', clearVisionSource);
  byId('vision-purpose').addEventListener('change', function () {
    updateVisionPurpose();
    byId('observation-editor').open = !automaticFloodAvailable(byId('media-file').files[0]);
  });
  byId('vision-show-footprint').addEventListener('change', function () {
    if (!this.checked) clearFootprint();
  });
  byId('manager-satellite').addEventListener('change', function () {
    if (!state.map || !state.satelliteLayer) return;
    if (this.checked) state.satelliteLayer.addTo(state.map);
    else state.map.removeLayer(state.satelliteLayer);
  });
  byId('pick-anchor').addEventListener('click', function () { setPicking(true, 'vision'); });
  byId('start-region').addEventListener('click', function () {
    if (!byId('observation-canvas').width) { message('vision-message', '请先选择可读取的图片或视频画面。'); return; }
    state.currentRegionPoints = []; state.drawingRegion = true;
    message('vision-message', '已开始圈选，至少点 3 个顶点后选择“完成区域”。', true);
    drawObservationRegions();
  });
  byId('undo-region-point').addEventListener('click', function () {
    state.currentRegionPoints.pop(); drawObservationRegions();
  });
  byId('finish-region').addEventListener('click', finishObservationRegion);
  byId('save-vision-scene').addEventListener('click', saveVisionScene);
  byId('refresh-vision-scenes').addEventListener('click', refreshVisionScenes);
  byId('load-vision-scene').addEventListener('click', loadVisionScene);
  byId('delete-vision-scene').addEventListener('click', deleteVisionScene);
  byId('clear-regions').addEventListener('click', function () {
    state.observationRegions = []; state.currentRegionPoints = []; state.drawingRegion = false;
    state.observationSceneId = null;
    renderObservationRegionList(); drawObservationRegions();
  });
  byId('observation-canvas').addEventListener('click', function (event) {
    if (!state.drawingRegion) return;
    var bounds = this.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    state.currentRegionPoints.push([
      Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
      Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)),
    ]);
    drawObservationRegions();
  });
  byId('media-file').addEventListener('change', function () {
    clearDjiTrackData();
    var file = byId('media-file').files[0];
    state.captureTimeEdited = false;
    state.captureTimeAutoValue = '';
    state.djiSubtitleReadId += 1;
    renderSelectedMedia(file);
    state.observationSceneId = null; state.frameSignature = null;
    state.observationRegions = []; state.currentRegionPoints = []; state.drawingRegion = false;
    var pending = readPendingVisionUpload();
    if (fileMatchesPending(file, pending) && pending.captured_at) {
      byId('captured-at').value = localDateTimeValue(Number(pending.captured_at));
    } else {
      byId('captured-at').value = '';
      if (!file) {
        state.anchor = null;
        byId('selected-anchor').textContent = '尚未标注影像区域';
        byId('selected-anchor').classList.remove('is-set');
      }
    }
    renderObservationRegionList();
    showObservationMedia(file);
    byId('camera-stabilized').disabled = !isVideoFile(file);
    if (!isVideoFile(file)) byId('camera-stabilized').checked = false;
    restorePendingVisionSettings(file);
    var subtitleRead = readDjiSubtitle();
    updateVisionSubmitState();
    updateVisionGuidance();
    return subtitleRead;
  });
  byId('pick-dji-subtitle').addEventListener('click', function () {
    byId('dji-subtitle-file').click();
  });
  byId('dji-subtitle-file').addEventListener('change', function () {
    clearDjiTrackData();
    clearDjiAutoCaptureTime();
    state.djiSubtitleFile = byId('dji-subtitle-file').files[0] || null;
    state.djiSubtitleReadId += 1;
    var reading = readDjiSubtitle();
    byId('dji-subtitle-file').value = '';
    return reading;
  });
  byId('show-dji-track').addEventListener('click', toggleDjiTrackPreview);
  byId('observation-video').addEventListener('timeupdate', updateDjiPlaybackMarker);
  byId('captured-at').addEventListener('input', function () {
    state.captureTimeEdited = true;
  });
  byId('vision-form').addEventListener('submit', submitVision);
  byId('vision-tab-upload').addEventListener('click', function () { setVisionTab('upload'); });
  byId('vision-tab-jobs').addEventListener('click', function () { setVisionTab('jobs'); });
  byId('vision-tab-upload').addEventListener('keydown', visionTabKeydown);
  byId('vision-tab-jobs').addEventListener('keydown', visionTabKeydown);
  // ===== 线索复核 =====
  var CLUE_KIND_LABELS = {
    official_notice: '官方通知', management_registry: '校园管理登记',
    web: '网页检索', vision: '现场影像', ugc_report: '用户现场上报',
  };
  var CLUE_STATUS_LABELS = {
    pending: '待复核', reviewing: '复核中', adopted: '已采纳', rejected: '已驳回', expired: '已过期',
  };
  var CLUE_EVENT_TYPES = [
    ['', '请选择实际影响类型'], ['construction', '施工'], ['event', '活动或人流密集'],
    ['closure', '道路封闭'], ['flooding', '积水'], ['accident', '事故或临时障碍'],
  ];

  function clueKindLabel(kind) { return CLUE_KIND_LABELS[kind] || kind || '未知来源'; }
  function clueStatusLabel(status) { return CLUE_STATUS_LABELS[status] || status || '未知状态'; }
  function clueShortId(id) { return String(id || '').slice(0, 8); }
  function formatClueTime(value) {
    if (!value) return '未指定';
    var date = new Date(value);
    if (!Number.isFinite(date.getTime())) return '时间未知';
    return formatBeijingDateTime(date, false);
  }
  function clueInputDate(value) {
    var date = value ? new Date(value) : new Date();
    if (!Number.isFinite(date.getTime())) return '';
    return new Date(date.getTime() + 8 * 3600000).toISOString().slice(0, 16);
  }
  function clueInputToIso(value) {
    var text = String(value || '').trim();
    if (!text) return null;
    if (text.length === 16) text += ':00';
    var milliseconds = Date.parse(text + '+08:00');
    return Number.isFinite(milliseconds) ? new Date(milliseconds).toISOString() : null;
  }
  function clueEdgeKey(candidate) {
    if (!candidate) return '';
    var u = Number(candidate.u), v = Number(candidate.v);
    return Math.min(u, v) + ':' + Math.max(u, v) + ':' + Number(candidate.key || 0);
  }
  function clueEmptyState(text, retry) {
    var node = document.createElement('div');
    node.className = 'empty-state';
    node.textContent = text;
    if (retry) {
      node.appendChild(document.createElement('br'));
      var button = document.createElement('button');
      button.type = 'button'; button.className = 'outline-button'; button.textContent = '重试';
      button.addEventListener('click', retry);
      node.appendChild(button);
    }
    return node;
  }
  function clueSearchable(row) {
    var values = [row.clue_id, row.summary, row.source_label, row.draft && row.draft.place,
      row.draft && row.draft.road_hint];
    (row.edge_candidates || []).forEach(function (candidate) { values.push(candidate.road_name); });
    return values.filter(Boolean).join(' ').toLocaleLowerCase();
  }
  function renderClueSourceCatalog(sources) {
    var node = byId('clue-source-catalog');
    if (!node) return;
    var enabled = (sources || []).filter(function (item) { return item.enabled; });
    var disabled = (sources || []).filter(function (item) { return !item.enabled; });
    var text = '已接入：' + (enabled.map(function (item) {
      return item.label + '（' + item.trust_level + ' 级）';
    }).join('、') || '无') + '。';
    if (disabled.length) {
      text += ' 尚未接入：' + disabled.map(function (item) { return item.label; }).join('、')
        + '；系统不会返回这些来源的抓取结果。';
    }
    node.textContent = text;
  }
  function renderClueRow(row) {
    var card = document.createElement('article');
    card.className = 'clue-row' + (row.clue_id === state.selectedClueId ? ' is-selected' : '');
    card.tabIndex = 0;
    card.setAttribute('role', 'button');
    card.setAttribute('aria-label', '查看线索 ' + row.clue_id);
    function open() { openClueDetail(row.clue_id); }
    card.addEventListener('click', open);
    card.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open(); }
    });
    var head = document.createElement('div'); head.className = 'clue-row-head';
    var status = document.createElement('span');
    status.className = 'event-status clue-status-' + row.status;
    status.textContent = clueStatusLabel(row.status);
    head.appendChild(status);
    var kind = document.createElement('span'); kind.className = 'clue-kind';
    kind.textContent = row.source_label || clueKindLabel(row.kind);
    head.appendChild(kind);
    var id = document.createElement('span'); id.className = 'clue-id';
    id.textContent = 'clue ' + clueShortId(row.clue_id);
    head.appendChild(id);
    card.appendChild(head);
    var summary = document.createElement('div'); summary.className = 'clue-summary';
    summary.textContent = row.summary || '无摘要';
    card.appendChild(summary);
    var meta = document.createElement('div'); meta.className = 'clue-meta';
    var parts = [];
    if (row.confidence != null && Number.isFinite(Number(row.confidence))) {
      parts.push('置信度 ' + Math.round(Number(row.confidence) * 100) + '%');
    }
    parts.push('发布 ' + formatClueTime(row.reported_at || row.created_at));
    if (row.valid_to) parts.push('有效至 ' + formatClueTime(row.valid_to));
    parts.push((row.candidate_count || 0) + ' 个候选路段');
    if (row.condition_ids && row.condition_ids.length) parts.push('事件 ' + row.condition_ids.join('、'));
    meta.textContent = parts.join(' · ');
    card.appendChild(meta);
    if (row.duplicate_of) {
      var duplicate = document.createElement('div'); duplicate.className = 'clue-duplicate';
      duplicate.textContent = '可能与线索 ' + clueShortId(row.duplicate_of) + ' 重复，请人工判断';
      card.appendChild(duplicate);
    }
    return card;
  }
  function renderClueList() {
    var list = byId('clue-list');
    if (!list) return;
    var query = String(byId('clue-search').value || '').trim().toLocaleLowerCase();
    var status = byId('clue-status-filter').value || 'all';
    var kind = byId('clue-kind-filter').value || 'all';
    var items = (state.clues || []).filter(function (row) {
      if (kind !== 'all' && row.kind !== kind) return false;
      if (status === 'unverified') {
        if (row.status !== 'pending' && row.status !== 'reviewing') return false;
      } else if (status !== 'all' && row.status !== status) {
        return false;
      }
      if (query && clueSearchable(row).indexOf(query) < 0) return false;
      return true;
    });
    list.replaceChildren();
    if (!state.clues.length) {
      list.appendChild(clueEmptyState('目前没有线索记录。可在上方登记官方通知、校园管理登记、网页结果或现场上报。'));
      return;
    }
    if (!items.length) {
      list.appendChild(clueEmptyState('没有符合筛选条件的线索，试试清除筛选。'));
      return;
    }
    items.forEach(function (row) { list.appendChild(renderClueRow(row)); });
  }
  async function refreshClues() {
    var list = byId('clue-list');
    if (!list) return;
    if (!state.clues.length) list.replaceChildren(clueEmptyState('正在读取线索…'));
    try {
      var data = await request('/api/manager/clues', 'GET');
      state.clues = data.clues || [];
      renderClueSourceCatalog(data.sources || []);
      renderClueList();
      if (state.cluePendingOpen) {
        var pending = state.cluePendingOpen;
        state.cluePendingOpen = '';
        openClueDetail(pending);
      }
    } catch (error) {
      list.replaceChildren(clueEmptyState(error.message || '线索列表暂时无法读取。', refreshClues));
    }
  }
  async function openClueDetail(clueId) {
    if (!clueId) return;
    state.selectedClueId = clueId;
    state.clueSelectedCandidate = -1;
    state.clueBinding = null;
    state.cluePickingCandidate = false;
    renderClueList();
    var panel = byId('clue-detail');
    panel.replaceChildren(clueEmptyState('正在读取线索详情…'));
    try {
      var data = await request('/api/manager/clues/' + encodeURIComponent(clueId), 'GET');
      if (state.selectedClueId !== clueId) return;
      state.clueDetail = data.clue;
      renderClueDetail(data.clue);
    } catch (error) {
      panel.replaceChildren(clueEmptyState(error.message || '线索详情暂时无法读取。', function () {
        openClueDetail(clueId);
      }));
    }
  }
  function clueField(labelText, node) {
    var label = document.createElement('label');
    label.textContent = labelText;
    label.appendChild(node);
    return label;
  }
  function clueFormSelect(options, value) {
    var select = document.createElement('select');
    options.forEach(function (pair) {
      var option = document.createElement('option');
      option.value = pair[0]; option.textContent = pair[1];
      select.appendChild(option);
    });
    select.value = value;
    return select;
  }
  function renderClueDetail(row) {
    if (state.clueMap) {
      try { state.clueMap.remove(); } catch (_) {}
      state.clueMap = null;
      state.clueMapLayers = null;
    }
    state.clueDetail = row;
    var panel = byId('clue-detail');
    panel.replaceChildren();
    var head = document.createElement('div'); head.className = 'clue-detail-head';
    var title = document.createElement('h3'); title.textContent = row.summary || '线索详情';
    var status = document.createElement('span');
    status.className = 'event-status clue-status-' + row.status;
    status.textContent = clueStatusLabel(row.status);
    head.append(title, status);
    panel.appendChild(head);
    var meta = document.createElement('p'); meta.className = 'clue-meta';
    meta.textContent = (row.source_label || clueKindLabel(row.kind)) + ' · 可信度 ' + (row.trust_level || '-')
      + ' 级' + (row.confidence != null ? ' · 模型置信度 ' + Math.round(Number(row.confidence) * 100) + '%' : '')
      + ' · 登记于 ' + formatClueTime(row.created_at);
    panel.appendChild(meta);
    var idLine = document.createElement('p'); idLine.className = 'clue-id-line';
    idLine.id = 'clue-detail-id';
    idLine.dataset.clueId = row.clue_id;
    idLine.textContent = '线索编号：' + row.clue_id;
    var copy = document.createElement('button');
    copy.type = 'button'; copy.className = 'quiet-button'; copy.textContent = '复制';
    copy.addEventListener('click', function () {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(row.clue_id).then(function () {
          message('clue-review-message', '线索编号已复制。', true);
        });
      }
    });
    idLine.appendChild(copy);
    panel.appendChild(idLine);
    if (row.duplicate_of) {
      var duplicate = document.createElement('p'); duplicate.className = 'clue-duplicate';
      duplicate.textContent = '系统判断可能与线索 ' + row.duplicate_of + ' 重复；是否合并由复核人决定。';
      panel.appendChild(duplicate);
    }
    var detailBody = document.createElement('div'); detailBody.className = 'clue-detail-body';
    var detailLeft = document.createElement('div'); detailLeft.className = 'clue-detail-left';
    var detailRight = document.createElement('div'); detailRight.className = 'clue-detail-right';
    detailBody.append(detailLeft, detailRight);
    panel.appendChild(detailBody);

    var evidence = document.createElement('section'); evidence.className = 'clue-evidence';
    var evidenceTitle = document.createElement('h4'); evidenceTitle.textContent = '原始证据';
    evidence.appendChild(evidenceTitle);
    if (Array.isArray(row.source_tags) && row.source_tags.indexOf('local_onsite_ocr') >= 0) {
      var ocrNote = document.createElement('p'); ocrNote.className = 'vision-job-meta';
      ocrNote.textContent = '以下文字由现场图片本地识读生成，仅作核对草稿，请逐字对照原图。';
      evidence.appendChild(ocrNote);
    }
    if (row.raw_text) {
      var pre = document.createElement('pre'); pre.className = 'clue-raw-text'; pre.textContent = row.raw_text;
      evidence.appendChild(pre);
    } else {
      var none = document.createElement('p'); none.className = 'clue-meta';
      none.textContent = '没有保存原文；请结合影像或来源链接核对。';
      evidence.appendChild(none);
    }
    if (row.source_url) {
      var link = document.createElement('a');
      link.href = row.source_url; link.target = '_blank'; link.rel = 'noopener';
      link.textContent = '打开来源网页';
      evidence.appendChild(link);
    }
    if (row.media_ref) {
      var media = document.createElement('p'); media.className = 'clue-meta';
      media.textContent = '媒体：' + row.media_ref;
      evidence.appendChild(media);
      var isImageRef = row.kind === 'vision' ||
        row.media_ref.indexOf('/api/manager/clue-media/') === 0 ||
        /^(https?:)?\/\//i.test(row.media_ref);
      if (isImageRef) {
        var preview = document.createElement('img');
        preview.className = 'clue-media-preview'; preview.alt = '线索媒体预览'; preview.src = row.media_ref;
        preview.addEventListener('error', function () {
          preview.replaceWith(clueEmptyState('媒体预览暂时无法加载，请打开来源链接核对。'));
        });
        evidence.appendChild(preview);
      }
    }
    detailLeft.appendChild(evidence);

    var candidates = Array.isArray(row.edge_candidates) ? row.edge_candidates : [];
    var candidateSection = document.createElement('section'); candidateSection.className = 'clue-candidates';
    var candidateTitle = document.createElement('h4');
    candidateTitle.textContent = '候选路段（选中后在地图上高亮并重新核对吸附）';
    candidateSection.appendChild(candidateTitle);
    var candidateList = document.createElement('div');
    candidateList.className = 'clue-candidate-list'; candidateList.id = 'clue-candidate-list';
    if (!candidates.length) {
      var noCandidate = document.createElement('p'); noCandidate.className = 'clue-meta';
      noCandidate.textContent = '还没有可核验的候选路段。请在地图上选路补充，或驳回该线索。';
      candidateList.appendChild(noCandidate);
    }
    candidates.forEach(function (candidate, index) {
      var label = document.createElement('label');
      label.className = 'clue-candidate'; label.dataset.index = String(index);
      var radio = document.createElement('input');
      radio.type = 'radio'; radio.name = 'clue-candidate'; radio.value = String(index);
      radio.addEventListener('change', function () { selectClueCandidate(index); });
      var copyText = document.createElement('span');
      var name = document.createElement('strong');
      name.textContent = candidate.road_name || '未命名道路';
      var detail = document.createElement('small');
      detail.textContent = '吸附 ' + Number(candidate.distance_m || 0).toFixed(1) + ' 米 · '
        + (candidate.chain_length_m ? Math.round(candidate.chain_length_m) + ' 米路段' : '单条边');
      copyText.append(name, document.createElement('br'), detail);
      label.append(radio, copyText);
      candidateList.appendChild(label);
    });
    candidateSection.appendChild(candidateList);
    var mapNode = document.createElement('div');
    mapNode.id = 'clue-map'; mapNode.className = 'clue-map';
    candidateSection.appendChild(mapNode);
    var addButton = document.createElement('button');
    addButton.type = 'button'; addButton.id = 'clue-add-candidate'; addButton.className = 'outline-button';
    addButton.textContent = state.cluePickingCandidate ? '取消地图选路' : '在地图补充候选路段';
    addButton.addEventListener('click', toggleClueCandidatePicking);
    candidateSection.appendChild(addButton);
    detailRight.appendChild(candidateSection);

    var editable = row.status === 'pending' || row.status === 'reviewing';
    var draft = row.draft || {};
    var formSection = document.createElement('section'); formSection.className = 'clue-form';
    var formTitle = document.createElement('h4'); formTitle.textContent = '复核与采纳';
    formSection.appendChild(formTitle);
    var grid = document.createElement('div'); grid.className = 'clue-form-grid';
    var summaryInput = document.createElement('input');
    summaryInput.maxLength = 60; summaryInput.value = row.summary || ''; summaryInput.id = 'clue-summary';
    var typeSelect = clueFormSelect(CLUE_EVENT_TYPES, draft.event_type || '');
    typeSelect.id = 'clue-event-type';
    var nameInput = document.createElement('input');
    nameInput.maxLength = 30; nameInput.value = draft.name || ''; nameInput.id = 'clue-event-name';
    var descriptionInput = document.createElement('textarea');
    descriptionInput.maxLength = 200; descriptionInput.rows = 2; descriptionInput.value = draft.description || '';
    descriptionInput.id = 'clue-event-description';
    var directionSelect = clueFormSelect(
      [['both', '双向'], ['forward', '仅 A → B'], ['reverse', '仅 B → A']],
      draft.direction || 'both'
    );
    directionSelect.id = 'clue-direction';
    var actionSelect = clueFormSelect(
      [['', '请选择提示、缓行或禁止通行'], ['notice', '提示，不改变路线'],
       ['slowdown', '缓行，增加时间成本'], ['closure', '禁止通行，规划时绕开']],
      draft.action || ''
    );
    actionSelect.id = 'clue-action';
    var modesWrap = document.createElement('fieldset');
    modesWrap.className = 'clue-mode-fieldset';
    var modesLegend = document.createElement('legend'); modesLegend.textContent = '受影响的出行方式';
    modesWrap.appendChild(modesLegend);
    var modeValues = draft.affected_modes && draft.affected_modes.length
      ? draft.affected_modes : (draft.blocked_modes && draft.blocked_modes.length ? draft.blocked_modes : []);
    var modeInputs = {};
    [['walk', '步行'], ['bike', '骑行'], ['drive', '驾车']].forEach(function (pair) {
      var label = document.createElement('label');
      var input = document.createElement('input');
      input.type = 'checkbox'; input.value = pair[0]; input.checked = modeValues.indexOf(pair[0]) >= 0;
      input.id = 'clue-mode-' + pair[0];
      input.addEventListener('change', function () { updateClueAdoptState(); });
      modeInputs[pair[0]] = input;
      label.append(input, document.createTextNode(' ' + pair[1]));
      modesWrap.appendChild(label);
    });
    var costInput = document.createElement('input');
    costInput.type = 'number'; costInput.min = '1'; costInput.max = '5'; costInput.step = '0.1';
    costInput.value = draft.cost_multiplier || 1.5; costInput.id = 'clue-cost';
    var costWrap = clueField('缓行成本倍数', costInput);
    var startInput = document.createElement('input');
    startInput.type = 'datetime-local'; startInput.step = '60'; startInput.id = 'clue-start';
    startInput.value = clueInputDate(row.valid_from || new Date().toISOString());
    var endInput = document.createElement('input');
    endInput.type = 'datetime-local'; endInput.step = '60'; endInput.id = 'clue-end';
    endInput.value = clueInputDate(row.valid_to || new Date(Date.now() + 2 * 3600 * 1000).toISOString());
    var noteInput = document.createElement('textarea');
    noteInput.maxLength = 300; noteInput.rows = 2; noteInput.value = row.review_note || '';
    noteInput.id = 'clue-review-note';
    noteInput.placeholder = '写明查看了哪些原始证据、道路和时间如何核对（至少 8 字）';
    var mergeSelect = document.createElement('select');
    mergeSelect.multiple = true; mergeSelect.id = 'clue-merge-ids';
    var mergeWrap = clueField('合并同路段线索（可选）', mergeSelect);
    mergeWrap.id = 'clue-merge-wrap'; mergeWrap.hidden = true;
    var rejectReason = document.createElement('textarea');
    rejectReason.rows = 2; rejectReason.maxLength = 1000; rejectReason.id = 'clue-reject-reason';
    rejectReason.placeholder = '驳回依据（例如：通知已撤销、道路不符、时间已过）';
    var rejectWrap = clueField('驳回依据', rejectReason);

    grid.append(
      clueField('摘要', summaryInput),
      clueField('事件类型', typeSelect),
      clueField('事件名称', nameInput),
      clueField('现场说明', descriptionInput),
      clueField('影响方向', directionSelect),
      clueField('对路线的处理方式', actionSelect),
      modesWrap,
      costWrap,
      clueField('开始生效（北京时间）', startInput),
      clueField('结束时间（北京时间）', endInput),
      clueField('复核依据', noteInput),
      mergeWrap
    );
    formSection.appendChild(grid);
    if (editable) formSection.appendChild(rejectWrap);
    var formMessage = document.createElement('p');
    formMessage.className = 'form-message'; formMessage.id = 'clue-review-message'; formMessage.setAttribute('role', 'status');
    formSection.appendChild(formMessage);
    var actions = document.createElement('div'); actions.className = 'clue-actions';
    var startReviewButton = null;
    if (row.status === 'pending') {
      startReviewButton = document.createElement('button');
      startReviewButton.type = 'button'; startReviewButton.className = 'outline-button';
      startReviewButton.id = 'clue-start-review';
      startReviewButton.textContent = '开始复核';
      startReviewButton.addEventListener('click', startClueReview);
      actions.appendChild(startReviewButton);
    }
    var saveButton = document.createElement('button');
    saveButton.type = 'button'; saveButton.className = 'outline-button'; saveButton.textContent = '保存草稿';
    saveButton.id = 'clue-save';
    saveButton.addEventListener('click', saveClueDraft);
    var adoptButton = document.createElement('button');
    adoptButton.type = 'button'; adoptButton.className = 'primary-button'; adoptButton.id = 'clue-adopt';
    adoptButton.innerHTML = '采纳并发布事件 <span>→</span>';
    adoptButton.addEventListener('click', adoptClue);
    var rejectButton = document.createElement('button');
    rejectButton.type = 'button'; rejectButton.className = 'quiet-button'; rejectButton.textContent = '驳回线索';
    rejectButton.id = 'clue-reject';
    rejectButton.addEventListener('click', rejectClue);
    actions.append(saveButton, adoptButton);
    if (editable) actions.appendChild(rejectButton);
    formSection.appendChild(actions);
    if (!editable) {
      [summaryInput, typeSelect, nameInput, descriptionInput, directionSelect, actionSelect,
        costInput, startInput, endInput, noteInput, mergeSelect, rejectReason].forEach(function (control) {
        control.disabled = true;
      });
      Object.keys(modeInputs).forEach(function (key) { modeInputs[key].disabled = true; });
    }
    if (row.status === 'adopted') {
      var adopted = document.createElement('p'); adopted.className = 'clue-adopted-note';
      adopted.textContent = '已采纳为事件：' + (row.condition_ids || []).join('、')
        + '。路线使用以事件记录为准。';
      formSection.appendChild(adopted);
      var history = document.createElement('button');
      history.type = 'button'; history.className = 'outline-button'; history.textContent = '查看事件记录';
      history.addEventListener('click', function () { selectWorkspace('event-history', true); });
      formSection.appendChild(history);
    } else if (row.status === 'rejected' || row.status === 'expired') {
      var ended = document.createElement('p'); ended.className = 'clue-meta';
      ended.textContent = clueStatusLabel(row.status) + (row.review_note ? '：' + row.review_note : '');
      formSection.appendChild(ended);
    }
    detailRight.appendChild(formSection);

    state.clueForm = {
      summary: summaryInput, type: typeSelect, name: nameInput, description: descriptionInput,
      direction: directionSelect, action: actionSelect, modes: modeInputs, cost: costInput,
      costWrap: costWrap, start: startInput, end: endInput, note: noteInput, merge: mergeSelect,
      mergeWrap: mergeWrap, rejectReason: rejectReason, message: formMessage,
      adopt: adoptButton, save: saveButton, startReview: startReviewButton,
    };
    [summaryInput, nameInput, descriptionInput, startInput, endInput, noteInput].forEach(function (control) {
      control.addEventListener('input', updateClueAdoptState);
    });
    [typeSelect, directionSelect, actionSelect].forEach(function (control) {
      control.addEventListener('change', function () {
        updateClueActionVisibility();
        refreshClueMergeOptions();
        if (directionSelect === control && state.clueSelectedCandidate >= 0) prepareClueBinding();
        updateClueAdoptState();
      });
    });
    mergeSelect.addEventListener('change', function () {
      state.clueMergeIds = new Set(Array.prototype.map.call(mergeSelect.selectedOptions || [], function (option) {
        return option.value;
      }));
    });
    state.clueMergeIds = new Set();
    updateClueActionVisibility();
    ensureClueMap(row);
    updateClueAdoptState();
    if (editable && candidates.length) selectClueCandidate(0);
  }
  function clueSelectedModes() {
    var form = state.clueForm;
    if (!form) return [];
    return ['walk', 'bike', 'drive'].filter(function (mode) {
      return form.modes[mode] && form.modes[mode].checked;
    });
  }
  function updateClueActionVisibility() {
    var form = state.clueForm;
    if (!form || !form.costWrap) return;
    form.costWrap.hidden = form.action.value !== 'slowdown';
  }
  function updateClueAdoptState() {
    var row = state.clueDetail, form = state.clueForm;
    if (!row || !form || !form.adopt) return;
    var editable = row.status === 'pending' || row.status === 'reviewing';
    var modes = clueSelectedModes();
    var note = form.note.value.trim();
    var endValue = form.end.value;
    var canAdopt = editable && row.status === 'reviewing' && !!state.clueBinding
      && state.clueBinding.candidateIndex === state.clueSelectedCandidate
      && note.length >= 8 && note.length <= 300
      && !!form.type.value && !!form.action.value && modes.length > 0
      && !!endValue && !state.clueBusy;
    form.adopt.disabled = !canAdopt;
    if (form.save) form.save.disabled = !editable || state.clueBusy;
    if (form.startReview) form.startReview.disabled = state.clueBusy;
    if (!editable) return;
    var hints = [];
    if (row.status === 'pending') hints.push('请先点击“开始复核”。');
    if (!state.clueBinding) hints.push('请选择候选路段并等待道路绑定核对完成。');
    if (note.length < 8) hints.push('请填写至少 8 个字的复核依据。');
    if (!form.type.value) hints.push('请选择事件类型。');
    if (!form.action.value) hints.push('请选择对路线的处理方式。');
    if (!modes.length) hints.push('请至少选择一种受影响出行方式。');
    if (!endValue) hints.push('请设置结束时间。');
    if (hints.length) message('clue-review-message', hints[0]);
  }
  function refreshClueMergeOptions() {
    var row = state.clueDetail, form = state.clueForm;
    if (!row || !form || !form.merge) return;
    var select = form.merge;
    select.replaceChildren();
    var selected = state.clueSelectedCandidate >= 0
      ? (row.edge_candidates || [])[state.clueSelectedCandidate] : null;
    var primaryType = form.type.value || (row.draft && row.draft.event_type) || '';
    (state.clues || []).forEach(function (other) {
      if (other.clue_id === row.clue_id || other.status !== 'reviewing') return;
      if (primaryType && other.draft && other.draft.event_type && other.draft.event_type !== primaryType) return;
      if (selected) {
        var key = clueEdgeKey(selected);
        var shared = (other.edge_candidates || []).some(function (candidate) {
          return clueEdgeKey(candidate) === key;
        });
        if (!shared) return;
      }
      var option = document.createElement('option');
      option.value = other.clue_id;
      option.textContent = clueShortId(other.clue_id) + ' · ' + (other.summary || '无摘要');
      select.appendChild(option);
    });
    form.mergeWrap.hidden = !select.options.length;
  }
  function ensureClueMap(row) {
    var node = byId('clue-map');
    if (!node || !window.L) return;
    state.clueMap = L.map('clue-map', { zoomControl: true, preferCanvas: true })
      .setView([30.5352, 114.363], 16);
    L.tileLayer('https://webrd0{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}', {
      subdomains: ['1', '2', '3', '4'], maxZoom: 18,
      attribution: '© <a href="https://ditu.amap.com/" target="_blank" rel="noopener">高德地图</a>',
    }).addTo(state.clueMap);
    state.clueMapLayers = L.layerGroup().addTo(state.clueMap);
    state.clueMap.on('click', handleClueMapClick);
    window.setTimeout(function () { if (state.clueMap) state.clueMap.invalidateSize(); }, 60);
    renderClueMap(row);
  }
  function renderClueMap(row) {
    if (!state.clueMap || !state.clueMapLayers) return;
    state.clueMapLayers.clearLayers();
    var bounds = [];
    (row.edge_candidates || []).forEach(function (candidate, index) {
      var selected = index === state.clueSelectedCandidate;
      var geometry = (candidate.geometry_gcj || []).map(function (point) { return [point[1], point[0]]; });
      if (geometry.length >= 2) {
        L.polyline(geometry, {
          color: selected ? '#d48943' : '#9da79c', weight: selected ? 6 : 3,
          opacity: selected ? 0.95 : 0.7,
        }).addTo(state.clueMapLayers);
        bounds = bounds.concat(geometry);
      }
      if (candidate.snap_lat_gcj != null && candidate.snap_lng_gcj != null) {
        L.circleMarker([candidate.snap_lat_gcj, candidate.snap_lng_gcj], {
          radius: selected ? 8 : 5, color: '#fff', weight: 2,
          fillColor: selected ? '#d48943' : '#365f50', fillOpacity: 1,
        }).addTo(state.clueMapLayers);
        bounds.push([candidate.snap_lat_gcj, candidate.snap_lng_gcj]);
      }
    });
    if (bounds.length) state.clueMap.fitBounds(bounds, { padding: [24, 24], maxZoom: 18 });
  }
  function toggleClueCandidatePicking() {
    state.cluePickingCandidate = !state.cluePickingCandidate;
    var button = byId('clue-add-candidate');
    if (button) button.textContent = state.cluePickingCandidate ? '取消地图选路' : '在地图补充候选路段';
    message('clue-review-message', state.cluePickingCandidate
      ? '请在地图上点击要补充的道路。' : '已取消地图选路。');
  }
  async function handleClueMapClick(event) {
    if (!state.cluePickingCandidate || !state.selectedClueId || state.clueBusy) return;
    state.cluePickingCandidate = false;
    var clueId = state.selectedClueId;
    message('clue-review-message', '正在核对点击位置与路网…');
    try {
      var data = await request('/api/manager/clues/' + encodeURIComponent(clueId), 'PATCH', {
        candidate_point: { lng: event.latlng.lng, lat: event.latlng.lat },
      });
      if (state.selectedClueId !== clueId) return;
      state.clueDetail = data.clue;
      renderClueDetail(data.clue);
      refreshClues();
    } catch (error) {
      message('clue-review-message', error.message || '补充候选路段失败，请重试。');
    }
  }
  function selectClueCandidate(index) {
    var row = state.clueDetail;
    if (!row) return;
    state.clueSelectedCandidate = index;
    var list = byId('clue-candidate-list');
    if (list) {
      Array.prototype.forEach.call(list.querySelectorAll('.clue-candidate'), function (node) {
        var isSelected = Number(node.dataset.index) === index;
        node.classList.toggle('is-selected', isSelected);
        var radio = node.querySelector('input');
        if (radio) radio.checked = isSelected;
      });
    }
    renderClueMap(row);
    refreshClueMergeOptions();
    prepareClueBinding();
  }
  async function prepareClueBinding() {
    var row = state.clueDetail, form = state.clueForm;
    var index = state.clueSelectedCandidate;
    if (!row || !form || index < 0) {
      state.clueBinding = null;
      updateClueAdoptState();
      return;
    }
    var candidate = (row.edge_candidates || [])[index];
    if (!candidate) {
      state.clueBinding = null;
      updateClueAdoptState();
      return;
    }
    var lng = candidate.snap_lng_gcj, lat = candidate.snap_lat_gcj;
    if (lng == null || lat == null) {
      if (row.location) { lng = row.location.lng; lat = row.location.lat; }
      else if (candidate.geometry_gcj && candidate.geometry_gcj.length) {
        lng = candidate.geometry_gcj[0][0]; lat = candidate.geometry_gcj[0][1];
      }
    }
    if (lng == null || lat == null) {
      state.clueBinding = null;
      message('clue-review-message', '该候选路段缺少可核验位置，请在地图上补充候选。');
      updateClueAdoptState();
      return;
    }
    var direction = form.direction.value || 'both';
    message('clue-review-message', '正在核对道路绑定…');
    try {
      var params = new URLSearchParams({
        lng: String(lng), lat: String(lat),
        u: String(candidate.u), v: String(candidate.v), key: String(candidate.key),
        direction: direction,
      });
      var data = await request('/api/road-conditions/snap?' + params.toString(), 'GET');
      if (state.selectedClueId !== row.clue_id || state.clueSelectedCandidate !== index) return;
      state.clueBinding = {
        snap: data.snap, token: data.snap.binding_token,
        direction: direction, candidateIndex: index,
      };
      updateClueAdoptState();
      message('clue-review-message', '道路绑定已核对：' + (data.snap.road_name || '未命名道路')
        + ' · 吸附 ' + Number(data.snap.dist_m || 0).toFixed(1) + ' 米', true);
    } catch (error) {
      state.clueBinding = null;
      message('clue-review-message', error.message || '道路绑定核对失败，请重新选择候选路段。');
      updateClueAdoptState();
    }
  }
  async function startClueReview() {
    if (state.clueBusy || !state.clueDetail) return;
    state.clueBusy = true;
    updateClueAdoptState();
    try {
      var data = await request(
        '/api/manager/clues/' + encodeURIComponent(state.clueDetail.clue_id), 'PATCH',
        { status: 'reviewing' }
      );
      state.clueBusy = false;
      state.clueDetail = data.clue;
      renderClueDetail(data.clue);
      refreshClues();
    } catch (error) {
      state.clueBusy = false;
      message('clue-review-message', error.message || '开始复核失败，请重试。');
      updateClueAdoptState();
    }
  }
  async function saveClueDraft() {
    var row = state.clueDetail, form = state.clueForm;
    if (!row || !form || state.clueBusy) return;
    var draft = Object.assign({}, row.draft || {});
    draft.event_type = form.type.value;
    draft.name = form.name.value.trim();
    draft.description = form.description.value.trim();
    draft.direction = form.direction.value;
    draft.action = form.action.value;
    draft.affected_modes = clueSelectedModes();
    draft.blocked_modes = form.action.value ? [] : clueSelectedModes();
    draft.cost_multiplier = form.action.value === 'slowdown' ? Number(form.cost.value) : null;
    state.clueBusy = true;
    updateClueAdoptState();
    try {
      var data = await request('/api/manager/clues/' + encodeURIComponent(row.clue_id), 'PATCH', {
        summary: form.summary.value.trim(),
        draft: draft,
        valid_from: clueInputToIso(form.start.value),
        valid_to: clueInputToIso(form.end.value),
        review_note: form.note.value.trim(),
      });
      state.clueBusy = false;
      state.clueDetail = data.clue;
      renderClueDetail(data.clue);
      refreshClues();
      message('clue-review-message', '草稿已保存。', true);
    } catch (error) {
      state.clueBusy = false;
      message('clue-review-message', error.message || '保存失败，请重试。');
      updateClueAdoptState();
    }
  }
  async function adoptClue() {
    var row = state.clueDetail, form = state.clueForm;
    if (!row || !form || state.clueBusy) return;
    if (!state.clueBinding) {
      message('clue-review-message', '请先选择候选路段并等待道路绑定核对完成。');
      return;
    }
    var modes = clueSelectedModes();
    var note = form.note.value.trim();
    var payload = {
      type: form.type.value,
      name: form.name.value.trim() || form.summary.value.trim().slice(0, 30),
      description: form.description.value.trim(),
      direction: form.direction.value,
      action: form.action.value,
      affected_modes: modes,
      cost_multiplier: form.action.value === 'slowdown' ? Number(form.cost.value) : null,
      start_time: clueInputToIso(form.start.value),
      end_time: clueInputToIso(form.end.value),
      review_note: note,
      lng: Number(state.clueBinding.snap.snap_lng_gcj),
      lat: Number(state.clueBinding.snap.snap_lat_gcj),
      edge_ref: {
        u: Number(state.clueBinding.snap.u),
        v: Number(state.clueBinding.snap.v),
        key: Number(state.clueBinding.snap.key),
      },
      binding_token: state.clueBinding.token,
      clue_ids: Array.from(state.clueMergeIds || []),
    };
    state.clueBusy = true;
    updateClueAdoptState();
    try {
      var data = await request(
        '/api/manager/clues/' + encodeURIComponent(row.clue_id) + '/adopt', 'POST', payload
      );
      state.clueBusy = false;
      var detail = await request('/api/manager/clues/' + encodeURIComponent(row.clue_id), 'GET');
      state.clueDetail = detail.clue;
      renderClueDetail(detail.clue);
      refreshClues();
      refreshEvents();
      message('clue-review-message',
        '已采纳为事件 ' + data.condition.id + '；用户端下一次路线请求会使用该事件。', true);
    } catch (error) {
      state.clueBusy = false;
      message('clue-review-message', error.message || '采纳失败，请核对后重试。');
      updateClueAdoptState();
    }
  }
  async function rejectClue() {
    var row = state.clueDetail, form = state.clueForm;
    if (!row || !form || state.clueBusy) return;
    var reason = form.rejectReason.value.trim();
    if (!reason) {
      message('clue-review-message', '请填写驳回依据。');
      return;
    }
    state.clueBusy = true;
    updateClueAdoptState();
    try {
      await request('/api/manager/clues/' + encodeURIComponent(row.clue_id) + '/reject', 'POST', {
        reason: reason,
      });
      state.clueBusy = false;
      var detail = await request('/api/manager/clues/' + encodeURIComponent(row.clue_id), 'GET');
      state.clueDetail = detail.clue;
      renderClueDetail(detail.clue);
      refreshClues();
    } catch (error) {
      state.clueBusy = false;
      message('clue-review-message', error.message || '驳回失败，请重试。');
      updateClueAdoptState();
    }
  }
  async function submitClueCreation(button, payload) {
    if (state.clueBusy) return;
    state.clueBusy = true;
    var original = button.textContent;
    button.disabled = true;
    button.textContent = '正在登记…';
    message('clue-create-message', '');
    try {
      var data = await request('/api/manager/clues', 'POST', payload);
      state.clueBusy = false;
      button.disabled = false;
      button.textContent = original;
      var clues = data.clues || [];
      if (!clues.length) {
        message('clue-create-message', data.message || '没有找到可登记的线索。');
        refreshClues();
        return;
      }
      message('clue-create-message', '已登记 ' + clues.length + ' 条待复核线索：'
        + clues.map(function (clue) { return clueShortId(clue.clue_id); }).join('、'), true);
      state.cluePendingOpen = clues[0].clue_id;
      refreshClues();
    } catch (error) {
      state.clueBusy = false;
      button.disabled = false;
      button.textContent = original;
      message('clue-create-message', error.message || '登记失败，请重试。');
    }
  }
  function readNoticeImageAsDataUrl(file) {
    return new Promise(function (resolve, reject) {
      var reader = new FileReader();
      reader.onload = function () {
        if (typeof reader.result !== 'string' || !reader.result.startsWith('data:image/')) {
          reject(new Error('截图读取结果无效，请重新选择图片。'));
          return;
        }
        resolve(reader.result);
      };
      reader.onerror = function () { reject(new Error('截图读取失败，请重试。')); };
      reader.onabort = function () { reject(new Error('截图读取已取消。')); };
      reader.readAsDataURL(file);
    });
  }
  var noticeImageReading = false;
  var noticeImageObjectUrl = '';
  byId('clue-notice-image').addEventListener('change', function () {
    var file = this.files && this.files[0];
    var status = byId('clue-notice-image-status');
    var preview = byId('clue-notice-image-preview');
    if (noticeImageObjectUrl) URL.revokeObjectURL(noticeImageObjectUrl);
    noticeImageObjectUrl = '';
    if (!file) {
      preview.hidden = true;
      preview.removeAttribute('src');
      status.textContent = '可上传 8MB 以内的 PNG、JPEG、WebP 或 GIF 图片。';
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      this.value = '';
      preview.hidden = true;
      status.textContent = '图片超过 8MB，请压缩后再选择。';
      return;
    }
    if (!['image/png', 'image/jpeg', 'image/webp', 'image/gif'].includes(file.type)) {
      this.value = '';
      preview.hidden = true;
      status.textContent = '图片格式不支持，请选择 PNG、JPEG、WebP 或 GIF。';
      return;
    }
    noticeImageObjectUrl = URL.createObjectURL(file);
    preview.src = noticeImageObjectUrl;
    preview.hidden = false;
    status.textContent = '已选择 ' + file.name + ' · ' + (file.size / 1024 / 1024).toFixed(2) + 'MB';
  });
  async function submitOfficialNotice(button, manual) {
    var text = byId('clue-notice-text').value.trim();
    var media = byId('clue-notice-media').value.trim();
    var file = byId('clue-notice-image').files && byId('clue-notice-image').files[0];
    if (!text && !media && !file) {
      message('clue-create-message', '请粘贴通知原文、选择截图或填写公开截图链接。');
      return;
    }
    if (noticeImageReading || state.clueBusy) return;
    var payload = {
      kind: 'official_notice',
      raw_text: text,
      source_url: byId('clue-notice-url').value.trim() || null,
      media_ref: media || null,
      manual: !!manual,
    };
    if (file) {
      if (file.size > 8 * 1024 * 1024) {
        message('clue-create-message', '图片超过 8MB，请压缩后再选择。');
        return;
      }
      noticeImageReading = true;
      var original = button.textContent;
      button.disabled = true;
      button.textContent = '正在读取截图…';
      try {
        payload.image_base64 = await readNoticeImageAsDataUrl(file);
        payload.image_mime = file.type;
      } catch (error) {
        message('clue-create-message', error.message || '截图读取失败，请重试。');
        return;
      } finally {
        noticeImageReading = false;
        button.disabled = false;
        button.textContent = original;
      }
    }
    submitClueCreation(button, payload);
  }
  async function registerVisionClue(job, candidateIndex, button) {
    if (!button || button.disabled) return;
    button.disabled = true;
    var original = button.textContent;
    button.textContent = '正在登记…';
    try {
      var data = await request('/api/manager/clues/from-vision', 'POST', {
        job_id: job.job_id, candidate_index: candidateIndex,
      });
      var clue = data.clues && data.clues[0];
      button.textContent = '已登记，待复核';
      var note = document.createElement('p');
      note.className = 'vision-job-meta';
      var ocr = clue && clue.vision_flags && clue.vision_flags.onsite_notice_ocr;
      var fieldDraft = clue && clue.vision_flags && clue.vision_flags.field_notice_extraction;
      var ocrMessage = ocr && ocr.status === 'recognized'
        ? ' · 已识读到 ' + Number(ocr.line_count || 0) + ' 行现场文字，已保存为待核对原文'
        : ocr && ocr.status === 'no_text' ? ' · 图片中未识读到现场文字'
          : ocr && ocr.status === 'unavailable' ? ' · 现场文字识读不可用，请查看原图'
            : '';
      var fieldMessage = fieldDraft && fieldDraft.status === 'draft_ready'
        ? ' · 已整理 ' + (Array.isArray(fieldDraft.fields) ? fieldDraft.fields.length : 0) + ' 项通知字段草稿，待核对'
        : fieldDraft && fieldDraft.status === 'no_fields' ? ' · 未整理出明确通知字段，需人工填写'
          : fieldDraft && fieldDraft.status === 'unavailable' ? ' · 通知字段抽取不可用，可根据原文手动填写'
            : '';
      note.textContent = '线索已登记：' + (clue ? clue.clue_id : '') + ocrMessage + fieldMessage
        + (data.publishable ? '' : ' · ' + (data.publish_blockers || []).join('、') + '，不能发布');
      button.parentNode.appendChild(note);
      if (clue) {
        state.cluePendingOpen = clue.clue_id;
        refreshClues();
      }
    } catch (error) {
      button.disabled = false;
      button.textContent = original;
      var failure = document.createElement('p');
      failure.className = 'vision-job-meta';
      failure.textContent = error.message || '线索登记失败，请重试。';
      button.parentNode.appendChild(failure);
    }
  }

  byId('refresh-clues').addEventListener('click', refreshClues);
  ['clue-search', 'clue-status-filter', 'clue-kind-filter'].forEach(function (id) {
    var control = byId(id);
    if (control) control.addEventListener(id === 'clue-search' ? 'input' : 'change', renderClueList);
  });
  byId('clear-clue-filters').addEventListener('click', function () {
    byId('clue-search').value = '';
    byId('clue-status-filter').value = 'all';
    byId('clue-kind-filter').value = 'all';
    renderClueList();
  });
  byId('clue-management-submit').addEventListener('click', function () {
    var modes = Array.from(document.querySelectorAll('.clue-management-mode:checked'))
      .map(function (input) { return input.value; });
    if (!modes.length) {
      message('clue-create-message', '请选择至少一种受影响的出行方式。');
      return;
    }
    var action = byId('clue-management-action').value;
    var cost = Number(byId('clue-management-cost').value);
    if (action === 'slowdown' && (!Number.isFinite(cost) || cost < 1 || cost > 5)) {
      message('clue-create-message', '缓行倍数需在 1 到 5 之间。');
      return;
    }
    submitClueCreation(this, {
      kind: 'management_registry',
      record_id: byId('clue-management-record-id').value.trim(),
      source_unit: byId('clue-management-source-unit').value.trim(),
      summary: byId('clue-management-summary').value.trim(),
      event_type: byId('clue-management-event-type').value,
      road_hint: byId('clue-management-road').value.trim(),
      place: byId('clue-management-place').value.trim(),
      description: byId('clue-management-description').value.trim(),
      action: action,
      affected_modes: modes,
      direction: byId('clue-management-direction').value,
      cost_multiplier: action === 'slowdown' ? cost : null,
      valid_from: clueInputToIso(byId('clue-management-valid-from').value),
      valid_to: clueInputToIso(byId('clue-management-valid-to').value),
    });
  });
  byId('clue-notice-submit').addEventListener('click', function () {
    submitOfficialNotice(this, false);
  });
  byId('clue-notice-manual').addEventListener('click', function () {
    submitOfficialNotice(this, true);
  });
  byId('clue-web-submit').addEventListener('click', function () {
    var query = byId('clue-web-query').value.trim();
    var url = byId('clue-web-url').value.trim();
    if (!query && !url) {
      message('clue-create-message', '请填写检索词或网页链接。');
      return;
    }
    submitClueCreation(this, { kind: 'web', query: query, url: url });
  });
  byId('clue-ugc-submit').addEventListener('click', function () {
    var place = byId('clue-ugc-place').value.trim();
    var description = byId('clue-ugc-description').value.trim();
    var lng = byId('clue-ugc-lng').value.trim();
    var lat = byId('clue-ugc-lat').value.trim();
    var crs = byId('clue-ugc-crs').value;
    if (!place && !description) {
      message('clue-create-message', '请至少填写地点或现场描述。');
      return;
    }
    if ((lng && !lat) || (!lng && lat)) {
      message('clue-create-message', '请同时填写经纬度。');
      return;
    }
    var payload = {
      kind: 'ugc_report', place: place, description: description, crs: crs,
      media_id: byId('clue-ugc-media').value.trim() || null,
    };
    if (lng && lat) payload.coord = { lng: Number(lng), lat: Number(lat), crs: crs };
    submitClueCreation(this, payload);
  });

  byId('condition-form').addEventListener('submit', submitEvent);
  byId('refresh-events').addEventListener('click', refreshEvents);
  byId('logout').addEventListener('click', async function () {
    try { await request('/api/admin/logout', 'POST', {}); } catch (_) {}
    setLoggedOut('已退出管理台。');
  });

  resetEventValidity();
  updatePublishState();
  request('/api/admin/status', 'GET').then(function (data) {
    if (data.is_admin) setLoggedIn(data);
    else if (!data.login_enabled) message('login-message', '管理功能尚未配置，请联系系统管理员。');
  }).catch(function () { message('login-message', '管理服务暂时不可用，请稍后刷新。'); });
}());
