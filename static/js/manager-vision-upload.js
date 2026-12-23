(function () {
  'use strict';

  function create(dependencies) {
    var state = dependencies.state;
    var storageKey = dependencies.storageKey;
    var isVideoFile = dependencies.isVideoFile;
    var byId = dependencies.byId;
    var renderObservationRegionList = dependencies.renderObservationRegionList;
    var updateVisionPurpose = dependencies.updateVisionPurpose;
    var message = dependencies.message;
    var request = dependencies.request;
    var poseForUpload = dependencies.poseForUpload;

  function readPendingVisionUpload() {
    try { return JSON.parse(window.sessionStorage.getItem(storageKey) || 'null'); }
    catch (_) { return null; }
  }

  function savePendingVisionUpload(value) {
    try {
      if (value) window.sessionStorage.setItem(storageKey, JSON.stringify(value));
      else window.sessionStorage.removeItem(storageKey);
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

    return {
      readPendingVisionUpload: readPendingVisionUpload,
      savePendingVisionUpload: savePendingVisionUpload,
      fileMatchesPending: fileMatchesPending,
      restorePendingVisionSettings: restorePendingVisionSettings,
      localDateTimeValue: localDateTimeValue,
      captureTimeEpoch: captureTimeEpoch,
      captureTimeProvenance: captureTimeProvenance,
      showVisionUploadProgress: showVisionUploadProgress,
      uploadVideoInChunks: uploadVideoInChunks,
    };
  }

  window.WHUManagerVisionUpload = { create: create };
})();
