(function () {
  'use strict';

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


  window.WHUManagerDjiTelemetry = Object.freeze({
    MAX_DJI_GPS_STORED_POINTS: MAX_DJI_GPS_STORED_POINTS,
    MAX_DJI_TRACK_DISPLAY_POINTS: MAX_DJI_TRACK_DISPLAY_POINTS,
    parseDjiSubtitle: parseDjiSubtitle,
    parseDjiGpsTrack: parseDjiGpsTrack,
    parseDjiPoseTrack: parseDjiPoseTrack,
    convertPoseForUpload: convertPoseForUpload,
    poseForUpload: poseForUpload,
  });
})();
