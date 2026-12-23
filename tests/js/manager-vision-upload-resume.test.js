const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { webcrypto, createHash } = require('node:crypto');

const moduleSource = fs.readFileSync(path.join(__dirname, '../../static/js/manager-vision-upload.js'), 'utf8');
const telemetrySource = fs.readFileSync(path.join(__dirname, '../../static/js/dji-telemetry.js'), 'utf8');
const pendingKey = 'whu-manager-pending-upload-test';

function setup(oldPose, incomingPose, { oldDigest = true, crypto = webcrypto } = {}) {
  const file = { name: 'same.mp4', size: 100, lastModified: 1, slice: (a, b) => ({ size: b - a }) };
  const pending = { upload_id: 'previous', filename: file.name, size: file.size, last_modified: 1,
    camera_stabilized: false, captured_at: 1000, observation_regions: [], scene_id: null, anchor: null };
  const storage = new Map();
  storage.set(pendingKey, JSON.stringify(pending));
  const calls = [];
  let stored = oldPose;
  const progress = { hidden: true };
  const progressBar = { value: 0 };
  const progressLabel = { textContent: '' };
  const elements = new Map([
    ['vision-upload-progress', progress], ['vision-upload-bar', progressBar],
    ['vision-upload-label', progressLabel],
  ]);
  const window = {
    crypto,
    setTimeout,
    sessionStorage: {
      getItem(key) { return storage.get(key) || null; },
      setItem(key, value) { storage.set(key, String(value)); },
      removeItem(key) { storage.delete(key); },
    },
  };
  const context = vm.createContext({ window, TextEncoder, Uint8Array, Date, Intl, encodeURIComponent });
  vm.runInContext(telemetrySource, context);
  vm.runInContext(moduleSource, context);
  const poseForUpload = context.window.WHUManagerDjiTelemetry.poseForUpload;
  const serializedOld = poseForUpload(oldPose);
  if (oldDigest) {
    storage.set(pendingKey, JSON.stringify({ ...pending,
      camera_pose_sha256: createHash('sha256').update(JSON.stringify(serializedOld)).digest('hex') }));
  }
  stored = serializedOld;
  const upload = context.window.WHUManagerVisionUpload.create({
    state: { anchor: null, uploadChunkBytes: 100 },
    storageKey: pendingKey,
    isVideoFile: () => true,
    byId: id => elements.get(id) || null,
    renderObservationRegionList() {},
    updateVisionPurpose() {},
    message() {},
    poseForUpload,
    request: async (url, method, body) => {
      calls.push({ url, method, body });
      if (url === '/api/manager/vision-uploads' && method === 'POST') {
        stored = body.camera_pose ? JSON.parse(body.camera_pose) : null;
        return { upload_id: 'new', offset: 100 };
      }
      if (method === 'GET') return { size: 100, offset: 100 };
      if (url.endsWith('/complete')) return { job: { camera_pose: stored } };
      throw new Error('unexpected request ' + url);
    },
  });
  return { calls, progress, progressBar, progressLabel, serializedOld,
    readPending: () => upload.readPendingVisionUpload(),
    run: () => upload.uploadVideoInChunks(file, false, 1000,
      { capture_time_source: 'dji_srt', capture_timezone: 'Asia/Shanghai' }, [], null, incomingPose) };
}

const oldPose = { parsed: true, pointCount: 1, sampled: false,
  points: [{ lng: 114.36, lat: 30.53, rel_alt_m: 50 }] };
const changedPose = { parsed: true, pointCount: 1, sampled: false,
  points: [{ lng: 114.37, lat: 30.54, rel_alt_m: 100 }] };

test('unchanged pose resumes the existing upload and reports completion', async () => {
  const env = setup(oldPose, oldPose);
  const digestBuffer = await webcrypto.subtle.digest('SHA-256', new TextEncoder().encode(JSON.stringify(env.serializedOld)));
  assert.equal(env.readPending().camera_pose_sha256, Buffer.from(digestBuffer).toString('hex'));
  const result = await env.run();
  assert.equal(env.calls[0].url, '/api/manager/vision-uploads/previous');
  assert.equal(result.job.camera_pose.trajectory[0].rel_alt_m, 50);
  assert.equal(env.progress.hidden, false);
  assert.equal(env.progressBar.value, 100);
});

for (const [label, previous, incoming] of [
  ['changed subtitle', oldPose, changedPose],
  ['new subtitle', null, changedPose],
  ['removed subtitle', oldPose, null],
]) {
  test(label + ' starts a new session with the current pose', async () => {
    const env = setup(previous, incoming);
    const result = await env.run();
    assert.equal(env.calls[0].url, '/api/manager/vision-uploads');
    assert.equal(result.job.camera_pose && result.job.camera_pose.trajectory[0].rel_alt_m,
      incoming && incoming.points[0].rel_alt_m);
  });
}

test('legacy pending metadata and unavailable crypto never resume old sessions', async () => {
  for (const options of [{ oldDigest: false }, { crypto: null }]) {
    const env = setup(oldPose, oldPose, options);
    await env.run();
    assert.equal(env.calls[0].url, '/api/manager/vision-uploads');
  }
});
