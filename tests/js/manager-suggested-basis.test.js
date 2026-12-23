const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function loadSuggestedBasisLabel() {
  const source = fs.readFileSync(require.resolve('../../static/js/manager.js'), 'utf8');
  const telemetrySource = fs.readFileSync(require.resolve('../../static/js/dji-telemetry.js'), 'utf8');
  const djiPreviewSource = fs.readFileSync(require.resolve('../../static/js/manager-dji-preview.js'), 'utf8');
  const visionUploadSource = fs.readFileSync(require.resolve('../../static/js/manager-vision-upload.js'), 'utf8');
  const marker = 'function appendSuggestedEdges(card, job, payload) {';
  const end = source.indexOf(marker);
  assert.ok(end > 0, 'manager.js suggested-edges boundary exists');
  const context = vm.createContext({
    L: {},
    window: {
      sessionStorage: {
        getItem() { return null; },
        setItem() {},
        removeItem() {},
      },
    },
    document: {
      getElementById() { return null; },
    },
  });
  vm.runInContext(telemetrySource, context);
  vm.runInContext(djiPreviewSource, context);
  vm.runInContext(visionUploadSource, context);
  vm.runInContext(source.slice(0, end) + `
    globalThis.managerBasis = {
      suggestedBasisLabel: suggestedBasisLabel,
    };
  ` + '\n})();', context);
  return context.managerBasis;
}

const helpers = loadSuggestedBasisLabel();

test('suggestedBasisLabel maps each known basis to its Chinese label', () => {
  assert.equal(helpers.suggestedBasisLabel('mask_projection'), '按影像轮廓投影排序');
  assert.equal(helpers.suggestedBasisLabel('pose_footprint'), '按拍摄范围排序');
  assert.equal(helpers.suggestedBasisLabel('radius_only'), '邻近路段参考');
});

test('suggestedBasisLabel falls back for unknown or missing basis', () => {
  assert.equal(helpers.suggestedBasisLabel(undefined), '邻近路段参考');
  assert.equal(helpers.suggestedBasisLabel(null), '邻近路段参考');
  assert.equal(helpers.suggestedBasisLabel('some-future-basis'), '邻近路段参考');
});
