const test = require('node:test');
const assert = require('node:assert/strict');
const routeDelta = require('../../static/js/route-delta.js');

test('route-change summary reports metric deltas and model-evidence limits', () => {
  const text = routeDelta.summarize({
    recommended_length_m: 500,
    duration_min: 7,
    slope_avg_recommended: 3,
    scenery_avg_recommended: 2,
    recommended_edge_ids: [[1, 2, 0]],
  }, {
    recommended_length_m: 540,
    duration_min: 7.8,
    slope_avg_recommended: 2,
    scenery_avg_recommended: 4,
    recommended_edge_ids: [[1, 3, 0], [3, 2, 0]],
    pareto_decision: { unknown_annotation_m: 20 },
  }, '切换为风景优先');

  assert.match(text, /切换为风景优先/);
  assert.match(text, /500 m → 540 m（多 40 m）/);
  assert.match(text, /7\.0 → 7\.8 分钟（多 0\.8 分钟）/);
  assert.match(text, /道路序列已变化/);
  assert.match(text, /20 m 的坡度或风景标注不完整/);
  assert.match(text, /不能代替现场核实/);
});

test('route-change summary handles unchanged roads and missing previous metrics', () => {
  const text = routeDelta.summarize({ recommended_edge_ids: [[1, 2, 0]] }, {
    recommended_edge_ids: [[1, 2, 0]],
    recommended_length_m: 600,
    duration_min: 8,
  }, '路线更新完成');

  assert.match(text, /路线更新完成/);
  assert.match(text, /道路序列未变化/);
  assert.doesNotMatch(text, /NaN|undefined/);
});
