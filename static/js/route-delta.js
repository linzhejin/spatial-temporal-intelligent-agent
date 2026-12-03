(function (root, factory) {
    var api = factory();
    if (typeof module === 'object' && module.exports) module.exports = api;
    if (root) root.WHURouteDelta = api;
})(typeof window !== 'undefined' ? window : globalThis, function () {
    'use strict';

    function finiteMetric(route, keys) {
        for (var i = 0; i < keys.length; i += 1) {
            var value = Number(route && route[keys[i]]);
            if (route && route[keys[i]] != null && Number.isFinite(value)) return value;
        }
        return null;
    }

    function formatDistance(value) {
        return value >= 1000 ? (value / 1000).toFixed(2) + ' km' : Math.round(value) + ' m';
    }

    function formatDelta(value, digits, unit) {
        var rounded = Number(value.toFixed(digits));
        if (Math.abs(rounded) < Math.pow(10, -digits)) return '无变化';
        return (rounded > 0 ? '多 ' : '少 ') + Math.abs(rounded).toFixed(digits) + unit;
    }

    function sameRoadSequence(previous, next) {
        var before = previous && previous.recommended_edge_ids;
        var after = next && next.recommended_edge_ids;
        if (!Array.isArray(before) || !Array.isArray(after)) return null;
        return JSON.stringify(before) === JSON.stringify(after);
    }

    function summarize(previous, next, actionText) {
        var parts = [String(actionText || '路线已更新') + '。'];
        var oldDistance = finiteMetric(previous, ['recommended_length_m', 'distance_m']);
        var newDistance = finiteMetric(next, ['recommended_length_m', 'distance_m']);
        if (oldDistance != null && newDistance != null) {
            parts.push('距离 ' + formatDistance(oldDistance) + ' → ' + formatDistance(newDistance) +
                '（' + formatDelta(newDistance - oldDistance, 0, ' m') + '）。');
        }
        var oldDuration = finiteMetric(previous, ['duration_min']);
        var newDuration = finiteMetric(next, ['duration_min']);
        if (oldDuration != null && newDuration != null) {
            parts.push('估时 ' + oldDuration.toFixed(1) + ' → ' + newDuration.toFixed(1) +
                ' 分钟（' + formatDelta(newDuration - oldDuration, 1, ' 分钟') + '）。');
        }
        var sequenceSame = sameRoadSequence(previous, next);
        if (sequenceSame === true) parts.push('道路序列未变化。');
        if (sequenceSame === false) parts.push('道路序列已变化。');

        var oldSlope = finiteMetric(previous, ['slope_avg_recommended']);
        var newSlope = finiteMetric(next, ['slope_avg_recommended']);
        if (oldSlope != null && newSlope != null) {
            parts.push('路网标注平均坡度 ' + oldSlope.toFixed(1) + ' → ' + newSlope.toFixed(1) + '。');
        }
        var oldScenery = finiteMetric(previous, ['scenery_avg_recommended']);
        var newScenery = finiteMetric(next, ['scenery_avg_recommended']);
        if (oldScenery != null && newScenery != null) {
            parts.push('路网标注平均风景等级 ' + oldScenery.toFixed(1) + ' → ' + newScenery.toFixed(1) + '。');
        }
        var unknown = finiteMetric(next && next.pareto_decision, ['unknown_annotation_m']);
        if (unknown != null && unknown > 0) {
            parts.push('新路线约 ' + Math.round(unknown) + ' m 的坡度或风景标注不完整。');
        }
        if (oldSlope != null || newSlope != null || oldScenery != null || newScenery != null) {
            parts.push('这些属性基于路网标注，不能代替现场核实。');
        }
        return parts.join(' ');
    }

    return { summarize: summarize };
});
