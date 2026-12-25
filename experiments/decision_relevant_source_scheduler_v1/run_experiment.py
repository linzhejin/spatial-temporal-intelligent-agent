from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASELINE_SUMMARY = ROOT / "experiments/multisource_interactive_replay_v1/verification_summary.json"
RESULT = HERE / "decision_scheduler_results.json"
PAGE = HERE / "index.html"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.decision_relevant_source_scheduler import choose_decision_relevant_source  # noqa: E402
from agents.scene_source_scheduler import choose_next_source  # noqa: E402


def _build() -> dict:
    route_summary = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))["route"]
    direct = route_summary["baseline_distance_m"]
    detour = route_summary["confirmed_closed_distance_m"]
    scenarios = [
        {"scenario_id": "closed_active", "label": "核实封闭且仍有效", "facts": {"state": "closed", "validity": "active"}, "route_id": "detour", "reachable": True, "route_cost_m": detour},
        {"scenario_id": "open_active", "label": "核实开放且仍有效", "facts": {"state": "open", "validity": "active"}, "route_id": "direct", "reachable": True, "route_cost_m": direct},
        {"scenario_id": "closed_expired", "label": "曾封闭但已经过期", "facts": {"state": "closed", "validity": "expired"}, "route_id": "direct", "reachable": True, "route_cost_m": direct},
    ]
    source_profiles = [
        {
            "source_id": "公开通知检索", "fields": ["validity", "notice_text", "publisher"],
            "capabilities": ["source_text", "road_binding", "validity"], "max_latency_s": 5,
            "answers_by_scenario": {
                "closed_active": {"validity": "active", "notice_text": "有施工通知", "publisher": "校园通知"},
                "open_active": {"validity": "active", "notice_text": "有施工通知", "publisher": "校园通知"},
                "closed_expired": {"validity": "expired", "notice_text": "有施工通知", "publisher": "校园通知"},
            },
        },
        {
            "source_id": "现场核实", "fields": ["state", "validity"],
            "capabilities": ["state", "validity"], "max_latency_s": 12,
            "answers_by_scenario": {
                "closed_active": {"state": "closed", "validity": "active"},
                "open_active": {"state": "open", "validity": "active"},
                "closed_expired": {"state": "closed", "validity": "expired"},
            },
        },
        {
            "source_id": "图片线索识别", "fields": ["visual_candidate"],
            "capabilities": ["source_text"], "max_latency_s": 4,
            "answers_by_scenario": {
                "closed_active": {"visual_candidate": "施工物体候选"},
                "open_active": {"visual_candidate": "施工物体候选"},
                "closed_expired": {"visual_candidate": "施工物体候选"},
            },
        },
        {
            "source_id": "驾车交通接口", "fields": ["drive_slowdown"],
            "capabilities": ["state"], "modes": ["drive"], "max_latency_s": 4,
            "answers_by_scenario": {
                "closed_active": {"drive_slowdown": "缓行"},
                "open_active": {"drive_slowdown": "缓行"},
                "closed_expired": {"drive_slowdown": "畅通"},
            },
        },
    ]
    old_candidates = [{
        "source_id": item["source_id"], "capabilities": item["capabilities"],
        "modes": item.get("modes"), "max_latency_s": item["max_latency_s"],
        "available": item.get("available", True),
        "lineage_id": item.get("lineage_id"),
    } for item in source_profiles]
    baseline = choose_next_source(
        required_facts={"source_text", "road_binding", "state", "validity"},
        known_facts=set(), candidates=old_candidates, mode="walk",
        remaining_time_s=20, remaining_queries=2,
    )
    candidates = [{
        "source_id": item["source_id"], "fields": item["fields"],
        "max_latency_s": item["max_latency_s"], "modes": item.get("modes"),
        "available": item.get("available", True), "lineage_id": item.get("lineage_id"),
        "answers_by_scenario": item["answers_by_scenario"],
    } for item in source_profiles]
    by_deadline = {}
    for deadline in (8, 20):
        by_deadline[str(deadline)] = choose_decision_relevant_source(
            scenarios=scenarios, candidates=candidates, mode="walk",
            remaining_time_s=deadline,
        )
    checks = {
        "baseline_count_scheduler_prefers_notice": baseline.get("source_id") == "公开通知检索",
        "short_deadline_keeps_contingency": by_deadline["8"]["status"] == "retain_contingency",
        "longer_deadline_selects_field_review": by_deadline["20"].get("source_id") == "现场核实",
        "detour_uses_production_route_distance": detour > direct,
        "algorithm_uses_no_probabilities": all(not value["probability_model_used"] for value in by_deadline.values()),
    }
    if not all(checks.values()):
        raise AssertionError(f"decision scheduler experiment failed: {checks}")
    return {
        "version": "decision-relevant-source-scheduler-v1",
        "evidence_boundary": {
            "route_distances": "read from existing production route replay summary on local campus graph",
            "source_answer_profiles": "constructed synthetic inputs for method demonstration",
            "scheduler_runtime": "actual Python functions executed for both baseline and prototype",
            "field_performance_claim": False,
            "probabilities_or_calibration": False,
        },
        "route_scenarios": scenarios,
        "source_profiles": [{k: v for k, v in item.items() if k != "answers_by_scenario"} for item in source_profiles],
        "current_scheduler": baseline,
        "decision_relevant_scheduler": by_deadline,
        "checks": checks,
        "interpretation": [
            "当前字段补齐规则倾向选公开通知，因为它能补三个字段。",
            "按路线差异评估时，公开通知只区分有效和过期，仍分不清有效期间道路是开还是关。",
            "现场核实同时回答道路状态和有效时间，能把三个可能路线分别区分。",
            "剩余八秒不够现场核实时，算法保留条件路线和备选，不把待核信息当作封路。",
            "上述来源结果是为验证选择逻辑构造的答案，不是对真实通知、现场人员或接口速度的测量。",
        ],
    }


def _page(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>按路线决策选择查证来源</title><style>
:root{font-family:Inter,'Microsoft YaHei',sans-serif;color:#13263b;background:#f1f5f9}body{margin:0}.wrap{max-width:1120px;margin:auto;padding:36px 24px}.hero{background:#102f55;color:white;border-radius:20px;padding:30px 34px}.eyebrow{color:#94c8ff;font-size:13px;letter-spacing:.12em}.hero h1{margin:10px 0 8px;font-size:30px}.hero p{color:#d6e5f5;line-height:1.7;margin:0}.section{margin-top:28px}.section h2{font-size:20px;margin:0 0 14px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.card{background:white;border:1px solid #d8e2ec;border-radius:14px;padding:17px}.card b{display:block;margin-bottom:9px}.muted{color:#52677e;font-size:14px;line-height:1.6}.bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.button{border:1px solid #b9cada;background:white;color:#17385b;padding:10px 15px;border-radius:10px;cursor:pointer;font-weight:650}.button.active{background:#155db0;color:white;border-color:#155db0}.result{background:white;border:1px solid #cbd9e7;border-radius:16px;padding:20px;margin-top:12px}.result h3{margin:0 0 8px}.pill{display:inline-block;padding:5px 9px;border-radius:999px;background:#e6f1ff;color:#155db0;font-weight:700;font-size:13px}.warning{background:#fff6e7;border:1px solid #f0d5a7;border-radius:12px;padding:14px;margin-top:18px;color:#684811;line-height:1.65}.table{width:100%;border-collapse:collapse;background:white;border-radius:14px;overflow:hidden}.table th,.table td{text-align:left;padding:12px;border-bottom:1px solid #e3eaf1;font-size:14px}.table th{background:#eaf1f8}.foot{margin-top:20px;color:#5b6d80;font-size:13px;line-height:1.65}@media(max-width:720px){.wrap{padding:20px 14px}.grid{grid-template-columns:1fr}.hero h1{font-size:24px}.table th,.table td{padding:9px 6px;font-size:12px}}
</style><div class="wrap"><header class="hero"><div class="eyebrow">智慧出行智能体 · 方法原型</div><h1>查证哪个来源，取决于它能否改变路线判断</h1><p>同一组道路情景下，比较“补齐字段最多”和“最能区分路线结果”两种选法。路线距离由项目路线程序计算，来源回答是明确标注的模拟输入。</p></header><section class="section"><h2>三种可能的道路情景</h2><div id="scenarios" class="grid"></div></section><section class="section"><h2>给来源调度器的剩余时间</h2><div class="bar"><button class="button active" data-deadline="8">剩 8 秒</button><button class="button" data-deadline="20">剩 20 秒</button></div><div id="result" class="result"></div></section><section class="section"><h2>两种选法的差别</h2><table class="table"><thead><tr><th>选择方式</th><th>本次选择</th><th>理由</th></tr></thead><tbody id="comparison"></tbody></table></section><div class="warning"><b>方法边界</b><br>原型用有限情景中的来源回答把情景分组，计算每组最坏情况下还剩多少路线差异，然后按“路线差异最小、响应时限较短、来源编号稳定”排序。它假设情景答案准确，不含来源可信概率，也没有证明真实来源能达到表中延迟。</div><div class="foot">路线基线来自校园图上的项目实算。当前演示里的通知、现场核实、图片线索和接口答案均为构造输入。该算法是研究原型，尚未替换线上现行调度规则。</div></div><script>const D=__DATA__;const fieldName={state:"道路状态",validity:"有效时间",notice_text:"通知内容",publisher:"发布单位",visual_candidate:"图片候选",drive_slowdown:"驾车缓行"};const esc=s=>String(s).replace(/[&<>\"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;'}[c]));function show(deadline){const route=D.route_scenarios;document.querySelector('#scenarios').innerHTML=route.map(s=>`<article class="card"><b>${esc(s.label)}</b><div class="muted">可行路线：${esc(s.route_id==='detour'?'绕行路线':'原路线')}<br>实算距离：${s.route_cost_m.toFixed(1)} 米${s.route_id==='detour'?`<br>比原路线多走 ${(s.route_cost_m-D.route_scenarios.find(x=>x.route_id==='direct').route_cost_m).toFixed(1)} 米`:``}</div></article>`).join('');const x=D.decision_relevant_scheduler[String(deadline)];const chosen=x.status==='scheduled'?`建议查证：${esc(x.source_id)}`:'不建议临时查询';document.querySelector('#result').innerHTML=`<span class="pill">${x.status==='scheduled'?'已排定':'保留备选路线'}</span><h3>${chosen}</h3><div class="muted">${x.status==='scheduled'?`查证项目：${x.fields.map(f=>esc(fieldName[f]||f)).join('、')}。查证后，最坏情况下仍可能对应 ${x.worst_case_remaining_ambiguity.distinct_route_count} 种路线。`:'可用来源要么赶不上时限，要么无法减少路线选择的不确定性。按条件路线策略保留备选，不能把线索直接当成封路。'}</div>`;const old=D.current_scheduler;document.querySelector('#comparison').innerHTML=`<tr><td>按可补字段数</td><td>${esc(old.source_id)}</td><td>优先选能补字段较多的来源，本次不判断这些字段是否改变路线。</td></tr><tr><td>按路线差异</td><td>${chosen}</td><td>${deadline===8?'时间不足以完成能改变路线判断的查证，因此保留备选。':'先比较来源回答能把路线情景分成几组，再选最能消除路线差异的来源。'}</td></tr>`;document.querySelectorAll('[data-deadline]').forEach(b=>b.classList.toggle('active',Number(b.dataset.deadline)===deadline))}document.querySelectorAll('[data-deadline]').forEach(b=>b.onclick=()=>show(Number(b.dataset.deadline)));show(8);</script></html>""".replace("__DATA__", payload)


def main() -> None:
    data = _build()
    RESULT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    PAGE.write_text(_page(data), encoding="utf-8")
    print(json.dumps({"result": str(RESULT), "page": str(PAGE), "checks": data["checks"],
                      "baseline_choice": data["current_scheduler"].get("source_id"),
                      "prototype_8s": data["decision_relevant_scheduler"]["8"]["status"],
                      "prototype_20s": data["decision_relevant_scheduler"]["20"].get("source_id")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
