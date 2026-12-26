from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REPLAY_DIR = ROOT / "experiments/multisource_interactive_replay_v1"
BASELINE_SUMMARY = REPLAY_DIR / "verification_summary.json"
REPLAY_DATA = REPLAY_DIR / "replay_data.json"
RESULT = HERE / "decision_scheduler_results.json"
PAGE = HERE / "index.html"
PUBLIC_PAGE = ROOT / "static/research/decision_relevant_source_scheduler_v1/index.html"
PUBLIC_ALIAS_PAGE = ROOT / "static/research/multisource-route-policy.html"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.decision_relevant_source_scheduler import (  # noqa: E402
    choose_adaptive_source_policy,
    choose_decision_relevant_source,
)
from agents.scene_source_scheduler import choose_next_source  # noqa: E402


def _build() -> dict:
    verification = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))
    route_summary = verification["route"]
    replay_routes = json.loads(REPLAY_DATA.read_text(encoding="utf-8"))["routes"]
    direct = replay_routes["baseline"]["distance_m"]
    detour = replay_routes["fallback"]["distance_m"]
    if direct != route_summary["baseline_distance_m"]:
        raise AssertionError("replay and verification baseline distances disagree")
    if detour != route_summary["confirmed_closed_distance_m"]:
        raise AssertionError("replay and verification detour distances disagree")
    scenarios = [
        {
            "scenario_id": "closed_active", "label": "核实封闭且仍有效",
            "facts": {"state": "closed", "validity": "active"},
            "route_costs_m": {"direct": None, "detour": detour},
        },
        {
            "scenario_id": "open_active", "label": "核实开放且仍有效",
            "facts": {"state": "open", "validity": "active"},
            "route_costs_m": {"direct": direct, "detour": detour},
        },
        {
            "scenario_id": "closed_expired", "label": "曾封闭但已经过期",
            "facts": {"state": "closed", "validity": "expired"},
            "route_costs_m": {"direct": direct, "detour": detour},
        },
    ]
    source_profiles = [
        {
            "source_id": "公开通知检索", "fields": ["validity"],
            "capabilities": ["source_text", "road_binding", "validity"], "max_latency_s": 5,
            "answers_by_scenario": {
                "closed_active": {"validity": "active"},
                "open_active": {"validity": "active"},
                "closed_expired": {"validity": "expired"},
            },
        },
        {
            "source_id": "现场核实", "fields": ["state"],
            "capabilities": ["state", "validity"], "max_latency_s": 12,
            "answers_by_scenario": {
                "closed_active": {"state": "closed"},
                "open_active": {"state": "open"},
                "closed_expired": {"state": "closed"},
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
        "available": item.get("available", True), "lineage_id": item.get("lineage_id"),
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
    single_query_by_deadline = {
        str(deadline): choose_decision_relevant_source(
            scenarios=scenarios, candidates=candidates, mode="walk",
            remaining_time_s=deadline,
        )
        for deadline in (8, 16, 20)
    }
    adaptive_by_deadline = {
        str(deadline): choose_adaptive_source_policy(
            scenarios=scenarios, candidates=candidates, mode="walk",
            remaining_time_s=deadline,
        )
        for deadline in (8, 16, 20)
    }
    checks = {
        "baseline_count_scheduler_prefers_notice": baseline.get("source_id") == "公开通知检索",
        "one_query_is_not_enough_at_20s": single_query_by_deadline["20"]["status"] == "retain_contingency",
        "adaptive_policy_keeps_contingency_at_8s": adaptive_by_deadline["8"]["action"] == "execute_contingency",
        "adaptive_policy_keeps_contingency_at_16s": adaptive_by_deadline["16"]["action"] == "execute_contingency",
        "adaptive_policy_uses_two_sources_at_20s": (
            adaptive_by_deadline["20"]["action"] == "query_source"
            and adaptive_by_deadline["20"]["query_count"] == 2
        ),
        "adaptive_policy_reduces_modeled_regret_to_zero": adaptive_by_deadline["20"]["worst_case_route_regret_m"] == 0,
        "adaptive_policy_uses_seventeen_second_worst_case_path": adaptive_by_deadline["20"]["worst_case_elapsed_s"] == 17,
        "detour_uses_production_route_distance": detour > direct,
        "route_outputs_match_verification_summary": direct == route_summary["baseline_distance_m"] and detour == route_summary["confirmed_closed_distance_m"],
        "algorithm_uses_no_probabilities": all(
            not value["probability_model_used"]
            for group in (single_query_by_deadline, adaptive_by_deadline)
            for value in group.values()
        ),
    }
    if not all(checks.values()):
        raise AssertionError(f"decision scheduler experiment failed: {checks}")
    return {
        "version": "decision-relevant-source-scheduler-v3",
        "evidence_boundary": {
            "route_distances": "read from replay_data.json produced by production route code and cross-checked with verification_summary.json",
            "route_edge_counts": {"baseline": replay_routes["baseline"]["edge_count"], "fallback": replay_routes["fallback"]["edge_count"]},
            "route_edge_sha256": {
                "baseline": hashlib.sha256(json.dumps(replay_routes["baseline"]["edges"], separators=(",", ":")).encode()).hexdigest(),
                "fallback": hashlib.sha256(json.dumps(replay_routes["fallback"]["edges"], separators=(",", ":")).encode()).hexdigest(),
            },
            "source_answer_profiles": "constructed synthetic inputs for method demonstration",
            "scheduler_runtime": "actual Python functions executed for both baseline and prototype",
            "adaptive_policy": "exact enumeration over the supplied finite scenarios and source-answer partitions",
            "field_performance_claim": False,
            "probabilities_or_calibration": False,
        },
        "route_scenarios": scenarios,
        "source_directions": [
            {
                "source_id": "校园通知与公开网页",
                "ingress": "公开网页检索器与武汉大学通知适配器",
                "extract": "正文、发布单位、页面时间和原文明示的有效时段",
                "use": "产生可追溯的道路线索，地点和事件状态仍需核对",
                "boundary": "适配器已实现，当前回答和响应上界为模拟",
            },
            {
                "source_id": "管理登记与现场上报",
                "ingress": "管理端登记接口与用户现场报告入口",
                "extract": "道路、状态、方向、出行方式、观察时间及可选照片",
                "use": "登记为待核线索，人工复核采纳后才成为路线约束",
                "boundary": "软件入口已实现，本例现场核实回答为模拟",
            },
            {
                "source_id": "现场影像",
                "ingress": "影像上传、文字识别和视觉候选提取流程",
                "extract": "告示文字和施工物候选，普通照片保留附近道路候选",
                "use": "提供待核线索，不单凭识别结果判定道路封闭",
                "boundary": "有历史样例，不代表当前校园实时现场",
            },
            {
                "source_id": "外部交通与天气",
                "ingress": "高德机动车交通查询及天气适配器",
                "extract": "交通状态、道路匹配、方向和数据时间",
                "use": "新鲜且匹配时调整驾车成本，不用于步行封路判断",
                "boundary": "存在一次真实接口探测，本例未用于步行路线",
            },
        ],
        "source_profiles": [{k: v for k, v in item.items() if k != "answers_by_scenario"} for item in source_profiles],
        "current_scheduler": baseline,
        "decision_relevant_scheduler": single_query_by_deadline,
        "adaptive_scheduler": adaptive_by_deadline,
        "checks": checks,
        "interpretation": [
            "当前字段补齐规则倾向选公开通知，因为它能补三个字段。",
            "通知只能区分有效与过期，现场核实只能区分开放与封闭，单独查任何一项都不能排除最坏路线后悔值。",
            "自适应策略先查通知；若通知已过期就停止查询，若仍有效再查现场状态，最坏路径共需17秒。",
            "剩余16秒不足以完成需要的两类查证，算法不启动无法闭环的查询并保留备选路线。",
            "路线距离来自项目实算，来源回答与5秒/12秒时延是构造输入，不代表实际准确率或速度。",
        ],
    }


def _page(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>多源查证与路线决策</title>
<style>
:root{font-family:Inter,'Microsoft YaHei',sans-serif;color:#172b42;background:#f2f5f8}body{margin:0}.wrap{max-width:1180px;margin:auto;padding:34px 24px}.hero{background:#12345a;color:#fff;border-radius:18px;padding:30px 34px}.eyebrow{font-size:13px;letter-spacing:.1em;color:#9dc9f1}.hero h1{margin:10px 0;font-size:30px}.hero p{margin:0;line-height:1.7;color:#d9e7f5}.section{margin-top:26px}.section h2{font-size:20px;margin:0 0 13px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.source-grid{grid-template-columns:repeat(4,minmax(0,1fr))}.card,.result,.policy-node,.leaf{background:#fff;border:1px solid #d8e1eb;border-radius:13px;padding:16px}.card b{display:block;margin-bottom:7px}.muted{font-size:14px;line-height:1.6;color:#54697f}.tag{display:inline-block;margin-top:8px;padding:4px 8px;border-radius:999px;background:#e8f1fb;color:#225b91;font-size:12px}.bar{display:flex;gap:8px;flex-wrap:wrap}.button{border:1px solid #c1cfdd;background:#fff;color:#1e466c;border-radius:9px;padding:9px 14px;cursor:pointer;font-weight:650}.button.active{background:#155db0;border-color:#155db0;color:#fff}.result{margin-top:12px;padding:20px}.pill{display:inline-block;padding:5px 9px;border-radius:999px;background:#e8f1fb;color:#155db0;font-size:13px;font-weight:700}.result h3{margin:10px 0 6px}.tree{display:grid;gap:10px;margin-top:14px}.policy-node{border-left:4px solid #2373bd}.branches{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:10px}.branch{background:#f7f9fc;border:1px solid #e0e7ef;border-radius:10px;padding:12px}.leaf{background:#f1f6f2;border-color:#cfe1d1}.table{width:100%;border-collapse:collapse;background:#fff;border-radius:12px;overflow:hidden}.table th,.table td{text-align:left;padding:11px;border-bottom:1px solid #e3eaf1;font-size:14px;vertical-align:top}.table th{background:#eaf1f8}.note{background:#fff7e9;border:1px solid #edd7b0;border-radius:12px;padding:14px;line-height:1.65;color:#624b24;margin-top:16px}.foot{font-size:13px;line-height:1.65;color:#5d7082;margin-top:16px}@media(max-width:850px){.source-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:620px){.wrap{padding:18px 12px}.hero{padding:22px 18px}.hero h1{font-size:24px}.grid,.source-grid,.branches{grid-template-columns:1fr}.table th,.table td{padding:8px 6px;font-size:12px}}
</style></head><body><main class="wrap">
<header class="hero"><div class="eyebrow">智慧出行智能体 · 多源时空约束方法演示</div><h1>来源查证要看它能否改变路线判断</h1><p>通知给出限制时间，现场核实给出道路状态。智能体按剩余时间安排查询，并根据已返回的信息决定下一步查谁、何时停止以及保留哪条路线。</p><p><a href="../multisource_interactive_replay_v1/多源时空场景回放.html" style="display:inline-block;margin-top:14px;color:#fff;font-weight:700">打开多源情景与路线回放 →</a></p></header>
<section class="section"><h2>四类来源如何进入系统</h2><div id="sources" class="grid source-grid"></div></section>
<section class="section"><h2>三种道路情景与路线结果</h2><div id="scenarios" class="grid"></div></section>
<section class="section"><h2>行程还剩多少查证时间</h2><div class="bar"><button class="button" data-deadline="8">8 秒</button><button class="button" data-deadline="16">16 秒</button><button class="button active" data-deadline="20">20 秒</button></div><div id="result" class="result"></div></section>
<section class="section"><h2>三种调度方式的差别</h2><table class="table"><thead><tr><th>方式</th><th>本例结果</th><th>判断依据</th></tr></thead><tbody id="comparison"></tbody></table></section>
<div class="note"><b>路线距离差</b>按每种模拟道路状态分别比较所选路线与该状态下最短可行路线的长度，再取其中最大的差值。算法在当前仍分不清的情景里，搜索一个可根据查询回答分支的来源顺序。本例只对列出的模拟情景做有限枚举，没有估计来源概率。</div>
<div class="foot">路线长度取自项目校园路网回放。通知内容、现场回答以及 5 秒、12 秒响应上界是构造输入。道路事件仍需人工复核采纳。该算法是研究原型，没有接入线上路线调度。</div></main>
<script>
const D=__DATA__;
const esc=s=>String(s).replace(/[&<>\"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;'}[c]));
const scenarioName={closed_active:'确认封闭，且仍在有效期',open_active:'确认开放，且仍在有效期',closed_expired:'曾经封闭，但已过期'};
const routeName={direct:'原路线',detour:'绕行路线'};
const factName={validity:'有效时间',state:'道路状态',visual_candidate:'施工物候选',drive_slowdown:'驾车缓行'};
function renderPolicy(policy){
 if(policy.action==='execute_contingency'){
  const routeDifference=policy.worst_case_route_regret_m<=0.05?'在列出的模拟路况中，该分支选中的路线都是对应路况下的最短可行路线。':`同一条路线要覆盖尚未区分的路况，部分路况下可能比最短可行路线长最多 ${policy.worst_case_route_regret_m.toFixed(1)} 米。`;
  return `<div class="leaf"><b>停止查询，保留当前备选路线</b><div class="muted">共同可行路线：${esc(routeName[policy.best_robust_route_id]||policy.best_robust_route_id)}。${routeDifference}</div></div>`;
 }
 const branches=policy.branches.map(branch=>{
  const answer=Object.entries(branch.answer).map(([key,value])=>`${factName[key]||key}＝${value}`).join('，');
  return `<div class="branch"><b>收到回答：${esc(answer)}</b>${renderPolicy(branch.policy)}</div>`;
 }).join('');
 return `<div class="policy-node"><b>查询${esc(policy.source_id)}</b><div class="muted">本轮最多 ${policy.max_latency_s.toFixed(0)} 秒。可补信息：${policy.fields.map(f=>esc(factName[f]||f)).join('、')}。</div><div class="branches">${branches}</div></div>`;
}
function show(deadline){
 document.querySelector('#sources').innerHTML=D.source_directions.map(item=>`<article class="card"><b>${esc(item.source_id)}</b><div class="muted"><b>接入</b> ${esc(item.ingress)}<br><b>提取</b> ${esc(item.extract)}<br><b>用途</b> ${esc(item.use)}</div><span class="tag">${esc(item.boundary)}</span></article>`).join('');
 document.querySelector('#scenarios').innerHTML=D.route_scenarios.map(s=>{const routes=Object.entries(s.route_costs_m).filter(([,cost])=>cost!==null).sort((a,b)=>a[1]-b[1]);const best=routes[0];return `<article class="card"><b>${esc(s.label)}</b><div class="muted">最短可行路线：${esc(routeName[best[0]]||best[0])}<br>项目实算：${best[1].toFixed(1)} 米</div></article>`}).join('');
 const single=D.decision_relevant_scheduler[String(Math.min(deadline,20))];
 const adaptive=D.adaptive_scheduler[String(deadline)];
 const regret=adaptive.worst_case_route_regret_m;
 const status=adaptive.action==='query_source'?'找到可在时限内完成的多轮查证顺序':'当前时限内无法完成能减少路线后悔值的查证';
 const routeSummary=regret<=0.05?'按来源回答逐步确定路况后，系统在列出的模拟路况中都选到了对应的最短可行路线。':`因时限不足而保留同一条备选路线，在尚未区分的路况中最多会比最短可行路线长 ${regret.toFixed(1)} 米。`;
 document.querySelector('#result').innerHTML=`<span class="pill">${adaptive.action==='query_source'?'查询顺序已安排':'保留条件路线和备选'}</span><h3>${status}</h3><div class="muted">${routeSummary} 最慢查询路径 ${adaptive.worst_case_elapsed_s.toFixed(0)} 秒，共 ${adaptive.query_count} 次查询。</div><div class="tree">${renderPolicy(adaptive)}</div>`;
 const old=D.current_scheduler;
 const singleText=single.status==='scheduled'?`选择${single.source_id}`:'不安排单次查询';
 const adaptiveText=adaptive.action==='query_source'?`先查${adaptive.source_id}，按回答再决定`:'保留备选路线';
 document.querySelector('#comparison').innerHTML=`<tr><td>按可补字段数</td><td>${esc(old.source_id)}</td><td>通知能补多个记录字段，但字段多不代表足以区分道路状态。</td></tr><tr><td>只查一个来源</td><td>${esc(singleText)}</td><td>本例里通知只能分有效期，现场只能分开放或封闭。单查一项后，同一条备选路线在部分路况下会比最短可行路线长最多 321.3 米。</td></tr><tr><td>按模拟情景中的路线差安排多轮查询</td><td>${esc(adaptiveText)}</td><td>${deadline===20?'20 秒内先查通知，若仍有效再查现场，最慢路径 17 秒；按回答分支后，列出的模拟路况都选到了对应的最短可行路线。':'当前时限不够完成两类必要查询，不启动一个赶不上闭环的查询。'}</td></tr>`;
 document.querySelectorAll('[data-deadline]').forEach(button=>button.classList.toggle('active',Number(button.dataset.deadline)===deadline));
}
document.querySelectorAll('[data-deadline]').forEach(button=>button.addEventListener('click',()=>show(Number(button.dataset.deadline))));
show(20);
</script></body></html>""".replace("__DATA__", payload)


def main() -> None:
    data = _build()
    RESULT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    page = _page(data)
    PAGE.write_text(page, encoding="utf-8")
    PUBLIC_PAGE.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PAGE.write_text(page, encoding="utf-8")
    alias_page = page.replace(
        'href="../multisource_interactive_replay_v1/多源时空场景回放.html"',
        'href="multisource-scene-replay.html"',
    )
    PUBLIC_ALIAS_PAGE.write_text(alias_page, encoding="utf-8")
    print(json.dumps({"result": str(RESULT), "page": str(PAGE),
                      "public_pages": [str(PUBLIC_PAGE), str(PUBLIC_ALIAS_PAGE)],
                      "checks": data["checks"],
                      "baseline_choice": data["current_scheduler"].get("source_id"),
                     "single_query_20s": data["decision_relevant_scheduler"]["20"]["status"],
                      "adaptive_8s": data["adaptive_scheduler"]["8"]["action"],
                      "adaptive_16s": data["adaptive_scheduler"]["16"]["action"],
                      "adaptive_20s_first_source": data["adaptive_scheduler"]["20"].get("source_id"),
                      "adaptive_20s_query_count": data["adaptive_scheduler"]["20"]["query_count"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
