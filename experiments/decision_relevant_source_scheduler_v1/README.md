# 按路线决策选择查证来源（研究原型）

## 目的

当前 `agents.scene_source_scheduler.choose_next_source` 按可补字段数量、最长响应时间和来源编号安排查询。它适合补齐记录，却不会判断一个字段是否能让行程选择更好的路线。

本原型把来源查询和路线选择放到同一组有限场景中。每种道路状态先有各条候选路线的可行性与项目实算距离。一个来源的可能回答将道路场景分组。对每组，算法计算必须提前选一条在组内都能走的路线时，最坏情况下比该场景最短可行路线多走多少。然后选择能降低“最坏多走距离”的来源，并检查出行方式、来源谱系和剩余时限。

这里的路线后悔值是相对每种情景下最短可行路线的额外距离，不是统计置信度，也不代表实际用户一定会多走。算法没有来源可信概率，假设输入的来源回答准确。它是有限情景下的确定性调度启发式，不是完整的 K-adaptability 求解器，也不是已校准的信息价值模型。

## 当前演示

打开 `index.html`，切换“剩 8 秒”和“剩 20 秒”。

- 8 秒时，公开通知能补几项文本/时段字段，但“有效期间开放”和“有效期间封闭”仍在同一组。这个组里安全的共同路线是绕行，最坏路线后悔值为 321.3 米。现场核实模拟需要 12 秒，超出时限，因此系统保留备选路线。
- 20 秒时，现场核实回答道路状态和有效时间，三个可能场景被分开，可按各自最短可行路线执行。模型中的最坏路线后悔值从 321.3 米降到 0，调度器选择现场核实。
- 现行字段补齐规则选择公开通知，因为它声明能补三项字段。差异体现了两个调度目标，不表示现行规则错误，也不能据此宣称真实查证收益。

路线距离从 `experiments/multisource_interactive_replay_v1/replay_data.json` 的生产路线回放输出读取，并与 `verification_summary.json` 交叉核对，对应固定校园图与端点；结果 JSON 还记录基线和保底路线的边数与边序列哈希。通知、现场、图片和外部交通的情景回答，以及 5 秒、12 秒延迟均为构造输入。步行路线不使用高德驾车交通结果。

## 复跑

```powershell
python experiments/decision_relevant_source_scheduler_v1/run_experiment.py
pytest -q --basetemp experiments/.pytest-decision-scheduler-20261225 tests/test_decision_relevant_source_scheduler.py tests/test_decision_relevant_source_scheduler_replay.py
python experiments/decision_relevant_source_scheduler_v1/smoke_browser.py
```

结果写入 `decision_scheduler_results.json`，页面写入 `index.html`。检查包含旧调度规则选择公开通知、短时限保留备选、长时限选择现场核实、路线后悔值从 321.3 米降至 0 米，以及未使用来源概率模型。浏览器脚本会真实打开本地 HTML，并检查时限切换、结果文字和窄屏布局。

## 方法定义

令有限道路情景集合为 \(\Omega\)，候选路线集合为 \(R\)。在情景 \(\omega\) 下，\(R(\omega)\subseteq R\) 是可行路线集合，\(c(r,\omega)\) 是项目路线程序计算的路线距离。该情景下的最优可行代价为

\[
c^*(\omega)=\min_{r\in R(\omega)}c(r,\omega).
\]

对一组当前无法再区分的情景 \(B\)，必须选一条在整组情景下均可行的路线。其最坏路线后悔值定义为

\[
\mathrm{Reg}(B)=\min_{r\in\cap_{\omega\in B}R(\omega)}\max_{\omega\in B}\bigl[c(r,\omega)-c^*(\omega)\bigr].
\]

来源 \(q\) 在不同情景下的模拟回答产生分组 \(\Pi_q\)。查证后的最坏后悔值为

\[
J(q)=\max_{B\in\Pi_q}\mathrm{Reg}(B),\qquad J_0=\mathrm{Reg}(\Omega).
\]

只有当 \(J(q)<J_0\)，且来源适用于当前出行方式、谱系未重复、声明的最长响应时间不超过行程剩余时限时，来源才有资格进入排序。算法按 \(J(q)\)、响应上界和来源编号依次排序。如果没有合格来源，则不查询并保留条件路线/备选方案。每获得一个真实回答后，可缩小情景集合并重新计算，但本演示尚未实现真实适配器逐次回灌。

## 与成熟方法的关系及本原型边界

这一思路受到两类成熟方法启发。其一，决策依赖的信息发现研究把“什么时候花资源查信息”纳入多阶段稳健优化，常以预留若干候选策略并在观测后择优的 K-adaptability 近似处理。其二，不确定旅程规划把多条可行路径组织成执行时按结果选择的条件策略。本原型只借鉴“查证选择会影响何时能知道什么”以及“路线要为未决情景保留可行后备”这两个建模思路；目前实现的是一个有限场景 minimax-regret 排序规则，没有实现文献中的精确分解算法、K-adaptability 整数规划或 POMDP/贝叶斯信息价值计算。

可供方法定位复核的公开研究：

- Vayanos, Georghiou, and Yu, *Robust Optimization with Decision-Dependent Information Discovery*, [arXiv:2004.08490](https://arxiv.org/abs/2004.08490)。
- Paradiso, Georghiou, Dabia, and Tönissen, *Exact and Approximate Schemes for Robust Optimization Problems with Decision-Dependent Information Discovery*, *INFORMS Journal on Computing* 37(6), 2025, [DOI: 10.1287/ijoc.2023.0290](https://doi.org/10.1287/ijoc.2023.0290). Its open research code includes robust shortest path and sensor placement/orienteering formulations at [INFORMSJoC/2023.0290](https://github.com/INFORMSJoC/2023.0290).
- Botea and Braghin, *Contingent versus Deterministic Plans in Multi-Modal Journey Planning*, ICAPS 2015, [AAAI proceedings PDF](https://cdn.aaai.org/ojs/13691/13691-40-17209-1-2-20201228.pdf).

来源回答可靠性、情景覆盖真实度、响应上界的实测校准，以及多来源事实抽取与这些场景之间的映射均未验证。该函数尚未接入线上路线调度，没有替换生产规则。
