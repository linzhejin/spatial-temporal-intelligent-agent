# 多源查证与路线决策自适应调度（研究原型）

## 目的

当前 `agents.scene_source_scheduler.choose_next_source` 按可补字段数量、最长响应时间和来源编号安排查询。它适合补齐记录，却不会判断一个字段是否能让行程选择更好的路线。第一版路线后悔值原型只能评估一个来源，本版增加有限情景下的自适应多轮查询树，允许智能体根据上一条来源的回答决定是否继续查。

本原型把来源查询和路线选择放到同一组有限情景中。每种道路状态先有各条候选路线的可行性与项目实算距离。来源回答把道路情景分组。旧版只评估一个来源，本版对剩余时间内可能完成的来源顺序作有限枚举，收到每个回答后继续查证或停止，最后保留一条在未决情景中都可行的路线。

这里的路线后悔值是相对每种情景下最短可行路线的额外距离，不是统计置信度，也不代表实际用户一定会多走。算法按最坏路线后悔值、最坏查询时间、查询轮数和来源编号依次比较策略。它假设输入情景和来源回答准确、响应上界可靠，不使用来源可信概率。输入最多 12 个情景和 10 个来源，用于小规模离线演示。

## 当前演示

本地打开 `index.html`，或访问线上独立静态页
`https://whuspati.online/research/multisource-route-policy.html`，切换“8 秒”“16 秒”和“20 秒”。
公开页面由本实验脚本同步生成，不依赖线上导航 API。
该页也可从[多源情景与路线回放](https://whuspati.online/research/multisource-scene-replay.html)打开。

- 当前按字段数的调度在 20 秒时选公开通知，因为它声明可以补三个缺项字段。这个规则没有判断查询结果是否足以改变路线。
- 单次路线后悔值规则发现通知或现场核实都不能单独消除歧义，因此不安排单次查询。
- 自适应策略在 20 秒时先查通知。若通知已过期就停止查询；若通知仍有效，再查现场状态。最慢查询路径为 17 秒。按来源回答分支后，系统在列出的模拟路况中都选到了对应的最短可行路线。这个结果只说明给定情景和模拟回答下的路线选择。
- 8 秒或 16 秒不足以完成两类必要查证，因此不启动一个赶不上闭环的查询，保留路线备选。
- 通知、现场、图片和外部交通回答，以及 5 秒、12 秒响应上界均为构造输入。分支代表假设回答，不代表真实适配器输出。

路线距离从 `experiments/multisource_interactive_replay_v1/replay_data.json` 的生产路线回放输出读取，并与 `verification_summary.json` 交叉核对，对应固定校园图与端点；结果 JSON 还记录基线和保底路线的边数与边序列哈希。通知、现场、图片和外部交通的情景回答，以及 5 秒、12 秒延迟均为构造输入。步行路线不使用高德驾车交通结果。

## 复跑

```powershell
python experiments/decision_relevant_source_scheduler_v1/run_experiment.py
pytest -q --basetemp experiments/.pytest-decision-scheduler-20261225 tests/test_decision_relevant_source_scheduler.py tests/test_decision_relevant_source_scheduler_replay.py
python experiments/decision_relevant_source_scheduler_v1/smoke_browser.py
```

结果写入 `decision_scheduler_results.json`，页面写入 `index.html`。检查覆盖字段数规则、单次查证不足、多轮策略分支、8/16 秒时保留备选、20 秒时两类来源顺序查询、最坏路径耗时 17 秒，以及构造情景下后悔值从 321.3 米降至 0 米。浏览器脚本会真实打开本地 HTML，检查四类来源、策略树、时限切换和窄屏布局。

## 方法定义

令有限道路情景集合为 \(\Omega\)，候选路线集合为 \(R\)。在情景 \(\omega\) 下，\(R(\omega)\subseteq R\) 是可行路线集合，\(c(r,\omega)\) 是项目路线程序计算的路线距离。该情景下的最优可行代价为

\[
c^*(\omega)=\min_{r\in R(\omega)}c(r,\omega).
\]

对一组当前无法再区分的情景 \(B\)，必须选一条在整组情景下均可行的路线。其最坏路线后悔值定义为

\[
\mathrm{Reg}(B)=\min_{r\in\cap_{\omega\in B}R(\omega)}\max_{\omega\in B}\bigl[c(r,\omega)-c^*(\omega)\bigr].
\]

单次来源 \(q\) 在不同情景下的模拟回答产生分组 \(\Pi_q\)。单次查证后的最坏后悔值为

\[
J(q)=\max_{B\in\Pi_q}\mathrm{Reg}(B),\qquad J_0=\mathrm{Reg}(\Omega).
\]

自适应策略把每个来源的模拟回答映射为情景分支。对当前仍可能的情景组 \(B\)，停止查询的代价为 \(\mathrm{Reg}(B)\)。若查来源 \(q\)，回答将情景拆成子组 \(B_y\)，并消耗其最长响应上界 \(t_q\)。有限时域递推为

\[
V(B,Q,T)=\min\left\{\mathrm{Reg}(B),\min_{q\in Q:t_q\le T}\max_{y\in Y_q(B)}V(B_y,Q\setminus\{q\},T-t_q)\right\}.
\]

其中 \(Q\) 是尚可查询的来源，\(T\) 是剩余时间，\(Y_q(B)\) 是来源 \(q\) 在当前情景组中可能返回的答案。算法枚举输入范围内的查询树，先最小化终端最坏路线后悔值，再比较最坏查询时间、查询轮数和来源编号。某个来源第一步不必立即降低后悔值，只要后续查询能形成更好的完整策略，它仍可被安排。无可改进策略时停止查询，保留共同可行路线。

计算规模随情景数、来源数和回答组合增长。当前实现限制最多 12 个情景、10 个来源。这里的精确性只针对给定有限输入成立，不能说明情景覆盖真实校园，也不能替代真实回答与时延校准。

## 与成熟方法的关系及本原型边界

这一思路受到决策依赖的信息发现与不确定旅程规划启发。它把“先查什么、收到回答后查不查下一项”写成有限情景下的自适应决策树，并以最坏路线后悔值为目标。本原型没有实现文献中的精确分解算法、K-adaptability 整数规划或 POMDP/贝叶斯信息价值计算，也没有让真实来源适配器逐次回灌回答。

可供方法定位复核的公开研究：

- Vayanos, Georghiou, and Yu, *Robust Optimization with Decision-Dependent Information Discovery*, [arXiv:2004.08490](https://arxiv.org/abs/2004.08490)。
- Paradiso, Georghiou, Dabia, and Tönissen, *Exact and Approximate Schemes for Robust Optimization Problems with Decision-Dependent Information Discovery*, *INFORMS Journal on Computing* 37(6), 2025, [DOI: 10.1287/ijoc.2023.0290](https://doi.org/10.1287/ijoc.2023.0290). Its open research code includes robust shortest path and sensor placement/orienteering formulations at [INFORMSJoC/2023.0290](https://github.com/INFORMSJoC/2023.0290).
- Botea and Braghin, *Contingent versus Deterministic Plans in Multi-Modal Journey Planning*, ICAPS 2015, [AAAI proceedings PDF](https://cdn.aaai.org/ojs/13691/13691-40-17209-1-2-20201228.pdf).

来源回答可靠性、情景覆盖真实度、响应上界的实测校准，以及多来源事实抽取与这些情景之间的映射均未验证。该函数尚未接入线上路线调度，没有替换生产规则。当前结果只支持有限构造情景下的策略对照，不能支持真实来源融合效果结论。
