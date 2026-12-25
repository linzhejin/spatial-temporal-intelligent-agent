# 按路线决策选择查证来源（研究原型）

## 目的

当前 `agents.scene_source_scheduler.choose_next_source` 优先选择能补齐较多字段的来源。字段数量能帮助完成资料收集，但不能回答一个关键问题：来源返回后，路线是否会改变？本原型将一组可能的道路状态分别送入项目既有路线计算，比较每个来源回答会把这些情景分成哪些组，再优先选择能够最大幅度减少路线差异、且预计能在剩余时限内返回的来源。

算法没有来源可信概率。它假设输入中列出的来源回答准确，因此只是有限场景下的“最坏情况路线差异”原型，不等同于现实查证收益、期望信息价值或经校准的来源调度器。

## 当前演示

打开 `index.html`，切换“剩 8 秒”和“剩 20 秒”。

- 8 秒时，公开通知虽然能补几项字段，却无法区分有效期间道路开放还是封闭。现场核实要 12 秒，超出剩余时限。原型因此保留备选路线。
- 20 秒时，现场核实可以区分“封闭且有效”“开放且有效”“封闭但已过期”，调度器选择现场核实。
- 现行字段补齐规则会选择公开通知，因为其声明可补字段较多。该差异说明调度目标的不同，不代表现行规则错误或原型已证明更优。

路线距离来自 `experiments/multisource_interactive_replay_v1/verification_summary.json`，对应固定校园图与端点。通知、现场、图片和外部交通的情景回答，以及 5 秒、12 秒延迟均为构造输入。步行路线不使用高德驾车交通结果。

## 复跑

```powershell
python experiments/decision_relevant_source_scheduler_v1/run_experiment.py
pytest -q --basetemp experiments/.pytest-decision-scheduler-20261225 tests/test_decision_relevant_source_scheduler.py tests/test_decision_relevant_source_scheduler_replay.py
```

结果写入 `decision_scheduler_results.json`，页面写入 `index.html`。检查包含当前规则选择公开通知、短时限保留备选、长时限选择现场核实、封闭路线距离高于基线以及未使用概率模型。

## 方法定义

令有限情景集合为 \(\Omega\)，每个情景由项目路线程序得到可达性、路线边序列标识和路线距离。来源 \(q\) 在各情景下的模拟回答将 \(\Omega\) 划分为若干组 \(\Pi_q\)。每组内部仍然可能发生的路线差异记为

\[
A(B)=\bigl(\mathbf{1}[\text{可达性不一致}],\;|\{\pi(\omega):\omega\in B\}|,\;\max_{\omega\in B}d(\omega)-\min_{\omega\in B}d(\omega)\bigr).
\]

来源的最坏情况剩余差异为 \(\max_{B\in\Pi_q}A(B)\)，按字典序优先最小化该量，再比较响应上界与来源编号。只有能严格降低基线差异、适用于当前出行方式、来源谱系未重复且时限可满足的来源才会入选。否则结果为保留条件方案。

距离范围是路线长度差，不是统计置信度。有限情景是否覆盖真实状态、来源回答能否可靠区分情景、延迟上界是否实测，均未验证。该函数尚未接入线上路线调度，也没有替换生产规则。
