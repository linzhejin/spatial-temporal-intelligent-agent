# 校园路网时态路线受控回放 v2

此实验使用仓库缓存的 WHU 校园图和生产路线算法，但**道路事件、事件时间窗和事件真值均由脚本模拟**。它不是现场道路观测、真实供应商事件、真实独立来源融合或安全率估计。

## 复现

在仓库根目录运行：

```powershell
python experiments/campus_network_route_replay_v2/run_replay.py
```

固定输入在 `cases.json`：4 对起终点、步行和 shortest 策略、固定出发 epoch。每对先用 `spatial.routing.compute_route` 求基线路线，再从实际基线路线中点选一条有向边。脚本为该边构造两个只用于实验的事件时间窗：

1. **overlapping_synthetic_closure**：事件在模型预计经过该边的时段内生效。`spatial.temporal_routing.compute_route_with_temporal_conditions` 应约束该边并重新规划。
2. **event_after_route_window**：事件在基线路线预计到达后才开始。路线应保持不变。

脚本会断言重叠事件的目标边从结果路线消失，且晚到事件既不影响目标边也不改变路径。所有路径、事件窗口、距离、估计时间、迭代结果和故障分母写入 `paired_rows.csv`；图、输入及生产模块指纹写入 `summary.json`。

## 本次结果

- 使用图：`data/whu_road_network.graphml`，5,087 节点、14,622 条有向边，SHA-256 `94a5fa3cc4c1c98d97e034eb05c05b68e7d4ae1144a7471791550056dc432a41`。
- 重叠模拟封闭：4/4 条路线避开指定有向边，4/4 发生路径变化，时态求解收敛 4/4。
- 路线到达后才生效的模拟封闭：4/4 路线不变，未提前移除目标边，时态求解收敛 4/4。

这些计数只证明当前生产路线/时态函数对这 4 个人工控制场景的执行行为。图的拓扑来自本地项目数据，但实时通行状态没有经现场核实；实验不运行 Flask API、授权检查、GPS、浏览器、Amap 或其他来源适配器。只测 walk/shortest。不能据此宣称真实多源融合、校园现场优势、算法普遍正确或现场安全。
