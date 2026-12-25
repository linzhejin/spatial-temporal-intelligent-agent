# 校园多源时空约束演示

## 打开演示

双击 `校园多源约束演示.html` 即可在浏览器中打开。页面、照片、路网和路线结果都嵌在这一个 HTML 文件里，不需要登录、启动服务或访问在线地图。

页面可切换四种路线条件，并播放/重置条件规划过程。路线回放采用固定校园路网、起终点、驾车方式和出发时刻。

## 复跑结果

在项目根目录执行：

```powershell
python experiments/multisource_unified_case_v1/build_demo.py --reuse-vision
```

这会重新调用项目管理端接口、交通解析/匹配逻辑和智能体 `plan_route` 工具，写入本目录的 `case_result.json` 并生成单文件页面。线索、审核、事件和路线快照都写入临时隔离目录，不写产品数据库或持久道路事件文件。

只改页面模板、不重新计算路线时执行：

```powershell
python experiments/multisource_unified_case_v1/build_demo.py --render-only
```

要重新执行视觉识别，可省略 `--reuse-vision`。该操作需要项目外的本地 OWL-ViT ONNX 模型与其运行环境。模型候选和照片 SHA-256 保存在 `vision_result.json` 与 `case_result.json`。

如需查看四张历史调研照片的独立模型输出，可执行：

```powershell
python experiments/multisource_unified_case_v1/audit_photo_candidates.py
```

该命令会在本目录生成 `image_candidate_inventory.json`，记录每张照片的 SHA-256、候选数、未校准分数、模型版本和审核状态。候选数不是准确率，也没有改变主回放选用的照片。候选只供人工复核，不表示模型识别了道路封闭或通行状态；结果不写入产品数据库。

当前四张照片的一次本地推理分别返回 1、2、0、0 个候选；产生候选的分数为 0.1007、0.1344 和 0.1144，均为未校准检测分数。由于没有独立标注，这些数量和分数只描述该次模型输出，不支持准确率、召回率或真实路况识别能力结论。`verify_demo.py` 在清单存在时会核对四张照片哈希、模型身份及所有候选仍需人工复核。

运行轻量产物校验：

```powershell
python experiments/multisource_unified_case_v1/verify_demo.py
```

Chromium 页面交互验收并生成整页截图：

```powershell
python experiments/multisource_unified_case_v1/smoke_browser.py
```

## 数据来源及边界

| 来源 | 本次演示中实际使用的材料 | 接入和处理 | 证据边界 |
| --- | --- | --- | --- |
| 现场图像 | 本地历史调研照片，调用项目视觉识别代码和本地模型 | 识别施工相关候选，保留待人工核对状态，再走管理线索接口 | 照片、推理与候选是真实本地输入；照片的具体路段、时刻和本次复核结论为模拟 |
| 校园管理登记 | `SIM-DEMO-001` 模拟登记 | 通过项目管理端登记接口入库，绑定校园有向路段；与图像线索一起通过事件采纳接口 | 记录、时段、封闭事实和审核过程是演示输入 |
| 道路交通 | 一条模拟的高德交通态势格式道路记录 | 调用项目响应解析、校园道路匹配和通行成本代码 | 此回放的速度、状态和发生时刻为模拟；历史公开接口探测单独列出，未用于本路线组 |

## 一组实际计算的路线对照

系统把异构线索归到同一组字段：校园有向路段、有效起止时间、通行方向、出行方式、约束类型、来源与核实状态。规划时先按出发时间、路段方向和出行方式筛选适用约束；确认封闭作为不可通行边，交通缓行作为时间成本，待核线索不直接封路，而进入条件路线的情景分支。智能体在共同路段后安排核实，按反馈切换路线，超时则保留保底方案。

| 情形 | 距离 | 预计用时 | 说明 |
| --- | ---: | ---: | --- |
| 无约束 | 2,077.4 m | 5.0 min | 基线路线经过模拟施工边 |
| 仅施工 | 2,152.4 m | 5.2 min | 施工边被避开，距离增加 75 m |
| 仅交通 | 2,077.4 m | 5.5 min | 路径长度不变，缓行成本增加模型用时 |
| 施工与交通 | 2,152.4 m | 5.7 min | 两种约束进入同一次规划 |

条件规划使用保留备选、途中核实、超时回退的项目实现。输出包括约 739 m 的共同路段、约 136 s 的核实截止时间，以及“确认畅通”“确认封闭”“未确认走保底”三类分支。这个回放展示已有规划流程如何使用多源线索，输入中的人工核实仍为模拟。

另有一条历史高德接口探测记录，时间为 2026-12-24 20:53（中国标准时间）。当次返回 31 条道路，匹配到校园路网的 17 条道路/221 条有向路段；该次路线快照没有载入缓行约束。它能说明项目适配器曾接到供应商返回，但不代表当前路况，也不是上表结果的输入。

所有用时都是模型估计，不是现场旅行时间。演示不代表道路状态已由校方确认，也不把接口一次返回称为持续实时监测。

## 对应的项目入口

- 图像候选：`vision.construction_assist.run_construction_assist`，再由 `/api/manager/clues/from-vision` 转为待核线索。
- 管理登记：`/api/manager/clues`。道路绑定与审核通过后，由 `api.road_clue_adoption.adopt_road_clue` 合并线索来源并形成道路事件。
- 交通信息：`spatial.live_traffic.fetch_live_traffic`、`_normalize_provider_response` 与 `match_traffic_roads`。
- 路线调用：`agents.tools._prepare_route_context` 和 `execute_tool("plan_route", ...)`；条件路线在 `agents.route_scenario_handler` 与 `agents.conditional_execution` 中生成。
