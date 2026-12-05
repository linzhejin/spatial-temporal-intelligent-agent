# 珞珈智行：当前进度与接手交接

核对时间：2026-11-30（北京时间）。本轮系统排查访客端与管理端交互，修复管理台长道路名导致事件类型后缀被截断的问题，并通过回归、双远端同步和生产部署；11 月 29 日的导航与语音修复继续生效。论文稿件与论文实验记录未处理。下方旧交接和研究记录按各自日期理解。

**当前状态：**生产功能提交 `263ccc1` 已同步至 GitHub、Gitee 和生产，包含 11 月 29 日的路线/语音修复与本轮管理台静态修复。生产从 `d0920f8` 快进更新；本轮只改前端静态资源，未重启服务。四个服务均为 active，公网 `/health` 返回 200/ok，管理台脚本版本为 `20261130-event-name-limit-v1`。

## 0. 当前产品与发布状态（2026-11-30）

- 生产 `/home/ubuntu/campus-spatial-intelligence-agent` 的功能代码为 `263ccc1`；`whu-walker`、`whu-agent-worker`、`whu-vision-worker`、`whu-vision-trial-worker` 均 active。本机与公网 `/health` 返回 200，状态为 `ok`；公网 Service Worker 为 `whu-walker-v145`，管理台脚本版本为 `20261130-event-name-limit-v1`。
- 2026-11-30 交互层修复提交 `263ccc1` 已推送 GitHub、Gitee 并快进部署，旧版本为 `d0920f8`。发布前管理台 HTML/JS 备份位于 `/home/ubuntu/luojia-release-backups/manager-ui-20261130-263ccc1-from-d0920f8`，文件哈希与旧提交对象核对一致；无数据库迁移，静态更新未重启服务。公网 `/manager`、版本化 JS 与 `/health` 均返回 HTTP 200，服务端 JS 与提交对象一致。详见[84 号交互层验收记录](docs/development/84_用户交互层系统排查与修复验收_20261130.md)。
- Android 更新包已发布为 1.4.3（versionCode 8），SHA-256 为 `98f9894666e9508b77036dc6510b3d9b28ff2e10ee88166cadfd91c872b9bbc5`。生产清单与公网实际 APK 字节哈希一致，APK 签名证书与上一版一致。
- 发布前数据库、环境配置、道路事件文件和四个服务单元的备份已在临时库恢复验证：`/home/ubuntu/luojia-release-backups/20261129T100404Z-44800596`。备份时 Agent 与视觉任务队列均为空；本次无数据库迁移。
- 本轮验收：JavaScript 259/259、路线状态和重算 API 47/47、Service Worker 浏览器升级/回退 1/1 通过；Android APK 编译、包版本检查和签名验证通过。尚未在实体手机上验证持续收音，也未进行校园实地 GPS 偏航测试，相关硬件行为不视为现场验收通过。详见[83 号上线验收记录](docs/development/83_偏航重算与语音续听上线验收_20261129.md)。
- 本次交互层复核：JavaScript 259/259、浏览器 59 项通过/29 项可选环境门控跳过、课程路网与玉兰二门路线测试 12/12 通过。未运行的可选场景、实体 Android 设备和校园现场核验边界见 84 号记录。
- 已接入线索来源为官方通知（A 级）、网页检索（C 级）、无人机巡检影像（B 级）、用户现场上报（B 级）。天气预警、交管接口、校内电子屏和历史记录采集器保持关闭，不向管理员或用户宣称已经接入。任何来源都只产生待核线索，不会自动发布。
- 管理台线索接口为 `GET/POST /api/manager/clues`、`POST /api/manager/clues/from-vision`、`GET/PATCH /api/manager/clues/<id>`、`POST /api/manager/clues/<id>/adopt` 和 `/reject`；采用现有双通道管理员鉴权。智能体工具总数为 17，其中新增 `query_road_clues`、`collect_road_clues`、`report_field_clue`。
- 线索 JSON 文件尚未创建；路况事件仍使用既有 `ROAD_CONDITIONS_FILE`。2026-11-23 发布前的数据库与路况文件备份记录为 `/home/ubuntu/luojia-release-backups/20261123T134356Z-94dbc20e`。
- 线索与智能体测试 273/273、智能体及规划回归 351/351、线索复核浏览器 E2E 1/1、事件控件浏览器回归 27/27 通过；全量校园数据结构校验通过。路段标注仍有 9,510 条占位说明，本次未把它们当成实测数据。
- 生产图片通道已复用既有 DeepSeek Flash 配置，真实武汉大学通知截图抽取成功，置信度 0.95；未写入生产线索或道路事件。通知文本没有明确年份，因此生效起止时间保持空值。
- E3 运行记录为诊断性质，`formal_ready: false`，不能作为正式论文实验结论。相机标定工具通过代码或合成测试，不等于相机已完成校园现场标定或定位精度验收。

## 历史方向重置记录（2026-11-16）

产品方向回到“影像自动对应路段”：视频用 SRT、照片用 EXIF/XMP 读取位置与姿态，配合相机内参算出地面覆盖范围，再由覆盖范围与路网相交给出候选路段；人工只确认道路是否真受影响，不再承担把影像放到地图上的定位工作。实施计划见 `.trae/documents/影像自动对应路段恢复与方向纠偏.md`，产品分支为 `codex/vision-auto-localization-20261116`。

论文验收、Songdo/CRASAR 复核、检查点与标注线已冻结在 `codex/vision-road-registration-20261113`（标签 `research/vision-acceptance-20261116`），不合并进 `main`。跑偏方向的文档与实验产物已移到 `research/local/vision_acceptance_20261116/`，不再出现在 Git 状态和产品文档索引里。

当前阻塞：相机内参与离地高度现场标定。未标定前只显示“姿态参考”，不自动预选路段；标定门槛与回退开关见计划文件。不要因为本次方向调整就宣称自动定位已验收，也不要修改路线权重或发布闸门。

## 1. 从哪里接手

本节的主线、生产服务和客户端信息是此前交接快照，不是 2026-11-19 的线上核验结果。当前本地代码状态见第 0 节；当前代码事实见下方自动生成区。

- 当前主线：`C:\Users\HUAWEI\Desktop\campus-spatial-intelligence-agent`，分支 `main`。交接时本机 HEAD、GitHub `main`、Gitee `main` 和生产 HEAD 均为 `6b0ee95`。
- 生产：`ubuntu@whuspati.online`，目录 `/home/ubuntu/campus-spatial-intelligence-agent`。`whu-walker`、`whu-agent-worker`、`whu-vision-worker`、`whu-vision-trial-worker` 当时均为 active，`/health` 为 ok。
- `6b0ee95` 管理台状态横幅只显示后端合并的能力提示，不再附加旧对照模型的加载状态（曾出现“可用”与“加载失败”并存）；试用提示改为“这是试用影像，结果不能发布为校园路况。”；管理台脚本版本为 `20261110-manager-status-v3`，Service Worker 仍为 `whu-walker-v129`。不要把 [64 号积水记录](docs/development/64_积水图片辅助识别实施与上线状态_20261110.md) 中的 `71b5f32` 和 `v128` 当成最新生产版本：它们是那次发布的历史证据。
- Android App 为 `1.4.2`、versionCode `7`；本轮网页和积水功能不需要重新安装 APK。用户此前对对话体验给过正面反馈，但本次影像功能和最新网页在 App 真机上的逐项验收仍待用户反馈；手机尺寸浏览器不等于真机。
- 本地资料入口：`C:\Users\HUAWEI\Desktop\homework\珞珈智行`；其中 `04_代码\本地仓库` 是指向桌面仓库的 Junction，`当前交接` 入口指向本文件。[项目目录说明](docs/项目目录说明.md)与 `04_代码\工作区索引.txt` 已于 2026-11-10 按收拢后的 8 个工作区重写，可直接作为当前入口；更早的索引版本是历史快照。

交接前的桌面仓库已有用户工作：`docs/README.md` 修改、`.screenshots/`、未跟踪的 60 号和 63 号记录。60／63 号与 `.screenshots/` 已按 2026-11-16 的方向重置移到 `research/local/vision_acceptance_20261116/`，不再属于产品文档索引；需要历史证据时从该目录读取，不要搬回 `docs/development/`。

## 2. 产品和对话框架

珞珈智行面向武汉大学校园地点查询、路线、天气和道路事件。用户端为手机／电脑网页和 Android WebView；管理台为 `/manager`。路网与计算使用现有校园数据、NetworkX/OSMnx 和地图服务；生成数据统计见文末自动事实区，但生成时的 Git 提交号不是当前生产版本。

- 新版主路径让 DeepSeek 阅读当前会话全部**已接受**的用户和助手原文、交互、任务状态及结果引用，决定任务关系和工具调用。不要回到“换一批／换几家”等固定话术分支修补。前端单条输入当前限制 200 字，新会话消息接口 500 字；完整会话仍受模型总输入上限影响。
- 入口和调用链：`static/js/app.js` → `api/conversations.py` 的会话消息接口 → `storage/task_repository.py` → `jobs/worker.py` → `agents/context_builder.py`、`agents/workflow.py`、`agents/dialogue.py` → 地点／路线／天气／路况工具 → 回复、卡片和地图。`api/runs.py` 提供运行轮询与取消。服务端负责会话归属、版本、地点 ID、任务状态和迟到结果校验；旧接口及旧模式保留兼容，不能等同于新版完整会话。
- 起点、地点搜索中心、半径、活动要求、已展示候选、已选地点和路线偏好分别保存。默认搜索半径 1 公里；用户只说扩大时按两倍增加，上限 5 公里。任务总期限 75 秒，服务错误应保留需求并提供重试，不能伪装成语义追问。
- 用户确定的会话规则：普通切后台返回及页面刷新继续会话；彻底关闭／划掉或强制停止后重开开始空白会话；系统重建继续原会话。原生启动会话标识在 `android-app/src/online/whuspati/app/MainActivity.java`。这些行为已有浏览器和代码验收，逐项真机验证仍需单独记录。
- 回答与界面要求：日常回复平实简短，不复述卡片、来源编号、内部处理步骤或冗长报告；保留范围、道路封闭等影响选择的具体事实。不要把可靠性问题通过截断回答掩盖。

证据：[50 号框架与 App 记录](docs/development/50_模型主导会话与App生命周期_20261106.md)、[53 号复核](docs/development/53_对话框架复核与验收_20261107.md)、[56 号交互发布与工作区收拢](docs/development/56_交互层发布收尾与工作区收拢_20261108.md)。53 号的七轮真实 DeepSeek／地图／天气检查支持当时的调用链，不能证明所有表达或现场道路均正确。

## 3. 影像、积水与道路事件

### 生产已开放的范围

- 管理员选择“积水辅助识别（图片）”：上传照片、圈选路面、查看疑似积水轮廓、确认或排除候选、选择具体道路边和影响方式，再按现场依据发布／撤销。新积水候选默认“仅提示”；缓行和封闭须明确选择影响方式及出行方式。`purpose=trial` 的公开素材即使被确认，也由服务器禁止转成真实路况。
- 使用 Doodleverse FloodNet Res-UNet v7，FP32 ONNX SHA-256 `1ef47ccd3aef9cafee359485cfb38c65edcd6625e1552d02e23afacd98f7eb52`，概率阈值 `0.001`、圈选路面疑似积水比例阈值 `0.08`。生产模式为 `assisted_review`，`field_validated=false`；事故识别关闭，视频积水不在首版。
- 用户已明确接受**人工辅助模式不以校园现场精度报告为开启前置条件**。这不代表现场模型精度达标：模型可误报、漏报，不推断水深或实际通行能力；发布真实路况前仍需管理员核对现场。
- 单图完整分析共用 120 秒期限；人车检测和积水分割顺序运行、受监管子进程回收，取消要求 5 秒内终止。视觉 worker 通过数据库全局锁协调负载。试用 worker 完成任务后会正常退出，由 systemd 重新启动，期间可能有数秒等待；不能仅凭重启计数认定崩溃。
- 影像建议当前仍是“邻近道路参考”，未标定姿态／掩膜投影不投入生产；2026-11-16 起按第 0 节恢复自动定位，标定通过前不得把姿态结果写成已定位。候选、复核、拍摄时间、现场依据、具体 `edge_ref`、绑定令牌、方向和路网版本由服务端核验。相关代码见 `vision/worker.py`、`vision/assisted_image*.py`、`vision/specialized.py`、`vision/model_release.py`、`api/routes.py`、`storage/vision_repository.py`、`static/js/manager.js` 和 `spatial/road_conditions.py`。

### 验收与边界

- 2026-11-10 的实际模型链路在隔离数据库和真实浏览器完成提示、缓行、封闭、发布和撤销；公网以 `purpose=trial` 的公开图片实际生成并确认候选，另一个任务取消到终态为 0.835 秒，未创建虚假校园路况。四种页面宽度与真实 Service Worker 升级／回退当时通过。[64 号记录](docs/development/64_积水图片辅助识别实施与上线状态_20261110.md)包含原始失败、回退和证据，不能改写为全部首次通过。
- 64 张验证图和 69 张测试图的原模型／ONNX 数值对照通过：最大面积比例差约 0.211 个百分点、汇总掩膜 IoU 0.99837、8% 候选决策一致。这是**转换一致性**，不是识别准确率。
- 在公开 Ian 测试主样本中，Doodleverse 以 0.001 阈值检出积水 25/30，干燥道路正确 19/30；后者未达原选模 80% 门槛，且不能排除训练场景重叠。用户后来授权人工辅助上线，不应把旧对照结论篡改成通过，也不能把公开样本当校园现场精度。详见 `research/local/vision_acceptance_20261116/63_事故与积水模型对照验收_20261109.md`。
- Linux 完整 worker 在 640 MiB、75% CPU、无交换下连续处理 10 张混合图片；大图预检峰值 616.09 MiB，余量约 24 MiB。现有服务器已能运行，不需要先申请 GPU，但小规模检查不保证长时间或高并发稳定。
- 本地证据：`D:\LuoJiaValidation\doodleverse_onnx_parity_low_memory_20261110.json`、`D:\LuoJiaValidation\flood_resource_20261110_f661c60939\resource_acceptance.json`、`D:\LuoJiaValidation\flood_public_browser_final_20261110`。这些证据主要对应 `71b5f32` 的积水发布，不能冒充对后续 `670fc53` 的全量回归；本次交接只重新检查了当前线上能力与服务状态。
- 已发布模型清单为 `/home/ubuntu/luojia-models/floodnet-v7-f661c60939-r5/release.json`，模型和独立运行时在同目录。当前清单批准有效期至 **2027-02-08 15:38:56（北京时间）**；到期后的新启动／重新加载可能拒绝就绪，需按届时实际证据和授权处理，不要只改日期伪造验收。

## 4. 待办和产品风险

1. 根据用户安排，在 1.4.2 真机复核本次网页与积水功能；会话后台／刷新／划掉／强制停止／系统重建、真实定位和失败重试分别记录结果，不把历史正面反馈写成全部通过。
2. 若用户后续要求评估现场效果，单独收集有使用权、标注可靠、跨场景的校园影像及对应真值，评估误报、漏报、圈选误差和定位；现场校准通过前维持邻近道路参考。是否扩容应依据真实内存、耗时和负载测量决定。
3. 留意完整上下文带来的模型调用延迟和费用、640 MiB 的内存余量、外部地图／模型服务失败与人工复核负担。此前一次资源测试的健康探测异常未留下足够细节，后续两轮未复现；失败报告继续保留。
4. 无需主动开启事故模型、视频积水、付费算力或新研究实验。若需求改变，先确认用户的新目标及验收条件。

## 5. 工作区和资料保护

交接时 Git 登记了 8 个工作区。下表除桌面外均位于 `C:\Users\HUAWEI\.codex\worktrees\<名称>\campus-spatial-intelligence-agent`；变更数为 `git status --porcelain --untracked-files=normal` 的条目数，未跟踪目录可能折叠，不是文件总数。

| 名称／用途 | HEAD | 交接时变更条目 |
| --- | --- | ---: |
| 桌面 `main`：当前产品主线 | `6b0ee95` | 状态条目含既有用户内容与本次交接、目录说明编辑 |
| `9948`：研究协议、源码与证据，detached | `e7e7f02` | 447 |
| `agent-experiment-implementation`：研究实现与证据 | `ccfc0fe` | 0 |
| `luojia-next-phase`：后续研究与证据 | `48dbe6d` | 285 |
| `campus-data-reliability`：数据质量专项 | `85c5ff9` | 61 |
| `campus-environment-data`：环境数据专项 | `2035c78` | 24 |
| `core-route-personalization-v2`：路线算法与冻结基线 | `300d87b` | 35 |
| `oge-track1-full`：比赛代码、材料与证据 | `6709019` | 151 |

2026-11-10 在完整归档、独立恢复核对并逐文件哈希验证后，退役了 `luojia-system-release-20261105`（旧产品发布基线，`498f72a`）和 `e3-route-maintenance`（E3 路径维护实验，`48dbe6d`）。两者不再出现在当前检出中，分支与提交仍保留在桌面仓库；归档、仓库外 `deployment/` 与恢复说明位于 `D:\CodexArchives\luojia-worktrees\20261110-conservative`。同轮清理了 27 个未注册空目录／标记残留，6 个含 `AIC`／`GNSS_作业文件包` 的非项目资料目录保持原样。工作区索引见 `C:\Users\HUAWEI\Desktop\homework\珞珈智行\04_代码\工作区索引.txt`。

这些工作区可能包含独有提交、未提交源码和冻结证据；不要跨工作区覆盖、合并或清理。旧发布工作区不是最新生产代码。15 个旧工作区已按当时方案归档并验证恢复，归档在 `D:\CodexArchives\luojia-worktrees\20261107`，恢复前阅读其中 `恢复说明.md`，不得自动删除。保留 `tools/` 中 Android 构建依赖和原签名资料；密钥、`.env`、模型及原始素材不进入 Git。

**测试临时目录注意：** 仓库 `pytest.ini` 默认 `--basetemp=./.pytest_tmp`，pytest 会尝试清理该目录。上一轮一次误用默认值，因旧目录权限而报错；受保护旧目录仍在，但没有操作前清单，无法确认其他旧临时文件完整性。之后测试均使用 `D:\LuoJiaValidation` 下全新独立的 `--basetemp`。以后必须先确保指定路径不存在，自动化与浏览器联调使用独立 PostgreSQL 测试库，不连接或清空业务库。测试库清单在 `D:\LuoJiaValidation\flood_integration_test_databases_20261110.json`，使用前重新确认实例及库名。

## 6. 发布与回退注意事项

- 用户曾授权本项目按既定方案推送和部署，但每次仍需先确认当前任务范围、两端主线、生产 HEAD、用户未提交内容和并行修改；不要强推或覆盖别人刚发布的改动。2026-11-10 已出现其他工作与积水发布并行更新，应先核对再合入。
- 最近一次积水最终发布的备份为 `/home/ubuntu/luojia-release-backups/20261110T074005Z-133fef4e`，数据库已在临时库恢复核验，含配置、道路事件及四个服务配置；记录为 `/home/ubuntu/luojia-release-ops-20261105/model_release_20261110T074036Z.json`。这是 `71b5f32` 发布前的历史备份，不是以后发布的现成备份。
- `scripts/deploy/flood_release.py` 已不再写死前端资源版本和 Service Worker 缓存名：发布前从目标提交的 `static/index.html`、`static/manager.html`、`static/sw.js` 读取全部 `?v=` 版本与 `CACHE_NAME`，上线后逐项核对，读取失败则在停服前中止（`tests/test_flood_deployment_helpers.py` 覆盖）。模型包仍绑定验收提交（`validate_bundle` 要求 `target_commit` 与源码快照一致），APK 仍固定核对 1.4.2／7。**脚本尚未在生产实际运行过此版本**；下一次发布前仍须按目标提交重新核对四个服务、模型证据、停流排空、备份和恢复验证，不得回退覆盖后续用户改动。
- 发生回退时保留业务记录、诊断和数据库兼容扩展；试用任务与真实事件要继续隔离。不能把公开测试发布成实际校园事件。

## 7. 研究与比赛边界

论文实验保持暂停。历史开发检查曾有 18 道已见题、三架构 54 次执行：静态题图内审计 21 通过、2 违规、4 待判，动态题 19 通过、8 待判；评分器修复前后的记录分别保存，不应混算。另有 12 份公开素材形成的 24 个模拟道路映射回放，这些不是正式对照成绩，也不是现场识别证据。正式 300 项未见任务、主对照 2700 次和消融尚未完成。[研究历史交接](docs/research/17_当前进度与工作交接_20261030.md)及研究工作区保留原始证据。

用户明确不接受把 Agent、工具、记忆或重规划的组合直接包装成研究创新；如未来恢复研究，先证明同数据、工具和资源下的稳定基线失败，再决定机制是否值得做。避免把减少调用次数、模拟回放或单次模型运行写成端到端提速、现场精度或正式实验。

OGE 比赛是独立工作区和交付边界。其 2026-11-05 记录描述了腾讯云独立网页 `https://whuspati.online/oge-track1/` 的可复核初版候选，以及工作树同级 `artifacts/oge-track1-submission-initial/` 的源码包、项目说明和演示视频；当时个人 WebService 真实调用与 OGE 平台托管尚未完成，后续状态应重新核对，不能自动宣称平台验收。用户已取消 **OGE 初版范围内**的走访、补拍、道路纵坡测量、实际步行导航和现场精度评估，不要把它们重新列为比赛待办。详见 OGE 工作区的 `docs/development/OGE阶段成果与剩余事项.md`。

### 2026-11-10 增补：查新已完成，形式实验仍未启动

按用户要求完成材料对齐与文献查新，产物在 `C:\Users\HUAWEI\Desktop\homework\珞珈智行\02_论文\`：`推进方案_v3_20261110.md`（取代仓库内 10/22 旧推进计划，gate 制，含表 3—8 的分母口径）、`文献查新报告_20261110.md`、`实验补充\查新_20261110\`（检索脚本与原始命中）。

结论：提纲的三条子主张（条件保持、事件时效、迟到结果保护）**各已有 2026 年直接前作**；「依赖感知增量重算」本身即增量视图维护／自适应计算的经典问题。可辩护缺口只剩空间依赖粒度、事件适用性判定与「候选集合交集为空不等于最优候选会变」这一反直觉点。因此下一步不是赶正式实验，而是先做 **G1 强基线预实验**（48 题，仅"结构化状态 + 全量重算" vs 本文策略），预注册判定规则已写死；**本轮未执行任何付费批量调用，未改动实验代码**。代码侧已核验：依赖维护与保守复用判据确有实现（`agents/result_maintenance.py`、`agents/execution_dependencies.py`、`storage/route_proof_repository.py`），相关 96 项单测通过，但只覆盖行程前缀与精确最短路两个窄场景。

### 2026-11-11 增补：离线证据与正文素材包已产出

选题方向经用户确认保留道路管制与影像识别，题目由用户自拟；用户确认论文只需离线对照，不需要端到端成功率，原 G1 付费预实验取消。按规划执行了六步中的前五步，全部离线，未调用付费模型，未改生产。正文素材在 `C:\Users\HUAWEI\Desktop\homework\珞珈智行\02_论文\实验补充\素材_20261111\`：影像观测证据表、事件语义行为表、保守复用判据表、双策略对照表、终态取证协议、参考文献补齐清单与索引。

本轮新增代码只有 `experiments/maintenance_dual_policy_replay.py`（无模型双策略驱动器，AGENT_DIALOGUE_MODE=legacy，按 tests/test_place_result_maintenance.py 配方驱动 planner.run_agent 两段式），结果在 `experiments/results/maintenance_dual_policy/`（5 场景×2 策略 10/10 与预注册预期一致，两轮一致）。事件语义行为矩阵脚本在素材目录，13/13 通过。复用相关测试 47 项通过（独立 basetemp）。泄漏审计确认未见任务集仍为 0 例，正式实验 300 例配额未构建，14 项阻塞，证据在 `D:\LuoJiaValidation\split_audit_20261111`。

论文正文由用户本人撰写；素材只陈述有代码、测试或离线运行支撑的事实。端到端成功率目前没有任何数字可写，时延与 token 开销未测，这两点写正文前必须知道。

## 8. 下个对话的第一步

先读本文件和适用 `AGENTS.md`，确认用户的新任务；然后核对 `git status`、`git worktree list`、两端 `main` 与生产状态，保留所有用户已有改动。若任务涉及对话、影像或发布，分别先读上面链接的对应记录，以实际调用链和实测证据为准。本次导航与语音改动已部署；未提出新的任务前，不继续启动论文实验或其他生产变更。

## 附：本地代码自动事实快照

以下区块由 `scripts/docs/gen_facts.py` 自动生成。Git 提交和生成时间是生成时的快照，不代表此刻生产版本；稳定字段可用 `python scripts/docs/gen_facts.py --check` 复核，不要手改该区块。

<!-- FACTS:BEGIN -->
（以下为自动生成区，勿手改；更新：python scripts/docs/gen_facts.py）
- 版本：main @ 11cb95b ｜ origin/main 同步 ｜ gitee/main 同步 ｜ 生成于 2026-12-05 14:18
- Agent 工具 17 ｜ POI 443（含校门 17） ｜ 路网 5,087 节点 / 14,622 有向边 ｜ 人工边覆盖 208
- 前端 SW whu-walker-v148 ｜ Android 1.4.3 (versionCode 8) ｜ 数据库迁移 19（最新 019）
<!-- FACTS:END -->
