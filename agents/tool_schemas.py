"""LLM tool input contracts, kept separate from tool execution."""

from spatial.poi_taxonomy import ACTIVITY_LABELS

_MAX_VIA_POINTS = 10
_MAX_CLARIFY_OPTIONS = 5

# ===========================================================================
# 工具入参 Schema（OpenAI function calling 格式，DeepSeek 兼容）
# ===========================================================================

_ENDPOINT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "地点名称（POI 名/别名）；coord 类型时为显示名"},
        "poi_id": {"type": "string", "description": "已检索候选地点的稳定 ID；优先于名称重新匹配"},
        "type": {"type": "string", "enum": ["poi", "coord"],
                 "description": "poi=校内地点名；coord=WGS-84 坐标（如用户 GPS 定位）"},
        "lng": {"type": "number", "description": "经度（仅 type=coord 时填，WGS-84）"},
        "lat": {"type": "number", "description": "纬度（仅 type=coord 时填，WGS-84）"},
    },
    "required": ["name"],
}

_PREFERENCE_SCHEMA = {
    "constraints": {
            "type": "object",
            "description": "用户明确提出的通行、距离或时间硬约束；没有证据时不能声称已满足",
            "properties": {
                "distance": {"type": "string", "enum": ["short", "medium", "long"]},
                "slope": {"type": "string", "enum": ["avoid", "normal", "prefer"]},
                "avoid_steps": {"type": "boolean", "description": "用户明确要求不走台阶时设为 true；仅过滤已标注台阶的路段，未知通行属性不能视为已核实"},
                "scenery": {"type": "string", "enum": ["high", "normal"]},
                "max_distance_m": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "整条路网边序列的最大长度（米）；不含未核实的末端直线接驳，接驳距离另行提示"},
                "max_duration_s": {"type": "number", "exclusiveMinimum": 0,
                                  "description": "整条路网边序列的最大估算通行时间（秒）；不含未核实的末端直线接驳；plan_itinerary 另计各站停留时间"},
                "excluded_edge_ids": {"type": "array", "items": {"type": "string"},
                                      "description": "已知路段的精确有向 (u,v,key) JSON 三元组；不能凭道路名称猜 ID"},
                "require_verified_accessibility": {"type": "boolean",
                    "description": "要求已核实的全程无障碍证据；缺证据时必须说明无法保证"},
            },
    },
    "weights": {
        "type": "object",
        "description": "仅当用户明确给出数值比例时填写。普通通勤不填，由策略层执行纯最短路径 1.00/0.00/0.00",
        "properties": {
            "distance": {"type": "number"},
            "slope": {"type": "number"},
            "scenery": {"type": "number"},
            "greenery": {"type": "number"},
        },
    },
    "mode": {"type": "string", "enum": ["walk", "bike", "drive"],
             "description": "出行方式，默认 walk；用户明确说骑车/开车时才改"},
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "resolve_poi",
            "description": "按名称解析校内地点。用户提到的地点名不明确或你想确认它是否存在时调用。",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "地点名称或别名"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_place_details",
            "description": "返回校园主数据中地点的名称、别名、类别、位置、来源与核实状态。开放时间、入口和无障碍信息没有登记时明确返回 unknown；查不到只表示当前主数据未匹配，不代表现实中不存在。",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "地点正式名称或别名"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_poi_candidates",
            "description": "按类别/关键词检索校内地点候选。推荐附近地点时必须传用户本轮起点；工具会先检索完整类别，再按当前可用路网距离排序，估算距离包含起点和地点到路网节点的直线接驳，两端都未经现场核实。没有起点时应先询问；列举目录时可以不传起点。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {**_ENDPOINT_SCHEMA, "description": "附近推荐的本轮起点，可为坐标或校内地点；不可用旧路线终点代替"},
                    "subcategory": {
                        "type": "string",
                        "description": "细分类别：canteen 食堂 / restaurant 餐厅 / fastfood 快餐小吃 / "
                                       "coffee 咖啡 / tea_drink 奶茶饮品 / supermarket 超市 / "
                                       "convenience_store 便利店 / market 集贸市场 / toilet 卫生间 / "
                                       "library 图书馆 / classroom 教学楼 / gym 体育馆 / field 运动场 / "
                                       "pool 游泳池 / sakura 赏樱 / lake 湖泊 / hill 山景 / park 公园广场 / "
                                       "landmark 地标 / bank 银行 / hospital 医院 / post 邮政 等",
                    },
                    "subcategories": {
                        "type": "array", "items": {"type": "string"},
                        "description": "一个模糊需求覆盖的多个细分类；例如‘美食’传 canteen、restaurant、fastfood",
                    },
                    "activities": {
                        "type": "array", "items": {"type": "string", "enum": sorted(ACTIVITY_LABELS)},
                        "description": "按地点支持的用途精确筛选；例如 basketball、badminton、running、meal",
                    },
                    "poi_type": {"type": "string", "enum": ["dining", "study", "sports", "dorm", "gate",
                                                            "scenery", "service", "area"]},
                    "keyword": {"type": "string", "description": "名称关键词模糊匹配"},
                    "season": {"type": "string", "enum": ["spring", "summer", "autumn", "winter"]},
                    "near_poi": {"type": "string", "description": "兼容旧调用的起点 POI 名；推荐优先传 start"},
                    "mode": {"type": "string", "enum": ["walk", "bike", "drive"], "default": "walk"},
                    "constraints": _PREFERENCE_SCHEMA["constraints"],
                    "include_minor": {"type": "boolean",
                                      "description": "是否包含小店铺（连锁奶茶/咖啡档口），默认 true"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20,
                               "description": "附近推荐默认 4 个，目录检索默认 10 个"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_reachable_places",
            "description": "按已标记可通行路网搜索附近地点候选；地点到路网的最后一段是直线接驳估算、未经通行核实。用户问‘步行十分钟内有什么食堂/附近能去哪’时调用，不能把候选宣称为入口已确认可达。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "subcategory": {"type": "string", "description": "地点细分类，如 canteen、coffee、gym、library"},
                    "subcategories": {"type": "array", "items": {"type": "string"},
                                      "description": "可同时查询多个地点细分类"},
                    "activities": {
                        "type": "array", "items": {"type": "string", "enum": sorted(ACTIVITY_LABELS)},
                        "description": "按地点支持的用途精确筛选，如 basketball、running、meal",
                    },
                    "poi_type": {"type": "string", "enum": ["dining", "study", "sports", "dorm", "gate", "scenery", "service", "area"]},
                    "keyword": {"type": "string", "description": "地点名称关键词"},
                    "mode": {"type": "string", "enum": ["walk", "bike", "drive"], "default": "walk"},
                    "max_distance_m": {"type": "number", "description": "最大路网距离（米）；与 max_time_min 二选一"},
                    "max_time_min": {"type": "number", "description": "最大估算路网时间（分钟）；与 max_distance_m 二选一，默认 10 分钟"},
                    "include_minor": {"type": "boolean", "default": True},
                    "constraints": {"type": "object", "properties": {
                        "slope": {"type": "string", "enum": ["avoid", "normal"]},
                        "avoid_steps": {"type": "boolean", "description": "用户明确要求不走台阶时设为 true；只过滤已标记台阶的边"},
                    }},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
                },
                "required": ["start"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_routes",
            "description": "在相同起终点、出行方式、硬约束和路况快照下，对比最短、风景优先、绿意优先、平坦优先四种路线。绿意依据路侧 Sentinel-2 NDVI 分级，与人工景观评分分开。仅在用户明确要求比较路线或选择策略时调用；返回可核对的距离、估算时间、坡度、景观和绿量指标，不替用户切换当前路线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "end": _ENDPOINT_SCHEMA,
                    "mode": {"type": "string", "enum": ["walk", "bike", "drive"], "default": "walk"},
                    "constraints": _PREFERENCE_SCHEMA["constraints"],
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_route",
            "description": "规划起点到终点的单段路线。已核实的定时道路事件按计划经过每条路段的估算时刻核验；道路传闻可先用 scene_query_keyword 查线索，未核实信息不会直接封路。用户意图存在歧义时，可用 decision_scenarios 做反事实规划。若用户明确要求保留备选、边走边查，且已确认绝对到达截止时刻，可附 execution_policy；仅提供 scene_query_keyword 时，服务器会从本次结果的待核实线索生成开放/封闭/未知分支，不要求用户或模型手填内部 clue_id，也不要求模型手写三种情景。多条线索若道路/方式/方向/时窗冲突或不能唯一匹配，服务端拒绝生成。自定义 decision_scenarios 仍须明确给 fallback_label。查证是用户现场报告，不会自动查询公告/影像；未核实的开放情景只是待观察条件，不是当前事实。明确的用户约束不得放宽。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "end": _ENDPOINT_SCHEMA,
                    **_PREFERENCE_SCHEMA,
                    "departure_time": {
                        "type": "string",
                        "description": "可选当前或未来的计划出发时刻，必须是带时区的 ISO 8601 时间（如 2026-12-05T08:30:00+08:00）；用于逐路段匹配已核实的定时管制，不支持回溯规划。",
                    },
                    "scene_query_keyword": {
                        "type": "string", "minLength": 1, "maxLength": 120,
                        "description": "可选道路现场疑问的道路名或地点关键词。填写后服务端先查登记线索；无记录时提示 Agent 对近期问题查一次公开来源。pending/reviewing 只作未核实信息，不改变路线通行状态。",
                    },
                    "decision_question": {
                        "type": "string", "maxLength": 240,
                        "description": "仅在用户表述存在会影响路线选择的真实歧义时填写；写出区分不同理解的简短问题。",
                    },
                    "decision_scenarios": {
                        "type": "array", "minItems": 2, "maxItems": 4,
                        "description": "对同一条单段路线的 2 至 4 种合理解释做反事实规划。起终点只能补充同名候选地点 ID 来消解歧义，不能替换用户地点；已明确的用户约束不得放宽。",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string", "minLength": 1, "maxLength": 80,
                                          "description": "面向用户的简洁中文选项，例如‘最短路线’或‘较平坦路线’。"},
                                "observation_outcome": {
                                    "type": "string",
                                    "enum": ["verified_open", "verified_closed", "unknown"],
                                    "description": "仅用于 execution_policy：表示未来查证结果；unknown 包含超时、过期、不匹配或未核实，不代表道路畅通。",
                                },
                                "overrides": {
                                    "type": "object",
                                    "properties": {
                                        "start": _ENDPOINT_SCHEMA,
                                        "end": _ENDPOINT_SCHEMA,
                                        "mode": {"type": "string", "enum": ["walk", "bike", "drive"]},
                                        "strategy": {"type": "string", "enum": ["shortest", "recommended", "scenery", "flat", "greenery"]},
                                        "constraints": _PREFERENCE_SCHEMA["constraints"],
                                        "departure_time": {
                                            "type": "string",
                                            "description": "用于反事实路线核验的候选出发时刻，必须包含时区。",
                                        },
                                    },
                                    "additionalProperties": False,
                                },
                            },
                            "required": ["label", "overrides"],
                            "additionalProperties": False,
                        },
                    },
                    "execution_policy": {
                        "type": "object",
                        "description": "可选的单分叉条件执行策略设置；必须与 decision_scenarios 一起给出。",
                        "properties": {
                            "fallback_label": {
                                "type": "string", "minLength": 1, "maxLength": 80,
                                "description": "observation_outcome=unknown 的情景名称；该路线必须避开所有待查封闭边。",
                            },
                            "arrival_deadline": {
                                "type": "string",
                                "description": "用户确认的最晚到达时间，须为带时区的 ISO 8601 时间。",
                            },
                            "scene_clue_ids": {
                                "type": "array", "minItems": 1, "maxItems": 5,
                                "items": {"type": "string", "minLength": 1, "maxLength": 64},
                                "description": "可选的本次 query_road_clues 返回的待核实线索编号。仅在路线需要边走边查时使用，服务端仅在多来源字段一致且绑定到唯一同一道路后生成假设分支。",
                            },
                        },
                        "required": ["arrival_deadline"],
                        "additionalProperties": False,
                    },
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_via_route",
            "description": "规划带途经点的路径：如'去上课路上顺便买个笔记本'。via 可以指名具体地点，"
                         "也可以只给类别（自动从该类别里挑最顺路的），也可以用坐标设途经点。"
                         "先到某处、再到某处、最后到终点属于本工具，使用有序 via_points；不得臆造时间预算、停留或返程。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "end": _ENDPOINT_SCHEMA,
                    "via_name": {"type": "string", "description": "途经地点名（与 via_subcategory/via_coord 三选一）"},
                    "via_subcategory": {"type": "string",
                                        "description": "途经类别（如 supermarket/coffee/canteen），"
                                                       "自动选顺路的，与 via_name 二选一"},
                    "via_activity": {"type": "string", "enum": sorted(ACTIVITY_LABELS),
                                     "description": "按用途选一个顺路地点，例如 basketball、coffee、meal"},
                    "via_coord": {"type": "object",
                                  "description": "途经点坐标（WGS-84），与 via_name/via_subcategory 三选一",
                                  "properties": {
                                      "lng": {"type": "number", "description": "经度 WGS-84"},
                                      "lat": {"type": "number", "description": "纬度 WGS-84"},
                                  },
                                  "required": ["lng", "lat"]},
                    "via_points": {
                        "type": "array",
                        "description": "按用户给出的先后顺序必须经过的多个途经点；每项为地点名或 WGS-84 坐标。最多 10 个。与 via_name/via_subcategory/via_coord 单点参数互斥。",
                        "minItems": 1,
                        "maxItems": _MAX_VIA_POINTS,
                        "items": _ENDPOINT_SCHEMA,
                    },
                    **_PREFERENCE_SCHEMA,
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_itinerary",
            "description": "仅在用户明确给出时间预算的行程中使用，不得自行编造预算。单纯先到、再到、最后到的多点路线用 plan_via_route。计算路网步行时间估算与每站停留时间；超预算时只返回差额和可行性，不把路线作为已满足要求的结果提交。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "stops": {"type": "array", "minItems": 1, "maxItems": _MAX_VIA_POINTS,
                              "items": _ENDPOINT_SCHEMA,
                              "description": "按用户指定顺序访问的地点"},
                    "end": {**_ENDPOINT_SCHEMA, "description": "结束地点；不填时默认回到起点"},
                    "time_budget_min": {"type": "number", "exclusiveMinimum": 0,
                                        "maximum": 1440, "description": "可用总时间，分钟"},
                    "stop_duration_min": {"type": "number", "minimum": 0, "maximum": 240,
                                          "default": 15, "description": "每个地点的停留估算分钟数，默认 15"},
                    "mode": {"type": "string", "enum": ["walk", "bike", "drive"], "default": "walk"},
                    "constraints": _PREFERENCE_SCHEMA["constraints"],
                    "weights": _PREFERENCE_SCHEMA["weights"],
                },
                "required": ["start", "stops", "time_budget_min"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_tour",
            "description": "规划多点游览路线：如'游客想逛遍全校''推荐一条赏樱路线'。"
                         "未指定地点时自动选点；用户点名地点时将其作为必经站，生成环线或开放路线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "theme": {"type": "string",
                              "description": "游览主题：sakura 赏樱 / scenery 全校风景（默认）/ "
                                             "lake 湖畔 / landmark 地标建筑"},
                    "season": {"type": "string", "enum": ["spring", "summer", "autumn", "winter"],
                               "description": "按季节标签筛点，如春天赏樱"},
                    "start": _ENDPOINT_SCHEMA,
                    "loop": {"type": "boolean", "description": "true=回到起点环线（默认），false=开放路线"},
                    "max_pois": {"type": "integer", "description": "游览点数量上限 2~8，默认 6"},
                    "poi_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "maxItems": 8,
                        "description": "用户明确指定的必经游览地点，全部纳入路线；不得用其他景点替代。",
                    },
                    **_PREFERENCE_SCHEMA,
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_multimodal_route",
            "description": "规划分段换乘路径：如'先骑车到樱花大道再步行到珞珈山'"
                         "'骑车到校门再走进去'这类一次出行含多种出行方式的需求。"
                         "每段单独给 mode 和终点；第 N 段终点自动作为第 N+1 段起点。"
                         "不用于普通单方式路径（用 plan_route 即可）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": _ENDPOINT_SCHEMA,
                    "legs": {
                        "type": "array",
                        "description": "换乘段列表（2~4 段）。每段独立规划，按顺序拼接",
                        "items": {
                            "type": "object",
                            "properties": {
                                "mode": {"type": "string",
                                         "enum": ["walk", "bike", "drive"],
                                         "description": "本段出行方式"},
                                "end": _ENDPOINT_SCHEMA,
                                "via_name": {"type": "string",
                                             "description": "本段途经点（可选）；"
                                                            "不填则直接走终点"},
                            },
                            "required": ["mode", "end"],
                        },
                        "minItems": 2,
                        "maxItems": 4,
                    },
                    **{k: v for k, v in _PREFERENCE_SCHEMA.items()
                       if k != "mode"},
                },
                "required": ["start", "legs"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询武汉当前实时天气。用户问天气/要不要带伞/适不适合出门时必须调用，不允许凭印象回答。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_live_traffic",
            "description": "查询武汉大学校园及周边的高德实时机动车路况。用户询问当前拥堵/交通状态时必须调用；只返回供应商实际覆盖的路段，未返回不表示畅通。该数据不等于封路/施工确认，不用于步行或骑行路线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "road_name": {
                        "type": "string",
                        "description": "可选道路名，按规范化后的精确道路名筛选，不做模糊猜测",
                    },
                    "limit": {
                        "type": "integer", "minimum": 1, "maximum": 30, "default": 20,
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_road_conditions",
            "description": "查询当前生效的封路/施工/积水/事故/活动管制等路况事件（绑定具体路段，步行也会绕封路）。用户问'哪里在修路''哪段封了''能不能走'时必须调用。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_road_clues",
            "description": "查询路况线索：默认返回已采纳事件和待复核线索，待复核记录保留各自原始状态。"
                           "已采纳记录可结合来源描述为已确认；pending/reviewing 只能表述为“有线索显示……尚未核实”。"
                           "返回线索 ID、来源标签、可信度、摘要、有效期、绑定路段名和事件 ID，不返回原文全文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["adopted", "pending", "reviewing", "rejected", "expired"],
                        "description": "可选状态筛选；不填时覆盖已采纳和待复核（pending/reviewing）线索",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["official_notice", "web", "vision", "ugc_report"],
                        "description": "可选来源筛选",
                    },
                    "keyword": {"type": "string", "description": "按摘要、地点或道路名筛选"},
                    "near": {
                        "type": "object",
                        "description": "按已绑定候选路段做空间筛选，必须明确坐标系；未绑定路段的线索不会作为附近结果返回",
                        "properties": {
                            "lng": {"type": "number"},
                            "lat": {"type": "number"},
                            "crs": {"type": "string", "enum": ["GCJ02"]},
                            "radius_m": {"type": "number", "minimum": 1, "maximum": 5000, "default": 300},
                        },
                        "required": ["lng", "lat", "crs"],
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "collect_road_clues",
            "description": "通过服务端已注册的采集器登记道路线索：source=web 时检索网页（C 级），"
                           "source=whu_public_notice 时按道路关键词检索武汉大学公开通知（官方来源、仍待人工复核），"
                           "也可直接提供武汉大学通知正文链接；"
                           "source=official_notice 时把用户给出的通知原文登记为 A 级待核对线索。"
                           "结果是待处理线索，最多登记 3 条；同一来源、同一地点 10 分钟内限流，单次调用硬上限 8 秒。"
                           "失败或超时统一返回 unavailable，不得编造道路或事件。"
                           "采集成功也只表示已登记待核实，不代表已确认或已影响路线。",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string", "enum": ["web", "whu_public_notice", "official_notice"],
                        "description": "采集来源；默认 web。公开网页和校内通知检索用 query，用户提供的通知用 notice_text",
                    },
                    "query": {"type": "string", "description": "道路、地点或事件关键词（web 或 whu_public_notice）"},
                    "place": {"type": "string", "description": "用户关心的地点或区域，用于限流和检索"},
                    "url": {"type": "string", "description": "公开网页链接；whu_public_notice 只接受武汉大学通知正文链接"},
                    "notice_text": {
                        "type": "string",
                        "description": "官方通知原文（official_notice 必填，至少 10 字）；不得由你补写原文没有的内容",
                    },
                    "summary": {
                        "type": "string",
                        "description": "可选摘要，只能概括原文已明确说到的道路、时间与影响",
                    },
                    "draft": {
                        "type": "object",
                        "description": "可选结构化草稿；没有原文依据的字段必须留空，不得推测",
                        "properties": {
                            "event_type": {"type": "string"},
                            "name": {"type": "string"},
                            "place": {"type": "string"},
                            "road_hint": {"type": "string"},
                            "direction": {"type": "string"},
                            "action": {"type": "string"},
                            "affected_modes": {"type": "array", "items": {"type": "string"}},
                            "valid_from": {"type": "string"},
                            "valid_to": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "report_field_clue",
            "description": "登记用户描述的现场路况线索（地点、坐标、描述、照片引用），只返回“已登记，待核实”和线索 ID。"
                           "本工具没有采纳或发布权限，不能创建道路事件，也不能影响路线。"
                           "坐标必须明确说明 GCJ02 或 WGS84；未提供坐标或图片时保留已有信息，不要自动补造。",
            "parameters": {
                "type": "object",
                "properties": {
                    "place": {"type": "string", "description": "现场地点或道路名"},
                    "coord": {
                        "type": "object",
                        "properties": {
                            "lng": {"type": "number"},
                            "lat": {"type": "number"},
                            "crs": {"type": "string", "enum": ["GCJ02", "WGS84"]},
                        },
                        "required": ["lng", "lat", "crs"],
                    },
                    "description": {"type": "string", "description": "用户描述的现场情况"},
                    "media_id": {"type": "string", "description": "用户提供的照片或媒体引用"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "信息不足或存在歧义时向用户提问澄清（如起点缺失、地点有多个候选）。调用后本轮对话结束。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "给用户的问题，口语化、简短"},
                    "options": {"type": "array", "items": {"type": "string"},
                                "maxItems": _MAX_CLARIFY_OPTIONS,
                                "description": "可选回答，最多 5 个"},
                    "slot": {"type": "string",
                             "enum": ["start", "destination", "activity", "sport",
                                      "selection", "follow_up", "other"],
                             "description": "本次只追问的一项信息类型；能确定时填写，不能确定可省略"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_followup",
            "description": "向用户推荐 2~3 个后续可能的问法。在给出最终答复前调用，让用户能一键继续。",
            "parameters": {
                "type": "object",
                "properties": {
                    "suggestions": {
                        "type": "array",
                        "items": {"type": "object",
                                  "properties": {
                                      "label": {"type": "string", "description": "按钮显示文字（≤10 字）"},
                                      "query": {"type": "string", "description": "点击后发送的自然语言 query"},
                                  },
                                  "required": ["label", "query"]},
                        "description": "2~3 个跟进建议",
                    },
                },
                "required": ["suggestions"],
            },
        },
    },
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}
