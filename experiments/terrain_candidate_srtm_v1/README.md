# 校园道路坡度候选审计：SRTM 30 米地形栅格

本实验把现有 `terrain_profile_v1` 算法应用到本地 NASA/USGS SRTMGL1 Version 3.0 高程瓦片，检查全校园有向路网上的坡度候选覆盖和栅格分辨率风险。USGS 将全球 1 arc-second SRTM 说明为约 30 米分辨率并公开分发，来源说明见 [USGS SRTM 1 Arc-Second Global](https://www.usgs.gov/centers/eros/science/usgs-eros-archive-digital-elevation-shuttle-radar-topography-mission-srtm-1)。本机瓦片通过 ESA SNAP 辅助镜像取得，瓦片 SHA-256 保存在结果里。

## 本次实际结果

- 当前校园路网含 14,622 条有向边。30.833 米栅格对所有边都取到了数值候选。
- 算法将 1,446 条边标为中等置信度，13,176 条标为低置信度。中等置信度要求边长至少达到栅格分辨率的三倍。
- 1,040 条边的局部坡度估计达到 25%，其中 76 条达到 100%。在这种栅格尺度下，局部极值可能来自跨像元采样，不可直接解释成道路实测坡度。
- 所有输出仍是 `derived_unverified`。没有独立的道路坡度实测标签，无法估算误差或校准置信度。

这次计算说明现有 DEM 可以生成覆盖较广的地形候选，也暴露出短边和局部极值风险。它不能替换产品道路属性，不能判定台阶、铺装坡度或无障碍通行，也没有减少生产发布检查里的占位标注数量。现有路网包含混合来源，重分发许可尚未确定；因此本实验只保存汇总统计，不输出逐边坡度记录。

## 复跑

在项目根目录准备 `N30E114.hgt`，再指定一个新的输出 JSON 路径。结果文件采用独占创建，避免覆盖既有实验：

```powershell
python experiments/terrain_candidate_srtm_v1/audit_candidates.py `
  --dem D:\path\to\N30E114.hgt `
  --output experiments/terrain_candidate_srtm_v1/another_summary.json
```

当前这次汇总在 `observed_summary.json`。它记录 DEM、路网、属性主表的摘要指纹和算法输出统计，未写入正式 POI、路网、坡度标注或生产数据库。
