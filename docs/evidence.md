# 历史证据与取舍

历史项目 Epic Scene Replication 为受限访问快照。来源采用仓库名、提交、相对路径和散列，免暴露私有访问地址。主仓 `epic-scene-replication` 固定在 `3a60d1b79d314e197ee32e92442d419921ff4961`。复查 `a28e4961c120f5fb1a7f5c32168fd4bc3660897b` 与交接提交的五路线子树，Git 树对象均为 `c47de60067ba1ed95baf1021854e82db0b04e410`。仅按需获取目录和对象。

|来源（相对主仓）|读取范围与处理|
|---|---|
|`roadmap/2027-handoff.md`、`roadmap/2027-start.md`、`docs/00-源起.md`、`Agent.md`、`AGENTS.md`|交接、研究目标与旧规范。独立验收继续执行，历史组织不作为新项目预算或运行证明|
|`research/2026-12-29-refit/verification/stages.md`|核对十二阶段定义、旧 R115 静态范围、BA46 返工及退回原因。旧阶段 0/12|
|`research/2026-12-29-reframe/full/{normal,slow}.mp4`|摄影参照 Full，未与候选配对。两份文件现场取散列，缺原配对清单|
|`research/2026-12-30-five/`|15 对影片、逐条 job 回执，README、plan、scores、preflight、ends 图、batch、client、media、plate、prompt、inputs、pairs、street。详见[媒体核对](../research/001/media.json)|
|`research/2026-12-30-fusion/`|Union30 原速慢放、引导、求解和渲染回执、轨迹、memory、signed、identity、结构资料。复算用 `solver/shear10001`。详见[运动报告](../research/001/motion.md)|
|`research/2026-12-29-coupled/`|首尾 PNG、相机和投影、worker 字段及后端代码片段。无法确定历史实装版本。B 的两张 3DRealCar 实拍参考仅有摘要，E 的街景源自 Málaga Urban Dataset Extract 04，原始素材与上游合成未独立重建|

## 五个专项仓

仅核对远端版本和 README 描述，没有重新安装、训练或运行这些发行包。历史接口可作为候选，未加入新仓依赖。

|仓库|读取时 main 提交|保留的边界|
|---|---|---|
|cinematic-vehicle-dynamics|`3a7f0ada5fc4aa9c9771aa1fefae4f8b95cbeb01`|降阶车辆预演、事件对照|
|cinematic-neural-rendering|`8fd8e92be9c15188603424b7a16ff95c02c4e6c4`|高斯代理与预演，光照外推待验|
|cinematic-world-model|`764fb0495c7677f9bb7beb9c7cc5fbb3f0379d82`|八帧前缀单模板外推，临界翻滚留作反例|
|cinematic-evaluation|`5b90c4a8b98dd58ac39e7bdb874a4abaec46836c`|自动评价与回归候选，观感排名另验|
|cinematic-production-engine|`bf25f9c81c628491922b43c9d7ea6f4bb42dc25b`|制作时间线与编码接口，跨镜连续性另验|

## 资产处置与重新投入条件

|分类|具体资产及理由|重开或验证条件|
|---|---|---|
|直接继承|Full 摄影参照、Union30 运动反例、15 条失败样本、冻结时钟、配对与异常台账|只作回归证据。换资产、机位或模型即另立版本|
|重新验证|R115、BA46 同车几何，A 自由生成与 C 视频迁移，旧世界模型与剪辑|留出机位、异光照、底扫和座舱，临界翻滚与未见模板；复查开场旧伤和路面退化|
|适合重构|将实例记忆、运动与成像条件分离，独立核对端点、局部损伤和实际载入窗|同一部件、同一受力与像素可见性配对，隔离条件删除和错时比较|
|效果有限|顶框断连和提高求解频率仍穿地，E 局部立面不能解决近车身份，B 的前景掩盖绊点|需要改变接触几何、现场覆盖或可见性变量|
|缺运行条件|原扫描、实测承力结构与材质、B 实拍输入、历史推理环境和原始 107 帧候选|恢复合法输入、权重与构建指纹，验证源回执及可用算力|
|停止投入|原样复跑 D/E、盲抽种子、重复扫引导系数、靠提升频率消除结构误差、以 RSI 等级阻塞主线|只有能区分失败机制的新观测或单变量干预才重新立项|
|独立研究潜力|有符号车端与可见性回归、接触到像素的时延、可见表面与求解节点净空分歧|跨车、跨机位和未见失效模式独立复验后再考虑拆仓|

## 来源和公开范围

受限快照只在获授权环境使用。H3 社区许可第 V 节对输出的地域、展示、分发及其他模型改进用途有约束。公开仓使用原创测量图、派生指标和复核代码，保留原件摘要与定位。原速、五倍慢放、实拍参考、私有回执及使用原片像素的对照在本地权限域内处理。未获得整套材料全球公开分发依据。[MiniMax H3 许可原文](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
