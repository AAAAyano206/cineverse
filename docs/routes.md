# 蓝车倒扣后，如何认出同一车端

2026-12-30 · 四秒双车碰撞 · 公开资料核查与实验提案

**先定位第一次错端，再选生成器。** 蓝车仍是蓝车、质心轨迹正确、车顶已向下，三件事都成立时，画面仍可能把同一端的尾灯画成前灯。优先查车身局部证据能否穿过遮挡，再判断是输入矛盾、几何丢失，还是外观重绘覆盖了正确结构。

## 建议的三项检验

1. **先用现有材料查错，不生成。** 在碰前、接触、侧翻、倒扣、滑停及其间的可见帧，分别读首图、终图、引导视频和成片。两车各有固定实例编号。用车身坐标记录前后轴、左右灯组、前后玻璃、车顶及旧伤所在面板。按实际时间戳对齐，保留原片与四秒版区别。判读者先看无标记原图，再叠加投影。建议至少两类独立部件相互支持才判端，遮挡或严重模糊记未知并报告覆盖率。车身翻滚改变上下方向，不能由屏幕左右或速度方向推出前后。若几何、标记或输入本身矛盾，先查输入。
2. **检验端点证据能否识别错误。** 同一画面配两套假设，保持车色、位置和轮廓不变，只交换前后部件对应关系。另置一组把旧伤移到另一端。比较可见部件的重投影误差及独立盲读，配准和验收用不同部件。若错配同样好，或只能靠全程标未知避错，该判据失效。能区分后，再评估 [D2、D3 仅去掉终态关键帧的提案](../research/001/ablation.json)。两个种子都恢复且摄影、接触、滑行和旧伤均保留，才值得复验。两例也不能证明普遍有效。
3. **若运动正确而部件仍漂移，另立局部修复实验。** 固定原摄影、车身运动、遮挡和时轴，只给出错面板及窄边界的时序遮罩，配同车同端多角度参考，与原片成对盲比。遮罩外沿用原片，检查边界反光、拖影、接触阴影和旧伤重现。若整车姿态已错、触地漂浮、旧伤复原或移位，或靠新增烟尘挡住错误，均不能算修复。此项不混入上面的单变量试验。

旧伤随面板走，遮挡只改变可见性。新损伤须可追溯到车车、车顶与地面等接触事件。若有仿真记录，逐次保存物体对、接触时刻、接触点、法向和载荷，与成片独立核对。保持初态速度和操控不变，只横移另一辆车使其错开，检查是否仍按固定时刻无故起翻。只有二维画面时可报告可见的间隙和事件顺序，不能据此反推真实冲量或压溃量。

## 能借用什么

证据分列为**展示**（论文或作者示例）、**代码**（公开实现）、**权重**（发布页或作者下载说明）、**接口**（文档公开）和**项目实测**（有本项目运行记录）。各项互不替代。下列本地方法需要自备算力，未标单价处未核得本镜头的实耗。本轮只读资料，未下载权重、调用生成服务或付费。

| 方法与证据 | 可借用的机制 | 使用边界 |
| --- | --- | --- |
| [CarFusion 论文](https://openaccess.thecvf.com/content_cvpr_2018/papers/Reddy_CarFusion_Combining_Point_CVPR_2018_paper.pdf) · 展示、[标注转换代码](https://github.com/dineshreddy91/carfusion_to_coco/blob/master/carfusion2coco.py) | 多视角部件检测结合单视角点轨迹。车轮和灯组能在遮挡前后重新建立对应。 | 转换器只处理标注，[许可](https://github.com/dineshreddy91/carfusion_to_coco/blob/master/LICENSE)限非商业研究。未核得倒扣检测权重。先用自有素材手工校核。 |
| [FoundationPose](https://arxiv.org/html/2312.08344) · 展示、[代码](https://github.com/NVlabs/FoundationPose/blob/main/estimater.py#L159-L267)、[权重说明](https://github.com/NVlabs/FoundationPose) | 用内参、RGB-D、初始遮罩及模型或参考视图估计六自由度姿态，再从上一帧姿态细化。 | [研究评估许可](https://github.com/NVlabs/FoundationPose/blob/main/LICENSE)。需要 GPU 和可信深度。刚体位姿不能解释局部压溃，单目估深也不能充当独立真值。 |
| [SlotFormer](https://arxiv.org/pdf/2210.05861) · 展示、[代码](https://github.com/pairlab/SlotFormer/blob/master/slotformer/video_prediction/models/slotformer.py#L85-L124)、[权重说明](https://github.com/pairlab/SlotFormer/blob/master/docs/benchmark.md) | 从视频提取每个对象的特征，再联合预测其演化。适合作为遮挡后对象关联的研究对照。 | [MIT 代码](https://github.com/pairlab/SlotFormer)，权重与数据条款另核。需训练或推理算力。OBJ3D、CLEVRER 的对象预测没有验证同车前后端。 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) · 代码、[本地接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-contactforce) | 有几何、质量、惯量、接触参数和初态时，用 [mj_contactForce](https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_core_util.c#L2103-L2120) 读接触坐标系中的力和力矩。冲量需按仿真步长积分。 | Apache-2.0，通用 CPU 仿真。接触列表中可有未激活约束。碰撞体、摩擦与步长会影响结果，不能替代车辆变形标定。 |
| [RealWonder](https://arxiv.org/html/2603.05449v1) · 展示、[代码](https://github.com/liuwei283/RealWonder/blob/main/infer_sim.py)、[权重](https://huggingface.co/ziyc/realwonder) | 单图重建后施力，将仿真光流与粗 RGB 分别用于运动和遮挡提示。 | [CC BY-NC-SA 4.0](https://github.com/liuwei283/RealWonder/blob/main/LICENSE.md)，另依赖重建及 Wan 权重和 GPU。单图深度误差会传给碰撞结果，未验证本镜头。 |
| [WorldMax 论文及附录 D](https://arxiv.org/html/2612.25832v1) · 展示、[代码](https://github.com/jankinf/WorldMax) | [渲染器](https://github.com/jankinf/WorldMax/blob/main/src/worldmax/core/render.py#L104-L160)可按时间查询相机和实体可见性。[H3 后端](https://github.com/jankinf/WorldMax/blob/main/src/worldmax/backends/video/h3.py#L196-L231)分别传代理视频与外观图。 | Apache-2.0 编排框架，需另配模型服务或 GPU。论文以 MiniMax-H3 做多镜头比较，细部接触仍依赖底模。未见独立的 WorldMax 视频权重，实体可见性也不证明面板被正确绘出。 |

## 视频模型与可用入口

下表固定到可查版本。托管入口按各自服务条款及账户权限使用，价格为查阅时标价。除特别标明的历史记录外，未在本项目验证接入、可用额度或成片效果。

| 入口与证据 | 输入、成本与判断 |
| --- | --- |
| **MiniMax H3 本地** · [代码](https://github.com/MiniMax-AI/MiniMax-H3)、[权重](https://huggingface.co/MiniMaxAI/MiniMax-H3)、[项目历史实测记录](../research/001/ablation.json) | 历史 `MiniMaxAI/MiniMax-H3` 的 `ref2va` 同时传参考、首尾关键帧和视频，另列实例记忆。权重修订、服务构建和记忆实际加载仍待核对。33B 需 GPU，托管 Context-IR 未包含在开放发布内。[社区许可](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)排除欧盟、英国、韩国和美国，另有商用条件。 |
| **MiniMax H3 托管** · [V2 接口](https://platform.minimax.io/docs/api-reference/video-generation-v2-create) | `MiniMax-H3` 支持 4–15 秒，`MiniMax-H3-Max` 从 5 秒起。参考模式最多 9 图和 3 段视频，视频合计不超过 15 秒，不能与首尾帧混用。普通 H3 的 [768P 输入和输出各 0.08 美元/秒](https://platform.minimax.io/docs/pricing/overview)，4 秒入、4 秒出、至多 5 图合计 0.64 美元。不能按这个接口原样复跑历史配方。 |
| **Seedance** · [方舟模型表](https://docs.volcengine.com/docs/ark/model-list?lang=zh&redirect=1)、[接口](https://docs.volcengine.com/docs/ark/create-video-generation-task-api?lang=zh) | `doubao-seedance-2-6-261215` 支持 4–30 秒，最多 30 图、10 视频。`doubao-seedance-2-0-260128` 为 4–15 秒、9 图、3 视频。含视频的 720p [每百万 token 标价](https://docs.volcengine.com/docs/ark/model-pricing?lang=zh&redirect=1)分别为 42、28 元。需开通，含真人人脸参考有额外限制。未核得公开权重或车端绑定字段。 |
| **Kling** · [原厂更新记录](https://docs.qingque.cn/d/home/eZQAyImcbaS0fz-8ANjXvU5ed)、[fal 托管接口](https://fal.ai/models/kling/v4/reference-to-video/api) | 原厂记录有 `kling-v3-omni`。另一个入口 `kling/v4/reference-to-video` 支持 3–30 秒、主体与最多 8 张有序中间帧，未见逐帧精确时间字段。fal 含视频 720p 每计费秒 0.094 美元，按输入加输出且至少为输出的两倍计。原厂 4.0 同版接口、价格及权重未核得。 |
| **Wan** · [VACE 论文附录 C.1](https://arxiv.org/html/2503.07598v1)、[代码](https://github.com/Wan-Video/Wan2.1/blob/main/wan/vace.py#L139-L202)、[权重](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B) | `Wan2.1-VACE-14B` 采用 Apache-2.0，可联合视频、遮罩和参考图，适合局部改动。需 GPU，作者明述可能丢失身份。另有百炼 [wan2.7-r2v 接口](https://help.aliyun.com/zh/model-studio/wan-video-to-video-api-reference)，图视频混合最多 5 项，含视频时输出 2–10 秒。[北京 720p](https://help.aliyun.com/zh/model-studio/wan2-7-r2v) 输入最多计 5 秒，输入输出均 0.6 元/秒。两者控制项不同。 |
| **NVIDIA Cosmos** · [Transfer2.5 代码](https://github.com/nvidia-cosmos/cosmos-transfer2.5)、[权重](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B) | `Cosmos-Transfer2.5-2B` 可组合深度、边缘、分割与模糊 RGB。代码 Apache-2.0，权重 NVIDIA Open Model License。[单卡示例](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/inference.md)需 65.4 GB，720p、16 fps。另有 [Cosmos3-Nano-Sim-Transfer](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer)（OpenMDW 1.1），[一次一种空间控制](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/models/README.md)。两者均需外部仿真提供接触真值。 |

**取舍。** 首选已有素材的车端核验和单变量提案。只在几何可靠且局部重绘出错时优先考虑 VACE。若结构本身穿帮，先校正事件和几何，再考虑 Cosmos。多参考接口适合比较外观保持能力。换底模、改时长或改变参考组合均应另记实验，不能用来归因终态关键帧。
