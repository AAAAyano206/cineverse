# 候选技术知识库

范围为四秒车辆翻滚的候选方法。以下依据公开论文、官方文档和代码仓库整理，未运行算法、下载权重或验证项目资产。表中接口是建议的集成边界，计算量级为定性预估，须按分辨率、网格规模、步长与硬件实测。许可为代表实现的公开声明，论文、数据、权重及依赖需分别核对。未标明许可的方法暂未核查具体实现许可。

## B 重建与神经渲染

| 方法及一手来源 | 接口、许可与计算量级 | 成熟边界及四秒翻滚验证问题 |
|---|---|---|
| SfM / MVS，[COLMAP](https://github.com/colmap/colmap) | 图像与内参 → 相机位姿、稀疏点、深度图/稠密点；COLMAP 自身 BSD 类许可，依赖另查。CPU/GPU 离线，匹配与图像数相关 | 成熟的静态多视角重建。对同一辆车分组，留出机位，测重投影、尺度误差和轮廓；高反光车漆、玻璃与运动物体易失配 |
| NeRF / 3DGS，[NeRF](https://github.com/bmild/nerf)、[3DGS](https://github.com/graphdeco-inria/gaussian-splatting)、[Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) | 图像、位姿 → 辐射场或高斯及新视角；原始 NeRF MIT，Nerfstudio Apache-2.0，原始 3DGS 有研究用途限制，需查条款。单场景 GPU 优化，显存随采样/高斯数增长 | 静态视角合成成熟度较高，外推和镜面有限。留出侧底视角比较轮廓、车标位置、镜面高光；辐射颜色本身不能证明材质正确 |
| 动态 / 4DGS，[4DGaussians](https://github.com/hustvl/4DGaussians) | 时序图像、位姿、时间 → 时变高斯；仓库标注 Apache-2.0，子模块另查。GPU 训练，时间长度与形变网络增加成本 | 动态场景重放已有研究实现。留出时间和机位，检查车轮、车门及遮挡后身份；未证明能预测新碰撞或拓扑断裂 |
| 可微与逆渲染，[nvdiffrast](https://github.com/NVlabs/nvdiffrast)、[nvdiffrec](https://github.com/NVlabs/nvdiffrec)、[NeRFactor](https://arxiv.org/abs/2106.01970) | 网格、材质、光源 → 图像及梯度，或由图像优化几何/材质/光照；NVIDIA 各自源代码许可，nvdiffrast 为 1-Way Commercial，nvdiffrec 为 NVIDIA Source Code License，商用须核条款。GPU 迭代优化 | 几何、光照、反射分离欠约束。固定几何换灯、固定灯换机位，对比实拍高光与阴影，报告多解和误差 |
| 部件外观与光场，[PartNeRF](https://ktertikas.github.io/part_nerf/)、[NeRF-W](https://arxiv.org/abs/2008.02268)、[Stanford 光场相机](https://graphics.stanford.edu/papers/lfcamera/) | PartNeRF 用局部辐射场表达部件形状与纹理，NeRF-W 用图像外观编码，光场采样光线后重排。持久部件 ID 需另建。论文方法许可未核。密集采样或 GPU 优化 | 外观编码可吸收曝光差，光场依赖采样覆盖。跨镜头检查同一车门颜色、遮挡恢复及视差；未见机位超出采样范围时标记未知 |

## C 物理破坏与耦合

| 方法及一手来源 | 接口、许可与计算量级 | 成熟边界及四秒翻滚验证问题 |
|---|---|---|
| 刚体、多体与接触，[MuJoCo](https://github.com/google-deepmind/mujoco)、[Chrono](https://github.com/ProjectChrono/chrono) | 质量、惯量、关节、碰撞形状、控制 → 位姿、速度、接触力；Apache-2.0 / BSD-3-Clause。CPU 或并行仿真，成本随接触数和子步增长 | 成熟的刚体与多体工具。核对连续碰撞时刻、冲量、摩擦功与能量收支，检查穿透和时间步收敛 |
| 轮胎与悬架，[Chrono 车辆模型](https://api.projectchrono.org/vehicle_overview.html)、[轮胎模型](https://api.projectchrono.org/wheeled_tire.html) | 悬架硬点、轮胎参数、地形 → 轮载、轮胎力、行程；随 Chrono 许可，模块依赖另查。经验模型较轻，有限元轮胎较重 | 经验轮胎模型适用条件有限。对比轮胎接触斑、簧下质量与悬架行程对离地时刻的影响；接触斑需要相应模型支持 |
| FEM / MPM，[MFEM](https://github.com/mfem/mfem)、[Taichi Elements](https://github.com/taichi-dev/taichi_elements)、[夹层玻璃断裂研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC10647282/) | 网格或物质点、材料本构、边界 → 应力、变形；BSD-3-Clause / MIT。高成本，随自由度与稳定步长增长 | FEM 可建钣金塑性承力，MPM 可处理大变形；玻璃研究采用厚壳与内聚区模型。裂纹与碎片脱落需额外断裂准则和标定。比较残余凹陷、裂纹时序与脱落质量 |
| PBD / XPBD，[论文](https://matthias-research.github.io/pages/publications/XPBD.pdf)、[实现](https://github.com/InteractiveComputerGraphics/PositionBasedDynamics) | 粒子、约束、柔顺度 → 位置及约束响应；实现 MIT。迭代求解，成本约随约束数和迭代数增长 | 适合快速柔性预演。对比不同步长下的变形和接触，力与塑性损伤需额外验证 |
| Bond Graph，[OpenModelica BondLib](https://build.openmodelica.org/Documentation/BondLib.UsersGuide.Overview.Introduction.html) | 力/速度等功率共轭变量连接惯性、弹性和耗散元件；文档已核，库许可未核。集中参数模型通常较轻 | 用于悬架及传动能量记账。核查冲击前后储能与耗散；空间裂纹需独立模型 |
| 可微物理与损伤记忆，[DiffTaichi](https://arxiv.org/abs/1910.00935)、[接触梯度说明](https://docs.taichi-lang.org/blog/improving-gradient-computation) | 状态、材料参数、接触 → 下一状态与梯度；论文与文档已核，具体部署许可未核。反向传播增加显存与计算 | 接触切换梯度可能不稳定。保存部件塑性、裂纹、脱落状态并反馈接触与渲染，检查二次撞击是否继承损伤；双向耦合需自行实现验证 |

## D 可学习物理

| 方法及一手来源 | 接口、许可与计算量级 | 成熟边界及四秒翻滚验证问题 |
|---|---|---|
| PINN，[Raissi 等](https://arxiv.org/abs/1711.10561) | 坐标、边界、方程残差和观测 → 场或参数；论文许可不等于实现许可，后者未核。训练成本随采样与导数阶数增长 | 可用于局部参数反演。对照独立载荷测刚度辨识；冲击不连续处需要专门处理 |
| GNN 学得模拟器，[GNS](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html) | 粒子/部件图、历史状态 → 下一步状态；论文已核，代码及权重许可未核。消息传递随边数和层数增长 | 已有流体、刚体与可变形材料实验。比较未见车速和接触顺序下四秒滚动误差，检查长期漂移 |
| 神经算子，[FNO](https://arxiv.org/abs/2010.08895)、[NeuralOperator](https://github.com/neuraloperator/neuraloperator) | 参数场/边界 → 解场；实现 MIT。训练需解场样本，推理涉及网格与傅里叶变换 | 已在若干 PDE 上验证。测试不同网格与材料参数的应力场误差；复杂接触和断裂泛化未证实 |
| 物理条件编码器与世界模型，[可微物理学习与控制](https://papers.neurips.cc/paper_files/paper/2018/file/842424a1d0595b76ec4fa03c46e8d755-Paper.pdf)、[PHYRE](https://github.com/facebookresearch/phyre) | 观测、动作及物理条件 → 隐态、预测与控制；论文模型许可未核，PHYRE 仓库 Apache-2.0，权重与数据另查。训练及多步推演依赖数据量与时域 | 编码器与事件表示是可选设计。由影像辨识质量/摩擦时报告不可辨识性；按碰撞事件、部件记忆测预测，和无动作基线比较 |
| 因果、反事实与主动干预，[PHYRE](https://github.com/facebookresearch/phyre)、[可微物理学习与控制](https://papers.neurips.cc/paper_files/paper/2018/file/842424a1d0595b76ec4fa03c46e8d755-Paper.pdf) | 初态、干预、动作 → 条件轨迹和事件；需干预数据及对照，具体许可未核。多次推演增加成本 | 基准支持物理推理与控制研究，因果识别仍需干预设计。仅改变路面摩擦或初始角速度，测事件时间及方向；观察相关性不足以确认因果 |
| 隐态与部件记忆，[ADEPT](https://papers.nips.cc/paper_files/paper/2019/file/e88f243bf341ded9b4ced444795c3f17-Paper.pdf) | 图像、对象假设 → 概率物理状态与预测。论文方法实现许可未核。粒子滤波随假设数增加成本 | 论文结合对象表示、模拟与滤波。遮挡车轮后重新出现时检查身份和状态；永久形变及裂纹记忆需另建并验证 |
| 运动与外观解耦，[NeRF-W](https://arxiv.org/abs/2008.02268)、[4DGaussians](https://github.com/hustvl/4DGaussians) | 运动状态、部件 ID、外观条件 → 图像；许可同 B。GPU 优化及时序渲染 | 外观编码和形变可分别建模，仍可能互相补偿。锁定运动换灯、锁定外观改运动，检查高光、轨迹与身份是否串扰 |

## 验证边界

以上均为候选，公开结果仅支持各自论文实验范围。建议先定义同车尺度、同步多机位、照明与材料记录、部件 ID、接触事件时间及不确定性，再按未见机位和未见物理条件分别留出。四秒联合验证应同时报告视觉误差、轨迹及事件误差、损伤持续性、能量残差与计算成本。本文未验证任何候选在目标车辆上的可用性、权重授权或端到端性能。
