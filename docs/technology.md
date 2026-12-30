# 技术地图与可用性

2026-12-30 的资料快照。研究方法、公开实现、可下载权重、服务文档、账户已接通和本项目实测分别举证。价格、版本、授权和算力需在实际使用前复核。当前模型生成实测仅来自档案。

## A · 生成与控制

|对象|入口与代价|对本镜头的检验|
|---|---|---|
|扩散模型、扩散 Transformer（DiT）、潜空间视频扩散|[Wan 技术报告](https://arxiv.org/abs/2503.20314)及[实现](https://github.com/Wan-Video/Wan2.1)。时间压缩后联合去噪，开源实现和权重按版本查许可。长序列和高分辨率增大显存及推理成本|记录每个条件对应的潜时间窗。窄窗接触和相邻门板不能混成一个不可定位的标记|
|流匹配（Flow Matching）与整流流（Rectified Flow）|[训练库](https://github.com/facebookresearch/flow_matching)、[作者代码](https://github.com/gnobitab/RectifiedFlow)。可访问速度场时才能做内部干预。库、训练数据和所选权重各核许可，完整训练成本高|用同噪声零干预、错时和正确事件比较。只统计实际改变且可在画面定位的部件，检验背景泄漏|
|自回归视频与长时序记忆|[Rolling Forcing](https://github.com/TencentARC/RollingForcing)提供流式实现。需缓存、GPU、底模和对应许可，未接入|只在四秒内做遮挡前后状态保留检验，先测片内误差累积|
|多主体、三维持久性、世界模型、首尾与多参考、控制写入、局部再生成|[论文、代码、权重及后端核查](routes.md)覆盖 MiniMax H3、Seedance、Kling、Wan、Cosmos、WorldMax 等|把对象级持续、部件级方向、物理事件和摄影分别判读。换底模与移除尾帧分批|

## B、C、D · 重建、破坏与学习物理

[方法与许可索引](methods.md)覆盖相机标定和同车多视角、静动态神经表示、逆向成像、接触与材料、学习模拟器、反事实和主动干预。优先补足能观察车端、旧伤和承力边缘的传感与几何。未见机位、未见碰撞工况和未见模板分别留出。

## E · 影视工具和现场能力

本机抽查标准应用目录和命令搜索路径。已运行 FFmpeg、FFprobe、OpenCV 进行媒体分析与导出。`usdcat` 仅验证帮助入口。其余创作套件未在这些位置发现可运行入口，未核实远端安装或席位。下列成本指工作负载与授权类别。

|工具或能力|可对接入口、许可与计算成本|目标及成熟边界|
|---|---|---|
|Blender、摄影光学|[Python bpy](https://docs.blender.org/api/main/info_advanced_blender_as_bpy.html)、[Cycles 快门](https://docs.blender.org/manual/en/5.4/render/cycles/render_settings/motion_blur.html)。GPL，光追采样消耗 CPU/GPU 时间|读标定、实测相机运动、焦距、光圈、景深、曝光、动态模糊与高动态范围环境图（HDRI），验证玻璃和湿路反射。多曝光见证须保留短快门版|
|Houdini、Maya|[Hython/HAPI 批处理许可](https://www.sidefx.com/faq/question/how-does-houdini-engine-licensing-work/)、[Maya batch](https://help.autodesk.com/view/MAYAUL/2026/ENU/?guid=GUID-2E5D1D43-DC3D-4CB2-9A35-757598220F22)。商业授权，缓存、破碎和渲染成本高|程序化破坏与绑定。与 CAD、底扫、承力件和碰撞面逐部件对照，商业工具本身不能补足材料标定|
|Unreal Engine、DLSS、神经降噪|[Movie Render Pipeline](https://dev.epicgames.com/documentation/unreal-engine/movie-render-pipeline-in-unreal-engine)、[NVIDIA Streamline](https://developer.nvidia.com/rtx/streamline/)。引擎及 SDK 条款另核，依赖图形硬件、深度和运动矢量|测试实时预演、光追与超分辨率。保留未降噪原帧，专查轮辐重影和高光拖尾，生成帧另记|
|Substance 3D、MaterialX|[Automation Toolkit](https://helpx.adobe.com/legal/product-descriptions/substance.html)依订阅计划，[MaterialX](https://github.com/AcademySoftwareFoundation/MaterialX) Apache-2.0，贴图烘焙受分辨率影响|联通扫描与材质图。跨渲染器验证金属、玻璃、磨损和反射，另核素材授权|
|OpenUSD、OpenVDB|[UsdGeom](https://openusd.org/dev/api/usd_geom_page_front.html)与[源许可](https://github.com/PixarAnimationStudios/OpenUSD/blob/dev/LICENSE.txt)、[OpenVDB](https://github.com/AcademySoftwareFoundation/openvdb) Apache-2.0。场景组合消耗内存，体积缓存占磁盘|场景与时间采样交换，稀疏体积承接喷雾、尘烟。先核单位、轴向、快门内速度和事件时间|
|OpenColorIO、ACES、OpenEXR|[OCIO](https://github.com/AcademySoftwareFoundation/OpenColorIO)、[ACES Core](https://github.com/aces-aswf/aces-core) 当前主线 Apache-2.0、[OpenEXR](https://github.com/AcademySoftwareFoundation/openexr) BSD-3-Clause。配置和版本分列，多通道浮点帧带宽高|保存场景线性原件、显示变换和遮挡通道，避免对已经调色的图二次变换。必须做往返色块核验|
|Nuke、DaVinci Resolve|[Nuke Python 命令行](https://learn.foundry.com/nuke/developers/80/pythondevguide/command_line.html)为历史接口，现版待验。[Resolve Studio](https://www.blackmagicdesign.com/products/davinciresolve/studio)提供远程脚本入口。商业席位，合成和编码占 GPU、内存与磁盘|二维实拍、2.5D 立面投影、数字合成、剪辑和调色。重投影检查视差、遮挡与接触影，立面替换不能证明全街真实|
|FFmpeg、OpenCV|[FFmpeg](https://ffmpeg.org/legal.html) 随构建适用 LGPL/GPL，[OpenCV](https://github.com/opencv/opencv) Apache-2.0。CPU 解码可用|已核实时间戳、像素对应和四屏对照。编码正确仅代表可核验|
|虚拟制作|[东方影都现场能力](https://www.moviestudios.cn/)包括扫描、跟踪、实时渲染与见证摄影。属现场服务，未核实开放接口、数据许可或成本|用同步时间码、标定、HDRI、见证机和真实反射逼近现场条件，缺数据时不声称达到现场效果|
