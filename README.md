# Cineverse

从自然语言和可选参考出发，目标是自动完成导演、资产、仿真、生成、剪辑、声音、审片与返工，交付可直接播放的原创电影。双车样片《雨线》有九秒基线和六秒加速修订，蓝车受撞、绊轮、翻覆、落顶并倒扣滑行至停稳，银车保持直立分离。

[工程盘点与 31 个待解问题](docs/briefs/011/Cineverse-工程盘点.md) · [专家问题单](docs/briefs/011/Cineverse-专家问题单.md) · [011 诊断片与交互审片页](research/011/media/README.md)

[五分钟交付路线与 42 项技术取舍](docs/plan.md) · [阶段验收](docs/gates.md) · [研究台账](research/ledger.md)

## 343–344 · 湿路、背景快门与跟车节奏

[3 秒有声追拍](research/344/Cineverse-Rainline-344.mp4) · [342 和 344 同事件慢放](research/344/Rainline-342-vs-344.mp4) · [本机逐帧播放器](research/340/watch.html) · [6 秒完整翻滚说明](research/343/README.md) · [追拍说明](research/344/README.md)

完整事件序列以 36 fps 播放，两镜各比原片缩短三分之一。主车、湿路和远景分别计算运动曝光。首印静帧中，翻滚四组均偏向旧版，追拍四组中三组偏向新版。两镜都已完成一次修订及逐字节复算。断裂来源和压溃体积仍难辨，尚未获得电影级验收。公开核查用 `python3 -B tools/check344.py`。

## 341–342 · 翻覆后的快门、零件脱落与车顶接触

[后方追拍，4.5 秒有声](research/342/Cineverse-Rainline-342.mp4) · [340 与 342 慢放对比](research/342/Rainline-340-vs-342.mp4) · [逐帧审片](research/340/watch.html) · [双车九秒修订](research/341/README.md) · [近景记录](research/342/README.md)

341 在原翻车镜头上加入车顶六处分区受力、回弹、局部曝光、碎片和落地声。342 以新的追拍曝光重算有厚度的脱落件和湿地接触。首印盲评对落地和零件来源提出异议，两片均完成返工和复算，未获电影签收。核验用 `python3 -B tools/check342.py`。

## 337–340 · 九秒双车修订与独立尾向滑停

[播放尾向滑停，4.5 秒有声](research/340/Cineverse-Rainline-340.mp4) · [离线审片页](research/340/watch.html) · [双车九秒修订和慢放](research/337/README.md) · [实车六秒短轨](research/338/README.md) · [新建参考](research/339/README.md) · [尾向返工和检查](research/340/README.md)

337 从两轮离地开始处理轮面、接触火花和受压后的门框。独立审片能看出折痕持续，落顶火光仍显突兀。340 用新车和新机位单独渲染倒扣后的滑停，车顶承重观感仍未通过。各条样片独立计时，不能合并计算合格片长。公开副本可直接播放 340。基于受限旧片和实车数据的影片仅在授权工作区可见。公开复核运行 `python3 -B tools/check340.py`。

## 137–336 · 翻车失真提前定位到 F47

[200 项报告](research/336/README.md) · [逐项结果](research/336/index.json) · [连续帧原判](research/336/joint/A-sealed.md) · [六组匿名对照](research/336/joint/B-sealed.md) · [本地审片台](research/336/review.html)

近侧双轮刚离地时，轮圈发白和悬空感已经明显。独立实车样本上，四机位融合在 27 个留出视角中有 25 个降低中心区误差，六组盲排仍由实拍全部胜出。没有同车底面和受力证据。010 保留为失败基准，合格 0 秒。运行 `python3 -B tools/check336.py` 复核公开记录。

## 037–136 · 回到《雨线》，九秒试印未胜过 010

[100 项研究报告](research/136/README.md) · [逐项索引](research/136/index.json) · [两轮匿名审片](research/136/history/sealed.md) · [整镜原判](research/136/screen/sealed.md) · [母版与播放版](research/136/screen/final/validation.json)

**保留 010，036 只作物理预演。** 在同一双车镜头上做了车底相邻帧恢复、近侧顶框残形与湿地接触光影实验。盲审最早在抽样中指出模型感的是 F58，早于车顶着地。五段全幅和局部均判平，跟踪覆盖另有退步，0/12、合格 0 秒。试印和半速对比受原片条款限制，仅在授权本地提供。公开复核运行 `python3 -B tools/check136.py`。

## 017–036 · 湿路单车翻覆，七秒连续有声预演

[播放原速片](research/036/runout.mp4) · [四分之一速](research/036/runout-quarter.mp4) · [离线逐帧页，下载后打开](research/036/review.html) · [二十轮报告与复跑](research/036/README.md) · [独立原判](research/036/sealed.md)

![灰银轿车倒扣擦地的试验帧](research/036/frame-079.jpg)

**车门和机盖恢复，落顶与损伤仍未通过。** 原创试车道上，同一辆车接触单侧楔坡、翻转、短暂回弹并倒扣滑停。三个留出机位的正立盲审均选新版，翻车后车尾异色与车顶损伤不足仍可见。求解步频加倍后首次塑性变形时刻相差接近半秒。此片单独检验单车资产，不替换双车样片。合格电影时长仍为 0 秒。

[同角度旋转对比](research/028/comparison.mp4) · [三机位留出验证](research/027/README.md) · [接触时间与压溃量](research/030/README.md) · [Neel Gajera 实车扫描与 CC BY 4.0 许可](research/011/scan.md)

## 012–016 · 车底能看清了，机盖出现了暗斑

[五秒并排对照](research/016/compare.mp4) · [四分之一速](research/016/compare-quarter.mp4) · [单车大图](research/016/roll.mp4) · [逐轮对照页，下载后打开](research/016/review.html) · [五轮读数和否决项](research/016/README.md)

![左侧为 011 扫描，右侧为 016 补入轮胎和底盘后的同一角度](research/016/pair-A-90.jpg)

**独立静帧审阅在六处底面都选中新版，两版整车观感均未通过。** 在同一实车扫描上配准轮位，清除拖影，再补入原创底盘和轮胎。换机位后底板与管路仍可见，正立时机盖和车门出现局部退化。这里只检查受控旋转，未替换九秒《雨线》，合格时长仍为 0 秒。扫描由 Neel Gajera 制作，[CC BY 4.0 来源和改动](research/011/scan.md)。

## 011 · 让 Physon 带动实车高斯，翻到车底会怎样？

**刚体绑定通过，翻覆视角的结构检查失败。** 实车环拍重建转到 45° 已有拖影，90° 看不清底盘结构。另用带底板的样车做同角度对照，90° 没有透明破洞，两组都不透明的区域中仍有 43.76% 换了主导部件类别。受控转动和原生轨迹分别验证。保留九秒原片，未增加合格时长。

[实车与样车诊断](research/011/README.md) · [位姿与回放](research/011/poses.json) · [七角盲审](research/011/sealed.md) · [实车来源及限制](research/011/scan.md)

## 010 · 《雨线》车本身像实拍吗

**匿名静帧审片对两版车辆的评价相同。** 新版的路侧灯窗、积水反射和环境层次略获偏好，车顶接地和车壳的破损仍不足以体现车重。维持否决。九秒原速与可拖动的同帧审片页只留本地。

[摄影对照](research/010/README.md) · [独立原判](research/010/sealed.md) · [明暗和细节](research/010/appearance.json) · [成片复核](research/010/screening.json)

## 009 · 《雨线》滑到停下

**原速样片从四秒延至九秒。** 蓝车在 7.75 秒停住，留 1.25 秒看接地处。跟踪成片中车身与道路的相对位置，停稳段最大偏移为 0.089 像素。盲审指出停下后有定格感，顶框接地偏软，无法持续辨认同一处折痕。联合验收未通过。影像与声音仅留本地。

[实验与复核](research/009/README.md) · [独立原判](research/009/sealed.md) · [逐帧量测](research/009/motion.json) · [编码回执](research/009/screening.json)

## 008 · 《雨线》关掉火花看车顶

**匿名审片否决初版。** 倒扣后，门腰上的双亮线和真正接地的顶框容易被混为一处。对齐两个轮毂后，侧窗确实更浅，但放大仍可见弯曲描边。返工版 008R 去掉了额外亮边，立柱折痕偏弱，未经第二次盲审。翻转时黄线的最大局部偏差从 6.20 降至 0.98 像素。

[逐帧实验和对照](research/008/README.md) · [匿名原判](research/008/sealed.md) · [三维代理状态](research/008/states.json) · [编码回执](research/008/screening.json)

## 007 · 《雨线》车身比例与着地反馈

**四秒修订样片保留作对照，联合改善未通过。** 跟车时车头和风挡的可见跨度增加，近侧轴距投影缩短约 6%。模型匿名审片辨出了落顶火花，未能判定哪条更像真车，压溃后的轮廓仍不够清楚。腾空时还出现了局部标线弯折。原片及修订像素仅供本地查看。

[同帧测量、退化及复跑](research/007/README.md) · [独立审片](research/007/sealed.md) · [编码与复现记录](research/007/screening.json)

## 006 · 顶框回弹让蓝车短暂离地

**串联压缩层使峰载降到约 204 千牛，仍超出预定上限。** 16 点代理在两种求解频率下均出现连续 15 个完整窗的顶载中断。蓝车实际行进约 22.31 米，持续满足倒扣条件直到片尾的路程只有 4.67 米。方案退回。

[实验、诊断图及复跑](research/006/README.md) · [独立复算](research/006/verification.json) · [本地摄影小样盲审](research/006/sealed.md)

![压缩层对顶载与车身姿态的影响](research/006/rebound.png)

《雨线》为历史 Full 画面的四秒调色与原创拟音小样，仅在本地交付。它与本轮物理仿真分别核验，未计入新生成或正式合格时长。

## 005 · 顶框不再穿地，车辆为什么仍未通过

**16 点代理中，步末单侧约束把穿地压到 0.001 毫米容差内。** 但顶载峰值增加 50%–64%，蓝车有 32 帧未达到稳定倒扣要求。实际水平路程只差约 1.84 毫米。原始上舱支撑顶点未随历史仓库归档，原镜头仍未通过。

[四秒原速](research/005/comparison.mp4) · [二十秒慢放](research/005/comparison-slow.mp4) · [双频实验与结论](research/005/README.md) · [独立复核](research/005/audit.md) · [匿名审片](research/005/sealed.md)

![落顶初期的力峰值和随后 32 帧的车身摆动](research/005/curves.png)

## 004 · 哪些结果可以接入四秒镜头

**保留按原始时间窗回读状态的工具，继续拦截存在物理或身份冲突的镜头。** 9 个合成直线追越场景中，Physon 轨迹与固定几何判据判对 7 个，匀速对照判对 9 个。两次漏判在参考接触之前已出现约 20 厘米的横向间距偏差。旧镜头另查到接触求解时已有顶框压入，车顶、底盘和驾驶舱证据仍不齐全，160 个未拦截的门锚点次中，有 35 次存在轮胎遮挡风险。

[五项实验及复跑](research/004/README.md) · [9 秒轨迹动画](research/004/a/lateral.mp4) · [顶框三层净空](research/004/b/README.md) · [四秒状态回读](research/004/c/README.md) · [匿名审片](research/004/sealed.md) · [车门遮挡检查](research/004/e/README.md)

![两次漏判在参考接触前的横向间距](research/004/a/lateral.png)

## Physon 能否接管四秒预演

**可做离线对照，暂不接管物理状态。** 两套真实权重都能从显式初态运行四秒，两车位姿可以往返。但把原轨迹直接降到每秒 10 个样本，会漏掉蓝车轮墩通道的全部 13 个有载记录。上游 24 场大侧滚测试有 4 次误报和 4 次漏报。保留独立的接触、部件损伤和相机记录。[兼容性实测、对照与复跑](research/003/README.md)

![四秒预演的接触载荷在不同采样率下的保留情况](research/003/sampling.png)

## 翻滚时的左门旧伤

**新控制方案已拦截。** [复核门板朝向](research/001d/README.md)发现主镜 2.900 秒起的 17 个物理时刻，三个门点所在的名义平面均背向镜头。即便坐标全都跟上，也可能误改其他部件。T20、T21 暂不放行。

对每个门点检查控制范围能否跟上车门。[固定中心对照](research/001b/README.md)把漏写从 46/235 降到 5/235。[沿轨迹分配](research/001c/README.md)在各窗写格不超过存档上限的条件下，降到 0/235。下图展示最困难的一个点。结果只覆盖已知轨迹的控制位置，画面可见性和模型响应尚待验证。

![门点原位置、均值和沿轨迹分配](research/001c/coverage.png)

## 首轮结果 · 近镜的车尾为何变成车头

**预演和终态参考图要求相反的车端朝向镜头。** 重新匿名审查 15 条候选和一条摄影基准，独立审片识别出 D/E 全部六例。最早的 E2 在 F56 仍有红尾灯，F57 已出现白灯与格栅。相机和车辆姿态的独立复算表明，此时车尾更近。冲突已经定位，去除终图的效果待验证。

![四秒碰撞片中近端变化与相机几何的对照](research/001/timeline.png)

本次新增生成请求 **0**。历史候选联合复审 **0/15**，正式阶段通过 **0/12**，P1 返工。顶框扫描采样有 140 帧负净空，最深约 29.624 mm。静帧模型盲审有否决证据，尚无真人或实时动态验收。[逐条判帧与七项反证](research/001/README.md) · [相机与物理复算](research/001/motion.md) · [匿名原判](research/001/sealed.md) · [补充逐帧复核](research/001/supplement.md)

## 复核

Python 3.11 及以上。第一组命令只需标准库，可核对公开表、封存记录、相容性与离线差分。默认检查复现既有冲突时成功退出。给车端检查附加 `--require-compatible` 时，当前输入应被拦截并返回 1。

```sh
python3 -B tools/kinematics.py
python3 -B tools/check_ends.py
python3 -B tools/ablation.py
python3 -B tools/door_tracking.py
python3 -B tools/swept.py --require-all
python3 -B tools/door_facing.py
python3 -B tools/physon_audit.py
python3 -B tools/roof004.py
python3 -B tools/world004.py
python3 -B tools/judge005.py
python3 -B -m unittest discover -s tools -p 'test_round004.py'
```

下列命令另需 NumPy。未装 PyTorch 或 MuJoCo 时跳过对应的引擎测试。[本轮环境及可复算范围](research/004/README.md)

```sh
python3 -B tools/visibility004.py
python3 -B tools/visibility004_check.py
python3 -B -m unittest discover -s tools -p 'test_*.py'
```

原片含受分发条款限制的生成内容。这里提供可直接查看的派生图表、数据和代码。获授权的快照可在本地生成四屏对照，左上 Union、右上 C2、左下 D2、右下 E2，时间码为原速时间。输出包括 4 秒原速、20 秒同帧慢放、首尾参考对照和连续帧表。该对照用于诊断，原始单镜头按各自版本独立审查。[来源及公开范围](docs/evidence.md)

```sh
# SNAPSHOT 指向含 research 子目录的固定快照根。以下操作只读取本地原件。
python3 -B tools/audit.py --root "$SNAPSHOT" --output audit.json
python3 -B tools/kinematics.py --source "$SNAPSHOT/research"
python3 -B tools/guide.py --root "$SNAPSHOT" --output guide.csv
python3 -B tools/ablation.py --root "$SNAPSHOT"
python3 -B tools/review.py --root "$SNAPSHOT" --output .local/review
```

实测 Python 3.15.2、NumPy 2.5.5、OpenCV 5.1.0、FFmpeg / FFprobe 9.1，需支持 libx264 与 setts。媒体核验以固定快照的 17 对视频、两个引导、候选回执和输入清单为准，输出见 [media.json](research/001/media.json)。原始 107 帧候选缺件，严格复现未获确认。运行 `tools/plot.py` 可重绘公开图，实测 Python 3.13、Matplotlib 3.11.2 和中文字体。

## 项目入口

- [研究台账与预算实耗](research/ledger.md) · [研究原则、预算及资产管理](docs/research.md) · [长期工作规则](AGENTS.md)
- [架构决策与世界状态](docs/architecture.md) · [阶段依赖与验收](docs/gates.md) · [历史资产索引](docs/evidence.md)
- [技术地图](docs/technology.md) · [生成与世界模型路线](docs/routes.md) · [重建、物理及可学习模拟](docs/methods.md)
- [下一轮单变量提案](research/001/ablation.json) · [提示词](research/001/prompt.txt) · [480 个物理样本](research/001/motion.csv) · [96 帧引导对齐](research/001/guide.csv)
