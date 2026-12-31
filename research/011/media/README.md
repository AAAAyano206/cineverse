# 011 · 车辆翻转诊断片与审片对照

[工程盘点](../../../docs/briefs/011/Cineverse-工程盘点.md) · [专家问题单](../../../docs/briefs/011/Cineverse-专家问题单.md) · [完整实验记录](../README.md) · [影片校验记录](../screening.json)

**建议先看实车扫描转到 90° 时的车底，再对照下方样车的两条排气管。** 实车和蓝色样车是两辆不同的车。43.76% 的主导部件差异仅来自蓝色样车两组之间的比较。

## 播放或下载

| 诊断片 | 时长和帧率 | 看什么 |
| --- | --- | --- |
| [实车扫描翻转](https://raw.githubusercontent.com/AAAAyano206/cineverse/main/research/011/media/scan.mp4) | 5 秒，24 fps | 0.625 秒至 1.67 秒，留意前后轮内侧和车底的拖影。 |
| [蓝色样车的表面覆盖对照](https://raw.githubusercontent.com/AAAAyano206/cineverse/main/research/011/media/sweep.mp4) | 5 秒，24 fps | 左侧仅保留正立环拍可见的高斯，右侧保留全部表面。1.25 秒时透明缺口为零，管线和底板仍有明显差别。 |
| [原生物理姿态回放](https://raw.githubusercontent.com/AAAAyano206/cineverse/main/research/011/media/native.mp4) | 4.1 秒，10 fps | 相机跟随车心，右侧显示位移。41 个样本含起点与终点，覆盖 4 秒的物理时间。 |

前两条使用外加转角测试绑定和视角覆盖。第三条才是 Physon 的原生运动，这段轨迹没有翻车。三条都是无声诊断片。

**[下载七角交互审片页](https://raw.githubusercontent.com/AAAAyano206/cineverse/main/research/011/media/review.html)**。保存为 `review.html` 后用浏览器打开，所有画面都已内嵌。可用方向键切换角度，拖动分界线检查样车结构。GitHub 文件页只展示源码或下载入口。

## 直接查看静帧

[匿名对照原判](../sealed.md)已在揭盲前封存。下图左侧 M7 为完整表面，右侧 J2 为受限表面。影片中的左右排列与匿名对照图相反。

![90° 匿名对照，观察中央底板和管线](R3.png)

| 角度 | 蓝色样车匿名对照 | 实车扫描的颜色对照 |
| ---: | --- | --- |
| 0° | [R1](R1.png) | [原始与常数颜色](color-0.png) |
| 45° | [R2](R2.png) | [原始与常数颜色](color-45.png) |
| 90° | [R3](R3.png) | [原始与常数颜色](color-90.png) |
| 120° | [R4](R4.png) | [原始与常数颜色](color-120.png) |
| 150° | [R5](R5.png) | 未取样 |
| 180° | [R6](R6.png) | [原始与常数颜色](color-180.png) |
| 270° | [R7](R7.png) | 未取样 |

## 来源与发布范围

实车画面取自 Neel Gajera 的 [Beta Splatting Showcase Models](https://huggingface.co/neelgajera09/beta-splatting-showcase-models/tree/80ed7909658795dddb702620e45c9c3dcc47e18e/studio)，原资产按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。Cineverse 对 Camry 扫描进行了居中、缩放、坐标与姿态变换、视角颜色计算、重新投影和标注。颜色对照另外关闭了高阶球谐项。蓝色样车由[原创程序](../../../tools/asset011.py)构建。详见[来源及修改记录](../scan.md)。

本次归档在原实验完成后进行，保留预登记和原始审阅内容。影片与图片分别对应[影片回执](../screening.json)、[七角匿名清单](../blind.json)和[颜色测量](../color.json)。此目录不含原始扫描、模型权重或《雨线》受限历史画面。
