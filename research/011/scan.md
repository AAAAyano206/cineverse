# 同轮补充观察 · 实车扫描

在 011 写片和受限组测量前登记。沿用 [原协议](protocol.md) 的原始假设、对照、否决和 7 角匿名审阅，单独观察从旧项目来源清单追溯到的实车扫描。先前已检查原创车全表面 0°、90°、180° 的未编码帧，修整底板支撑和轮拱。保留一次本地候选组与一次复现组，组内文件固定如下，任何文件失败都计为该组已用。两组均保留在本地，无额外请求或物理回放。

1. native.mp4 使用 41 个原生姿态、每秒 10 样本、相机跟随中心、右侧平面轨迹。使用真实扫描。
2. sweep.mp4 是原创车两个条件并排，每秒 24 帧、120 帧。0° 和 360° 仅在数值比较中同时存在，循环不重复终点。
3. scan.mp4 是同一套外加旋转施于原始实车高斯，不补底、不训练、不重打光。保留原不透明度和三阶球谐系数，观察未覆盖视角的颜色和结构。相同机位，120 帧。检查首尾闭合、全片解码和离散角度。不以另一车型作真值，不并入匿名两组，也不从扫描单独计算真实车底缺失比例。

## 来源和改动

Neel Gajera，[Beta Splatting Showcase Models](https://huggingface.co/neelgajera09/beta-splatting-showcase-models)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，版本 [80ed790](https://huggingface.co/neelgajera09/beta-splatting-showcase-models/tree/80ed7909658795dddb702620e45c9c3dcc47e18e/studio)。作者标注为手机环拍后训练，车牌已替换。只取 studio/toyota-camry_3dgs.ply，15,384,722 字节，SHA-256 为 `be79985176cc736a14228db9c367c30bffd133dde17b3ae50be4ef240c4a5b84`。不公开再分发原文件。按纵向 0.1–99.9 百分位设为 4.81 米，沿用旧版展台的视觉长度，非该车实测。转坐标、居中、换视角、重新求外观与投影并加说明。原扫描和物理车只共享刚体位姿，未配准轮心和底部接触点。

出处经旧主仓交接快照 `research/2026-12-14-vehicle-splats/README.md` 追溯，轴向参考 [scans.py](https://github.com/AAAAyano206/cinematic-neural-rendering/blob/8fd8e92be9c15188603424b7a16ff95c02c4e6c4/heritage/vehicle-gaussian-scenes/scans.py)。这类扫描在旧项目已用于车体旋转。此处增加原生节点拟合、受控翻转、可观测性对照，保留旧路线的缺陷。
