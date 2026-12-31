# 034 · 能否在湿路上按镜像相机重投影车辆并把反射留在地面？

**该项判据达标。** 平面锚点最大投影差 0.000 px，地平线上最大差 0，6/6 帧地面变化达标。

使用另一台镜像相机渲染车辆，统一湿路、接触暗部与车身冷色填充。遮挡精度按代表点估计。

[frame-42.jpg](frame-42.jpg) · [frame-94.jpg](frame-94.jpg) · [pair.jpg](pair.jpg)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/mirror034.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 9.59 秒，单进程峰值 654.28 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/mirror034.py 34 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。
