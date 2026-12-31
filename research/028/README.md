# 028 · 转完一整圈会不会引入新的时间跳变？

**该项判据达标。** 相邻帧最大均差 7.11 → 6.98，闭合最大差 0。

全幅平均差符合预设，仅排查大面积时间跳变。

[comparison.mp4](comparison.mp4)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/confirm027.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 84.35 秒，单进程峰值 689.16 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/confirm027.py 28 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。

[四分之一速](compare-quarter.mp4) · [转封装与解码记录](slow.json)
