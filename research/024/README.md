# 024 · 高位扫描色度收缩能抑制车顶的彩色亮丝吗？

**该项判据达标。** 顶盖色差 P99 从 43.0 到 16.0，平均灰度变化 0.00。

压低了彩色尖峰，亮度拉丝仍需单独处理。

[pair.jpg](pair.jpg) · [upright.jpg](upright.jpg)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/finish024.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 6.22 秒，单进程峰值 516.48 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/finish024.py 24 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。
