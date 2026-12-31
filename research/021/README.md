# 021 · 车壳凸包与视线求交能否恢复正立局部颜色？

**该项判据达标。** 机盖差 0.00，门板差 0.00，最低底板覆盖 100.00%。

双场射线合成恢复了两个目标小区，轮面仍需单测。

[pair.jpg](pair.jpg) · [view-A-90.jpg](view-A-90.jpg)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/shell021.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 4.54 秒，单进程峰值 523.48 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/shell021.py 21 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。
