# 020 · 把扫描整层排到最前能同时保住外观和底板吗？

**该项判据未达标。** 扫描整体前置时机盖差 15.18，门板差 16.71，底面最低覆盖 0.00%。

全局前置会遮住整片底盘，放弃这个方案。

[base.jpg](base.jpg) · [pair.jpg](pair.jpg)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/lab017.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 4.63 秒，单进程峰值 537.98 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/lab017.py 20 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。
