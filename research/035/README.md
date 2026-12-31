# 035 · 金属擦地火星能否与实际接触地点和时间一致？

**该项判据达标。** 首发落后初触 29.2 ms，发射支点最大绝对离地差 15.5 mm，无载荷发射 0，停后 0.3 秒存活 0。

F65 有粒子但对照可见差为零。触发通过不代表每次都能看见。F52 和 F79 可见，保留遮挡反例。

[frame-125.jpg](frame-125.jpg) · [frame-52.jpg](frame-52.jpg) · [frame-79.jpg](frame-79.jpg) · [pair.jpg](pair.jpg)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/sparks035.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 7.84 秒，单进程峰值 654.05 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/sparks035.py 35 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。
