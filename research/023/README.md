# 023 · 同一个分界在另一侧和斜后方是否仍然有效？

**该项判据达标。** 三个机位保护区差为 0.002、0.004、0.001，六个底面最低 99.87%。

仅说明在三个已知投影上恢复了原始区域，并未验证真实颜色。

[pair.jpg](pair.jpg) · [view-A-90.jpg](view-A-90.jpg) · [view-B-0.jpg](view-B-0.jpg) · [view-C-0.jpg](view-C-0.jpg)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/shell021.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 6.62 秒，单进程峰值 544.28 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/shell021.py 23 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。
