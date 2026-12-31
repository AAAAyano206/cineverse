# 026 · 底盘材质调整能否改善明暗分离而不改变机械轮廓？

**该项判据达标。** B、C 底板灰度跨度分别为 51.0 → 59.0、48.0 → 52.0。

固定件颜色和粗糙度调整保留，灰度跨度不能代表真实性。

[pair.jpg](pair.jpg) · [side.jpg](side.jpg)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/finish024.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 4.85 秒，单进程峰值 607.89 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/finish024.py 26 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。
