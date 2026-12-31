# 032 · 作用到高斯的顶盖位移与地面接触是否吻合？

**该项判据达标。** 扫描点中心最低高度从 -156.2 到 -2.7 mm，尾段最大绝对间隙 1.1 mm。

高斯中心与地面的一致性改善。椭球尾部、接缝和真实钣金屈曲尚未通过。

[pair.jpg](pair.jpg) · [stop.jpg](stop.jpg)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/body031.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 4.70 秒，单进程峰值 524.94 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/body031.py 32 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。
