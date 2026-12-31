# 027 · 三个未见机位能否同时保留外壳与底盘？

**该项判据达标。** 新机位保护区差 0.625、0.602、0.883，六处中央最低覆盖 99.78%。

独立静帧先封存后解盲，原判见 sealed.md。三个正立均选 Y（027），六处底面未见明显退化，异色与亮丝仍使整车否决。

[D-0.jpg](D-0.jpg) · [D-120.jpg](D-120.jpg) · [D-90.jpg](D-90.jpg) · [E-0.jpg](E-0.jpg) · [E-270.jpg](E-270.jpg) · [E-300.jpg](E-300.jpg) · [F-0.jpg](F-0.jpg) · [F-120.jpg](F-120.jpg) · [F-90.jpg](F-90.jpg)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/confirm027.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 13.57 秒，单进程峰值 708.97 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/confirm027.py 27 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。

[匿名原判](sealed.md) · [解盲表](key.json) · [全部九对静帧](blind/) · [封存提交](https://github.com/AAAAyano206/cineverse/commit/582a7bf)
