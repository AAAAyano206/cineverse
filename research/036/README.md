# 036 · 这些组件能否在同一条从行驶到停车的镜头里同时成立？

**该项判据达标。** 原速片 168 帧、7 秒，PCM 触发误差上限 0.000 ms，末半秒车体位移 0.00 mm。

仅音画和时间检查达标。A5 独立静帧整镜否决，F33 车尾有紫蓝色带，倒扣损伤和重量不足，030 保持失败。

[frame-000.jpg](frame-000.jpg) · [frame-028.jpg](frame-028.jpg) · [frame-039.jpg](frame-039.jpg) · [frame-052.jpg](frame-052.jpg) · [frame-065.jpg](frame-065.jpg) · [frame-079.jpg](frame-079.jpg) · [frame-114.jpg](frame-114.jpg) · [frame-167.jpg](frame-167.jpg) · [runout.mp4](runout.mp4)

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/shot036.py) · [批次约束](../017/plan.md)

执行 2 笔，含失败 0 笔，正式主程序累计 139.52 秒，单进程峰值 842.03 MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/shot036.py 36 candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。
