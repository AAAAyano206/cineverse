# 004-A · 近失与接触判别

本轮未通过。九场同车直线追越里，MuJoCo 给出六场接触、三场近失。`u_main` 判对 7/9，漏掉 A05 和 A06，误报为零。匀速外推判对 9/9。双方共同命中的 A01–A04 首触平均绝对误差均为 40.625 毫秒，最大均为 87.5 毫秒。场景内证据不支持授予 `u_main` 新权限。[逐场 CSV](cases.csv) · [运行与判据报告](report.json)

| 场次 | B 横向初始偏移 | MuJoCo 首触 | `u_main` | 匀速外推 |
| --- | ---: | --- | --- | --- |
| A05 | 1.72 米 | 0.8125 秒，A 左前轮与 B 后保险杠第 1 块 | 漏判 | 0.9 秒 |
| A06 | 1.78 米 | 0.879167 秒，A 左前轮与 B 右后轮 | 漏判 | 0.9 秒 |

![漏判前的底盘横向间距](lateral.png)

**首触前已有横向偏差。** 在 0.8 秒，两场的参考横向间距仍为 1.720、1.780 米，模型分别为 1.917、1.978 米，相差约 197、198 毫米。读数取两车底盘原点的世界 Y 坐标差。该现象早于参考载荷首次过阈值，尚未隔离偏差来源。图中绿色与蓝色曲线在首次接触前重合。参考首触按 240 Hz 求解步结束时钟标记，每步约 4.17 毫秒。

[九秒动画](lateral.mp4) · [完整四秒的对齐采样](lateral.csv) · [复算和绘图](../../../tools/trace004.py)

对封存轨迹作事后诊断，`u_main` 的 10 Hz 底盘原点在 A05 与 A06 都于 1.2 秒达到原点间最小三维距离，分别为 2.322 米和 2.385 米。匀速对照同在 1.2 秒达到最小，分别为 1.720 米和 1.780 米。相对车宽方向上，0.9 秒时模型底盘原点横向差分别是 1.991 米和 2.053 米。两例模型逐帧均未记录跨车部件投影重叠。封存曲线可重查原点距离与投影重叠，无法恢复具体部件之间的最小表面净空。这些数值说明本轮读出如何漏判，整体轨迹准确度仍需独立度量。

两种预测共享分部件几何读出。表中预测首触指第一个达到 2 毫米投影重叠门槛的原生样本，载荷由 240 Hz MuJoCo 参考单独提供，收录首次大于 1 牛的跨车法向力。参考复刻同初态、同尺寸的底盘、轮和保险杠盒，但将保险杠刚接，训练场景使用弹簧连接。轮和地面的摩擦参数也有引擎语义差异。参考力用于筛选事件，数值不用于评估真实冲击载荷。九场合成直线追越只支持本轮判别结论，实车、其他碰撞工况和联合验收尚未测量。[冻结设计](design.md) · [MuJoCo 3.6.0 接触 API](https://mujoco.readthedocs.io/en/3.6.0/APIreference/APIfunctions.html#mj-contactforce) · [MuJoCo 3.6.0 模型参数](https://mujoco.readthedocs.io/en/3.6.0/XMLreference.html)

预测于 2026-12-30 14:33:06.001576 UTC 封存并重算散列，参考于 14:34:21.320932 UTC 启动。预测含四十次模型前向。双方各执行十次，九场加同输入 A05 复跑，无失败重试。A05 的预测状态散列、两类预测曲线和参考曲线逐项一致。执行区两侧单线程 CPU 合计 0.830 秒，付费与远端计算均为零。附加负测在两个环境合计覆盖六项，包括分离轴排除、错时钟、篡改封存、倒置执行时序、无封存启动和错误接触归属，未追加车辆推演或参考积分。

## 复跑

从仓库根目录运行。模型阶段沿用 003 可用的本地 PyTorch 环境与固定来源快照。以 `MODEL_PY` 和 `PHYSON_REPO` 指定各自入口，以 `RUN_DIR` 指定新的工作目录。参考侧另建独立环境，避免修改模型环境。需使用可获得 MuJoCo 3.6.0 预编译 wheel 的 Python 环境。本次使用 macOS arm64、Python 3.13.15、NumPy 2.6.0、PyTorch 2.16.0。[MuJoCo 3.6.0 安装包](https://pypi.org/project/mujoco/3.6.0/)

```sh
"$MODEL_PY" -m venv "$RUN_DIR/reference_env"
REF_PY="$RUN_DIR/reference_env/bin/python"
"$REF_PY" -m pip install --only-binary=:all: mujoco==3.6.0 numpy==2.6.0

"$MODEL_PY" tools/impact004_predict.py --repo "$PHYSON_REPO" --run-dir "$RUN_DIR"
"$REF_PY" tools/impact004_reference.py --run-dir "$RUN_DIR"
mkdir -p "$RUN_DIR/export"
"$MODEL_PY" tools/impact004_join.py --run-dir "$RUN_DIR" --out "$RUN_DIR/export"

"$MODEL_PY" tools/test_impact004.py -v
"$REF_PY" tools/test_impact004.py -v
# 以原封存文件核对公开横向表，不再调用模型，重新运行的封存时间和摘要会变化
python3 -B tools/trace004.py --sealed "$ORIGINAL_RUN_DIR"
# 公开表即可绘图，另需 Matplotlib、中文字体与 FFmpeg
python3 -B tools/trace004.py --output "$NEW_PLOT_DIR"
```

`cases.csv` 保留匿名场号、初始横向偏移、双方事件时间、分类、部件对、带符号的首触误差及模型断键时钟。载荷列为参考首触步中单接触点的最大法向力。空单元表示该事件或误差未定义。完整逐步参考曲线、10 Hz 预测读出曲线和预测张量散列由复跑入口在本地生成。每次复跑的运行时间和 UTC 封存时间会更新，逐例比较以 `cases.csv` 和场次数据为准。
