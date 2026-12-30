# 005 授权环境复算

[判据与上限](protocol.md) · [输入散列](driver.json) · [求解源码来源](../004/b/inputs.json) · [各档输出和内核摘要](runs.json) · [独立复核](audit.md)

公开版可以从 [samples.csv](samples.csv) 核对净空、载荷、姿态、路程和否决项，查看两段自绘几何动画。完整复算依赖受限历史材料。仅在本地已具备授权版本时使用。下列流程需要新一批独立的本地复算预算，不会由公开测试自动触发。

- `SRC` 为旧主库固定版本的 research 目录，含 004-B 的 source 清单及 Fusion 的 engine.py、signed.py、signed.json。其余只读定义在 `DEF` 下保持相同相对结构。两套目录可指向同一完整的授权 research 目录。
- `ENGINE` 指向车辆动力学引擎的仓库根，固定版本及七个 Python 模块见输入清单。实测 macOS arm64、Python 3.15.2、NumPy 2.5.5、Apple clang 21.0.0。仅用已核查的固定源码。C++17 本地动态库使用原有 -O3 选项。
- [输入脚本](../../tools/driver005.py)按来源重建两车驾驶命令与静态数组。[求解入口](../../tools/solve005.py)在临时目录组装受核查的历史文本变换，以 16 个标志点生成替代支撑，单独绑定替代内核。原扫描版的内核签名不会据此通过。I 的改动见[单步迭代](../../tools/step005.inc)。
- 外步频率决定每个 120 Hz 窗的名义步数，原轮胎阶段按既有条件再细分。每次调用使用新进程，记录输入、起始时刻、分组和摘要。主解运行前将预占持久化。一次只运行一个，失败保留原目录，不得删除预占重试。运行前检查可用本机 CPU 和磁盘余量。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python3 -B tools/roof004.py --source "$SRC" --definitions "$DEF"
python3 -B tools/world004.py --source "$SRC"
python3 -B tools/driver005.py --archive-research "$SRC" \
  --model "$DEF/2026-12-29-coupled/code/model.py" --engine "$ENGINE" --output "$work/input"
for tag in S4800 H4800 I4800 S9600 H9600 I9600 S4800r I4800r
do
  python3 -B tools/solve005.py --snapshot "$SRC" --definitions "$DEF" \
    --inputs "$work/input" --work "$work/runs" --case "$tag" || break
done
mkdir "$work/results"
python3 -B tools/judge005.py --runs "$work/runs" --driver "$work/input" --export "$work/results"
python3 -B tools/audit005.py --runs "$work/runs" --driver "$work/input" --snapshot "$SRC" > "$work/verification.json"
python3 -B tools/review005.py --dashboard-only --runs "$work/runs" --source "$SRC" --output "$work/film"
```

跨环境需逐项检查编译器、压缩包序列化和浮点差异。新运行的时间、占用与摘要可能变化，核对新的 results.json 和逐窗表。原封存目录直接执行 `tools/judge005.py --runs "$RUNS" --driver "$INPUT"` 可比对归档字节。诊断动画需要 Pillow、中文字体、FFmpeg 和 FFprobe；另用 Matplotlib 和中文字体运行 `python3 -B tools/plot005.py "$work/plot.png"` 可从公开表重画曲线。

**时钟及列名。** 每条轨迹有 480 行。start_mm 是帧首 16 点最低净空，end_min_mm 是窗内各个积分步完成后的最低值，end_min_s 是其所在步末时间。steps_below 与 seconds_below 分别为超限步数和对应步长之和，不推断两步之间的状态。travel_m 是当前到下一帧首的水平弦长，P479 无下一帧记 0。roof_ticks 是有载步数，peak_kN 是同一步各点法向合力的窗内峰值，impulse_Ns 是整窗冲量，v_end_z 是窗末垂直速度。door_mm、set_mm、elastic7_mm 是帧首值，依次为门伤、最大永久量和第 7 号顶框点的弹性量。iterations、error 是该窗内外迭代轮数与最后更新量的最大值。S/H 不运行外层迭代。独立复算的窗末弹性峰值时刻比帧首索引早一格。

表中滑行和净空以原始数据独立求值，判断使用未四舍五入的数字。所有跨度均按左闭右开记录。运行回执的 max_rss 为本机进程的峰值常驻内存字节数，不能解释为全部并行工具的峰值。
