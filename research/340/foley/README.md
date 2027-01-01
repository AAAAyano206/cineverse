# 340 雨中滑停拟音

`tools/foley340.py` 延续 009 的程序拟音方法，复用 036 的 NumPy 噪声、声像、包络和响度函数。339 静帧只用于判断声源方位。合成器不读取图片、既有录音或视频，不使用人声、音乐和外部音源。可通过公开脚本重新制作 WAV。

蓝车位于近景偏左，开场倒扣滑行速度为 14 m/s，以 4 m/s² 减速，滑行 24.5 m 后在 F84 停稳。按距离读取路面粗糙度和 111 组不规则激励，叠加车身低频共振、湿路飞溅和零星玻璃碎屑弹跳。右方银车发动机转速升高，声级随远离而降。没有另一次撞击。金属余振在停车前 45 ms 渐起，停稳后只有余振和雨底。该设计以固定速度曲线为依据，未经实车录音校准。

## 从仓库根目录复跑

在尚无目标 WAV 的工作区运行下列命令。脚本采用排他写入以保护已有样片。若文件已存在，可用 `--output` 指定一个新路径，比较输出散列。测试读取默认样片，若缺失则跳过依赖 WAV 的一项。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 tools/foley340.py
python3 tools/test_foley340.py -v
ffmpeg -hide_banner -nostats -threads 1 -filter_threads 1 -i .local/b340/foley/final.wav -af ebur128=peak=true -f null -
```

## 实耗与检查

首版预占和输入散列见 [reservation.json](reservation.json)，实测与 WAV 散列见 [measurements.json](measurements.json)。本机 Python 3.15.2、NumPy 2.5.5、FFmpeg 9.1，单线程。A1 由内部 Codex 执行，未获得可独立核验的模型部署名或推理强度。本轮未调用外部模型或服务。

| 尝试 | 次数 | 墙钟时间 | 峰值常驻内存 |
| --- | ---: | ---: | ---: |
| 首版 | 1 | 0.34 s | 150437888 B |
| 缺陷返工 | 0 | 0 | 0 |
| 定稿重放 | 1 | 0.26 s | 149045248 B |

两次 WAV 与测量 JSON 逐字节一致。无失败或额外合成。三个自动测试通过。24 fps，每帧 2000 样本，48 kHz 双声道 PCM16，每声道 216000 样本。样本 168000 起运动总线峰值为零。首尾采样均为零，FFmpeg 真峰值 −3.1 dBTP，综合响度 −17.8 LUFS。首半秒和末半秒 RMS 分别为 −16.333、−37.764 dBFS，衰减 21.431 dB。仅完成自动音频检查，未确认主观听感、最终封装后的真峰值或画声联合验收。
