#!/usr/bin/env python3
"""Original wet-road roof slide. The only input is the fixed 340 motion clock."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import wave

import numpy as np

from foley036 import RATE, FPS, add_event, integrated_loudness, noise, pulse, ramp, stereo

FRAMES = 108
N = FRAMES * RATE // FPS
STOP = 84 * RATE // FPS
T = np.arange(N) / RATE
SEED = 65340
DEFAULT = Path(__file__).resolve().parents[1] / ".local/b340/foley/final.wav"


def motion():
    t = np.minimum(T, STOP / RATE)
    return 14 - 4 * t, 14 * t - 2 * t**2


def rain(rng):
    air = 0.0064 * noise(rng, 85, 920, N) + 0.004 * noise(rng, 880, 3050, N)
    bed = stereo(air, 0)
    for ch in range(2):
        wash = 0.0068 * noise(rng, 340, 2840, N) + 0.0033 * noise(rng, 2360, 7460, N)
        bed[:, ch] += wash * (1 + 0.09 * noise(rng, 1, 12, N))
    for start in rng.uniform(0, N / RATE, 158):
        t = np.arange(1536) / RATE
        drop = noise(rng, 960, rng.uniform(2700, 6100), len(t))
        drop *= pulse(t, 0.0007, rng.uniform(0.0022, 0.0065))
        add_event(bed, start, drop * rng.uniform(0.004, 0.026), rng.uniform(-1, 1))
    return bed


def silver(rng):
    # Receding four-cylinder car. The source accelerates, the road spray darkens first.
    rpm = 3080 + 830 * T - 77 * T**2 + 18 * noise(rng, 1, 7, N)
    crank = np.cumsum(rpm / (60 * RATE))
    firing = 2 * crank + 0.027 * np.sin(np.pi * crank)
    burn = pulse(firing % 1, 0.036, 0.23) * rng.uniform(0.81, 1.12, 4)[firing.astype(int) % 4]
    exhaust = np.convolve(burn - burn.mean(), np.hanning(47) / 23, mode="same")
    wet = 0.022 * noise(rng, 270, 1300, N) + 0.016 * noise(rng, 1190, 3210, N)
    gain = (1 - ramp(T, 2.1, 1.2)) / (1 + 0.84 * T + 0.36 * T**2)
    return stereo((0.18 * exhaust + wet / (1 + T)) * gain, 0.76 - 0.47 * ramp(T, 0, 3.5))


def fragments(rng, bus):
    # Individual chips bounce at successively shorter intervals. No shatter or crash cue.
    t = np.arange(4608) / RATE
    for start in [0.006, 0.083, 0.184, 0.358, 0.612, 0.854, 1.33, 1.74, 2.37, 2.91]:
        for _ in range(rng.integers(2, 6)):
            onset = start + rng.exponential(0.024)
            pan = rng.uniform(-0.72, 0.48)
            gain = rng.uniform(0.032, 0.078) * (1 - start / 3.5)
            freq = rng.uniform(1720, 3810)
            chip = noise(rng, 1370, 6700, len(t)) * pulse(t, 0.00024, 0.002)
            for ratio in (1, 1.42, 2.13):
                chip += (0.73 / ratio * np.sin(2 * np.pi * freq * ratio * t)
                         * pulse(t, 0.00043, rng.uniform(0.005, 0.014)))
            interval = rng.uniform(0.031, 0.067)
            for _ in range(3):
                add_event(bus, onset, chip * gain, pan)
                onset += interval
                interval *= 0.61
                pan += 0.08 * np.sign(pan)
                gain *= 0.43


def slide(rng):
    speed, distance = motion()
    v = speed / 14
    pan = -0.19 + 0.10 * distance / distance[-1]

    def texture(spacing, low, high):
        knots = np.arange(0, distance[-1] + spacing, spacing)
        return np.interp(distance, knots, rng.uniform(low, high, len(knots)))

    # Sample a fresh strip of asphalt by *distance*. Fine scratches stretch as speed falls.
    reference = np.arange(round(distance[-1] * RATE / 14) + 2)
    load = texture(1.19, 0.66, 1.29) * texture(0.19, 0.54, 1.46)
    load *= np.minimum(speed / 0.60, 1)
    rumble = 0.082 * noise(rng, 48, 185, N) + 0.045 * noise(rng, 172, 512, N)
    dry = stereo(rumble * v**0.56 * load, pan)
    for offset in (-0.29, 0.21):
        strip = noise(rng, 510, 2840, len(reference))
        scrape = np.interp(distance * RATE / 14, reference, strip)
        burr = noise(rng, 930, 4210, N) * texture(0.59, 0.06, 1.4)
        contact = 0.060 * scrape * v**0.91 + 0.027 * burr * v**1.37
        dry += stereo(contact * load * texture(0.057, 0.48, 1.54), pan + offset)
        spray = noise(rng, 550, 4940, N) * (1 + 0.24 * noise(rng, 4, 27, N))
        dry += stereo(0.020 * spray * v**1.55, pan + 2 * offset)

    # Uneven road joints excite the same body modes, with a little pitch flex.
    teeth = np.cumsum(rng.lognormal(-1.84, 0.76, 340))
    indices = np.searchsorted(distance, teeth[teeth < distance[-1]])
    t = np.arange(6144) / RATE
    for i in indices:
        tick = noise(rng, 190, 1580, len(t)) * pulse(t, 0.00056, 0.006)
        for hz, level, decay in [(118, 0.81, 0.025), (323, 0.72, 0.021),
                                 (784, 0.55, 0.017), (1391, 0.33, 0.012)]:
            cycles = hz * rng.uniform(0.93, 1.07) * (t + 0.00093 * np.log1p(72 * t))
            tick += level * np.sin(2 * np.pi * cycles) * pulse(t, 0.0012, decay)
        gain = rng.uniform(0.027, 0.096) * v[i]**0.64
        add_event(dry, T[i], gain * tick, pan[i] + rng.uniform(-0.28, 0.28))
    fragments(rng, dry)
    # Dark, weak early paths from the roadside barrier. All sliding sound is gone at F84.
    bounce = np.convolve(dry.mean(axis=1), np.hanning(31) / 15, mode="same")
    for lag, level, side in ((0.014, 0.18, -0.72), (0.043, 0.11, 0.44), (0.081, 0.057, -0.35)):
        n = round(lag * RATE)
        dry[n:] += stereo(bounce[:-n] * level, side)
    dry *= (1 - ramp(T, 3.43, 0.07))[:, None]
    return dry, len(indices)


def metal_tail():
    # Weak, damped ringing starts under the last scrape, with no second onset at rest.
    t = np.maximum(T - 3.455, 0)
    tone = sum(level * np.sin(2 * np.pi * hz * t) * pulse(t, 0.014, decay)
               for hz, level, decay in ((166, 0.021, 0.115), (417, 0.014, 0.093),
                                         (957, 0.007, 0.082), (1543, 0.004, 0.058)))
    return stereo(tone, -0.11)


def rms_dbfs(samples):
    return round(10 * math.log10(np.mean(samples**2)), 3)


def render():
    rng = np.random.default_rng(SEED)
    scrape, grains = slide(rng)
    moving = scrape + silver(rng)
    if np.any(moving[STOP:]):
        raise ValueError("road or engine continued after F84")
    mix = moving + rain(rng) + metal_tail()
    mix *= (ramp(T, 0, 0.004) * (1 - ramp(T, 4.432, 0.067)))[:, None]
    mix = np.tanh(mix / 0.78)
    mix *= 10**(-3.1 / 20) / np.max(np.abs(mix))
    pcm = np.rint(mix * 32767).astype("<i2")
    x = pcm.astype(float) / 32768
    return pcm, {
        "seed": SEED, "rate_hz": RATE, "fps": FPS, "channels": 2, "format": "PCM16",
        "samples_per_channel": N, "stop_sample": STOP, "slide_grains": grains,
        "post_stop_moving_peak": float(np.max(np.abs(moving[STOP:]))),
        "pcm_peak_dbfs": round(20 * math.log10(np.abs(x).max()), 3),
        "pcm_rms_dbfs": rms_dbfs(x), "integrated_lufs": round(integrated_loudness(x), 3),
        "rms_dbfs_every_half_second": [rms_dbfs(block) for block in np.split(x, 9)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm, metrics = render()
    with path.open("xb") as dst, wave.open(dst, "wb") as wav:
        wav.setparams((2, 2, RATE, N, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
    metrics["wav_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
