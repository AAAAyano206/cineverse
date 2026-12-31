#!/usr/bin/env python3
"""Extend Rainline's existing PCM with deterministic, offline original Foley."""

import argparse
import math
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from foley006 import FPS, RATE, add_event, band, early_reflections, engine, noise, pulse, stereo, tires


FRAMES = 216
SAMPLES = FRAMES * RATE // FPS
REFERENCE = 95 / FPS
STOP = 186 / FPS
DECELERATION = 17 / (STOP - REFERENCE)
START = 3.20
FADE_IN = 3.70
FADE_END = 3.88
SILVER_EXIT = 5.40
SEED = 6509


def curve(time, points):
    seconds, values = zip(*points)
    return np.interp(time, seconds, values)


def rain(rng, time):
    size = len(time)
    air = 0.0055 * noise(rng, 240, 1080, size) + 0.0042 * noise(rng, 1050, 3850, size)
    bed = stereo(air, 0.03)
    for channel in range(2):
        shower = 0.0075 * noise(rng, 580, 3350, size) + 0.0028 * noise(rng, 2400, 6900, size)
        bed[:, channel] += shower * (1 + 0.12 * noise(rng, 0.8, 11, size))

    for onset in rng.uniform(0, len(time) / RATE, 141):
        drop_time = np.arange(rng.integers(790, 1610)) / RATE
        drop = noise(rng, 1050, rng.uniform(2800, 5700), len(drop_time))
        drop *= pulse(drop_time, 0.0009, rng.uniform(0.0028, 0.0075))
        add_event(bed, onset, rng.uniform(0.005, 0.023) * drop, rng.uniform(-0.95, 0.95))
    return bed


def silver_departure(rng, time):
    # Use the same four-cylinder source and wet tread texture as 006.
    silver_time = time[:4 * RATE]
    rpm = curve(silver_time, ((START, 4770), (3.88, 3900), (4.39, 4280),
                             (4.96, 4710), (5.48, 4470), (6.3, 4320)))
    rpm += 17 * noise(rng, 1.1, 9, len(silver_time))
    load = curve(silver_time, ((START, 0.58), (3.96, 0.56), (4.70, 0.68), (5.8, 0.57)))
    color = curve(silver_time, ((START, 0.83), (4.62, 0.65), (SILVER_EXIT, 0.37), (6.65, 0.08)))
    gain = curve(silver_time, ((START, 0.57), (3.89, 0.37), (4.29, 0.26), (4.80, 0.143),
                              (SILVER_EXIT, 0.045), (6.00, 0.014), (6.76, 0)))
    engine_wave = band(engine(rng, 4, rpm, load), 42, 1280)
    engine_wave += color * band(engine_wave, 320, 1280) * 0.32
    road = band(tires(rng, 0.70), 110, 3650) * color
    direct = (engine_wave + road) * gain
    pan = curve(silver_time, ((START, 0.19), (3.89, 0.65), (4.75, 0.83), (SILVER_EXIT, 0.90)))

    bus = np.zeros((len(time), 2))
    bus[:len(direct)] = stereo(direct, pan)
    reflected = np.zeros(len(time))
    reflected[:len(direct)] = direct
    early_reflections(bus, reflected, ((0.026, 0.12, -0.65), (0.052, 0.087, 0.52)))
    return bus


def metal_chip(rng, gain):
    time = np.arange(round(0.09 * RATE)) / RATE
    grit = noise(rng, 630, rng.uniform(2900, 4850), len(time))
    wave = 0.43 * grit * pulse(time, 0.00038, rng.uniform(0.004, 0.008))
    for frequency in rng.uniform(760, 3300, 3):
        cycles = frequency * (time + 0.00020 * np.log1p(time * 92))
        wave += rng.uniform(0.13, 0.30) * np.sin(2 * np.pi * cycles) * pulse(time, 0.00071, 0.011)
    return wave * gain


def roof_slide(rng, time):
    speed = np.maximum(DECELERATION * (STOP - time), 0)
    speed_fraction = speed / 17
    start_speed = DECELERATION * (STOP - START)
    distance = (start_speed**2 - speed**2) / (2 * DECELERATION)
    pavement = np.arange(0, distance[-1] + 0.33, 0.33)
    texture = np.interp(distance, pavement, rng.uniform(0.62, 1.34, len(pavement)))
    pan = -0.34 + 0.84 * distance / distance[-1]
    # Retain the load-bearing rumble longer than the high scrape and the spray.
    load = np.minimum(speed / 0.85, 1) * texture
    rumble = 0.058 * speed_fraction**0.81 * noise(rng, 115, 565, len(time))
    cutting = 0.048 * speed_fraction**1.14 * noise(rng, 510, 1930, len(time))
    hiss = 0.021 * speed_fraction**1.67 * noise(rng, 1470, 3650, len(time))
    spray = 0.011 * speed_fraction**1.55 * noise(rng, 970, 4980, len(time))
    spray *= 1 + 0.34 * noise(rng, 3, 21, len(time))
    direct = stereo(load * (rumble + cutting + hiss), pan)
    direct += stereo(spray, 0.72 * pan + 0.13)

    # Launch the short body resonances as the sliding roof passes road irregularities.
    # Their absolute spacing increases as speed falls, and their energy falls with it.
    teeth = np.cumsum(rng.lognormal(-1.44, 0.65, 195))
    for position in teeth[teeth < distance[-1]]:
        event_speed = math.sqrt(start_speed**2 - 2 * DECELERATION * position)
        onset = STOP - event_speed / DECELERATION
        event_time = np.arange(round(0.061 * RATE)) / RATE
        tick = noise(rng, 260, 1710, len(event_time)) * pulse(event_time, 0.0015, 0.008)
        for frequency, gain in ((437, 0.45), (881, 0.31), (1589, 0.20)):
            frequency *= rng.uniform(0.88, 1.12)
            cycles = frequency * (event_time + 0.00081 * np.log1p(event_time * 60))
            tick += gain * np.sin(2 * np.pi * cycles) * pulse(event_time, 0.002, 0.010)
        gain = rng.uniform(0.009, 0.040) * (event_speed / 17)**1.17
        add_event(direct, onset - START, gain * tick, float(np.interp(onset, time, pan)))

    chips = ((4.12, 0.044), (4.48, 0.031), (4.60, 0.018), (5.03, 0.039), (5.72, 0.026),
             (6.25, 0.023), (6.47, 0.016), (7.09, 0.014), (7.63, 0.011))
    for onset, gain in chips:
        piece_pan = float(np.interp(onset, time, pan)) + rng.uniform(-0.26, 0.19)
        add_event(direct, onset - START, metal_chip(rng, gain), piece_pan)

    settle_time = np.arange(round(0.16 * RATE)) / RATE
    settle = 0.012 * noise(rng, 110, 440, len(settle_time)) * pulse(settle_time, 0.004, 0.027)
    settle += 0.006 * np.sin(2 * np.pi * 163 * settle_time) * pulse(settle_time, 0.007, 0.031)
    add_event(direct, STOP - START, settle, pan[-1])

    reflections = np.zeros_like(direct)
    early_reflections(reflections, direct.mean(axis=1), ((0.021, 0.16, -0.60), (0.044, 0.135, 0.52),
                                                        (0.079, 0.078, -0.36), (0.122, 0.054, 0.32)))
    return direct + reflections


def render(original):
    rng = np.random.default_rng(SEED)
    first_sample = round(START * RATE)
    time = np.arange(first_sample, SAMPLES) / RATE
    continuation = rain(rng, time) + roof_slide(rng, time) + silver_departure(rng, time)
    highpass = signal.butter(2, 28, btype="highpass", fs=RATE, output="sos")
    continuation = signal.sosfilt(highpass, continuation, axis=0)
    # A short output ramp avoids an arbitrary sample cut through the last rain drop.
    tail = round(0.040 * RATE)
    continuation[-tail:] *= np.cos(np.linspace(0, np.pi / 2, tail))[:, None]**2

    begin = round(FADE_IN * RATE)
    end = round(FADE_END * RATE)
    phase = np.linspace(0, np.pi / 2, end - begin, endpoint=False)[:, None]
    result = continuation[begin - first_sample:].copy()
    result[:end - begin] *= np.sin(phase)
    result[:end - begin] += np.cos(phase) * (original[begin:end].astype(float) / 32767)
    pcm = np.empty((SAMPLES, 2), dtype=np.int16)
    pcm[:begin] = original[:begin]
    pcm[begin:] = np.rint(np.clip(result, -1, 1) * 32767).astype(np.int16)
    return pcm


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / ".local/006/foley/master.wav")
    parser.add_argument("--output", type=Path, default=root / ".local/009/foley/master.wav")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("the output must be separate from the original master")
    rate, original = wavfile.read(args.source)
    if rate != RATE or original.shape != (4 * RATE, 2) or original.dtype != np.int16:
        parser.error("the original must be four seconds of 48 kHz stereo signed 16-bit PCM")
    pcm = render(original)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(args.output, RATE, pcm)


if __name__ == "__main__":
    main()
