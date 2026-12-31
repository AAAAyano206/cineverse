#!/usr/bin/env python3
"""Render original Foley for the 96-frame historical Cineverse clip, offline."""

import argparse
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile


RATE = 48_000
FPS = 24
FRAMES = 96
SAMPLES = FRAMES * RATE // FPS
TIME = np.arange(SAMPLES) / RATE
FRONT_WHEEL = 42.8 / FPS
REAR_WHEEL = 45.1 / FPS
SIDE_LANDING = 63.0 / FPS
ROOF_LANDING = 73.0 / FPS
SEED = 6506


def curve(points):
    positions, values = zip(*points)
    return np.interp(TIME, positions, values)


def band(wave, low, high):
    sections = signal.butter(2, (low, high), btype="bandpass", fs=RATE, output="sos")
    return signal.sosfilt(sections, wave)


def noise(rng, low, high, length=SAMPLES):
    wave = band(rng.standard_normal(length), low, high)
    return wave / np.sqrt(np.mean(wave**2))


def stereo(wave, pan):
    angle = (np.asarray(pan) + 1) * np.pi / 4
    return np.column_stack((wave * np.cos(angle), wave * np.sin(angle)))


def add_event(bus, seconds, wave, pan):
    start = round(seconds * RATE)
    length = min(len(wave), len(bus) - start)
    bus[start:start + length] += stereo(wave[:length], pan)


def early_reflections(bus, source, taps):
    color = band(source, 115, 1800)
    for delay, gain, pan in taps:
        samples = round(delay * RATE)
        bus[samples:] += stereo(color[:-samples] * gain, pan)


def pulse(time, rise, decay):
    return -np.expm1(-time / rise) * np.exp(-time / decay)


def engine(rng, cylinders, rpm, load):
    """A four-stroke firing train with uneven cylinder amplitudes and two paths."""
    crank = np.cumsum(rpm / (60 * RATE))
    firing = crank * cylinders / 2
    firing += 0.028 * np.sin(2 * np.pi * crank / 2)
    index = firing.astype(int)
    cycle = firing - index
    cylinders_gain = rng.uniform(0.83, 1.13, cylinders)
    combustion = pulse(cycle, 0.025, 0.26) * cylinders_gain[index % cylinders]
    combustion *= 1 + 0.067 * noise(rng, 4, 28) + 0.046 * np.sin(np.pi * crank)

    exhaust = band(combustion, 38, 390)
    exhaust += 0.25 * band(combustion, 380, 1180)
    exhaust = np.tanh(exhaust * (2.0 + 2.5 * load))
    induction = noise(rng, 135, 1100) * (0.35 + 1.1 * combustion)
    belt = 0.003 * np.sin(2 * np.pi * crank * 5.74) * (0.45 + load)
    return (0.23 + 0.77 * load) * (0.22 * exhaust + 0.026 * induction + belt)


def tires(rng, intensity):
    road = noise(rng, 100, 440) * 0.057 * (1 + 0.18 * noise(rng, 8, 44))
    tread = noise(rng, 390, 1420) * 0.044 * (1 + 0.18 * noise(rng, 21, 68))
    spray = noise(rng, 1070, 3900) * 0.027 * (1 + 0.21 * noise(rng, 7, 29))
    return intensity * (road + tread + spray)


def rain(rng):
    air = noise(rng, 215, 1100) * 0.009 + noise(rng, 1120, 3700) * 0.008
    rain_bed = stereo(air, 0.04)
    for channel in range(2):
        diffuse = noise(rng, 550, 3350) * 0.011 + noise(rng, 2300, 7200) * 0.004
        diffuse *= 1 + 0.13 * noise(rng, 1, 14)
        rain_bed[:, channel] += diffuse

    for onset in rng.uniform(0, FRAMES / FPS, 67):
        time = np.arange(round(RATE * 0.024)) / RATE
        drop = noise(rng, 900, 4000, len(time)) * pulse(time, 0.0011, 0.004)
        add_event(rain_bed, onset, rng.uniform(0.007, 0.023) * drop, rng.uniform(-1, 1))
    return rain_bed


def impact(rng, mass, scrape, metal, modes):
    """Broad impact with short, inharmonic body modes and a muted asphalt transient."""
    time = np.arange(round(RATE * 0.36)) / RATE
    size = len(time)
    wave = mass * noise(rng, 45, 160, size) * pulse(time, 0.002, 0.029)
    wave += scrape * noise(rng, 145, 620, size) * pulse(time, 0.0007, 0.015)
    wave += metal * noise(rng, 570, 2050, size) * pulse(time, 0.00055, 0.017)
    for frequency, gain, decay in modes:
        bent_cycles = frequency * (time + 0.002 * np.log1p(time * 54))
        wave += gain * np.sin(2 * np.pi * bent_cycles) * pulse(time, 0.0018, decay)
    return wave


def add_debris(rng, bus, onset, duration, strength, pan, count):
    times = rng.beta(1.2, 2.8, count) * duration
    for offset in times:
        size = rng.integers(550, 2200)
        time = np.arange(size) / RATE
        grit = noise(rng, rng.uniform(520, 1140), rng.uniform(1750, 4350), size)
        grit *= pulse(time, 0.00045, rng.uniform(0.0026, 0.009))
        gain = strength * rng.uniform(0.17, 1) * np.exp(-1.7 * offset / duration)
        add_event(bus, onset + offset, gain * grit, pan + rng.uniform(-0.24, 0.24))


def contacts(rng):
    direct = np.zeros((SAMPLES, 2))
    events = (
        (FRONT_WHEEL, 0.22, 0.23, 0.22, 0.086, ((96, 0.13, 0.028), (191, 0.07, 0.029))),
        (REAR_WHEEL, 0.17, 0.28, 0.19, 0.077, ((80, 0.15, 0.041), (151, 0.07, 0.028))),
        (SIDE_LANDING, -0.06, 0.46, 0.32, 0.25,
         ((55, 0.25, 0.063), (124, 0.12, 0.034), (277, 0.094, 0.049), (612, 0.046, 0.064))),
        (ROOF_LANDING, -0.23, 0.37, 0.28, 0.26,
         ((66, 0.16, 0.048), (143, 0.10, 0.039), (328, 0.080, 0.053), (697, 0.037, 0.073))),
    )
    for onset, pan, mass, scrape, metal, modes in events:
        add_event(direct, onset, impact(rng, mass, scrape, metal, modes), pan)

    clatter = (
        (FRONT_WHEEL, 0.14, 0.12, 0.22, 8),
        (REAR_WHEEL, 0.17, 0.14, 0.10, 9),
        (SIDE_LANDING, 0.28, 0.26, -0.06, 19),
        (ROOF_LANDING, 0.62, 0.19, -0.22, 31),
    )
    for onset, length, strength, pan, count in clatter:
        add_debris(rng, direct, onset + 0.009, length, strength, pan, count)

    side = curve(((0, 0), (SIDE_LANDING, 0), (2.66, 1), (2.82, 0.74), (3.02, 0.30), (4, 0)))
    roof = curve(((0, 0), (2.97, 0), (ROOF_LANDING, 0.54), (3.10, 1),
                  (3.27, 0.80), (3.51, 0.59), (3.80, 0.43), (4, 0.33)))
    chatter = 1 + 0.31 * noise(rng, 11, 49) + 0.11 * noise(rng, 53, 115)
    peel = noise(rng, 270, 1090) * 0.10 + noise(rng, 780, 2450) * 0.074
    drag = noise(rng, 125, 530) * 0.105 + noise(rng, 570, 1880) * 0.094
    drag += noise(rng, 1410, 3240) * 0.048
    direct += stereo(chatter * (side * peel + roof * drag), curve(((0, 0), (2.6, -0.06), (4, -0.37))))

    reflections = np.zeros_like(direct)
    early_reflections(reflections, direct.mean(axis=1), ((0.021, 0.16, -0.60),
                                                        (0.044, 0.14, 0.52),
                                                        (0.079, 0.083, -0.36),
                                                        (0.122, 0.058, 0.32)))
    return direct + reflections


def render():
    rng = np.random.default_rng(SEED)
    lead_pan = curve(((0, 0.07), (0.65, 0.19), (1.60, 0.24), (2.15, 0.13),
                      (2.61, -0.06), (3.17, -0.24), (4, -0.40)))
    silver_pan = curve(((0, -0.44), (1.15, -0.30), (1.95, -0.33), (2.62, -0.21),
                        (3.05, 0.07), (3.48, 0.43), (4, 0.68)))
    lead_rpm = curve(((0, 2940), (0.55, 3910), (0.77, 4220), (0.93, 3230),
                      (1.71, 4360), (1.97, 4920), (2.08, 4670), (2.46, 3860),
                      (2.67, 2500), (3.06, 1570), (4, 920)))
    silver_rpm = curve(((0, 3120), (0.91, 3820), (1.48, 4390), (1.62, 3730),
                        (2.40, 4310), (3.13, 4980), (3.47, 4570), (4, 3820)))
    lead_rpm += 20 * noise(rng, 1.3, 10)
    silver_rpm += 16 * noise(rng, 1.1, 8)

    lead_load = curve(((0, 0.72), (0.78, 0.88), (0.87, 0.40), (1.10, 0.84),
                       (FRONT_WHEEL, 0.94), (1.99, 0.44), (2.50, 0.26), (2.66, 0.08), (4, 0.02)))
    silver_load = curve(((0, 0.53), (1.44, 0.72), (1.60, 0.49), (2.62, 0.69), (4, 0.55)))
    lead_tires = curve(((0, 0.73), (1.40, 1), (FRONT_WHEEL, 0.96), (REAR_WHEEL, 0.66),
                        (1.98, 0.05), (2.13, 0), (4, 0)))
    lead = engine(rng, 6, lead_rpm, lead_load)
    lead *= curve(((0, 0.92), (1.47, 1.06), (2.24, 0.94), (2.68, 0.46), (3.15, 0.20), (4, 0.07)))
    lead += tires(rng, lead_tires)

    silver_level = curve(((0, 0.50), (1.21, 0.43), (2.22, 0.45), (2.71, 0.43),
                          (3.19, 0.77), (3.62, 0.72), (4, 0.40)))
    silver = band(engine(rng, 4, silver_rpm, silver_load) + tires(rng, 0.7), 42, 2900)
    silver *= silver_level

    mix = rain(rng) + stereo(lead, lead_pan) + stereo(silver, silver_pan) + contacts(rng)
    early_reflections(mix, lead + silver, ((0.026, 0.12, -0.65), (0.052, 0.087, 0.52)))
    highpass = signal.butter(2, 28, btype="highpass", fs=RATE, output="sos")
    mix = signal.sosfilt(highpass, mix, axis=0)
    mix *= curve(((0, 0), (0.015, 0.37), (0.052, 1), (3.88, 1),
                  (3.96, 0.38), (TIME[-1], 0)))[:, None]
    # Restrain isolated noise peaks while preserving the relative impact weights.
    mix = np.tanh(mix / 0.85)
    return mix * (10 ** (-2 / 20) / np.max(np.abs(mix)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path(__file__).resolve().parents[1] / ".local/006/foley/master.wav"
    parser.add_argument("output", type=Path, nargs="?", default=default_output)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.rint(render() * 32767).astype(np.int16)
    wavfile.write(args.output, RATE, pcm)


if __name__ == "__main__":
    main()
