#!/usr/bin/env python3
"""Synthesize B36's original wet test-road Foley from the motion timeline."""

import argparse
import json
import math
from pathlib import Path
import tempfile
import wave

import numpy as np


RATE = 48_000
FPS = 24
FRAMES = 168
SAMPLES = FRAMES * RATE // FPS
TIME = np.arange(SAMPLES) / RATE
SEED = 65036


def noise(rng, low, high, size=SAMPLES):
    """Unit-RMS noise with smooth spectral skirts and fresh phase in each band."""
    freq = np.fft.rfftfreq(size, 1 / RATE)
    spectrum = np.fft.rfft(rng.standard_normal(size))
    highpass = (freq / low) ** 2 / (1 + (freq / low) ** 2)
    lowpass = 1 / (1 + (freq / high) ** 6)
    result = np.fft.irfft(spectrum * highpass * lowpass, size)
    return result / np.sqrt(np.mean(result**2))


def ramp(time, start, duration):
    progress = np.clip((time - start) / duration, 0, 1)
    return progress**2 * (3 - 2 * progress)


def pulse(time, attack, decay):
    return -np.expm1(-time / attack) * np.exp(-time / decay)


def stereo(signal, pan):
    angle = (np.clip(pan, -1, 1) + 1) * np.pi / 4
    return np.column_stack((signal * np.cos(angle), signal * np.sin(angle)))


def add_event(bus, seconds, signal, pan):
    first = round(seconds * RATE)
    length = min(len(signal), len(bus) - first)
    if length > 0:
        bus[first:first + length] += stereo(signal[:length], pan)


def road_texture(rng, distance, spacing):
    positions = np.arange(math.ceil(distance[-1] / spacing) + 1) * spacing
    return np.interp(distance, positions, rng.uniform(0.64, 1.31, len(positions)))


def ambience(rng):
    low_wind = noise(rng, 55, 220)
    open_air = noise(rng, 230, 1400)
    bed = stereo(0.0038 * low_wind + 0.0034 * open_air, 0.04)
    for channel in range(2):
        breeze = 0.0026 * noise(rng, 340, 2700) + 0.0012 * noise(rng, 1500, 4800)
        gust = np.interp(TIME, np.arange(8), rng.uniform(0.79, 1.22, 8))
        bed[:, channel] += breeze * gust
    return bed


def running_vehicle(rng, speed, spin, distance, wheels, trip, roof):
    # Mild clutch slip and uneven cylinder pressure keep the note attached to the car.
    engaged = np.ones(SAMPLES) if trip is None else 1 - ramp(TIME, trip, 0.34)
    roughness = np.interp(TIME, np.linspace(0, 7, 47), rng.normal(0, 13, 47))
    rpm = 960 + speed * (88 + 7 * wheels) * engaged + roughness
    crank = np.cumsum(rpm / (60 * RATE))
    firing = 2 * crank + 0.024 * np.sin(np.pi * crank)
    cycle = firing % 1
    cylinders = rng.uniform(0.87, 1.13, 4)[firing.astype(int) % 4]
    combustion = pulse(cycle, 0.052, 0.23) * cylinders
    combustion -= np.mean(combustion)
    exhaust = 0.19 * np.tanh(1.7 * combustion)
    induction = 0.016 * noise(rng, 100, 870) * (0.75 + 0.6 * combustion)
    mechanical = 0.008 * noise(rng, 255, 1200) * (0.62 + 0.65 * combustion)
    if roof is not None:
        engaged *= 1 - ramp(TIME, roof + 0.025, 0.34)
    motor = (exhaust + induction + mechanical) * (0.24 + 0.65 * engaged)
    motor *= 1 if roof is None else 1 - 0.94 * ramp(TIME, roof + 0.015, 0.55)

    relative_speed = np.minimum(speed / 20, 1.45)
    tread = 0.035 * noise(rng, 100, 430) + 0.026 * noise(rng, 320, 1180)
    tread *= relative_speed**0.85 * road_texture(rng, distance, 0.42)
    wet_shear = 0.020 * noise(rng, 890, 4300) + 0.013 * noise(rng, 450, 2200)
    wet_shear *= relative_speed**1.45 * road_texture(rng, distance, 0.83)
    airflow = 0.014 * noise(rng, 120, 720) + 0.011 * noise(rng, 430, 1950)
    airflow *= relative_speed**1.2 * (1.0 + 0.46 * np.minimum(spin / 5, 1))
    return motor + (tread + wet_shear) * wheels + airflow


def hit(rng, kind):
    time = np.arange(RATE * 4 // 10) / RATE
    # Low modes dominate the roof hit, with a short initial wet asphalt slap.
    mass, strike, edge, modes = {
        "trip": (0.23, 0.22, 0.21, ((94, 0.16, 0.050), (273, 0.07, 0.022), (653, 0.035, 0.033))),
        "side_contact": (0.39, 0.20, 0.17, ((71, 0.21, 0.058), (159, 0.12, 0.045), (377, 0.064, 0.039))),
        "roof_impact": (0.52, 0.35, 0.20, ((58, 0.24, 0.072), (127, 0.18, 0.048), (309, 0.108, 0.056),
                                             (721, 0.058, 0.051))),
        "roof_settle": (0.27, 0.16, 0.10, ((69, 0.14, 0.065), (177, 0.083, 0.036), (399, 0.038, 0.022))),
        "stop": (0.045, 0.024, 0.013, ((78, 0.019, 0.055), (191, 0.008, 0.034))),
    }[kind]
    size = len(time)
    result = mass * noise(rng, 38, 162, size) * pulse(time, 0.0021, 0.037)
    result += strike * noise(rng, 150, 690, size) * pulse(time, 0.0011, 0.020)
    result += edge * noise(rng, 680, 3800, size) * pulse(time, 0.0005, 0.010)
    for frequency, gain, decay in modes:
        bending = frequency * (time + 0.0013 * np.log1p(time * 87))
        phase = rng.uniform(-np.pi, np.pi)
        result += gain * np.sin(2 * np.pi * bending + phase) * pulse(time, 0.0018, decay)
    return result * (1 - ramp(time, 0.31, 0.08))


def grit(rng, gain):
    time = np.arange(2304) / RATE
    grit_band = noise(rng, rng.uniform(360, 910), rng.uniform(1800, 4400), len(time))
    result = grit_band * pulse(time, 0.00045, rng.uniform(0.0033, 0.0074))
    frequency = rng.uniform(290, 980)
    oscillation = np.sin(2 * np.pi * frequency * time + rng.uniform(0, 2 * np.pi))
    result += 0.22 * oscillation * pulse(time, 0.0016, 0.0083)
    return gain * result * (1 - ramp(time, 0.037, 0.010))


def contact_transients(rng, mix, pan, events, normal_load, trip_load):
    triggers = {}
    for name in ("trip", "side_contact", "roof_impact", "roof_settle", "stop"):
        seconds = events[name]
        if seconds is None:
            continue
        if name == "roof_settle" and (events["rebound"] is None or events["rebound"] >= seconds):
            continue
        sample = round(seconds * RATE)
        source_pan = pan[sample]
        gain = 1.0
        if name != "stop":
            loads = trip_load if name == "trip" else normal_load
            local_peak = loads[max(0, sample - RATE // 60):sample + RATE // 15].max(initial=0)
            gain = float(np.clip((local_peak / 44000) ** 0.24, 0.67, 1.15))
        add_event(mix, seconds, hit(rng, name) * gain, source_pan)
        triggers[name] = sample / RATE
        fragments = 3 if name == "stop" else 12 if name in ("trip", "roof_impact") else 6
        for offset in np.sort(0.012 + rng.beta(1.3, 2.7, fragments) * 0.22):
            level = gain * rng.uniform(0.023, 0.064) * np.exp(-6 * offset)
            add_event(mix, seconds + offset, grit(rng, level), source_pan + rng.uniform(-0.19, 0.19))
    return triggers


def sliding_vehicle(rng, mix, speed, normal_load, body, rail, pan):
    speed_fraction = np.minimum(speed / 20, 1.35)
    pressure = np.sqrt(np.clip(normal_load / 16_000, 0.10, 1.6)) * body
    travel = np.cumsum(speed * body) / RATE
    gravel = road_texture(rng, travel, 0.27)
    flex = road_texture(rng, travel, 0.86)
    friction = 0.099 * noise(rng, 80, 420) * speed_fraction**0.75
    friction += 0.087 * noise(rng, 390, 1610) * speed_fraction**1.08 * gravel
    friction += 0.046 * noise(rng, 1250, 4600) * speed_fraction**1.60 * flex
    friction *= pressure * np.minimum(speed / 0.70, 1.0)
    rail_shear = 0.052 * noise(rng, 385, 1660) + 0.031 * noise(rng, 1250, 4700)
    mix += stereo(friction + rail_shear * rail * speed_fraction**0.72, pan)

    # The same patch of road never rattles twice. Grain spacing is in meters,
    # so their cadence and level subside as the body loses speed.
    teeth = np.cumsum(rng.lognormal(-1.69, 0.65, 420))
    indices = np.searchsorted(travel, teeth[teeth < travel[-1]])
    for sample in indices:
        level = rng.uniform(0.014, 0.050) * speed_fraction[sample] ** 1.14 * pressure[sample]
        add_event(mix, TIME[sample], grit(rng, level), pan[sample] + rng.uniform(-0.15, 0.15))
    return len(indices)


def integrated_loudness(signal):
    """BS.1770 integrated loudness for 48 kHz stereo PCM."""
    # The padded FFT applies both K-weighting biquads with a silent filter history.
    size = 352_800
    delay = np.exp(-2j * np.pi * np.fft.rfftfreq(size))
    shelf = (1.53512485958697 - 2.69169618940638 * delay + 1.19839281085285 * delay**2)
    shelf /= 1 - 1.69065929318241 * delay + 0.73248077421585 * delay**2
    highpass = (1 - 2 * delay + delay**2) / (1 - 1.99004745483398 * delay + 0.99007225036621 * delay**2)
    spectrum = np.fft.rfft(signal, n=size, axis=0)
    weighted = np.fft.irfft(spectrum * (shelf * highpass)[:, None], n=size, axis=0)[:len(signal)]

    block_size = RATE * 4 // 10
    step = RATE // 10
    powers = np.array([np.sum(np.mean(weighted[i:i + block_size] ** 2, axis=0))
                       for i in range(0, len(signal) - block_size + 1, step)])
    offset_db = -0.691
    gated = powers[powers >= 10 ** ((-70 - offset_db) / 10)]
    if not gated.size:
        return None
    relative_threshold = gated.mean() * 0.1
    return offset_db + 10 * math.log10(gated[gated >= relative_threshold].mean())


def render(trajectory):
    """Return the interleaved PCM matrix and measurements without writing a file."""
    frames = trajectory["frames"]
    if len(frames) != FRAMES:
        raise ValueError(f"Foley requires {FRAMES} frames at {FPS} fps")
    frame_time = np.array([frame["t"] for frame in frames], dtype=float)
    if not np.allclose(frame_time, np.arange(FRAMES) / FPS, atol=1e-6, rtol=0):
        raise ValueError("Foley frame timestamps must start at zero with 1/24 second steps")

    def sample(key):
        values = np.array([frame[key] for frame in frames], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Foley frame field {key} contains non-finite values")
        return np.interp(TIME, frame_time, values)

    events = {}
    for name in ("trip", "side_contact", "roof_impact", "rebound", "roof_settle", "stop"):
        seconds = trajectory["events"].get(name)
        if seconds is not None:
            seconds = float(seconds)
            if not 0 <= seconds <= TIME[-1]:
                raise ValueError(f"Foley event {name} falls outside the 7-second timeline")
        events[name] = seconds

    speed = np.maximum(0, sample("speed"))
    spin = np.abs(sample("roll_rate"))
    normal_load = np.maximum(0, sample("normal_load"))
    trip_load = np.maximum(0, sample("trip_load"))
    distance = np.cumsum(speed) / RATE
    # A tracking shot with the car traveling left across screen.
    pan = 0.17 - 0.48 * distance / max(1.0, distance[-1])
    contacts = [frame["contact"] for frame in frames]
    wheels = np.interp(TIME, frame_time, [any(item.startswith("tire_") for item in active) for active in contacts])
    body = np.interp(TIME, frame_time, [any(item.startswith(("flank_", "roof_")) for item in active)
                                       for active in contacts])
    rail = np.sqrt(np.minimum(trip_load / 40_000, 1.5))
    if events["trip"] is not None:
        rail *= ramp(TIME, events["trip"], 0.005)
    first_body_contact = min((events[name] for name in ("side_contact", "roof_impact")
                              if events[name] is not None), default=None)
    if first_body_contact is not None:
        body *= ramp(TIME, first_body_contact, 0.013)
    if events["stop"] is not None:
        stop = events["stop"]
        speed *= 1 - ramp(TIME, stop - 0.080, 0.087)

    rng = np.random.default_rng(SEED)
    car = running_vehicle(rng, speed, spin, distance, wheels, events["trip"], events["roof_impact"])
    direct = stereo(car, pan)
    grains = sliding_vehicle(rng, direct, speed, normal_load, body, rail, pan)
    triggers = contact_transients(rng, direct, pan, events, normal_load, trip_load)
    mix = ambience(rng) + direct

    # Weak delayed, darkened paths give the direct effects an outdoor space.
    mono = np.mean(direct, axis=1)
    reflection = np.convolve(mono, np.hanning(29) / 14, mode="same")
    for delay, gain, reflection_pan in ((0.022, 0.106, 0.40), (0.043, 0.059, -0.38), (0.078, 0.037, 0.19)):
        samples = round(delay * RATE)
        mix[samples:] += stereo(reflection[:-samples] * gain, reflection_pan)

    mix -= mix.mean(axis=0)
    mix *= (ramp(TIME, 0, 0.027) * (1 - ramp(TIME, 6.945, TIME[-1] - 6.945)))[:, None]
    mix = 0.89 * np.tanh(mix / 0.89)
    peak_limit = 10 ** (-2 / 20)
    peak = np.abs(mix).max()
    if peak > peak_limit:
        mix *= peak_limit / peak
    pcm = np.rint(mix * 32767).astype("<i2")
    full_scale = pcm.astype(float) / 32768
    loudness = integrated_loudness(full_scale)
    metrics = {
        "rate_hz": RATE,
        "channels": 2,
        "sample_width_bytes": 2,
        "samples_per_channel": SAMPLES,
        "seed": SEED,
        "pcm_peak_dbfs": round(20 * math.log10(np.abs(full_scale).max()), 3),
        "pcm_rms_dbfs": round(20 * math.log10(np.sqrt(np.mean(full_scale**2))), 3),
        "integrated_lufs": None if loudness is None else round(loudness, 3),
        "events_s": events,
        "triggers_s": triggers,
        "slide_grains": grains,
    }
    return pcm, metrics


def write_wav(path, trajectory):
    """Write the deterministic stereo master and return JSON-serializable metrics."""
    pcm, metrics = render(trajectory)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as pending:
        temporary = Path(pending.name)
        try:
            with wave.open(pending, "wb") as output:
                output.setparams((2, 2, RATE, SAMPLES, "NONE", "not compressed"))
                output.writeframes(pcm.tobytes())
            pending.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return metrics


def main():
    from motion029 import solve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(write_wav(args.output, solve()), sort_keys=True))


if __name__ == "__main__":
    main()
