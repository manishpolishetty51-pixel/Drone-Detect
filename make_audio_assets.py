"""Generates assets/audio/applause.wav: synthesized applause with a light cheering crowd.

The sound is created from scratch by this script (random noise bursts and filtered
oscillators), so it carries no third-party licence. To use a real recording instead,
drop your own 16-bit PCM WAV (CC0 / licensed to you) at assets/audio/applause.wav.
Run:  python make_audio_assets.py [--force]
"""
import sys
import wave
from pathlib import Path

import numpy as np

SR = 44100
OUT = Path(__file__).parent / "assets" / "audio" / "applause.wav"


def bandpass(x, lo, hi):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    spec[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(spec, len(x))


def synth(seconds=12.0, seed=7):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    out = np.zeros(n)

    # 1) individual hand claps: short, decaying noise bursts in different bands
    templates = []
    for _ in range(24):
        length = int(rng.uniform(0.025, 0.06) * SR)
        burst = rng.standard_normal(length) * np.exp(-np.arange(length) / (rng.uniform(0.004, 0.012) * SR))
        lo = rng.uniform(500, 1800)
        templates.append(bandpass(np.pad(burst, (0, 2048)), lo, min(lo + rng.uniform(1500, 3500), 5500))[:length + 2048])
    t = np.arange(n) / SR
    density = 30 + 150 * np.minimum(t / 0.9, 1.0)          # claps per second, builds up quickly
    density *= 1 - 0.15 * np.clip((t - 6) / 6, 0, 1)         # very slight relaxing later on
    expected = density.sum() / SR
    count = int(expected)
    probs = density / density.sum()
    for pos in rng.choice(n, size=count, p=probs):
        tpl = templates[rng.integers(len(templates))] * rng.lognormal(0, 0.5)
        end = min(n, pos + len(tpl))
        out[pos:end] += tpl[:end - pos]

    # 2) dense "roar" of many overlapping claps
    roar = bandpass(rng.standard_normal(n), 900, 5000)
    out += roar * 0.10 * np.minimum(t / 1.2, 1.0)

    # 3) room reverb (exponentially decaying noise impulse response)
    ir = rng.standard_normal(int(0.6 * SR)) * np.exp(-np.arange(int(0.6 * SR)) / (0.14 * SR))
    ir[0] = 0
    wet = np.fft.irfft(np.fft.rfft(out, n + len(ir)) * np.fft.rfft(ir, n + len(ir)))[:n]
    out = out + 0.012 * wet

    # 4) cheering crowd: a soft vowel-like swell plus a few "woo" glides
    def vowel(f0_track, formants):
        phase = np.cumsum(2 * np.pi * f0_track / SR)
        saw = sum(np.sin(k * phase) / k for k in range(1, 18))
        return sum(bandpass(saw, fc - bw, fc + bw) for fc, bw in formants)

    swell = np.zeros(n)
    for _ in range(14):
        f0 = rng.uniform(110, 260) * (1 + 0.012 * np.sin(2 * np.pi * rng.uniform(4, 6) * t))
        swell += vowel(f0, [(750, 150), (1150, 200)]) * rng.uniform(0.5, 1.0)
    swell *= np.minimum(t / 1.0, 1.0) * (1 + 0.15 * np.sin(2 * np.pi * 0.7 * t))
    out += swell / (np.abs(swell).max() + 1e-9) * 0.28

    for start in (0.5, 1.3, 2.2, 3.4, 5.0, 6.8, 8.5, 10.2):
        m = int(0.55 * SR)
        s0 = int(start * SR)
        tt = np.arange(m) / SR
        f0 = rng.uniform(300, 480) * (1 + 0.35 * tt / 0.55) * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * tt))
        woo = vowel(f0, [(650, 120), (1100, 180)])
        woo *= np.sin(np.pi * tt / 0.55) ** 1.5
        out[s0:s0 + m] += woo / (np.abs(woo).max() + 1e-9) * 0.16

    out /= np.abs(out).max() + 1e-9
    out *= 0.9
    fade = int(0.05 * SR)
    out[:fade] *= np.linspace(0, 1, fade)
    tail = int(0.4 * SR)
    out[-tail:] *= np.linspace(1, 0, tail)
    return out


def write_wav(path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def generate(force=False):
    if OUT.exists() and not force:
        return OUT
    write_wav(OUT, synth())
    return OUT


if __name__ == "__main__":
    print("Wrote", generate(force="--force" in sys.argv))
