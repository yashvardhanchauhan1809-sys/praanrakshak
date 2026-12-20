"""Crash-suspect detector.

Pipeline (all on-device capable, no network needed):
 1. Candidate: accelerometer magnitude >= CAND_PEAK_G.
 2. Riding gate: GPS speed before the candidate must show the vehicle was moving.
 3. Evidence features: impact size, speed drop, post-impact stillness, orientation change.
 4. A small logistic model (weights in model.json) turns the evidence into a confidence.
 5. Two tiers: HIGH (auto-ticket) and LOW (ticket flagged "call the rider back first").
The rider additionally gets a COUNTDOWN_S 'I am safe' window before anything is sent.
"""
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np

FS = 50.0
CAND_PEAK_G = 2.5
MIN_RIDING_MS = 4.0          # ~14 km/h
DECISION_DELAY_S = 9.0       # needs 9 s of post-impact data (stillness window)
COUNTDOWN_S = 10.0           # 'I am safe' cancel window shown to the rider
FEATURE_NAMES = ["log_peak_g", "speed_before_kmh/50", "speed_drop", "still_fraction", "tilt_deg/90"]
MODEL_PATH = Path(__file__).with_name("model.json")


@dataclass
class Event:
    t_impact: float
    confidence: float
    tier: str            # "HIGH" | "LOW"
    features: dict
    peak_g: float


def find_candidates(acc, fs=FS):
    mag = np.linalg.norm(acc, axis=1)
    idx = np.where(mag >= CAND_PEAK_G)[0]
    if idx.size == 0:
        return []
    out, last = [int(idx[0])], int(idx[0])
    for i in idx[1:]:
        if i - last > 1.5 * fs:
            out.append(int(i))
        last = int(i)
    return out


def _nanmed(x):
    x = x[~np.isnan(x)]
    return float(np.median(x)) if x.size else float("nan")


def extract_features(acc, gyro, gps_t, gps_v, i, fs=FS):
    """Return (feature vector, dict) or None if there is not enough data around i."""
    n = len(acc)
    t = i / fs
    if i + int(9.5 * fs) >= n or i < int(4 * fs):
        return None
    sl = lambda a, b: slice(max(int(a * fs), 0), min(int(b * fs), n))
    mag = np.linalg.norm(acc, axis=1)
    peak = float(mag[sl(t - 0.1, t + 1.0)].max())
    gm = (gps_t >= t - 8) & (gps_t <= t - 1)
    v_pre = _nanmed(gps_v[gm])
    gp = (gps_t >= t + 3) & (gps_t <= t + 7)
    v_post = _nanmed(gps_v[gp])
    if np.isnan(v_pre):
        v_pre = 0.0
    if np.isnan(v_post):
        v_post = v_pre            # unknown after-speed => do not claim a stop
    drop = float(np.clip(1 - v_post / max(v_pre, 1e-3), 0, 1)) if v_pre > 0 else 0.0
    w = sl(t + 4, t + 9)
    am = mag[w]
    still = float(np.mean((np.abs(am - np.median(am)) < 0.08)
                          & (np.linalg.norm(gyro[w], axis=1) < 20)))
    g_pre = acc[sl(t - 3, t - 0.5)].mean(axis=0)
    g_post = acc[sl(t + 4, t + 8)].mean(axis=0)
    cos = np.dot(g_pre, g_post) / (np.linalg.norm(g_pre) * np.linalg.norm(g_post) + 1e-9)
    tilt = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    x = np.array([np.log(peak), v_pre * 3.6 / 50, drop, still, tilt / 90])
    return x, dict(peak_g=peak, v_pre_ms=v_pre, v_post_ms=v_post, speed_drop=drop,
                   still_fraction=still, tilt_deg=tilt)


def load_model(path=MODEL_PATH):
    return json.loads(Path(path).read_text())


def confidence(x, model):
    z = (x - np.array(model["mean"])) / np.array(model["std"])
    return float(1 / (1 + np.exp(-(np.dot(z, model["w"]) + model["b"]))))


def detect(acc, gyro, gps_t, gps_v, model=None, fs=FS):
    """Return list[Event] for a recorded or streamed window of sensor data."""
    model = model or load_model()
    events = []
    for i in find_candidates(acc, fs):
        r = extract_features(acc, gyro, gps_t, gps_v, i, fs)
        if r is None:
            continue
        x, d = r
        if d["v_pre_ms"] < MIN_RIDING_MS:          # not riding => ignore (e.g. phone dropped while parked)
            continue
        p = confidence(x, model)
        if p >= model["thr_low"]:
            tier = "HIGH" if p >= model["thr_high"] else "LOW"
            events.append(Event(i / fs, p, tier, d, d["peak_g"]))
    return events


def baseline_impact_only(acc, fs=FS, peak_g=4.0):
    """Naive baseline used for comparison: any impact >= peak_g raises an alert."""
    return bool((np.linalg.norm(acc, axis=1) >= peak_g).any())
