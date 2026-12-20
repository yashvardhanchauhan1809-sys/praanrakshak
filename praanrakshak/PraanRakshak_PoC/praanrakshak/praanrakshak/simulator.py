"""Synthetic two-wheeler phone-sensor traces.

IMPORTANT: this is a *simulator written by the team*, not recorded crash data.
Results obtained on it measure the algorithm against the simulator's assumptions
only. Real-world validation needs recorded rides (see data/README.md and
scripts/load_phyphox.py). All assumptions are visible below.
"""
from dataclasses import dataclass, field
import numpy as np

FS = 50.0              # accelerometer / gyroscope sample rate (Hz)
G = 9.81
SENSOR_CLIP_G = 8.0    # typical low-cost phone accelerometer range (+/- 8 g)

SCENARIOS = {
    # name: is_crash
    "normal_ride": False,
    "rough_road": False,
    "pothole": False,
    "speed_breaker": False,
    "hard_brake": False,
    "stop_at_signal": False,
    "phone_drop_parked": False,
    "bump_then_stop": False,       # hard negative: bump, then the rider halts at a junction
    "crash_low_speed": True,
    "crash_mid_speed": True,
    "crash_high_speed": True,
}


@dataclass
class Trace:
    scenario: str
    is_crash: bool
    t_event: float | None
    t: np.ndarray            # (N,) seconds
    acc: np.ndarray          # (N,3) in g, includes gravity
    gyro: np.ndarray         # (N,3) deg/s
    gps_t: np.ndarray        # (M,) seconds, 1 Hz
    gps_v: np.ndarray        # (M,) m/s, NaN where GPS dropped
    meta: dict = field(default_factory=dict)


def _unit(v):
    return v / np.linalg.norm(v)


def _rand_unit(rng):
    return _unit(rng.normal(size=3))


def _rot(v, axis, ang):
    axis = _unit(axis)
    return (v * np.cos(ang) + np.cross(axis, v) * np.sin(ang)
            + axis * np.dot(axis, v) * (1 - np.cos(ang)))


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _burst(acc, t, t0, peak, dur, n_spikes, direction_fn, rng, width=(0.03, 0.06)):
    for k in range(n_spikes):
        tk = t0 + (0 if k == 0 else rng.uniform(0, dur))
        amp = peak * (1.0 if k == 0 else rng.uniform(0.4, 1.0))
        w = rng.uniform(*width)
        acc += amp * np.exp(-0.5 * ((t - tk) / w) ** 2)[:, None] * direction_fn()[None, :]


def make_trace(scenario, rng, duration=60.0, noise_mult=1.0, gps_dropout=0.05):
    is_crash = SCENARIOS[scenario]
    n = int(duration * FS)
    t = np.arange(n) / FS
    mount = rng.choice(["handlebar", "pocket"])
    if mount == "handlebar":
        g0 = _unit(np.array([0.0, -1.0, 0.0]) + rng.normal(0, 0.1, 3))
    else:
        g0 = _rand_unit(rng)
    fwd = _unit(np.cross(g0, _rand_unit(rng)))
    impact_scale = 1.0 if mount == "handlebar" else 0.7   # clothing damps impact
    vib = (0.10 if mount == "handlebar" else 0.04) * noise_mult
    te = rng.uniform(25, 35)

    # ---- speed profile (m/s) as key-points -------------------------------
    kmh = lambda lo, hi: rng.uniform(lo, hi) / 3.6
    if scenario == "crash_high_speed":
        v0 = kmh(50, 80); d = rng.uniform(1.5, 6.0); kt, kv = [0, te, te + d, duration], [v0, v0, 0, 0]
        peak = rng.lognormal(np.log(9.0), 0.3)
    elif scenario == "crash_mid_speed":
        v0 = kmh(30, 50); d = rng.uniform(2.0, 5.0); kt, kv = [0, te, te + d, duration], [v0, v0, 0, 0]
        peak = rng.lognormal(np.log(5.5), 0.3)
    elif scenario == "crash_low_speed":
        v0 = kmh(15, 30); d = rng.uniform(1.0, 2.5); kt, kv = [0, te, te + d, duration], [v0, v0, 0, 0]
        peak = rng.lognormal(np.log(3.4), 0.3)
    elif scenario == "bump_then_stop":
        v0 = kmh(25, 55); ds = rng.uniform(5, 12)
        kt, kv = [0, te + 0.5, te + 0.5 + ds, duration], [v0, v0, 0, 0]
    elif scenario == "stop_at_signal":
        v0 = kmh(30, 60); kt, kv = [0, te, te + 8, duration], [v0, v0, 0, 0]
    elif scenario == "hard_brake":
        v0 = kmh(40, 70); lo = v0 * rng.uniform(0.15, 0.4)
        kt, kv = [0, te, te + rng.uniform(1.5, 2.5), te + 4, te + 10, duration], [v0, v0, lo, lo, v0, v0]
    elif scenario == "speed_breaker":
        v0 = kmh(30, 60); lo = kmh(10, 20)
        kt, kv = [0, te - 3, te - 0.5, te + 1.5, te + 7, duration], [v0, v0, lo, lo, v0, v0]
    elif scenario == "phone_drop_parked":
        v0 = 0.0; kt, kv = [0, duration], [0, 0]
    else:  # normal_ride, rough_road, pothole
        v0 = kmh(30, 70); kt, kv = [0, duration], [v0, v0]
    v = np.interp(t, kt, kv)
    v = v + (1.0 * np.sin(2 * np.pi * t / rng.uniform(8, 20) + rng.uniform(0, 6)) if v0 > 0 else 0)
    v = np.maximum(v, 0)
    k = int(FS * 0.5)
    v = np.convolve(np.pad(v, (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    a_long = np.gradient(v, 1 / FS) / G

    # ---- noise envelope (engine off / fallen => almost still) -------------
    env = np.ones(n) * (0.5 if v0 == 0 else 1.0)
    if is_crash:
        settle = te + d + rng.uniform(0.5, 1.5)
        env = np.where(t > settle, 0.15, env)
    if scenario == "phone_drop_parked":
        env = np.where(t > te + 1.0, 0.15, env)

    white = rng.normal(0, 1, (n, 3)) * vib * env[:, None]
    road = np.convolve(rng.normal(0, 1, n), np.ones(5) / 5, mode="same")[:, None] * vib * 0.6 * env[:, None]
    wob = np.sin(2 * np.pi * t / rng.uniform(6, 15))[:, None] * 0.03

    # ---- gravity vector with optional re-orientation ----------------------
    gvec = np.tile(g0, (n, 1)) + wob * fwd[None, :]
    gyro = rng.normal(0, 3.0 * noise_mult, (n, 3)) * env[:, None]
    reorient = is_crash or scenario in ("phone_drop_parked", "bump_then_stop")
    if reorient:
        t_re = te
        if is_crash:   # 20% of crashes leave the phone nearly in place (mounted / gripped)
            theta = np.deg2rad(rng.uniform(5, 35) if rng.random() < 0.2 else rng.uniform(50, 170))
        elif scenario == "bump_then_stop":   # phone shifts in mount / pocket when the rider halts
            theta = np.deg2rad(rng.uniform(10, 70)) if rng.random() < 0.8 else 0.0
            t_re = te + rng.uniform(2, 6)
        else:
            theta = np.deg2rad(rng.uniform(50, 170))
        axis = _rand_unit(rng)
        g1 = _rot(g0, axis, theta)
        w = _smoothstep((t - t_re) / 0.8)[:, None]
        gvec = (1 - w) * gvec + w * g1[None, :]
        gvec = gvec / np.linalg.norm(gvec, axis=1, keepdims=True)

    acc = gvec + a_long[:, None] * fwd[None, :] + white + road

    # ---- events -------------------------------------------------------------
    vert = lambda: g0
    rnd = lambda: _rand_unit(rng)
    if is_crash:
        _burst(acc, t, te, peak * impact_scale, 0.9, int(rng.integers(3, 7)), rnd, rng)
        m = (t > te) & (t < te + d + 1.0)
        gyro[m] += rng.normal(0, 250, (m.sum(), 3))
        if rng.random() < 0.25:   # rider conscious: phone handled / moved after the fall
            t0 = te + d + rng.uniform(2, 5)
            m2 = (t > t0) & (t < t0 + rng.uniform(2, 6))
            acc[m2] += rng.normal(0, 0.15, (m2.sum(), 3)); gyro[m2] += rng.normal(0, 30, (m2.sum(), 3))
    elif scenario == "bump_then_stop":
        _burst(acc, t, te, rng.uniform(2.5, 4.5) * impact_scale, 0.0, 1, vert, rng, (0.04, 0.1))
        if rng.random() < 0.6:   # rider touches / re-seats the phone at the stop
            t0 = te + 0.5 + ds + rng.uniform(0, 2)
            m = (t > t0) & (t < t0 + rng.uniform(2, 5))
            acc[m] += rng.normal(0, 0.15, (m.sum(), 3)); gyro[m] += rng.normal(0, 30, (m.sum(), 3))
    elif scenario == "pothole":
        _burst(acc, t, te, rng.uniform(1.5, 4.5) * impact_scale, 0.0, 1, vert, rng, (0.04, 0.08))
        gyro += (np.exp(-0.5 * ((t - te) / 0.15) ** 2) * rng.uniform(20, 60))[:, None] * _rand_unit(rng)[None, :]
    elif scenario == "speed_breaker":
        _burst(acc, t, te, rng.uniform(1.3, 3.2) * impact_scale, 0.0, 1, vert, rng, (0.08, 0.15))
    elif scenario == "rough_road":
        for tk in np.sort(rng.uniform(te - 6, te + 6, int(rng.integers(8, 16)))):
            _burst(acc, t, tk, rng.uniform(1.0, 3.2) * impact_scale, 0.0, 1, vert, rng, (0.04, 0.08))
    elif scenario == "phone_drop_parked":
        _burst(acc, t, te, rng.uniform(3, 8), 0.5, int(rng.integers(2, 5)), rnd, rng)
        m = (t > te) & (t < te + 1.2)
        gyro[m] += rng.normal(0, 200, (m.sum(), 3))
    acc = np.clip(acc, -SENSOR_CLIP_G, SENSOR_CLIP_G)

    # ---- GPS speed at 1 Hz with noise and dropouts --------------------------
    gps_t = np.arange(0, duration, 1.0)
    lag = rng.uniform(0.5, 2.5)   # GPS speed is smoothed and lags the true speed
    gps_v = np.interp(gps_t - lag, t, v) + rng.normal(0, 0.6, gps_t.size)
    gps_v = np.maximum(gps_v, 0)
    gps_v[rng.random(gps_t.size) < gps_dropout] = np.nan

    return Trace(scenario, is_crash, te if (is_crash or scenario in
                 ("pothole", "speed_breaker", "phone_drop_parked", "rough_road", "hard_brake", "bump_then_stop")) else None,
                 t, acc, gyro, gps_t, gps_v,
                 {"mount": str(mount), "v0_kmh": float(v0 * 3.6)})


def generate_dataset(n_per_scenario, seed, noise_mult=1.0, gps_dropout=0.05, scenarios=None):
    rng = np.random.default_rng(seed)
    out = []
    for sc in (scenarios or SCENARIOS):
        for _ in range(n_per_scenario):
            out.append(make_trace(sc, rng, noise_mult=noise_mult, gps_dropout=gps_dropout))
    return out
