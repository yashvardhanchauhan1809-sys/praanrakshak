"""Load a REAL recorded ride into the detector (Phyphox / any CSV logger).

Expected files (CSV with header, SI-ish units):
  motion.csv : time_s, ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps   (accelerometer WITH gravity, in g)
  gps.csv    : time_s, speed_ms
Usage: python scripts/load_phyphox.py motion.csv gps.csv
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from praanrakshak import detector as D


def load(motion_csv, gps_csv):
    m = np.genfromtxt(motion_csv, delimiter=",", names=True)
    g = np.genfromtxt(gps_csv, delimiter=",", names=True)
    t0 = m[m.dtype.names[0]]
    fs = 1.0 / np.median(np.diff(t0))
    grid = np.arange(t0[0], t0[-1], 1 / D.FS)             # resample to 50 Hz
    cols = list(m.dtype.names)
    res = lambda c: np.interp(grid, t0, m[c])
    acc = np.column_stack([res(c) for c in cols[1:4]]); gyro = np.column_stack([res(c) for c in cols[4:7]])
    gt = g[g.dtype.names[0]] - t0[0]; gv = g[g.dtype.names[1]]
    return grid - t0[0], acc, gyro, gt, gv, fs


if __name__ == "__main__":
    t, acc, gyro, gt, gv, fs = load(sys.argv[1], sys.argv[2])
    print(f"loaded {len(t)/D.FS:.0f} s of data (original rate ~{fs:.0f} Hz)")
    for e in D.detect(acc, gyro, gt, gv):
        print(f"t={e.t_impact:7.1f}s  tier={e.tier:4s} conf={e.confidence:.2f} peak={e.peak_g:.1f} g  {e.features}")
    print("done (no lines above = no crash suspect found)")
