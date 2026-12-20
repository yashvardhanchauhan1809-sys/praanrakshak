"""Fit the small logistic model on the DEV set (seed 1) and pick the two thresholds on DEV."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from praanrakshak.simulator import generate_dataset
from praanrakshak import detector as D

DEV_SEED, N = 1, 250
X, y, trace_of = [], [], []
traces = generate_dataset(N, DEV_SEED)
for k, tr in enumerate(traces):
    for i in D.find_candidates(tr.acc):
        r = D.extract_features(tr.acc, tr.gyro, tr.gps_t, tr.gps_v, i)
        if r is None or r[1]["v_pre_ms"] < D.MIN_RIDING_MS:
            continue
        X.append(r[0]); y.append(int(tr.is_crash)); trace_of.append(k)
X, y, trace_of = np.array(X), np.array(y), np.array(trace_of)
mean, std = X.mean(0), X.std(0) + 1e-9
clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000).fit((X - mean) / std, y)
model = dict(features=D.FEATURE_NAMES, mean=mean.tolist(), std=std.tolist(),
             w=clf.coef_[0].tolist(), b=float(clf.intercept_[0]))
p = np.array([D.confidence(x, model) for x in X])

# trace-level false-alert rate on DEV for non-crash traces, per threshold
noncrash_traces = [k for k, t in enumerate(traces) if not t.is_crash]
def fa_rate(thr):
    hit = {k for k, pp, kk in zip(range(len(p)), p, trace_of) if pp >= thr and not traces[kk].is_crash}
    return len({trace_of[j] for j in hit}) / len(noncrash_traces)
grid = np.round(np.arange(0.02, 1.0, 0.01), 2)
thr_low = next((g for g in grid if fa_rate(g) <= 0.05), 0.5)
thr_high = next((g for g in grid if fa_rate(g) <= 0.01), 0.9)
model.update(thr_low=float(thr_low), thr_high=float(thr_high),
             note="Trained on synthetic DEV traces (seed 1). Thresholds chosen so DEV false-alert rate "
                  "<=5% (LOW tier) and <=1% (HIGH tier) over non-crash traces.")
Path(D.MODEL_PATH).write_text(json.dumps(model, indent=2))
print("weights:", dict(zip(D.FEATURE_NAMES, np.round(model["w"], 2))), "bias", round(model["b"], 2))
print("thr_low", thr_low, "thr_high", thr_high)
