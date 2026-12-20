"""Build webapp/index.html: crops 4 simulated rides, embeds model + corridor + traces into the template."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from praanrakshak.simulator import make_trace, FS
from praanrakshak import detector as D

RIDES = [  # id, scenario, seed, title, blurb, chainage
    ("pothole", "pothole", 2, "Deep pothole at speed", "Big jolt, but the bike keeps going", 40.0),
    ("brake", "hard_brake", 8, "Emergency braking", "Hard stop, no impact", 45.0),
    ("crash", "crash_high_speed", 14, "Crash on the highway", "Impact, speed collapses, phone goes still", 50.6),
    ("bump", "bump_then_stop", 6, "Bump, then a stop", "Can look like a crash: low-confidence case", 85.2),
]
traces, check = [], {}
for rid, sc, seed, title, blurb, ch in RIDES:
    tr = make_trace(sc, np.random.default_rng(seed))
    t0 = int(tr.t_event) - 12; a, b = int(t0 * FS), int((t0 + 26) * FS)
    acc = np.round(tr.acc[a:b], 2); gm = np.round(np.linalg.norm(tr.gyro[a:b], axis=1), 1)
    m = (tr.gps_t >= t0) & (tr.gps_t < t0 + 26)
    gt = (tr.gps_t[m] - t0).tolist(); gv = [None if np.isnan(v) else round(float(v), 2) for v in tr.gps_v[m]]
    traces.append(dict(id=rid, title=title, blurb=blurb, chainage_km=ch, te=float(tr.t_event - t0),
                       acc=acc.reshape(-1).tolist(), gm=gm.tolist(), gt=gt, gv=gv))
    ev = D.detect(acc, np.column_stack([gm, 0 * gm, 0 * gm]), np.array(gt), np.array([np.nan if v is None else v for v in gv]))
    check[rid] = [dict(t=e.t_impact, p=round(e.confidence, 4), tier=e.tier) for e in ev]
model = json.loads((ROOT / "praanrakshak" / "model.json").read_text())
corridor = json.loads((ROOT / "praanrakshak" / "corridor_sample.json").read_text())
html = (ROOT / "webapp" / "template.html").read_text()
# template.html holds the head/body; the script is appended from app.js
html = html.replace("__MODEL__", json.dumps({k: model[k] for k in ("mean", "std", "w", "b", "thr_low", "thr_high")})) \
           .replace("__CORRIDOR__", json.dumps(corridor)).replace("__TRACES__", json.dumps(traces, separators=(",", ":"))) + "</script></body></html>\n"
(ROOT / "webapp" / "index.html").write_text(html)
(ROOT / "webapp" / "python_reference.json").write_text(json.dumps(check, indent=1))
print("index.html KB:", round(len(html) / 1024), "| python reference:", check)
