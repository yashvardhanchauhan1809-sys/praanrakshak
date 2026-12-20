"""End-to-end demo on simulated rides: sensors -> detector -> ticket -> family alert -> console.
Run:  python scripts/demo.py     then open console/index.html"""
import json, sys, time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from praanrakshak.simulator import make_trace
from praanrakshak import detector as D, ticket as T, notify as N
from make_console import build

FAST = "--fast" in sys.argv
pause = (lambda s: None) if FAST else time.sleep
corridor = T.load_corridor()
model = D.load_model()
RIDES = [  # (label, scenario, seed, start chainage km)
    ("Ride 1: steady highway riding", "normal_ride", 3, 30.0),
    ("Ride 2: deep pothole at speed", "pothole", 2, 40.0),
    ("Ride 3: emergency braking", "hard_brake", 8, 45.0),
    ("Ride 4: crash on the highway", "crash_high_speed", 14, 50.0),
    ("Ride 5: hard bump, then the rider stops at a junction (can look like a crash)", "bump_then_stop", 6, 85.0),
]
import shutil; shutil.rmtree(ROOT / "outbox", ignore_errors=True)
tickets, t0 = [], datetime(2026, 12, 21, 22, 40, 0, tzinfo=T.IST)
print("PraanRakshak demo (simulated sensor data)\n" + "=" * 60)
for k, (label, sc, seed, ch0) in enumerate(RIDES):
    tr = make_trace(sc, np.random.default_rng(seed))
    print(f"\n{label}\n  scenario={sc}, mount={tr.meta['mount']}, speed={tr.meta['v0_kmh']:.0f} km/h, sensor window={tr.t[-1]:.0f} s")
    pause(0.8)
    peak = np.linalg.norm(tr.acc, axis=1).max()
    ev = D.detect(tr.acc, tr.gyro, tr.gps_t, tr.gps_v, model)
    print(f"  max impact = {peak:.1f} g")
    if not ev:
        print("  -> no crash suspect. Nothing is sent.")
        continue
    e = ev[0]; f = e.features
    print(f"  impact at t={e.t_impact:.1f}s | speed {f['v_pre_ms']*3.6:.0f} -> {f['v_post_ms']*3.6:.0f} km/h | still {f['still_fraction']*100:.0f}% | phone turned {f['tilt_deg']:.0f} deg")
    print(f"  -> CRASH SUSPECT, confidence {e.confidence:.2f}, tier {e.tier}")
    print(f"  -> rider screen: 'Crash detected. Sending alert in {D.COUNTDOWN_S:.0f} s. Tap I AM SAFE to cancel.' (no tap)")
    chain = ch0 + tr.meta["v0_kmh"] * (e.t_impact) / 3600.0
    lat, lon = T.position_at(chain, corridor)
    tk = T.build_ticket(e, lat, lon, corridor=corridor, now=t0 + timedelta(minutes=7 * k) + timedelta(seconds=e.t_impact + D.DECISION_DELAY_S + D.COUNTDOWN_S))
    tickets.append(tk)
    print(f"  -> TICKET {tk['ticket_id']} to control room: {tk['summary']}")
    print(f"     operator action: {tk['operator_action']}")
    print(f"  (ticket leaves the phone ~{D.DECISION_DELAY_S + D.COUNTDOWN_S:.0f} s after impact by design: 9 s evidence + 10 s cancel window)")
    if e.tier == "HIGH":
        how = N.send(N.family_message(tk), outbox=str(ROOT / "outbox"))
        print(f"  -> family alert prepared ({how})")
    else:
        print("  -> LOW tier: family is NOT messaged yet; operator calls the rider back first")
    pause(0.8)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "demo_tickets.json").write_text(json.dumps(tickets, indent=2))
build(tickets, corridor, ROOT / "console" / "index.html")
print(f"\n{len(tickets)} ticket(s) created. Open console/index.html to see the control-room view.")
