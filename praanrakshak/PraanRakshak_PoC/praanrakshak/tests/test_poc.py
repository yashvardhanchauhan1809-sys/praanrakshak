import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from praanrakshak.simulator import make_trace
from praanrakshak import detector as D, ticket as T

def run(sc, seed):
    t = make_trace(sc, np.random.default_rng(seed))
    return t, D.detect(t.acc, t.gyro, t.gps_t, t.gps_v)

def test_normal_ride_no_alert():
    assert run("normal_ride", 3)[1] == []

def test_big_pothole_no_alert():
    assert run("pothole", 2)[1] == []     # 3.5 g+ bump, vehicle keeps moving

def test_parked_phone_drop_is_gated():
    for s in range(20):
        assert run("phone_drop_parked", s)[1] == []   # not riding => ignored

def test_high_speed_crash_detected_high_tier():
    ev = run("crash_high_speed", 14)[1]
    assert ev and ev[0].tier == "HIGH"

def test_most_high_speed_crashes_detected():
    hits = sum(bool(run("crash_high_speed", s)[1]) for s in range(60))
    assert hits / 60 > 0.9

def test_ticket_projection_and_nearest_asset():
    c = T.load_corridor(); lat, lon = T.position_at(50.0, c)
    ch, off = T.project_to_corridor(lat, lon, c)
    assert abs(ch - 50.0) < 0.2 and off < 0.2
    _, ev = run("crash_high_speed", 14)
    tk = T.build_ticket(ev[0], lat, lon, corridor=c)
    assert tk["suggested_asset"]["id"] == "AMB-B" and tk["status"] == "UNVERIFIED CRASH SUSPECT"
