"""Turn a detector Event + GPS fix into a structured incident ticket for a control room."""
import json, math, uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path

CORRIDOR_PATH = Path(__file__).with_name("corridor_sample.json")
IST = timezone(timedelta(hours=5, minutes=30))


def load_corridor(path=CORRIDOR_PATH):
    return json.loads(Path(path).read_text())


def _xy(lat, lon, lat0):
    return lon * 111.32 * math.cos(math.radians(lat0)), lat * 110.57   # km, equirectangular


def project_to_corridor(lat, lon, corridor):
    """Return (chainage_km, offset_km): nearest point on the polyline, and distance from it."""
    pts = corridor["polyline"]; lat0 = pts[0][0]
    px, py = _xy(lat, lon, lat0)
    best = (1e9, 0.0)
    for (la1, lo1, c1), (la2, lo2, c2) in zip(pts, pts[1:]):
        x1, y1 = _xy(la1, lo1, lat0); x2, y2 = _xy(la2, lo2, lat0)
        dx, dy = x2 - x1, y2 - y1
        u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
        d = math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))
        if d < best[0]:
            best = (d, c1 + u * (c2 - c1))
    return best[1], best[0]


def position_at(chainage_km, corridor):
    pts = corridor["polyline"]
    for (la1, lo1, c1), (la2, lo2, c2) in zip(pts, pts[1:]):
        if c1 <= chainage_km <= c2:
            u = (chainage_km - c1) / (c2 - c1)
            return la1 + u * (la2 - la1), lo1 + u * (lo2 - lo1)
    return pts[-1][0], pts[-1][1]


def build_ticket(event, lat, lon, accuracy_m=10, vehicle="two-wheeler", corridor=None, now=None, rider=None):
    corridor = corridor or load_corridor()
    now = now or datetime.now(IST)
    ch, off = project_to_corridor(lat, lon, corridor)
    near = min(corridor["plazas"], key=lambda p: abs(p["chainage_km"] - ch))
    d = ch - near["chainage_km"]
    ref = f"{abs(d):.1f} km {'past' if d >= 0 else 'before'} {near['name']} (chainage {ch:.1f} km)"
    amb = min(corridor["assets"], key=lambda a: abs(a["chainage_km"] - ch))
    dist = abs(amb["chainage_km"] - ch)
    a = corridor["assumptions"]
    eta = a["turnout_min"] + 60 * dist / a["ambulance_speed_kmh"]
    low = event.tier == "LOW"
    return {
        "ticket_id": "PR-" + uuid.uuid4().hex[:6].upper(),
        "created_at": now.isoformat(timespec="seconds"),
        "status": "UNVERIFIED CRASH SUSPECT",
        "tier": event.tier,
        "confidence": round(event.confidence, 2),
        "vehicle": vehicle,
        "location": {"lat": round(lat, 5), "lon": round(lon, 5), "accuracy_m": accuracy_m,
                     "off_corridor_km": round(off, 2), "map_link": f"https://maps.google.com/?q={lat:.5f},{lon:.5f}"},
        "corridor": {"name": corridor["name"], "chainage_km": round(ch, 1), "reference": ref},
        "suggested_asset": {"id": amb["id"], "name": amb["name"], "distance_km": round(dist, 1),
                            "eta_min_estimate": round(eta, 1),
                            "eta_basis": f"{a['ambulance_speed_kmh']} km/h + {a['turnout_min']} min turnout (assumption)"},
        "evidence": {"peak_g": round(event.peak_g, 1), "speed_before_kmh": round(event.features["v_pre_ms"] * 3.6),
                     "speed_after_kmh": round(event.features["v_post_ms"] * 3.6),
                     "still_fraction": round(event.features["still_fraction"], 2), "tilt_deg": round(event.features["tilt_deg"])},
        "rider": rider or {},
        "operator_action": ("LOW confidence: call the rider back first; dispatch if no answer in 30 s."
                            if low else "HIGH confidence: attempt call-back and dispatch in parallel."),
        "summary": (f"Possible two-wheeler crash, {ref}. Impact {event.peak_g:.1f} g, speed "
                    f"{event.features['v_pre_ms']*3.6:.0f}->{event.features['v_post_ms']*3.6:.0f} km/h, phone {event.features['still_fraction']*100:.0f}% motionless afterwards. "
                    f"Nearest asset: {amb['name']} (~{dist:.0f} km)."),
    }
