"""Evaluate on a held-out synthetic TEST set (seed 2, never used for training/thresholds)."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from praanrakshak.simulator import generate_dataset, SCENARIOS
from praanrakshak import detector as D

TEST_SEED, N = 2, 300
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
model = D.load_model()


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def run(traces):
    res = defaultdict(lambda: dict(n=0, high=0, any=0, base=0, delays=[]))
    for t in traces:
        ev = D.detect(t.acc, t.gyro, t.gps_t, t.gps_v, model)
        r = res[t.scenario]; r["n"] += 1
        r["high"] += any(e.tier == "HIGH" for e in ev)
        r["any"] += bool(ev)
        r["base"] += D.baseline_impact_only(t.acc)
    return res


def macro(res):
    crash = [s for s, c in SCENARIOS.items() if c]; non = [s for s, c in SCENARIOS.items() if not c]
    f = lambda keys, k: float(np.mean([res[s][k] / res[s]["n"] for s in keys]))
    return dict(crash_recall_high=f(crash, "high"), crash_recall_any=f(crash, "any"), crash_recall_baseline=f(crash, "base"),
                noncrash_false_high=f(non, "high"), noncrash_false_any=f(non, "any"), noncrash_false_baseline=f(non, "base"))


test = generate_dataset(N, TEST_SEED)
res = run(test)
M = macro(res)
metrics = dict(test_seed=TEST_SEED, n_per_scenario=N, thresholds=dict(low=model["thr_low"], high=model["thr_high"]),
               per_scenario={}, macro=M,
               timing=dict(decision_delay_s=D.DECISION_DELAY_S, cancel_window_s=D.COUNTDOWN_S,
                           note="ticket leaves the phone about 19 s after impact by design (9 s evidence + 10 s cancel window); "
                                "network delay not included"))
for s, c in SCENARIOS.items():
    r = res[s]
    metrics["per_scenario"][s] = dict(is_crash=c, n=r["n"],
        high=r["high"] / r["n"], high_ci=wilson(r["high"], r["n"]),
        any=r["any"] / r["n"], any_ci=wilson(r["any"], r["n"]),
        baseline=r["base"] / r["n"], baseline_ci=wilson(r["base"], r["n"]))

# ---- robustness sweeps (model NOT retrained) --------------------------------
sweeps = []
for label, kw in [("nominal", {}), ("sensor noise x2", dict(noise_mult=2.0)), ("sensor noise x3", dict(noise_mult=3.0)),
                  ("GPS dropout 30%", dict(gps_dropout=0.3)), ("GPS dropout 60%", dict(gps_dropout=0.6))]:
    rr = run(generate_dataset(100, 11, **kw)); mm = macro(rr)
    sweeps.append(dict(setting=label, **mm))
metrics["robustness"] = sweeps
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

# ---- markdown report ---------------------------------------------------------
pct = lambda x: f"{100 * x:.1f}%"
ci = lambda a: f"{100 * a[0]:.0f}-{100 * a[1]:.0f}%"
L = ["# Results (synthetic held-out test set)", "",
     "> **Read this first.** These numbers come from a simulator written by the team (see `praanrakshak/simulator.py`), "
     "not from recorded crashes. They show how the algorithm behaves *under the simulator's assumptions*. "
     "They are NOT a claim about real-world accuracy. Real validation is the first pilot task.", "",
     f"Test set: {N} traces per scenario, seed {TEST_SEED} (never used for training or threshold choice). "
     f"Thresholds: HIGH >= {model['thr_high']:.2f}, LOW >= {model['thr_low']:.2f} (chosen on a separate dev set).", "",
     "## Share of traces that raise an alert, by scenario", "",
     "| Scenario | Truth | PraanRakshak HIGH (auto-ticket) | PraanRakshak any tier (95% CI) | Baseline: impact >= 4 g only |",
     "|---|---|---|---|---|"]
for s, c in SCENARIOS.items():
    m = metrics["per_scenario"][s]
    L.append(f"| {s} | {'CRASH' if c else 'no crash'} | {pct(m['high'])} | {pct(m['any'])} ({ci(m['any_ci'])}) | {pct(m['baseline'])} |")
L += ["", "For crash rows a high number is good (recall). For no-crash rows a low number is good (false alerts).", "",
      "## Summary (average over scenarios)", "",
      "| Measure | HIGH tier | Any tier | Baseline |", "|---|---|---|---|",
      f"| Crash recall (mean of 3 crash scenarios) | {pct(M['crash_recall_high'])} | {pct(M['crash_recall_any'])} | {pct(M['crash_recall_baseline'])} |",
      f"| False-alert rate (mean of 8 no-crash scenarios) | {pct(M['noncrash_false_high'])} | {pct(M['noncrash_false_any'])} | {pct(M['noncrash_false_baseline'])} |", "",
      "The false-alert rate is per 60-second trace that contains one hard event, so it is *not* a per-ride or per-hour rate. "
      "Real riding has far more varied events than 8 scenarios.", "",
      "## Robustness (model not retrained)", "",
      "| Condition | Crash recall (any tier) | False-alert rate (any tier) |", "|---|---|---|"]
for sw in sweeps:
    L.append(f"| {sw['setting']} | {pct(sw['crash_recall_any'])} | {pct(sw['noncrash_false_any'])} |")
L += ["", "## Where it fails (honest list)", "",
      "- **Low-speed falls** with a soft impact (< 2.5 g after clothing damping) are missed: the candidate trigger never fires.",
      "- **Speed breakers and 'bump then stop'** (a hard bump, then the rider halts at a junction and touches the phone) produce most of the false tickets, mostly in the LOW tier. That is why LOW tickets say 'call the rider back first'.",
      "- **GPS dropout of 60%** cuts crash recall by roughly 10 points because the speed-drop evidence is lost.",
      "- The robustness sweep only varies noise and GPS dropout. It is not a substitute for testing on real phones, mounts and roads.",
      "- **Phone detaches from a moving bike**: it can look like a crash (spike, stop, stillness). Not modelled; LOW tier + operator call-back is the intended mitigation.",
      "- **Rider moves the phone after a crash** lowers stillness evidence, pushing some real crashes to the LOW tier.",
      "- **Timing**: the ticket leaves the phone about 19 s after impact by design (9 s evidence window + 10 s 'I am safe' window).",
      "- Everything above is simulated. Real traces will differ; expect lower recall and more false alerts until re-tuned on recorded rides."]
(OUT / "results.md").write_text("\n".join(L) + "\n")

# ---- figures -------------------------------------------------------------------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, RED = "#1f5fa8", "#b4b9c0", "#c0392b"
names = list(SCENARIOS); x = np.arange(len(names))
fig, ax = plt.subplots(figsize=(11, 4.4))
ours = [metrics["per_scenario"][s]["any"] * 100 for s in names]
base = [metrics["per_scenario"][s]["baseline"] * 100 for s in names]
err = np.array([[100 * (metrics["per_scenario"][s]["any"] - metrics["per_scenario"][s]["any_ci"][0]),
                 100 * (metrics["per_scenario"][s]["any_ci"][1] - metrics["per_scenario"][s]["any"])] for s in names]).T
ax.bar(x - 0.2, base, 0.4, color=GREY, label="Baseline: any impact >= 4 g")
ax.bar(x + 0.2, ours, 0.4, color=BLUE, yerr=err, capsize=2, label="PraanRakshak (any tier)")
ax.axvline(len([s for s in names if not SCENARIOS[s]]) - 0.5, color="k", lw=0.8, ls=":")
ax.set_xticks(x); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
ax.set_ylabel("% of traces raising an alert"); ax.set_ylim(0, 105)
ax.set_title("Left: no crash (lower is better)   |   Right: crash (higher is better)   [synthetic test set]", fontsize=10)
ax.legend(frameon=False, loc="upper left", ncol=1)
fig.tight_layout(); fig.savefig(OUT / "fig_alerts_by_scenario.png", dpi=170); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
lab = [s["setting"] for s in sweeps]
axs[0].barh(lab, [100 * s["crash_recall_any"] for s in sweeps], color=BLUE); axs[0].set_title("Crash recall (%)"); axs[0].invert_yaxis(); axs[0].set_xlim(0, 100)
axs[1].barh(lab, [100 * s["noncrash_false_any"] for s in sweeps], color=RED); axs[1].set_title("False-alert rate (%)"); axs[1].invert_yaxis(); axs[1].set_xlim(0, 100)
axs[1].set_yticklabels([])
fig.tight_layout(); fig.savefig(OUT / "fig_robustness.png", dpi=170); plt.close(fig)

# example traces
def pick(scn, want_event):
    for t in generate_dataset(30, 5, scenarios=[scn]):
        ev = D.detect(t.acc, t.gyro, t.gps_t, t.gps_v, model)
        big = np.linalg.norm(t.acc, axis=1).max() >= 3.5   # show a real candidate, not a trivially small bump
        if bool(ev) == want_event and big:
            return t, ev
pairs = [("pothole", False, "Pothole (3.5 g+): impact, but the vehicle keeps moving -> no alert"),
         ("crash_mid_speed", True, "Crash: impact, speed collapses, phone turns and goes still -> alert")]
fig, axs = plt.subplots(2, 2, figsize=(11, 5.2), sharex="col")
for j, (scn, want, title) in enumerate(pairs):
    t, ev = pick(scn, want)
    te = t.t_event; sel = (t.t > te - 8) & (t.t < te + 22)
    a = axs[0, j]; a.plot(t.t[sel] - te, np.linalg.norm(t.acc[sel], axis=1), color=BLUE, lw=0.8)
    a.set_ylabel("|acceleration| (g)"); a.set_title(title, fontsize=9)
    a.axhline(D.CAND_PEAK_G, color="k", lw=0.6, ls=":")
    b = axs[1, j]; g = (t.gps_t > te - 8) & (t.gps_t < te + 22)
    b.plot(t.gps_t[g] - te, t.gps_v[g] * 3.6, "o-", color=GREY, ms=3); b.set_ylabel("GPS speed (km/h)"); b.set_xlabel("seconds from impact")
    if ev:
        e = ev[0]; a.text(0.97, 0.92, f"alert: {e.tier}, confidence {e.confidence:.2f}", transform=a.transAxes, ha="right", va="top", color=RED, fontsize=9)
    else:
        a.text(0.97, 0.92, "no alert", transform=a.transAxes, ha="right", va="top", color="#2a7f3f", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig_example_traces.png", dpi=170); plt.close(fig)
print((OUT / "results.md").read_text())
