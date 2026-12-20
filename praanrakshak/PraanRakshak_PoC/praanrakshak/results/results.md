# Results (synthetic held-out test set)

> **Read this first.** These numbers come from a simulator written by the team (see `praanrakshak/simulator.py`), not from recorded crashes. They show how the algorithm behaves *under the simulator's assumptions*. They are NOT a claim about real-world accuracy. Real validation is the first pilot task.

Test set: 300 traces per scenario, seed 2 (never used for training or threshold choice). Thresholds: HIGH >= 0.49, LOW >= 0.09 (chosen on a separate dev set).

## Share of traces that raise an alert, by scenario

| Scenario | Truth | PraanRakshak HIGH (auto-ticket) | PraanRakshak any tier (95% CI) | Baseline: impact >= 4 g only |
|---|---|---|---|---|
| normal_ride | no crash | 0.0% | 0.0% (0-1%) | 0.0% |
| rough_road | no crash | 0.0% | 0.0% (0-1%) | 56.3% |
| pothole | no crash | 0.0% | 0.0% (0-1%) | 26.7% |
| speed_breaker | no crash | 2.3% | 15.3% (12-20%) | 7.0% |
| hard_brake | no crash | 0.0% | 0.0% (0-1%) | 0.0% |
| stop_at_signal | no crash | 0.0% | 0.0% (0-1%) | 0.0% |
| phone_drop_parked | no crash | 0.0% | 0.0% (0-1%) | 83.7% |
| bump_then_stop | no crash | 6.3% | 23.7% (19-29%) | 47.7% |
| crash_low_speed | CRASH | 76.7% | 77.3% (72-82%) | 35.3% |
| crash_mid_speed | CRASH | 95.7% | 97.3% (95-99%) | 75.0% |
| crash_high_speed | CRASH | 98.0% | 99.3% (98-100%) | 96.3% |

For crash rows a high number is good (recall). For no-crash rows a low number is good (false alerts).

## Summary (average over scenarios)

| Measure | HIGH tier | Any tier | Baseline |
|---|---|---|---|
| Crash recall (mean of 3 crash scenarios) | 90.1% | 91.3% | 68.9% |
| False-alert rate (mean of 8 no-crash scenarios) | 1.1% | 4.9% | 27.7% |

The false-alert rate is per 60-second trace that contains one hard event, so it is *not* a per-ride or per-hour rate. Real riding has far more varied events than 8 scenarios.

## Robustness (model not retrained)

| Condition | Crash recall (any tier) | False-alert rate (any tier) |
|---|---|---|
| nominal | 90.7% | 5.6% |
| sensor noise x2 | 90.3% | 4.8% |
| sensor noise x3 | 91.0% | 3.8% |
| GPS dropout 30% | 89.3% | 5.3% |
| GPS dropout 60% | 79.3% | 5.6% |

## Where it fails (honest list)

- **Low-speed falls** with a soft impact (< 2.5 g after clothing damping) are missed: the candidate trigger never fires.
- **Speed breakers and 'bump then stop'** (a hard bump, then the rider halts at a junction and touches the phone) produce most of the false tickets, mostly in the LOW tier. That is why LOW tickets say 'call the rider back first'.
- **GPS dropout of 60%** cuts crash recall by roughly 10 points because the speed-drop evidence is lost.
- The robustness sweep only varies noise and GPS dropout. It is not a substitute for testing on real phones, mounts and roads.
- **Phone detaches from a moving bike**: it can look like a crash (spike, stop, stillness). Not modelled; LOW tier + operator call-back is the intended mitigation.
- **Rider moves the phone after a crash** lowers stillness evidence, pushing some real crashes to the LOW tier.
- **Timing**: the ticket leaves the phone about 19 s after impact by design (9 s evidence window + 10 s 'I am safe' window).
- Everything above is simulated. Real traces will differ; expect lower recall and more false alerts until re-tuned on recorded rides.
