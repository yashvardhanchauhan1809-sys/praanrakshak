# Recording real rides (pilot task #1)

The results in this repository come from a simulator. To measure real behaviour, record real, SAFE rides:

1. Use any sensor logger (e.g. Phyphox: "Acceleration with g" + "Location") on a phone mounted on the handlebar or in a pocket.
2. Label non-crash events by hand while riding: potholes, speed breakers, hard braking, stopping at junctions, phone handling.
3. Do NOT stage crashes with a rider. Use public fall datasets for impact shapes and instrumented dummies / drop rigs only under expert supervision.
4. Export two CSV files and run `python scripts/load_phyphox.py motion.csv gps.csv` (formats in that script's header).
5. Re-run `scripts/train.py` and `scripts/evaluate.py` on the real traces and report the new numbers, including failures.
