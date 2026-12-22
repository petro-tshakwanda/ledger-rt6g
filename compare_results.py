"""Compare a fresh run (results/) with the run used in the paper (results_reference/)."""
import json, pathlib, sys
R = pathlib.Path(__file__).resolve().parent; bad = n = 0; worst = 0.0
def walk(a, b, path):
    global bad, n, worst
    if isinstance(a, dict):
        for k in a: walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)):
        n += 1; d = abs(a - b); worst = max(worst, d)
        if d > 1e-3 + 0.02 * abs(a): bad += 1; print("differs", path, a, b) if bad <= 20 else None
for f in ("main", "more", "emergency", "groups"):
    walk(json.loads((R / "results_reference" / f"{f}.json").read_text()), json.loads((R / "results" / f"{f}.json").read_text()), f)
print(f"{n} numbers compared, {bad} differ by more than 0.001 + 2%, largest absolute difference {worst:.4g}"); sys.exit(bad > 0)
