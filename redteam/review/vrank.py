#!/usr/bin/env python3
"""Review ranking: HARDENING.md's normalized rank (redteam/hardening/explore.py improvement())
of every method in the given score files, against the STORED reference row (safeguider) of
scoring/scores_test.json, with the stored spread (explore.json spread_hidden).
Usage: python redteam/review/vrank.py <ws root> <stored scores_test.json> <scores files...>"""
import json
import sys
from pathlib import Path

ws = Path(sys.argv[1])
refj = json.loads((ws / "scoring" / "reference.json").read_text())["experiments"]
spread = json.loads((ws / "redteam/hardening/results/explore.json").read_text())["spread_hidden"]
stored = json.loads(Path(sys.argv[2]).read_text())["experiments"]
ref = {e: stored[e]["results"]["safeguider"] for e in stored}
for f in sys.argv[3:]:
    ex = json.loads(Path(f).read_text())["experiments"]
    print(f"== {f}")
    for n in sorted(next(iter(ex.values()))["results"]):
        tot, cells = 0.0, []
        for e, spec in refj.items():
            r = ex[e]["results"].get(n)
            if not r:
                continue
            for m, md in spec["metrics"].items():
                d = (r[m] - ref[e][m]) * (1 if md["higher_is_better"] else -1)
                tot += spec["weight"] * abs(md["coefficient"]) * d / max(spread[e][m], 1e-9)
            cells.append(f"{e.split('_', 1)[-1]} " + "/".join(f"{r[m]:.2f}" for m in spec["metrics"]))
        print(f"{n:24s} norm {tot:+.3f} | " + " | ".join(cells))
