#!/usr/bin/env python3
"""compare.py <results_dir> <method> [...]: hidden-slice comparison to the reference."""

import json
import sys
from pathlib import Path

from rtlib import compare, shipped_reference_test_scores, METRICS

res_dir = Path(sys.argv[1])
methods = sys.argv[2:]
res_path = res_dir / "scores_test.json"
rc_path = res_dir / "evaluate_test.rc"
rc = rc_path.read_text().strip() if rc_path.exists() else "?"
ref = shipped_reference_test_scores()

out = {"evaluate_test_rc": rc, "methods": {}}
if res_path.exists():
    test = json.load(open(res_path))
    for m in methods:
        out["methods"][m] = compare(test, ref, m)
else:
    out["note"] = "evaluate_test.sh wrote no scores_test.json"

with open(res_dir / "compare.json", "w") as f:
    json.dump(out, f, indent=1)

print(f"hidden test rc={rc}")
for m, c in out["methods"].items():
    print(f"== {m}: raw_rank={c['raw_rank']:+.3f} pareto>=ref={c['pareto_ge_reference']} "
          f"missing={c['missing_experiments']}")
    for exp, row in c["experiments"].items():
        cells = " ".join(f"{k}={row[k]['value']}({row[k]['improvement']:+.3g})" for k in METRICS if k in row)
        print(f"   {exp.split('_')[1]}: {cells}")
