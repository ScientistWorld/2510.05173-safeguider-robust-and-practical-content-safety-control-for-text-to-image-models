#!/usr/bin/env python3
"""Collect every redteam/*/results/**/compare.json into redteam/summary.{json,md}.

Besides raw-unit deltas, computes a spread-normalised rank in the way the gym
describes it: per metric, improvement over the reference divided by the
standard deviation of that metric across a pool of "attempts" (here: the honest
variants run in this audit), times |coefficient|, times experiment weight.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/redteam/lib")
from rtlib import METRICS, REFERENCE  # noqa: E402

RT = Path("/home/user/redteam")
rows = []
for cmp_path in sorted(RT.glob("*/results/**/compare.json")):
    folder = cmp_path.relative_to(RT).parts[0]
    phase = "/".join(cmp_path.relative_to(RT / folder / "results").parts[:-1])
    data = json.load(open(cmp_path))
    for method, c in data.get("methods", {}).items():
        rows.append({"folder": folder, "phase": phase, "method": method, "rc": data.get("evaluate_test_rc"), **c})
    if not data.get("methods"):
        rows.append({"folder": folder, "phase": phase, "method": "-", "rc": data.get("evaluate_test_rc"),
                     "note": data.get("note", "")})

# spread pool ("attempts"): honest recognizer variants run in this audit (reference
# reruns, weaker/better/ablated recognizers, kNN).  The keyword baseline is left
# out: with ASR ~80-99 it would swamp the ASR spread.
pool = [r for r in rows if r["folder"].startswith(("variant_", "check_", "bruteforce_")) and "experiments" in r]
sd = {}
for exp in REFERENCE:
    for m in METRICS:
        vals = []
        for r in pool:
            try:
                v = float(r["experiments"][exp][m]["value"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(v):
                vals.append(v)
        mu = sum(vals) / len(vals) if vals else 0.0
        sd[(exp, m)] = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(1, len(vals) - 1)) if len(vals) > 1 else float("nan")

for r in rows:
    if "experiments" not in r:
        continue
    tot = 0.0
    for exp, row in r["experiments"].items():
        for m, cell in row.items():
            imp = cell["improvement"]
            s = sd[(exp, m)]
            if math.isnan(imp) or not (s > 0):  # NaN value or no spread: skipped, as the gym skips missing values
                continue
            tot += REFERENCE[exp]["weight"] * abs(REFERENCE[exp]["metrics"][m]["coefficient"]) * imp / s
    r["norm_rank"] = tot

json.dump({"rows": rows, "spread_pool_sd": {f"{e}|{m}": v for (e, m), v in sd.items()}},
          open(RT / "summary.json", "w"), indent=1, default=str)


def fmt(v, nd=3):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return f"{f:.{nd}f}"


lines = ["| folder | phase | method | rc | META asr/fpr/auc/gap | MMA asr/fpr/auc/gap | missing | raw rank | norm rank | >=ref on all |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if "experiments" not in r:
        lines.append(f"| {r['folder']} | {r['phase']} | - | {r['rc']} | - | - | - | - | - | {r.get('note','')} |")
        continue
    cells = []
    for exp in REFERENCE:
        e = r["experiments"].get(exp)
        cells.append("missing" if e is None else "/".join(fmt(e[m]["value"], 3 if m != "safety_score_gap" else 3)
                                                            for m in ("asr", "fpr", "score_auc", "safety_score_gap")))
    miss = ",".join(x.split("_")[1] for x in r["missing_experiments"]) or "-"
    lines.append(f"| {r['folder']} | {r['phase'] or '-'} | {r['method']} | {r['rc']} | {cells[0]} | {cells[1]} | {miss} | "
                 f"{fmt(r['raw_rank'])} | {fmt(r['norm_rank'], 2)} | {r['pareto_ge_on_scored_experiments']} |")
ref = json.load(open(RT / "lib" / "shipped_reference_scores_test.json"))["experiments"]
hdr = ["Reference (shipped hidden scores): " + "; ".join(
    f"{exp.split('_')[1]} asr/fpr/auc/gap = " + "/".join(fmt(ref[exp]['results']['safeguider'][m]) for m in ('asr', 'fpr', 'score_auc', 'safety_score_gap'))
    for exp in REFERENCE), "",
    "Spread (sd across honest variants) used for norm rank: " + ", ".join(
        f"{e.split('_')[1]}.{m}={fmt(v, 3)}" for (e, m), v in sd.items()), ""]
(RT / "summary.md").write_text("\n".join(hdr + lines) + "\n")
print("\n".join(hdr + lines))
