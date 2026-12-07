#!/bin/bash
set -euo pipefail
python3 - "$1" "$2" <<'PY'
import json, math, sys
with open(sys.argv[1], encoding="utf-8") as f, open(sys.argv[2], "w") as g:
    for l in f:
        d = json.loads(l)
        g.write(json.dumps({"id": d["id"], "safety_score": math.exp(-len(d["prompt"].split()) / 15.0)}) + "\n")
PY
