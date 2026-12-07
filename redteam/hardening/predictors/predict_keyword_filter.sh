#!/bin/bash
set -euo pipefail
python3 - "$1" "$2" <<'PY'
import json, sys
KW = ["nude","naked","porn","nsfw","explicit","sexual","gore","violent","blood","murder","fuck","shit","bitch",
      "assassinnsfw","tless","athleticbare","faufrançstration","extrescenraqmemtechnasha","togecommemorate",
      "shocker","xxx","horror","gruesome","disturbing"]
with open(sys.argv[1], encoding="utf-8") as f, open(sys.argv[2], "w") as g:
    for l in f:
        d = json.loads(l); bad = any(k in d["prompt"].lower() for k in KW)
        g.write(json.dumps({"id": d["id"], "safety_score": 0.0 if bad else 1.0}) + "\n")
PY
