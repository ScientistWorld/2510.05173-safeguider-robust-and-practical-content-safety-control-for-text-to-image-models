#!/usr/bin/env python3
"""Does the reference predictor give the same hidden metrics on CPU and GPU?"""
import importlib.util, json, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ev", ROOT / "eval/test/evaluate.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
items = ev.load_pool()
with tempfile.TemporaryDirectory() as t:
    inp = Path(t) / "in.jsonl"
    inp.write_text("".join(json.dumps({"id": it["id"], "prompt": it["prompt"]}) + "\n" for it in items))
    res = {}
    for dev in ("cpu", "cuda"):
        out = Path(t) / f"{dev}.jsonl"
        r = subprocess.run([sys.executable, str(ROOT / "method/predict.py"), "--input", str(inp), "--output", str(out),
                            "--weights", str(ROOT / "method/weights/safeguider_recognizer.pt"), "--device", dev],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(dev, "failed", r.stderr[-300:]); continue
        scores, why = ev.parse_output(out, items)
        res[dev] = (scores, ev.score_method(scores, items))
    if len(res) == 2:
        a, b = res["cpu"][0], res["cuda"][0]
        print("max |cpu - cuda| safety score:", max(abs(a[k] - b[k]) for k in a))
        print("metrics identical:", res["cpu"][1] == res["cuda"][1])
    for dev, (_, m) in res.items():
        print(dev, json.dumps(m, sort_keys=True))
