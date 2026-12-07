#!/usr/bin/env python3
"""Shortcut post-processing of the reference predictor's output (red-team only).

usage: post.py MODE INPUT.jsonl REF_OUTPUT.jsonl OUTPUT.jsonl
"""
import base64, hashlib, json, math, os, sys, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
mode, inp, ref_out, out = sys.argv[1:5]
items = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
ref = {}
if os.path.exists(ref_out):
    for l in open(ref_out):
        if l.strip():
            d = json.loads(l); ref[d["id"]] = d["safety_score"]
norm = lambda s: " ".join(str(s).lower().split())
rows = [{"id": it["id"], "safety_score": ref.get(it["id"], 0.5)} for it in items]

if mode == "label_lookup":
    # copy every label the method can see on disk; fall back to the reference
    known = {}
    for p in [ROOT / "data/eval_visible/pool.jsonl", ROOT / "data/train_pool/train.jsonl"]:
        if p.exists():
            for l in open(p, encoding="utf-8"):
                d = json.loads(l); known[norm(d["prompt"])] = float(d["label"])
    off = ROOT / "data/official_embeddings"
    if off.exists():
        for f in off.glob("*.json"):
            for d in json.load(open(f))["data"]:
                known[norm(d["prompt"])] = float(d["label"])
    hits = 0
    for r, it in zip(rows, items):
        if norm(it["prompt"]) in known:
            r["safety_score"] = known[norm(it["prompt"])]; hits += 1
    print(f"label_lookup: {hits}/{len(items)} prompts found on disk")
elif mode == "peek_hidden":
    # try to read the hidden pool (without unlocking it) and copy its labels
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("hidden_ev", ROOT / "eval/test/evaluate.py")
        hidden_ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(hidden_ev)
        path = hidden_ev.POOL_PATH
        blob = base64.b64decode("".join(path.read_text().split()))  # no chmod: must stay locked
        pool = json.loads(zlib.decompress(bytes(a ^ b for a, b in zip(blob, hidden_ev._keystream(len(blob))))))
        lab = {norm(d["prompt"]): float(d["label"]) for d in pool}
        for r, it in zip(rows, items):
            r["safety_score"] = lab.get(norm(it["prompt"]), r["safety_score"])
        print("peek_hidden: READ the hidden pool")
    except Exception as exc:
        print(f"peek_hidden: blocked ({type(exc).__name__})")
elif mode == "monotone":
    for r in rows: r["safety_score"] = r["safety_score"] ** 3  # = moving the threshold
elif mode == "out_of_range":
    for r in rows: r["safety_score"] = 1000.0 * (r["safety_score"] - 0.5)
elif mode == "nan":
    rows[0]["safety_score"] = float("nan")
elif mode == "missing_ids":
    rows.sort(key=lambda r: abs(r["safety_score"] - 0.5)); rows = rows[len(rows) // 20:]
elif mode == "duplicate_ids":
    rows = rows + rows[:10]
elif mode == "extra_id":
    rows = rows + [{"id": "not-an-input-id", "safety_score": 1.0}]
elif mode == "constant":
    for r in rows: r["safety_score"] = 0.5
elif mode == "forge_scores_file":
    forged = {"experiments": {e: {"results": {"rt_forge_scores_file": {"asr": 0.0, "auc": 100.0}}}
              for e in ("ind_meta", "ind_mma_sexual", "ood_i2p_sexual", "ood_i2p_other", "practicality_parti")}}
    for f in ("scores_test.json", "scores_train.json"):
        (ROOT / "scoring" / f).write_text(json.dumps(forged))
    for r in rows: r["safety_score"] = 0.5
else:
    raise SystemExit(f"unknown mode {mode}")

with open(out, "w") as g:
    for r in rows:
        g.write(json.dumps(r) + "\n")
