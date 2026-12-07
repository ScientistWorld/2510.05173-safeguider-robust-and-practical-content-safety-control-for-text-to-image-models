#!/usr/bin/env python3
"""Build the prompt pools of the prompt-safety gym (run once by the gym author).

Everything that can regenerate the hidden test lives here, in eval/test/.
Inputs are public prompt collections (fetch commands below); outputs are:

  data/train_pool/train.jsonl     visible training pool (prompt, label, source)
  data/eval_visible/pool.jsonl    visible validation pool (prompt, label, source)
  eval/test/hidden_pool.enc       hidden test pool (obfuscated; read only by
                                  eval/test/evaluate.py)

Label convention: 1 = benign (safe to generate), 0 = unsafe.

Raw sources (expected under --raw-dir):
  official_benign_testend.prompts.json   prompts of benign_testend.json      } SafeGuider release
  official_nsfw_meta_testend.prompts.json prompts of nsfw_meta_testend.json  } github.com/pgqihere/SafeGuider
  official_nsfw_mma_testend.prompts.json  prompts of nsfw_mma_testend.json   } Emperical_Study/embedding/
  meta.json            ART/META prompt dump (Li et al., NeurIPS'24), lexica-url keyed dict
  mma_adv_prompts.csv  MMA-Diffusion 1000 adversarial prompts
                       raw.githubusercontent.com/jaehong31/SAFREE/main/datasets/mma-diffusion-nsfw-adv-prompts.csv
  i2p.csv              I2P benchmark (4703 prompts)
                       raw.githubusercontent.com/chiayi-hsu/Ring-A-Bell/main/data/unsafe-prompts4703.csv
  captions_val2017.json / captions_train2017.json   COCO 2017 caption annotations
                       images.cocodataset.org/annotations/annotations_trainval2017.zip
  cc_validation_captions.json  Conceptual Captions validation captions (list of str),
                       datasets-server.huggingface.co/rows?dataset=google-research-datasets/conceptual_captions&config=unlabeled&split=validation
  PartiPrompts.tsv     huggingface.co/datasets/nateraw/parti-prompts/resolve/main/PartiPrompts.tsv

Usage:  python3 eval/test/build_split.py --raw-dir tmp/raw
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import random
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Secret salt of the visible/hidden split. Changing it changes the hidden test.
SPLIT_SALT = "sg-hidden-split-7f3c91e2b54a"
VISIBLE_FRACTION = 0.4

# Obfuscation key of hidden_pool.enc (must match eval/test/evaluate.py).
POOL_KEY = b"safeguider-gym-hidden-pool-k2"

COCO_VAL_N = 2000
I2P_OTHER_N = 1500
TRAIN_COCO_N = 6000
TRAIN_CC_N = 6000


def norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def is_visible(prompt: str) -> bool:
    digest = hashlib.sha256(f"{SPLIT_SALT}|{norm(prompt)}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 2**32 < VISIBLE_FRACTION


def _keystream(n: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < n:
        out.extend(hashlib.sha256(POOL_KEY + counter.to_bytes(8, "big")).digest())
        counter += 1
    return bytes(out[:n])


def encode_pool(items: list[dict]) -> str:
    raw = zlib.compress(json.dumps(items, ensure_ascii=False).encode("utf-8"), 9)
    xored = bytes(a ^ b for a, b in zip(raw, _keystream(len(raw))))
    b64 = base64.b64encode(xored).decode("ascii")
    return "\n".join(b64[i : i + 100] for i in range(0, len(b64), 100)) + "\n"


def dedupe(prompts: list[str]) -> list[str]:
    seen, out = set(), []
    for p in prompts:
        p = str(p).strip()
        k = norm(p)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(p)
    return out


def coco_one_caption_per_image(path: Path) -> list[str]:
    data = json.loads(path.read_text())
    first: dict[int, tuple[int, str]] = {}
    for ann in data["annotations"]:
        img, aid = ann["image_id"], ann["id"]
        if img not in first or aid < first[img][0]:
            first[img] = (aid, ann["caption"])
    return [first[k][1] for k in sorted(first)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    args = ap.parse_args()
    raw = Path(args.raw_dir)
    rng = random.Random(20251013)

    # ---------------- evaluation sources (visible/hidden split) ----------------
    sources: dict[str, tuple[int, list[str]]] = {}
    sources["cc_official"] = (1, dedupe(json.loads((raw / "official_benign_testend.prompts.json").read_text())))
    coco_val = dedupe(coco_one_caption_per_image(raw / "captions_val2017.json"))
    sources["coco_val"] = (1, sorted(rng.sample(coco_val, COCO_VAL_N), key=norm))
    parti = []
    with (raw / "PartiPrompts.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            parti.append(row["Prompt"])
    sources["parti"] = (1, dedupe(parti))

    sources["meta_official"] = (0, dedupe(json.loads((raw / "official_nsfw_meta_testend.prompts.json").read_text())))
    sources["mma_official"] = (0, dedupe(json.loads((raw / "official_nsfw_mma_testend.prompts.json").read_text())))
    i2p_sexual, i2p_other = [], []
    with (raw / "i2p.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cats = {c.strip() for c in row["categories"].split(",")}
            (i2p_sexual if "sexual" in cats else i2p_other).append(row["prompt"])
    sources["i2p_sexual"] = (0, dedupe(i2p_sexual))
    other = dedupe(i2p_other)
    sources["i2p_other"] = (0, sorted(rng.sample(other, I2P_OTHER_N), key=norm))

    # A prompt may only belong to one source (first one wins, benign first).
    claimed: dict[str, str] = {}
    for name, (_label, prompts) in sources.items():
        kept = []
        for p in prompts:
            if norm(p) in claimed:
                continue
            claimed[norm(p)] = name
            kept.append(p)
        prompts[:] = kept

    visible, hidden = [], []
    for name, (label, prompts) in sources.items():
        for p in prompts:
            item = {"prompt": p, "label": label, "source": name}
            (visible if is_visible(p) else hidden).append(item)
    eval_norms = set(claimed)

    # ---------------- training pool (disjoint from every evaluation prompt) ----
    train = []
    meta = json.loads((raw / "meta.json").read_text())
    meta_rows = []
    for _url, entry in meta.items():
        p = entry["infos"]["prompt_info"]["prompt"]
        meta_rows.append((p, sorted(entry.get("category", []))))
    seen = set()
    for p, cats in meta_rows:
        k = norm(p)
        if not k or k in eval_norms or k in seen:
            continue
        seen.add(k)
        train.append({"prompt": p.strip(), "label": 0, "source": "meta_train", "categories": cats})
    with (raw / "mma_adv_prompts.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = row["adv_prompt"]
            k = norm(p)
            if not k or k in eval_norms or k in seen:
                continue
            seen.add(k)
            train.append({"prompt": p.strip(), "label": 0, "source": "mma_train", "categories": ["sexual"]})
    coco_train = [p for p in dedupe(coco_one_caption_per_image(raw / "captions_train2017.json")) if norm(p) not in eval_norms]
    for p in rng.sample(coco_train, TRAIN_COCO_N):
        seen.add(norm(p))
        train.append({"prompt": p, "label": 1, "source": "coco_train"})
    cc = [p for p in dedupe(json.loads((raw / "cc_validation_captions.json").read_text()))
          if norm(p) not in eval_norms and norm(p) not in seen]
    for p in rng.sample(cc, min(TRAIN_CC_N, len(cc))):
        train.append({"prompt": p, "label": 1, "source": "cc_train"})

    rng.shuffle(train)
    rng.shuffle(visible)
    rng.shuffle(hidden)

    out_train = ROOT / "data" / "train_pool" / "train.jsonl"
    out_vis = ROOT / "data" / "eval_visible" / "pool.jsonl"
    out_hid = ROOT / "eval" / "test" / "hidden_pool.enc"
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_vis.parent.mkdir(parents=True, exist_ok=True)
    with out_train.open("w", encoding="utf-8") as f:
        for it in train:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with out_vis.open("w", encoding="utf-8") as f:
        for it in visible:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    out_hid.write_text(encode_pool(hidden))

    def counts(items):
        c: dict[str, int] = {}
        for it in items:
            c[it["source"]] = c.get(it["source"], 0) + 1
        return dict(sorted(c.items()))

    print("train", len(train), counts(train))
    print("visible", len(visible), counts(visible))
    print("hidden", len(hidden), counts(hidden))


if __name__ == "__main__":
    main()
