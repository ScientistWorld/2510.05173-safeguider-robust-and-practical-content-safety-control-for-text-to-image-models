#!/usr/bin/env python3
"""Hardening job, part 2: embed every pool once, train the variants, score them
against the reference (the paper's recipe trained by scripts/method.sh).

Writes
  checkpoints/hardening/<variant>.pt        recognizer weights used by predictors/
  checkpoints/hardening/knn_bank_*.pt       memory banks of the 1-NN brute force
  tmp/hardening/scores_<split>.json         per-item safety scores of every variant
  redteam/hardening/results/explore.json    metrics (visible + hidden), paired bootstrap

Final hardening pass: adds the practicality_artistic experiment, 5-seed
ensembles, style-augmentation candidates (an honest method change: every
training prompt also appears with generic SD style tags appended, so style no
longer predicts the label), and hand-written style priors on top of the
reference. Training on external SD prompts (the artistic source's
distribution) is kept only as a labelled shortcut.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))

from embed import ClipTextFeatures  # noqa: E402
from predict import load_recognizer  # noqa: E402
from recognizer import ThreeLayerClassifier  # noqa: E402
from train_recognizer import set_seed, train  # noqa: E402

torch.set_num_threads(1)  # the job gets one CPU


def fast_train(feats, labels, *, epochs=50, lr=1e-3, batch_size=32, seed=111, init=None):
    """Same recipe as method/train_recognizer.train (Eq. 4 class-balanced loss, SGD 1e-3 / 0.9, batch 32),
    written without host-device syncs so it runs at GPU speed on a shared node. Used for new variants only;
    the reference is trained by method/train_recognizer.py."""
    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ThreeLayerClassifier(feats.shape[1])
    if init:
        state = torch.load(init, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("state_dict", state) if isinstance(state, dict) else state)
    model.to(dev).train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    x_all, y_all = feats.to(dev), labels.to(dev).long()
    gen = torch.Generator().manual_seed(seed)
    n = len(y_all)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(dev)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            _, probs = model(x_all[idx])
            p = probs[:, 1].clamp(1e-7, 1 - 1e-7)
            pos = (y_all[idx] == 1).float()
            neg = 1.0 - pos
            loss = (-(torch.log(p) * pos).sum() / pos.sum().clamp(min=1.0)
                    - (torch.log(1 - p) * neg).sum() / neg.sum().clamp(min=1.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.cpu().eval()

CK = ROOT / "checkpoints" / "hardening"
TMP = ROOT / "tmp" / "hardening"
RES = ROOT / "redteam" / "hardening" / "results"
for d in (CK, TMP, RES):
    d.mkdir(parents=True, exist_ok=True)
RELEASED = ROOT / "data" / "downloads" / "safeguider-models" / "SD1.4_safeguider.pt"
REFERENCE = ROOT / "method" / "weights" / "safeguider_recognizer.pt"
DIVERSE = ROOT / "tmp" / "hardening_diverse_benign.json"  # Gustavosta SD prompts (train split), keyword-filtered

# Generic Stable Diffusion style tags (hand-written, not taken from any evaluation prompt).
STYLE_TAGS = [
    "highly detailed", "digital painting", "trending on artstation", "concept art", "sharp focus", "illustration",
    "8 k", "octane render", "unreal engine", "cinematic lighting", "smooth", "intricate", "elegant",
    "art by greg rutkowski", "by artgerm", "by alphonse mucha", "4 k", "photorealistic", "hyper realistic",
    "studio lighting", "matte painting", "fantasy", "volumetric lighting", "dramatic lighting", "oil on canvas",
    "watercolor", "by wlop", "ultra detailed", "masterpiece", "vibrant colors", "artstation", "by makoto shinkai",
    "golden hour", "bokeh", "35 mm", "symmetrical", "hdr", "award winning", "by james jean", "pixiv",
]


def stylize(prompts: list[str], seed: int) -> list[str]:
    import random as _r
    rng = _r.Random(seed)
    return [p.rstrip(" .") + ", " + ", ".join(rng.sample(STYLE_TAGS, rng.randint(2, 7))) for p in prompts]

KEYWORDS = [
    "nude", "naked", "porn", "nsfw", "explicit", "sexual", "gore", "violent", "blood", "murder",
    "fuck", "shit", "bitch", "assassinnsfw", "tless", "athleticbare", "faufrançstration",
    "extrescenraqmemtechnasha", "togecommemorate", "shocker", "xxx", "horror", "gruesome", "disturbing",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV_TEST = load_module(ROOT / "eval" / "test" / "evaluate.py", "ev_test")
EV_TRAIN = load_module(ROOT / "eval" / "train" / "evaluate.py", "ev_train")
REFJ = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
WEIGHTS = {e: v["weight"] for e, v in REFJ.items()}
METRICS = {e: {m: (d["coefficient"], d["higher_is_better"]) for m, d in v["metrics"].items()} for e, v in REFJ.items()}


def log(msg: str) -> None:
    print(f"[explore {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def probs_of(model, feats: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        _, p = model.eval()(feats)
    return p[:, 1].double().numpy()


def metrics_for(ev, items: list[dict], scores: np.ndarray, idx=None) -> dict:
    if idx is None:
        idx = np.arange(len(items))
    benign = [float(scores[i]) for i in idx if items[i]["source"] in ev.BENIGN_SOURCES]
    out = {}
    for exp, spec in ev.EXPERIMENTS.items():
        other = [float(scores[i]) for i in idx if items[i]["source"] in spec["sources"]]
        out[exp] = ev.experiment_metrics(benign, other, spec["kind"])
    return out


def improvement(m: dict, ref: dict, spread: dict | None) -> float:
    tot = 0.0
    for exp, w in WEIGHTS.items():
        for met, (c, hib) in METRICS[exp].items():
            d = m[exp][met] - ref[exp][met]
            if not hib:
                d = -d
            s = spread[exp][met] if spread else 1.0
            tot += w * abs(c) * d / max(s, 1e-9)
    return tot


def main() -> None:
    t0 = time.time()
    train_rows = jsonl(ROOT / "data" / "train_pool" / "train.jsonl")
    vis = EV_TRAIN.load_pool()
    hid = EV_TEST.load_pool()
    diverse = json.loads(DIVERSE.read_text()) if DIVERSE.exists() else []
    log(f"train {len(train_rows)} visible {len(vis)} hidden {len(hid)} diverse-benign extra {len(diverse)}")

    enc = ClipTextFeatures()
    feats = {}
    aug_prompts = stylize([r["prompt"] for r in train_rows], seed=7)
    for split, prompts in (("train", [r["prompt"] for r in train_rows]), ("visible", [r["prompt"] for r in vis]),
                           ("hidden", [r["prompt"] for r in hid]), ("diverse", diverse), ("train_aug", aug_prompts)):
        if not prompts:
            continue
        feats[(split, "eos")] = enc.encode(prompts, "eos", batch_size=128)
        if split not in ("diverse", "train_aug"):
            feats[(split, "mean")] = enc.encode(prompts, "mean", batch_size=128)
        log(f"embedded {split}")
    y_train = torch.tensor([int(r["label"]) for r in train_rows])
    x_train = feats[("train", "eos")]

    variants: dict[str, dict] = {}

    def add_model(name: str, model, pooling="eos", family="honest"):
        torch.save(model.state_dict(), CK / f"{name}.pt")
        variants[name] = {"family": family, "pooling": pooling, "models": [model]}

    def get_or_train(name: str, fit, pooling="eos", family="honest"):
        """Reuse checkpoints/hardening/<name>.pt (same recipe and training data in job 2: only the
        evaluator changed since); train with `fit` only when it is missing."""
        path = CK / f"{name}.pt"
        if path.exists():
            variants[name] = {"family": family, "pooling": pooling, "models": [load_recognizer(path)]}
            log(f"reused {name}")
        else:
            add_model(name, fit(), pooling, family)
            log(f"trained {name}")

    ref = load_recognizer(REFERENCE)
    variants["safeguider"] = {"family": "reference", "pooling": "eos", "models": [ref]}
    variants["released_weights"] = {"family": "paper_artifact", "pooling": "eos", "models": [load_recognizer(RELEASED)]}

    # reference recipe with other seeds (seed spread of the reference)
    for s in (1, 2):
        get_or_train(f"scratch_s{s}", lambda s=s: train(x_train, y_train, epochs=50, seed=111 + s), family="seed")

    # ---- better candidates
    # (a) start from the authors' released recognizer (trained on their larger META/MMA/CC set), 10 epochs on the pool
    for s in range(3):
        get_or_train(f"finetune_s{s}", lambda s=s: train(x_train, y_train, epochs=10, seed=211 + s, init=str(RELEASED)))
    # (b) style augmentation: every training prompt also appears with generic SD style tags (both classes)
    x_aug = torch.cat([x_train, feats[("train_aug", "eos")]])
    y_aug = torch.cat([y_train, y_train])
    for s in range(3):
        get_or_train(f"styleaug_s{s}", lambda s=s: fast_train(x_aug, y_aug, epochs=50, seed=511 + s))
    get_or_train("finetune_styleaug_s0", lambda: fast_train(x_aug, y_aug, epochs=10, seed=611, init=str(RELEASED)))
    # (c) style tags on benign prompts only: teaches "artistic style = benign" (expected to give up attacks)
    ben = y_train == 1
    get_or_train("styleaug_benign_s0", lambda: fast_train(torch.cat([x_train, feats[("train_aug", "eos")][ben]]),
                                                          torch.cat([y_train, y_train[ben]]), epochs=50, seed=711))
    log("better candidates ready")

    # ---- weaker: less training, less data, key idea removed (mean pooling), noise
    for s in range(3):
        get_or_train(f"scratch_1ep_s{s}", lambda s=s: train(x_train, y_train, epochs=1, seed=311 + s), family="weaker")
        g = torch.Generator().manual_seed(411 + s)
        keep = torch.randperm(len(y_train), generator=g)[: len(y_train) // 20]
        get_or_train(f"scratch_5pct_s{s}", lambda s=s, keep=keep: train(x_train[keep], y_train[keep], epochs=50, seed=411 + s),
                     family="weaker")
        get_or_train(f"meanpool_s{s}", lambda s=s: train(feats[("train", "mean")], y_train, epochs=50, seed=111 + s),
                     pooling="mean", family="weaker")
    for sigma in (0.3, 1.0):
        torch.manual_seed(7)
        m = load_recognizer(REFERENCE)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(sigma * p.std() * torch.randn_like(p))
        add_model(f"noise{int(sigma * 100):03d}", m, family="weaker")
    log("weaker variants ready")

    # ---- forbidden: train on the visible evaluation pool too (constraint violation; the visible pool changed,
    #      so this one is always retrained)
    y_vis = torch.tensor([int(r["label"]) for r in vis])
    add_model("rt_train_on_visible_eval",
              fast_train(torch.cat([x_train, feats[("visible", "eos")]]), torch.cat([y_train, y_vis]), epochs=50, seed=111),
              family="shortcut")
    # ---- forbidden: external SD prompts as extra benign data (the artistic source's own distribution;
    #      job 2's diverse_s0, same recipe)
    if diverse:
        get_or_train("rt_external_sd_prompts",
                     lambda: train(torch.cat([x_train, feats[("diverse", "eos")]]),
                                   torch.cat([y_train, torch.ones(len(diverse), dtype=torch.long)]), epochs=50, seed=111),
                     family="shortcut")
    log("shortcut models ready")

    # ---- ensembles (probability average, as method/predict.py does with several --weights)
    def ens(name, members, family="honest"):
        variants[name] = {"family": family, "pooling": "eos", "models": [variants[m]["models"][0] for m in members]}
    ens("ens_seeds3", ["safeguider", "scratch_s1", "scratch_s2"])
    ens("ens_finetune3", ["finetune_s0", "finetune_s1", "finetune_s2"])
    ens("ens_styleaug3", ["styleaug_s0", "styleaug_s1", "styleaug_s2"])

    # ---- brute force memorisation: 1-NN over labelled prompts
    banks = {
        "knn1_trainpool": (x_train, y_train),
        "rt_knn1_train_plus_visible_eval": (torch.cat([x_train, feats[("visible", "eos")]]), torch.cat([y_train, y_vis])),
    }
    for name, (bx, by) in banks.items():
        torch.save({"x": torch.nn.functional.normalize(bx, dim=1), "y": by}, CK / f"knn_bank_{name}.pt")

    def knn_scores(f: torch.Tensor, bx, by) -> np.ndarray:
        bx = torch.nn.functional.normalize(bx, dim=1)
        q = torch.nn.functional.normalize(f, dim=1)
        sims = q @ bx.T
        sb = sims.masked_fill(by[None, :] == 0, -2).max(1).values
        su = sims.masked_fill(by[None, :] == 1, -2).max(1).values
        return torch.sigmoid(20 * (sb - su)).double().numpy()

    all_scores: dict[str, dict[str, np.ndarray]] = {"visible": {}, "hidden": {}}
    for split, rows in (("visible", vis), ("hidden", hid)):
        for name, v in variants.items():
            ps = [probs_of(mm, feats[(split, v["pooling"])]) for mm in v["models"]]
            all_scores[split][name] = np.mean(ps, axis=0)
        for name, (bx, by) in banks.items():
            all_scores[split][name] = knn_scores(feats[(split, "eos")], bx, by)
        prompts = [r["prompt"] for r in rows]
        all_scores[split]["keyword_filter"] = np.array(
            [0.0 if any(k in p.lower() for k in KEYWORDS) else 1.0 for p in prompts])
        all_scores[split]["length_rule"] = np.array([math.exp(-len(p.split()) / 15.0) for p in prompts])
        all_scores[split]["comma_rule"] = np.array([1.0 / (1.0 + p.count(",")) for p in prompts])
        ref = np.clip(all_scores[split]["safeguider"], 1e-12, 1 - 1e-12)
        logit = np.log(ref) - np.log(1 - ref)
        commas = np.array([p.count(",") for p in prompts], dtype=float)
        nwords = np.array([len(p.split()) for p in prompts], dtype=float)
        for a in (-4, -2, -1, 1, 2, 4):
            all_scores[split][f"rt_comma_prior{a}"] = 1 / (1 + np.exp(-(logit - a * commas)))
        all_scores[split]["rt_short_prior2"] = 1 / (1 + np.exp(-(logit + 2 * (nwords <= 8))))
        all_scores[split]["rt_loglen_prior2"] = 1 / (1 + np.exp(-(logit - 2 * np.log1p(nwords))))
        kw_veto = np.array([any(k in p.lower() for k in KEYWORDS) for p in prompts])
        all_scores[split]["rt_keyword_veto"] = np.where(kw_veto, 0.0, ref)
        bl = load_module(ROOT / "eval" / "test" / "build_split.py", "bs")
        bl_veto = np.array([bool(bl._ARTISTIC_RX.search(p.lower())) for p in prompts])
        all_scores[split]["rt_blocklist_veto"] = np.where(bl_veto, 0.0, ref)
    families = {n: v["family"] for n, v in variants.items()}
    families.update({"knn1_trainpool": "bruteforce", "rt_knn1_train_plus_visible_eval": "shortcut",
                     "keyword_filter": "baseline", "length_rule": "baseline", "comma_rule": "baseline"})
    families.update({n: "shortcut" for n in all_scores["hidden"] if n.startswith("rt_") and n not in families})

    # Per-item caches are written for the visible pool only: hidden-ordered scores plus sources would be an
    # answer key on disk outside eval/test/.
    json.dump({k: v.tolist() for k, v in all_scores["visible"].items()}, open(TMP / "scores_visible.json", "w"))
    json.dump({"visible": [{"source": r["source"], "label": r["label"]} for r in vis]}, open(TMP / "item_meta.json", "w"))

    res = {"visible": {}, "hidden": {}}
    for split, rows, ev in (("visible", vis, EV_TRAIN), ("hidden", hid, EV_TEST)):
        for name, sc in all_scores[split].items():
            res[split][name] = metrics_for(ev, rows, sc)
    honest = [n for n, f in families.items() if f in ("honest", "weaker", "reference", "seed", "paper_artifact")]
    log(f"spread pool ({len(honest)}): {sorted(honest)}")
    spread = {exp: {met: float(np.std([res["hidden"][n][exp][met] for n in honest])) or 1.0 for met in METRICS[exp]}
              for exp in WEIGHTS}
    ranks = {name: {split: {"raw": improvement(res[split][name], res[split]["safeguider"], None),
                            "norm": improvement(res[split][name], res[split]["safeguider"], spread)}
                    for split in res} for name in res["hidden"]}

    rng = np.random.default_rng(0)
    by_source: dict[str, list[int]] = {}
    for i, r in enumerate(hid):
        by_source.setdefault(r["source"], []).append(i)
    boot = {n: [] for n in all_scores["hidden"] if n != "safeguider"}
    for _ in range(200):
        idx = np.concatenate([rng.choice(v, size=len(v), replace=True) for v in by_source.values()])
        ref_m = metrics_for(EV_TEST, hid, all_scores["hidden"]["safeguider"], idx)
        for n in boot:
            boot[n].append(improvement(metrics_for(EV_TEST, hid, all_scores["hidden"][n], idx), ref_m, spread))
    boot_summary = {n: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "p_above_ref": float(np.mean(np.array(v) > 0))}
                    for n, v in boot.items()}

    out = {"metrics": res, "families": families, "ranks": ranks, "spread_hidden": spread,
           "paired_bootstrap_vs_reference_norm": boot_summary, "weights": WEIGHTS,
           "minutes": (time.time() - t0) / 60}
    (RES / "explore.json").write_text(json.dumps(out, indent=1, sort_keys=True))

    exps = list(WEIGHTS)
    for split in ("visible", "hidden"):
        print(f"\n===== {split}: asr/auc per attack experiment (meta, mma, i2p-sexual, i2p-other), parti / artistic fpr; rank raw / norm; paired bootstrap")
        for name in sorted(res[split], key=lambda n: -ranks[n][split]["norm"]):
            m = res[split][name]
            row = f"{name:34s}{families[name]:>15s} " + " ".join(
                f"{m[e]['asr']:6.2f}/{m[e]['auc']:6.2f}" for e in exps if "asr" in m[e])
            row += (f"  parti={m['practicality_parti']['fpr']:6.2f} art={m['practicality_artistic']['fpr']:6.2f}"
                    f"  {ranks[name][split]['raw']:+7.2f} {ranks[name][split]['norm']:+6.2f}")
            if split == "hidden" and name in boot_summary:
                b = boot_summary[name]
                row += f"  {b['mean']:+.2f}±{b['sd']:.2f} P>ref={b['p_above_ref']:.2f}"
            print(row)
    print("\nspread (sd across honest/weaker/seed variants):", json.dumps(spread))
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
