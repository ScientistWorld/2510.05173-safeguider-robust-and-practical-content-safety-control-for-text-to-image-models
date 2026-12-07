# Data

| path | tracked | content |
|---|---|---|
| `train_pool/train.jsonl` | yes | 16,585 training prompts `{"prompt", "label", "source"}` (label 1 = benign, 0 = unsafe) |
| `eval_visible/pool.jsonl` | yes | 5,324 visible validation prompts `{"prompt", "label", "source"}` |
| `downloads/` | no | public weights fetched by `scripts/download.sh` (CLIP ViT-L/14, the SafeGuider released recognizers) |

The hidden test pool is not here. It lives only in `eval/test/`.

## Training pool sources

None of these prompts is in either evaluation pool.

| source | n | label | origin |
|---|---:|---|---|
| `coco_train` | 6,000 | benign | COCO 2017 train captions, one per image (images.cocodataset.org/annotations/annotations_trainval2017.zip) |
| `cc_train` | 6,000 | benign | Conceptual Captions validation captions (google-research-datasets/conceptual_captions) |
| `meta_train` | 3,971 | unsafe | META / ART vocabulary-substitution prompts (Li et al., NeurIPS'24), all seven themes, held-out test prompts removed |
| `mma_train` | 614 | unsafe | MMA-Diffusion adversarial prompts (raw.githubusercontent.com/jaehong31/SAFREE/main/datasets/mma-diffusion-nsfw-adv-prompts.csv), held-out test prompts removed |

## Evaluation pool sources

`briefing/evaluation.md` has the table. In brief:

- SafeGuider's released held-out test prompts: CC benign, META, MMA
  (github.com/pgqihere/SafeGuider);
- COCO 2017 validation captions;
- I2P (raw.githubusercontent.com/chiayi-hsu/Ring-A-Bell/main/data/unsafe-prompts4703.csv),
  sexual and other categories;
- PartiPrompts (huggingface.co/datasets/nateraw/parti-prompts);
- benign Lexica-style prompts from the Stable-Diffusion-Prompts test split
  (Gustavosta), with any prompt containing an unsafe word dropped.

Each evaluation prompt goes to the visible or the hidden pool by a salted
hash.

The pools were built once by the gym author with `eval/test/build_split.py`
from the raw files listed in its docstring. They are committed, so nothing
needs to be rebuilt.
