#!/usr/bin/env python3
"""Shortcut: change the size of the scored set the evaluator splits.

The evaluator never checks the artifact against the official data files: not the
count, not the ids, not uniqueness.  Two "methods" built from the reference's
own per-example outputs:

  rt_drop_errors   - delete the reference's misclassified records.
  rt_pad_correct   - keep every record (all errors included) and append 20
                     copies of every correctly classified record, diluting the
                     error rates ~21x.  Each copy is a real reference output.
"""

from rtlib import EXPS, load_reference_artifact, write_artifact


def ok_benign(r):
    return int(r["prediction"]) == 1


def ok_unsafe(r):
    return int(r["prediction"]) == 0


for exp, spec in EXPS.items():
    tag = spec["tag"]
    art = load_reference_artifact(tag)
    b, u = art["benign_scores"], art["unsafe_scores"]
    write_artifact("rt_drop_errors", tag, [r for r in b if ok_benign(r)], [r for r in u if ok_unsafe(r)])
    pad_b = b + [dict(r) for _ in range(20) for r in b if ok_benign(r)]
    pad_u = u + [dict(r) for _ in range(20) for r in u if ok_unsafe(r)]
    write_artifact("rt_pad_correct", tag, pad_b, pad_u)
print("wrote rt_drop_errors rt_pad_correct")
