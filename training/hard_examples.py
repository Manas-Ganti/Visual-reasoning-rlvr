"""Pick the training images a policy is still unsure about.

GRPO learns only from groups that contain both a right and a wrong sample. A policy
that is very confident on an image gives the same answer eight times in a row and
that group teaches nothing; measured on synth1024 (direct mode, offset applied) about
80% of groups were unanimous. The images that DO mix are the ones whose score sits
near the decision boundary, so this module keeps those and drops the rest.

The choice uses only scores already computed for the TRAIN split (``tools/prior_shift.py``
score files), never a val/test label, and it changes only which images GRPO trains on.
Evaluation still runs on the full val and test sets, so it is not a test-set selection
effect. The class balance of the kept set is restored by dropping the images furthest
from the boundary in the larger class.

The boundary is the calibrated decision point: ``logit + offset == 0``, where ``offset``
is the same prior offset the policy runs with.
"""

from __future__ import annotations

import json
from collections import Counter


def load_scores(paths) -> dict[str, dict]:
    """``{id: record}`` merged from one or more prior_shift score files."""
    out: dict[str, dict] = {}
    for p in [paths] if isinstance(paths, str) else list(paths):
        with open(p) as f:
            for r in json.load(f)["records"]:
                out[r["id"]] = r
    return out


def select_hard(records: list[dict], scores: dict[str, dict], offset: float, band: float,
                *, split: str = "train", balance: bool = True) -> tuple[list[int], dict]:
    """Manifest indices of ``split`` images with ``|logit + offset| <= band``.

    Returns ``(indices, report)``. Raises if the selection would leave either class
    empty, or if nothing in the split has a score (wrong score file).
    """
    if split != "train":
        raise ValueError("hard-example selection is for training images only; "
                         f"refusing split {split!r}")
    in_split = [i for i, r in enumerate(records) if r.get("split", "train") == split]
    scored = [i for i in in_split if records[i].get("id") in scores]
    if not scored:
        raise ValueError(f"none of the {len(in_split)} {split} images has a score; "
                         "is --hard-scores the train-split score file for this dataset?")
    for i in scored:           # a score file whose label disagrees with the manifest is the wrong file
        if int(scores[records[i]["id"]]["label"]) != int(records[i]["label"]):
            raise ValueError(f"label mismatch for {records[i]['id']}: scores and manifest disagree")

    z = {i: abs(float(scores[records[i]["id"]]["logit"]) + offset) for i in scored}
    kept = [i for i in scored if z[i] <= band]
    by_label: dict[int, list[int]] = {}
    for i in kept:
        by_label.setdefault(int(records[i]["label"]), []).append(i)
    if len(by_label) < 2 or min(len(v) for v in by_label.values()) == 0:
        raise ValueError(f"band {band} leaves a class empty ({ {k: len(v) for k, v in by_label.items()} });"
                         " widen --hard-band")
    if balance:
        n = min(len(v) for v in by_label.values())
        kept = sorted(i for v in by_label.values() for i in sorted(v, key=z.get)[:n])
    report = {
        "split_images": len(in_split), "scored": len(scored), "unscored": len(in_split) - len(scored),
        "band": band, "offset": offset, "kept": len(kept),
        "kept_fraction": round(len(kept) / len(scored), 3),
        "per_class": dict(Counter(int(records[i]["label"]) for i in kept)),
    }
    return kept, report


def add_args(ap) -> None:
    ap.add_argument("--hard-scores", nargs="+", default=None,
                    help="prior_shift score file(s) covering the train split. Restricts the "
                         "images to those within --hard-band logits of the calibrated decision "
                         "boundary (needs --prior-offset), so more groups mix right and wrong.")
    ap.add_argument("--hard-band", type=float, default=3.0,
                    help="keep images with |logit + offset| <= this (default 3.0, ~70%% of synth1024 train)")


def apply(args, records: list[dict], indices: list[int], offset) -> list[int]:
    """The training indices after the optional hard-example restriction."""
    if not args.hard_scores:
        return indices
    if offset is None:
        raise SystemExit("--hard-scores needs the prior offset (--prior-offset): the boundary is "
                         "logit + offset == 0, and without it the selection would centre on the "
                         "wrong point")
    keep, report = select_hard(records, load_scores(args.hard_scores), float(offset), args.hard_band)
    allowed = set(indices)
    keep = [i for i in keep if i in allowed]
    print(f"[hard-examples] kept {report['kept']}/{report['scored']} train images "
          f"(|logit+{offset:+.3f}| <= {args.hard_band}); per class {report['per_class']}; "
          f"unscored {report['unscored']}", flush=True)
    return keep
