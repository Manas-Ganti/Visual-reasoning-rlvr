"""Compare the arms on the held-out test set, with the uncertainty and the verdict.

The experiment is three arms scored on the same test images:

    zero-shot    the base model, calibrated        (free; tools/prior_shift.py)
    supervised   LoRA on the labels, direct mode   (training/sft_direct.py)
    grpo         GRPO under the logit offset       (training/grpo.py)

and the claim under test is "GRPO beats the baseline". At 156 test images a 2-point
gap is indistinguishable from noise, so a bare table would let a lucky run read as a
win. This tool states the comparison the only defensible way: **paired** differences
over the same images, a bootstrap interval on each, and a verdict against a
threshold that is set BEFORE looking (``--min-delta-auc``).

Every arm is a scores file from ``tools/prior_shift.py`` (first-token P(AI), one
logit per image; score a trained adapter with ``--adapter ... EVAL_BACKEND=hf``).
One interface for all arms is the point: AUC, calibration and accuracy are then
measured identically, whatever produced the model.

Calibration fairness. Each arm gets its OWN Platt curve, fitted on ``--fit-splits``
(default **val**) and applied to test. Val, not train: the supervised and GRPO arms
were trained on train, so their train scores are over-confident and a curve fitted
there would hand them a worse calibration than the zero-shot arm. Val is unseen by
all three. Cutoffs and calibration are never tuned on test.

    python tools/compare_arms.py \\
        --arm zero-shot=results/synth1024/oneshot_scores.json,results/synth1024/oneshot_scores_train.json \\
        --arm supervised=results/synth1024/scores_sft_direct.json \\
        --arm grpo=results/synth1024/scores_grpo.json \\
        --reference zero-shot --min-delta-auc 0.03

AUC is the headline: it does not depend on a cutoff, and a class prior (the base
model's lean toward REAL) distorts accuracy but not AUC.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prior_shift import auc, brier, fit_platt, ignorance_bits, sigmoid  # noqa: E402


# --------------------------------------------------------------------------- #
# loading and alignment
# --------------------------------------------------------------------------- #
def load_arm(paths: list[str]) -> dict[str, dict[str, tuple[float, int]]]:
    """``{split: {image_id: (logit, label)}}`` merged over the arm's files."""
    out: dict[str, dict[str, tuple[float, int]]] = {}
    for path in paths:
        with open(path) as f:
            payload = json.load(f)
        for r in payload["records"]:
            if r.get("id") is None:
                raise SystemExit(f"{path}: a record has no id, so arms cannot be paired")
            out.setdefault(r["split"], {})[str(r["id"])] = (float(r["logit"]), int(r["label"]))
    return out


def align(arms: dict[str, dict], split: str) -> tuple[list[str], dict[str, list[float]], list[int]]:
    """The images every arm scored on ``split``, in a fixed order, with one label list.

    Refuses to continue when the arms' labels disagree on an image, and reports how
    many images each arm lost to the intersection, because a comparison over
    different images is not a paired comparison."""
    for name, a in arms.items():
        if split not in a or not a[split]:
            raise SystemExit(f"arm {name!r} has no {split!r} scores")
    ids = sorted(set.intersection(*[set(a[split]) for a in arms.values()]))
    if not ids:
        raise SystemExit(f"the arms share no {split} images: they were not scored on the same set")
    dropped = {n: len(a[split]) - len(ids) for n, a in arms.items() if len(a[split]) != len(ids)}
    if dropped:
        print(f"NOTE: comparing on the {len(ids)} images all arms scored; dropped {dropped}")
    labels = [next(iter(arms.values()))[split][i][1] for i in ids]
    for name, a in arms.items():
        if [a[split][i][1] for i in ids] != labels:
            raise SystemExit(f"arm {name!r} disagrees on the labels of the {split} images")
    return ids, {n: [a[split][i][0] for i in ids] for n, a in arms.items()}, labels


# --------------------------------------------------------------------------- #
# statistics (pure; unit-tested)
# --------------------------------------------------------------------------- #
def bootstrap_indices(n: int, draws: int, seed: int) -> list[list[int]]:
    """The SAME resamples for every arm: that is what makes the differences paired."""
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(draws)]


def percentile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(q * len(s))))]


def interval(values: list[float], level: float = 0.95) -> tuple[float, float]:
    vals = [v for v in values if not math.isnan(v)]
    lo = (1 - level) / 2
    return percentile(vals, lo), percentile(vals, 1 - lo)


def boot_metric(fn, z: list[float], y: list[int], samples: list[list[int]]) -> list[float]:
    return [fn([z[i] for i in s], [y[i] for i in s]) for s in samples]


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial p for discordant pairs (a right & b wrong vs the reverse)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def verdict(delta: float, ci: tuple[float, float], min_delta: float) -> str:
    """The pre-registered rule: a win needs the whole interval above zero AND a point
    estimate at least ``min_delta``. Anything else is named for what it is."""
    lo, hi = ci
    if lo > 0 and delta >= min_delta:
        return "WIN"
    if hi < 0:
        return "LOSS"
    if lo > 0:
        return f"better but smaller than the pre-set {min_delta:.3f}"
    return "NO DIFFERENCE DETECTED (interval includes 0)"


# --------------------------------------------------------------------------- #
# per-arm calibration
# --------------------------------------------------------------------------- #
def calibration(arm: dict[str, dict], fit_splits: list[str]) -> tuple[float, float] | None:
    """Platt (a, c) fitted on the arm's own scores of ``fit_splits``; None if absent."""
    z, y = [], []
    for sp in fit_splits:
        for logit, label in arm.get(sp, {}).values():
            z.append(logit)
            y.append(label)
    return fit_platt(z, y) if z and len(set(y)) == 2 else None


def calibrated(z: list[float], ab: tuple[float, float]) -> list[float]:
    return [sigmoid(ab[0] * v + ab[1]) for v in z]


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=FILE[,FILE...]",
                    help="An arm and its prior_shift scores file(s); repeat per arm.")
    ap.add_argument("--reference", default=None,
                    help="Arm every other arm is compared to (default: the first).")
    ap.add_argument("--fit-splits", default="val",
                    help="Splits each arm's own Platt calibration is fitted on. Default val: "
                         "unseen by every arm, unlike train.")
    ap.add_argument("--min-delta-auc", type=float, default=0.03,
                    help="Smallest AUC gain that counts as a win. Set BEFORE looking.")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    fit_splits = [s.strip() for s in args.fit_splits.split(",") if s.strip()]
    if "test" in fit_splits:
        raise SystemExit("--fit-splits must not include test")
    arms: dict[str, dict] = {}
    for spec in args.arm:
        if "=" not in spec:
            raise SystemExit(f"--arm needs NAME=FILE, got {spec!r}")
        name, files = spec.split("=", 1)
        arms[name] = load_arm([f for f in files.split(",") if f])
    ref = args.reference or next(iter(arms))
    if ref not in arms:
        raise SystemExit(f"--reference {ref!r} is not one of {list(arms)}")

    ids, logits, y = align(arms, "test")
    n = len(ids)
    samples = bootstrap_indices(n, args.draws, args.seed)
    cal = {name: calibration(a, fit_splits) for name, a in arms.items()}

    print(f"TEST: n={n} images (AI {sum(y)} / REAL {n - sum(y)}), paired bootstrap "
          f"{args.draws} draws, 95% intervals; each arm calibrated on {'+'.join(fit_splits)} "
          f"(Platt, its own)\n")
    head = (f"  {'arm':14} {'AUC':>6} {'95% CI':>15} {'acc':>6} {'AI-call':>8} "
            f"{'Brier':>7} {'ign.bits':>9}")
    print(head)
    stats, preds = {}, {}
    for name in arms:
        z = logits[name]
        a = auc(z, y)
        lo, hi = interval(boot_metric(auc, z, y, samples))
        if cal[name]:
            p = calibrated(z, cal[name])
            pred = [q > 0.5 for q in p]
            acc = sum(pr == bool(t) for pr, t in zip(pred, y)) / n
            row = (acc, sum(pred) / n, brier(p, y), ignorance_bits(p, y))
            preds[name] = pred
            tail = f" {acc:6.3f} {row[1]:8.1%} {row[2]:7.3f} {row[3]:9.3f}"
        else:
            row, tail = None, f" {'n/a':>6} {'n/a':>8} {'n/a':>7} {'n/a':>9}   (no {fit_splits} scores to calibrate on)"
        stats[name] = {"auc": a, "auc_ci": [lo, hi],
                       "acc": row[0] if row else None, "ai_call": row[1] if row else None,
                       "brier": row[2] if row else None, "ignorance_bits": row[3] if row else None}
        print(f"  {name:14} {a:6.3f} [{lo:5.3f}, {hi:5.3f}]{tail}")

    print(f"\nPaired differences vs {ref!r} (same images, same resamples); win rule: whole "
          f"interval above 0 and delta-AUC >= {args.min_delta_auc:.3f}\n")
    diffs = {}
    for name in arms:
        if name == ref:
            continue
        d_auc = auc(logits[name], y) - auc(logits[ref], y)
        boots = [a - b for a, b in zip(boot_metric(auc, logits[name], y, samples),
                                       boot_metric(auc, logits[ref], y, samples))]
        ci = interval(boots)
        line = f"  {name} - {ref}:  dAUC {d_auc:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
        entry = {"d_auc": d_auc, "d_auc_ci": list(ci), "verdict": verdict(d_auc, ci, args.min_delta_auc)}
        if name in preds and ref in preds:
            only_a = sum(1 for p, q, t in zip(preds[name], preds[ref], y)
                         if (p == bool(t)) and (q != bool(t)))
            only_b = sum(1 for p, q, t in zip(preds[name], preds[ref], y)
                         if (p != bool(t)) and (q == bool(t)))
            pv = mcnemar_exact(only_a, only_b)
            d_brier = stats[name]["brier"] - stats[ref]["brier"]
            d_ign = stats[name]["ignorance_bits"] - stats[ref]["ignorance_bits"]
            line += (f"   dBrier {d_brier:+.3f}  dIgn {d_ign:+.3f} bits   McNemar: {name}-only "
                     f"{only_a} / {ref}-only {only_b}, p={pv:.3f}")
            entry.update(d_brier=d_brier, d_ignorance_bits=d_ign, mcnemar_p=pv,
                         only_arm=only_a, only_ref=only_b)
        print(line)
        print(f"      -> {entry['verdict']}")
        diffs[name] = entry

    print("\nRead AUC first. Brier / ignorance are lower-is-better, so a NEGATIVE d is the arm "
          "doing better. At this n an interval that includes 0 is the expected outcome for a "
          "small real gain: it is 'underpowered', not 'no effect'.")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"n": n, "reference": ref, "fit_splits": fit_splits,
                       "min_delta_auc": args.min_delta_auc, "arms": stats, "diffs": diffs}, f, indent=2)
        print(f"saved -> {args.json_out}")


if __name__ == "__main__":
    main()
