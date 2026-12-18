"""Measure and move the model's class prior, using only the val split.

The base model ranks these images well (one-shot AUC ~0.93) and still answers REAL
to most of them. That lean is a *class prior*: a threshold shift, not blindness.
GRPO cannot fix it (its advantage is computed inside a group on one image, so the
pressures toward AI and toward REAL cancel across balanced data — see
``results/what_we_know.md``), and a policy that says REAL on an AI image in all G
samples gives zero advantage there. So the prior has to be moved first, by
something that is not GRPO, and moved *measurably*.

This tool does the measuring and the fitting. It takes the first-token score the
ceiling probe uses, P(AI)/(P(AI)+P(REAL)), works in logit space, and fits three
corrections on the **val** split only:

  offset   a constant added to the logit so the policy calls AI on the val AI
           fraction of images (the prior shifted to the data's prior, no labels
           used beyond that fraction)
  best-acc the logit threshold that maximises val accuracy
  platt    a logistic fit  p = sigmoid(a * logit + c)  — offset plus rescale, so
           it also fixes calibration

then reports test accuracy, AI-call rate, per-class recall, Brier, ignorance and
AUC with each correction applied. AUC is unchanged by an offset (it is monotone), and
the report prints it so a change in AUC cannot be mistaken for a prior shift.

Two stages, so the fit can be redone on a laptop without a GPU:

    # GPU (vLLM; Tinkercliffs A100/H200, not Owl B200):
    python tools/prior_shift.py --backend vllm --tensor-parallel-size 2 \\
        --splits val,test --scores-out results/synth1024/oneshot_scores_base.json
    # CPU:
    python tools/prior_shift.py --scores-in results/synth1024/oneshot_scores_base.json

Nothing is ever tuned on test. The test numbers here are the honest ones; the
"best accuracy" the ceiling probe prints picks its threshold on the test labels and
is optimistic.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ceiling_probe import auc  # noqa: E402  (one AUC implementation, shared)

EPS = 1e-4  # clip P(AI) before the logit: a saturated score would be +-inf.


# --------------------------------------------------------------------------- #
# pure functions — everything below is unit-tested (tests/test_prior_shift.py)
# --------------------------------------------------------------------------- #
def logit(p: float) -> float:
    p = min(max(p, EPS), 1.0 - EPS)
    return math.log(p / (1.0 - p))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def fit_offset_to_rate(logits: list[float], target_rate: float) -> float:
    """The offset b such that a fraction ``target_rate`` of ``logits + b`` is > 0.

    Placed halfway between the two order statistics that straddle the cut, so the
    answer does not depend on tie-breaking. Uses no labels: it moves the prior to
    wherever the caller says the data's prior is.
    """
    n = len(logits)
    if n == 0:
        raise ValueError("no scores to fit")
    k = round(target_rate * n)          # how many images should be called AI
    ordered = sorted(logits, reverse=True)
    if k <= 0:
        return -(ordered[0] + 1.0)      # nobody above zero
    if k >= n:
        return -(ordered[-1] - 1.0)     # everybody above zero
    return -(ordered[k - 1] + ordered[k]) / 2.0


def best_accuracy_threshold(logits: list[float], labels: list[int]) -> tuple[float, float]:
    """(threshold, accuracy): the logit cut that maximises accuracy on these data.

    Candidate cuts are midpoints of the observed scores — a fixed grid steps over
    the narrow band where a reluctant model's scores live.
    """
    n = len(logits)
    cand = sorted(set(logits))
    cuts = [cand[0] - 1.0] + [(a + b) / 2 for a, b in zip(cand, cand[1:])] + [cand[-1] + 1.0]
    best = (-1.0, 0.0)
    for t in cuts:
        acc = sum((z >= t) == bool(y) for z, y in zip(logits, labels)) / n
        if acc > best[0] or (acc == best[0] and abs(t) < abs(best[1])):
            best = (acc, t)
    return best[1], best[0]


def _platt_loss(a: float, c: float, logits: list[float], labels: list[int], l2: float) -> float:
    """Penalised negative log-likelihood, written so a huge |a*z + c| cannot overflow."""
    total = 0.5 * l2 * a * a
    for z, y in zip(logits, labels):
        t = a * z + c
        # -log sigmoid(t) for y=1, -log sigmoid(-t) for y=0, via softplus
        total += (math.log1p(math.exp(-abs(t))) + max(-t, 0.0)) if y == 1 else \
                 (math.log1p(math.exp(-abs(t))) + max(t, 0.0))
    return total


def fit_platt(logits: list[float], labels: list[int], l2: float = 1e-3,
              iters: int = 100) -> tuple[float, float]:
    """Logistic regression p = sigmoid(a*z + c), by damped Newton. Returns (a, c).

    A small L2 on ``a`` keeps the fit finite when the classes are separable on the
    sample. Plain Newton from a=1 diverged to a ~ -1e6 on an overconfident model
    (logits far too large), so each step is halved until the loss actually falls.
    No numpy/scipy: the data are a few hundred scalars.
    """
    a, c = 1.0, 0.0
    loss = _platt_loss(a, c, logits, labels, l2)
    for _ in range(iters):
        ga = gc = 0.0
        haa = hac = hcc = 0.0
        for z, y in zip(logits, labels):
            p = sigmoid(a * z + c)
            w = p * (1.0 - p)
            ga += (p - y) * z
            gc += p - y
            haa += w * z * z
            hac += w * z
            hcc += w
        ga += l2 * a
        haa += l2
        hcc += 1e-9                      # keep the Hessian invertible when p saturates
        det = haa * hcc - hac * hac
        if abs(det) < 1e-18:
            break
        da = (hcc * ga - hac * gc) / det
        dc = (haa * gc - hac * ga) / det
        step = 1.0
        while step > 1e-8:
            cand = _platt_loss(a - step * da, c - step * dc, logits, labels, l2)
            if cand < loss:
                break
            step /= 2.0
        else:
            break                        # no descent direction left: converged
        a, c, loss = a - step * da, c - step * dc, cand
        if abs(step * da) + abs(step * dc) < 1e-9:
            break
    return a, c


def brier(probs: list[float], labels: list[int]) -> float:
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(probs)


def ignorance_bits(probs: list[float], labels: list[int], lo: float = 0.01,
                   hi: float = 0.99) -> float:
    """Mean -log2 of the probability given to the true class, clipped to [lo, hi]
    exactly as the evaluation harness does (always-0.5 = 1.000 bits)."""
    total = 0.0
    for p, y in zip(probs, labels):
        q = min(max(p, lo), hi)
        total += -math.log2(q if y == 1 else 1.0 - q)
    return total / len(probs)


def summarize(logits: list[float], labels: list[int], *, offset: float = 0.0,
              a: float = 1.0, c: float = 0.0) -> dict:
    """Test-time numbers for one correction: AI = (logit + offset) > 0, and the
    probability = sigmoid(a * logit + c)."""
    n = len(logits)
    pred = [(z + offset) > 0 for z in logits]
    n_ai = sum(labels)
    n_real = n - n_ai
    tp = sum(1 for p, y in zip(pred, labels) if p and y == 1)
    tn = sum(1 for p, y in zip(pred, labels) if (not p) and y == 0)
    probs = [sigmoid(a * z + c) for z in logits]
    return {
        "n": n,
        "acc": (tp + tn) / n,
        "ai_call_rate": sum(pred) / n,
        "recall_ai": tp / n_ai if n_ai else float("nan"),
        "recall_real": tn / n_real if n_real else float("nan"),
        "brier": brier(probs, labels),
        "ignorance_bits": ignorance_bits(probs, labels),
        "auc": auc(logits, labels),
    }


def fit_all(val_logits: list[float], val_labels: list[int]) -> dict:
    """Every correction, fitted on the given scores and nothing else (the caller picks
    which splits: val by default, train for a zero-shot model)."""
    prior = sum(val_labels) / len(val_labels)
    offset = fit_offset_to_rate(val_logits, prior)
    thr, thr_acc = best_accuracy_threshold(val_logits, val_labels)
    a, c = fit_platt(val_logits, val_labels)
    return {
        "n": len(val_logits),
        "ai_fraction": prior,
        "offset": offset,
        "best_acc_threshold": thr,
        "best_acc_threshold_acc": thr_acc,
        "platt_a": a,
        "platt_c": c,
    }


def format_report(fit: dict, blocks: list[tuple[str, list[float], list[int]]]) -> str:
    """One table per ``(title, logits, labels)`` block, every correction applied.

    The first block should be TEST. The rest show the splits the fit used (to expose
    over-fitting) or held out (a second honest check)."""
    rows = [
        ("default (no shift)", dict(offset=0.0)),
        ("offset to fit AI fraction", dict(offset=fit["offset"])),
        ("best-accuracy threshold", dict(offset=-fit["best_acc_threshold"])),
        # Platt calls AI when a*z + c > 0, i.e. z + c/a > 0 for a > 0: the offset is +c/a.
        ("platt (offset + rescale)", dict(offset=fit["platt_c"] / fit["platt_a"]
                                          if fit["platt_a"] else 0.0,
                                          a=fit["platt_a"], c=fit["platt_c"])),
    ]
    lines = []
    for title, split_logits, split_labels in blocks:
        lines.append(f"\n=== {title}: n={len(split_logits)} "
                     f"(AI {sum(split_labels)} / REAL {len(split_labels) - sum(split_labels)}) ===")
        lines.append(f"  {'correction':28} {'acc':>6} {'AI-call':>8} {'rec(AI)':>8} "
                     f"{'rec(REAL)':>10} {'Brier':>7} {'ign.bits':>9} {'AUC':>6}")
        for label, kw in rows:
            s = summarize(split_logits, split_labels, **kw)
            lines.append(f"  {label:28} {s['acc']:6.3f} {s['ai_call_rate']:8.1%} "
                         f"{s['recall_ai']:8.3f} {s['recall_real']:10.3f} "
                         f"{s['brier']:7.3f} {s['ignorance_bits']:9.3f} {s['auc']:6.3f}")
    lines.append("\n(offset / threshold rows change accuracy and AI-call rate only; their Brier and "
                 "ignorance use the raw logit and mean nothing. Read calibration from the platt row.)")
    lines.append("The AUC column must be identical down each block: a correction that moves it "
                 "is not a prior shift.")
    lines.append("Report the TEST block. Every other block is a check: 'fit data' shows "
                 "over-fitting, 'held out' is a second unseen sample.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# scoring (GPU, vLLM only: it needs first-token logprobs)
# --------------------------------------------------------------------------- #
def score_splits(args) -> list[dict]:
    from PIL import Image

    from ceiling_probe import score_ai
    from data import degradation
    from env import prompts
    from training import common, vllm_backend

    domain = args.domain or prompts.resolve_domain(args.dataset)
    question = args.question or prompts.classify_prompt(domain)
    # The offset must be fitted on the prompt the policy will actually be run with:
    # the first-token prior depends on the system prompt and the format it states.
    # "direct" is exactly what InvestigationEnv(mode="direct") shows the agent.
    system = ([{"role": "system", "content": [
        {"type": "text", "text": prompts.direct_system_prompt(domain)}]}]
        if args.prompt == "direct" else [])
    question = prompts.DIRECT_USER_TEXT if args.prompt == "direct" else question
    rows = [json.loads(l) for l in open(args.manifest) if l.strip()]
    policy = vllm_backend.build_policy(args, adapter=args.adapter)
    if not hasattr(policy, "first_token_logprobs"):
        raise SystemExit("prior_shift needs first-token logprobs: use --backend vllm or hf")

    records: list[dict] = []
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        idx = [i for i, r in enumerate(rows) if r.get("split") == split]
        idx = common.limit_balanced(idx, rows, args.limit)
        items = [rows[i] for i in idx]
        print(f"[{split}] {len(items)} images", flush=True)
        uncovered = 0
        for start in range(0, len(items), args.batch):
            chunk = items[start:start + args.batch]
            obs = []
            for r in chunk:
                img = Image.open(os.path.join(common.REPO_ROOT, r["file_name"])).convert("RGB")
                img = degradation.apply(img, args.degradation)     # same code the env uses
                obs.append({"messages": system + [{"role": "user", "content": [
                    {"type": "image"}, {"type": "text", "text": question}]}],
                    "images": [img]})
            for r, lp in zip(chunk, policy.first_token_logprobs(obs, top_k=args.logprob_top_k)):
                s = score_ai(lp)
                if s is None:
                    uncovered += 1
                    continue
                records.append({"id": r.get("id"), "split": split,
                                "label": int(r["label"]), "p_ai": s, "logit": logit(s)})
            print(f"  {min(start + args.batch, len(items))}/{len(items)}", flush=True)
        if uncovered:
            print(f"  WARNING: {uncovered} {split} image(s) had no AI/REAL token in the "
                  f"top-k and were dropped")
    return records


def main() -> None:
    from data.degradation import LEVELS
    from training import common, vllm_backend

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores-in", nargs="+", default=None,
                    help="Skip the GPU stage and fit from saved scores file(s); several files "
                         "are merged (e.g. the val/test file plus a train-only file).")
    ap.add_argument("--fit-splits", default="val",
                    help="Comma list of splits the corrections are fitted on (default val). "
                         "'train' is legitimate for a ZERO-SHOT model, which has never seen "
                         "those labels: more images, a steadier estimate, and val stays free "
                         "for choosing checkpoints. Never include test.")
    ap.add_argument("--scores-out", default=None,
                    help="Where to save the per-image scores (GPU stage).")
    ap.add_argument("--fit-out", default=None,
                    help="Where to save the fitted corrections as JSON (default: next to "
                         "the scores, *_fit.json).")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--limit", type=int, default=None,
                    help="Class-balanced cap per split (default: whole split).")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--logprob-top-k", type=int, default=20)
    ap.add_argument("--domain", default=None)
    ap.add_argument("--prompt", choices=["classify", "direct"], default="classify",
                    help="classify: the one-word question the ceiling probe asks. direct: the "
                         "system prompt + user turn of InvestigationEnv(mode='direct'). Fit the "
                         "offset on the prompt the policy will run with.")
    ap.add_argument("--degradation", choices=list(LEVELS), default="clean",
                    help="Degrade every image (jpeg q30, or half-res blur) before scoring. A "
                         "signal that is a generator fingerprint tends to collapse under mild "
                         "JPEG/resizing; a semantic artifact survives. Fit on clean, then "
                         "measure here to see whether the clean-fitted offset still holds.")
    ap.add_argument("--question", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--model", default=common.DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None,
                    help="Optional LoRA: measure the prior of a trained policy instead of base.")
    vllm_backend.add_backend_args(ap)
    args = ap.parse_args()
    args.dataset = args.dataset or common.DATASET
    args.manifest = args.manifest or common.manifest_path(args.dataset)

    fit_splits = [x.strip() for x in args.fit_splits.split(",") if x.strip()]
    if "test" in fit_splits:
        raise SystemExit("--fit-splits must not include test: it is the split the result is "
                         "reported on")

    if args.scores_in:
        records, meta = [], {}
        for path in args.scores_in:
            with open(path) as f:
                payload = json.load(f)
            meta = meta or payload.get("meta", {})
            records += payload["records"]
        scores_path = args.scores_in[0]
    else:
        records = score_splits(args)
        meta = {"model": args.model, "adapter": args.adapter, "dataset": args.dataset,
                "limit": args.limit, "prompt": args.prompt, "degradation": args.degradation,
                "note": "first-token score P(AI)/(P(AI)+P(REAL)), one-shot, full image"}
        scores_path = args.scores_out or os.path.join(
            common.results_dir(args.dataset), "oneshot_scores.json")
        os.makedirs(os.path.dirname(scores_path), exist_ok=True)
        with open(scores_path, "w") as f:
            json.dump({"meta": meta, "records": records}, f)
        print(f"saved {len(records)} scores -> {scores_path}")

    have = {r["split"] for r in records}
    missing = [sp for sp in fit_splits + ["test"] if sp not in have]
    if missing:
        print(f"\nscores saved; not fitting yet: no {missing} records in what was scored "
              f"(have {sorted(have)}). Refit with --scores-in <files covering "
              f"{fit_splits + ['test']}> --fit-splits {args.fit_splits}")
        return

    pick = lambda splits: ([r["logit"] for r in records if r["split"] in splits],
                           [r["label"] for r in records if r["split"] in splits])
    fit_z, fit_y = pick(fit_splits)
    test_z, test_y = pick(["test"])
    fit = fit_all(fit_z, fit_y)
    fit["fit_splits"] = fit_splits
    print(f"\nmodel={meta.get('model')} adapter={meta.get('adapter')} "
          f"dataset={meta.get('dataset')} prompt={meta.get('prompt')} "
          f"degradation={meta.get('degradation', 'clean')}")
    print(f"fit on {'+'.join(fit_splits)} only (n={fit['n']}): offset {fit['offset']:+.3f} logits, "
          f"best-acc threshold {fit['best_acc_threshold']:+.3f} "
          f"(fit acc {fit['best_acc_threshold_acc']:.3f}), "
          f"platt a={fit['platt_a']:.3f} c={fit['platt_c']:+.3f}")

    blocks = [("TEST (report this)", test_z, test_y),
              (f"FIT DATA ({'+'.join(fit_splits)})", fit_z, fit_y)]
    for sp in ("train", "val"):
        if sp not in fit_splits and sp in have:
            z, y = pick([sp])
            blocks.append((f"{sp.upper()} (held out from the fit)", z, y))
    print(format_report(fit, blocks))

    fit_out = args.fit_out or scores_path.replace(".json", "") + "_fit.json"
    with open(fit_out, "w") as f:
        json.dump({"meta": meta, "fit": fit}, f, indent=2)
    print(f"\nsaved fit -> {fit_out}")


if __name__ == "__main__":
    main()
