"""Do the cells the agent CHOSE carry more signal than random cells?

``budget_probe`` already measured what random cells give a one-shot reader (budget 6:
AUC 0.820). It could not say whether the agent's cell choice adds anything, because the
agent never picked those cells. This takes the cells an agent really opened in an eval
run and scores them with the same one-shot reader, against random cells in the same
number per image, on the same images:

    overview only            the floor
    random, matched count    same k per image, drawn at random (mean over --random-draws)
    agent-chosen             the cells the agent opened
    agent's written verdict  the final P(fake) the agent itself produced (no model run)

How to read the result:
    chosen ~ random     where it looks does not matter here; the lever is turning evidence
                        into an answer, not finding it
    chosen > random     choosing cells is a skill, and there is something for GRPO to learn
    written << chosen   the agent sees the evidence but loses it between seeing and answering

    EVAL_BACKEND=vllm python tools/cell_choice_probe.py --backend vllm --auc \\
        --episodes logs/synth1024/eval_sft_ledger.jsonl --phase eval-policy

Scores the BASE model (no adapter): the question is about the cells, not the policy.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ceiling_probe import auc, score_ai  # noqa: E402  (one implementation, shared)
from env import grid, prompts  # noqa: E402
from training import common, vllm_backend  # noqa: E402


def load_agent_runs(path: str, phase: str | None = None, degradation: str = "clean") -> dict[str, dict]:
    """episode_id -> {cells, p_fake} from an eval/GRPO episode log, first episode per image."""
    runs: dict[str, dict] = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if phase and r.get("phase") != phase:
                continue
            if r.get("degradation", "clean") != degradation:
                continue
            eid = r.get("episode_id")
            if eid is None or eid in runs:
                continue
            runs[eid] = {"cells": sorted(set(r.get("inspected_cells") or [])),
                         "p_fake": r.get("final_p_fake")}
    return runs


def matched_random(rng: random.Random, n_cells: int, k: int) -> list[int]:
    """k distinct cells (1-based), drawn uniformly."""
    return sorted(rng.sample(range(1, n_cells + 1), min(k, n_cells)))


def paired_bootstrap(a: dict, b: dict, labels: dict, n: int = 1000, seed: int = 0):
    """95% CI of AUC(a) - AUC(b), resampling images. a, b, labels: id -> value."""
    ids = [i for i in labels if i in a and i in b]
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        s = [rng.choice(ids) for _ in ids]
        y = [labels[i] for i in s]
        if 0 < sum(y) < len(y):
            diffs.append(auc([a[i] for i in s], y) - auc([b[i] for i in s], y))
    diffs.sort()
    if not diffs:
        return float("nan"), float("nan")
    return diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    vllm_backend.add_backend_args(ap)
    ap.add_argument("--model", default=common.DEFAULT_MODEL)
    ap.add_argument("--dataset", default=common.DATASET)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--episodes", required=True, help="Episode JSONL from an eval run.")
    ap.add_argument("--phase", default=None, help="Keep only this phase, e.g. eval-policy.")
    ap.add_argument("--degradation", default="clean")
    ap.add_argument("--random-draws", type=int, default=3)
    ap.add_argument("--grid-size", type=int, default=4)
    ap.add_argument("--reveal-size", type=int, default=336)
    ap.add_argument("--overview-long-edge", type=int, default=56)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--auc", action="store_true")
    ap.add_argument("--logprob-top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.auc:
        raise SystemExit("--auc is required: this compares rankings, not committed answers.")

    from PIL import Image

    args.manifest = args.manifest or common.manifest_path(args.dataset)
    runs = load_agent_runs(args.episodes, args.phase, args.degradation)
    rows = {r["id"]: r for r in (json.loads(l) for l in open(args.manifest) if l.strip())}
    items = [rows[i] for i in runs if i in rows]
    if not items:
        raise SystemExit(f"no episode in {args.episodes} matches a manifest row "
                         f"(phase={args.phase}, degradation={args.degradation})")
    labels = {r["id"]: int(r["label"]) for r in items}
    ks = sorted(len(runs[r["id"]]["cells"]) for r in items)
    print(f"[cell-choice] {len(items)} images from {args.episodes}; cells opened per image: "
          f"min {ks[0]}, median {ks[len(ks) // 2]}, max {ks[-1]}")

    domain = prompts.resolve_domain(args.dataset)
    question = prompts.classify_prompt(domain)
    n_cells = grid.num_cells(args.grid_size)
    args.max_inspects = max(max(ks), 1)
    policy = vllm_backend.build_policy(args, adapter=None)
    if not hasattr(policy, "first_token_logprobs"):
        raise SystemExit("--auc needs first-token logprobs: use --backend vllm")

    conditions = ["overview", "agent"] + [f"random{d}" for d in range(args.random_draws)]
    scores: dict[str, dict[str, float]] = {c: {} for c in conditions}

    for start in range(0, len(items), args.batch):
        chunk = items[start:start + args.batch]
        imgs = {r["id"]: Image.open(os.path.join(common.REPO_ROOT, r["file_name"])).convert("RGB")
                for r in chunk}
        for cond in conditions:
            obs_list = []
            for r in chunk:
                k = len(runs[r["id"]]["cells"])
                if cond == "overview":
                    cells = []
                elif cond == "agent":
                    cells = runs[r["id"]]["cells"]
                else:
                    rng = random.Random(f"{args.seed}:{cond}:{r['id']}")
                    cells = matched_random(rng, n_cells, k)
                img = imgs[r["id"]]
                images = [grid.make_overview(img, long_edge=args.overview_long_edge,
                                             restore_to=img.size[0])]
                images += [grid.crop_cell(img, c, args.grid_size, upscale_to=args.reveal_size)
                           for c in cells]
                content = [{"type": "image"} for _ in images] + [{"type": "text", "text": question}]
                obs_list.append({"messages": [{"role": "user", "content": content}], "images": images})
            for r, lp in zip(chunk, policy.first_token_logprobs(obs_list, top_k=args.logprob_top_k)):
                s = score_ai(lp)
                if s is not None:
                    scores[cond][r["id"]] = s
        print(f"  {min(start + args.batch, len(items))}/{len(items)}", flush=True)

    # Only images scored in EVERY condition, so each arm is the same set of images.
    ids = [i for i in labels if all(i in scores[c] for c in conditions)]
    y = [labels[i] for i in ids]
    a = lambda c: auc([scores[c][i] for i in ids], y)  # noqa: E731
    rand = [a(c) for c in conditions if c.startswith("random")]
    rand_mean = sum(rand) / len(rand)
    written = {i: runs[i]["p_fake"] for i in ids if runs[i]["p_fake"] is not None}
    wy = [labels[i] for i in written]

    print(f"\n=== AUC on {len(ids)} images (same images, same reader) ===")
    print(f"  overview only             {a('overview'):.3f}")
    print(f"  random cells, matched k   {rand_mean:.3f}   (draws: "
          + ", ".join(f"{x:.3f}" for x in rand) + ")")
    print(f"  agent-chosen cells        {a('agent'):.3f}")
    if len(written) > 5 and 0 < sum(wy) < len(wy):
        print(f"  agent's written verdict   {auc(list(written.values()), wy):.3f}   "
              f"(its own final P(fake), n={len(written)})")
    mean_rand = {i: sum(scores[c][i] for c in conditions if c.startswith('random')) / args.random_draws
                 for i in ids}
    lo, hi = paired_bootstrap({i: scores["agent"][i] for i in ids}, mean_rand, labels)
    print(f"\n  chosen - random: {a('agent') - rand_mean:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]")
    if lo > 0:
        print("  -> the agent's cells carry more signal than random ones.")
    elif hi < 0:
        print("  -> the agent's cells carry LESS signal than random ones.")
    else:
        print("  -> no measurable difference: where it looks does not separate it from chance here.")


if __name__ == "__main__":
    main()
