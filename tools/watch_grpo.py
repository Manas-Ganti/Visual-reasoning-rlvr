"""Health metrics for a running GRPO job, read from its completions parquet.

Reads only files the trainer has already written, so it is safe to run against a
live job. The reward curve alone hides the failures that matter here: a policy
can hold its mean reward while collapsing onto one class, saturating confidence,
or spending its whole budget every episode.

    python tools/watch_grpo.py --dataset synth1024
    python tools/watch_grpo.py --dataset synth1024 --last 20   # recent steps only
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import common  # noqa: E402

_VERDICT = re.compile(r"VERDICT\s+(AI|REAL)", re.I)
_CONF = re.compile(r"confidence\s*=\s*([01](?:\.\d+)?|\.\d+)", re.I)
_PFAKE = re.compile(r"P\(fake\)\s*=\s*([01](?:\.\d+)?|\.\d+)", re.I)
_FINDING = re.compile(r"FINDING[:\*\s]*(NOT[\s_]*THERE|ARTIFACT|CLEAN)", re.I)
_INSPECT = re.compile(r"\bINSPECT\s+\d+", re.I)
_LOOP = re.compile(r"apolog|misunderstand|corrected version|Final Correction|let me clarify", re.I)


def row_metrics(text: str) -> dict:
    v = _VERDICT.findall(text or "")
    conf = _CONF.findall(text or "")
    pf = [float(x) for x in _PFAKE.findall(text or "")]
    tags = [t.upper() for t in _FINDING.findall(text or "")]
    verdict = v[-1].upper() if v else None
    return {
        "answered": bool(v),
        "verdict": verdict,
        "conf": float(conf[-1]) if conf else None,
        "inspects": len(_INSPECT.findall(text or "")),
        "pfake_final": pf[-1] if pf else None,
        "saturated": bool(pf) and (pf[-1] <= 0.02 or pf[-1] >= 0.98),
        "n_artifact": tags.count("ARTIFACT"),
        "n_tags": len(tags),
        "bare_ai": verdict == "AI" and "ARTIFACT" not in tags,
        "early_pfake": len(pf) > 1,
        "loop": bool(_LOOP.search(text or "")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=common.DATASET)
    ap.add_argument("--model", default="32b")
    ap.add_argument("--last", type=int, default=0, help="Only the N most recent step files.")
    ap.add_argument("--dir", default=None,
                    help="Checkpoint dir holding completions/. Defaults to the one implied "
                         "by --model/--dataset; pass it explicitly for a run written to a "
                         "custom --output-dir, whose completions the default path misses.")
    args = ap.parse_args()

    import pandas as pd

    ckpt = args.dir or common.checkpoint_dir("grpo", args.model, args.dataset)
    files = sorted(glob.glob(os.path.join(ckpt, "completions", "*.parquet")))
    if not files:
        raise SystemExit(f"no completions under {ckpt}/completions — has the job written a step yet?")
    if args.last:
        files = files[-args.last:]

    frames = []
    for f in files:
        try:
            d = pd.read_parquet(f)
        except Exception:
            continue          # the newest file may be mid-write
        step = int(re.search(r"(\d+)", os.path.basename(f)).group(1))
        col = "completion" if "completion" in d.columns else d.columns[1]
        m = pd.DataFrame([row_metrics(t) for t in d[col].fillna("")])
        m["step"] = step
        for c in ("episode_reward_func", "reward", "advantage"):
            if c in d.columns:
                m[c] = d[c].values
        frames.append(m)
    a = pd.concat(frames, ignore_index=True)

    rew = next((c for c in ("episode_reward_func", "reward") if c in a.columns), None)
    n = len(a)
    print(f"{len(files)} step file(s), {n} rollouts, steps {a.step.min()}–{a.step.max()}\n")

    ai = (a.verdict == "AI").sum()
    real = (a.verdict == "REAL").sum()
    print(f"  verdict balance   AI {ai}  REAL {real}   "
          f"({ai / max(ai + real, 1):.0%} AI)   <- 50% on a balanced split")
    print(f"  answered          {a.answered.mean():.0%}")
    print(f"  mean confidence   {a.conf.dropna().mean():.2f}   <- 0.97 means it never hedges")
    print(f"  belief saturated  {a.saturated.mean():.0%}   (P(fake) at 0.0 or 1.0)")
    print(f"  inspects/episode  {a.inspects.mean():.2f}   <- 4.0 means the budget is always spent")
    print(f"  ARTIFACT share    {a.n_artifact.sum() / max(a.n_tags.sum(), 1):.0%}   (of FINDING tags)")
    print(f"  unsupported AI    {a.bare_ai.sum() / max(ai, 1):.0%}   (AI verdicts with no ARTIFACT finding)")
    print(f"  early P(fake)     {a.early_pfake.mean():.0%}   (format says final turn only)")
    print(f"  loops             {a.loop.mean():.0%}")
    if rew:
        print(f"  mean reward       {a[rew].mean():+.3f}   positive {(a[rew] > 0).mean():.0%}")

    if len(files) > 3 and rew:
        print("\n  trend (equal thirds):")
        a["b"] = pd.qcut(a.step, 3, labels=["early", "mid", "late"], duplicates="drop")
        t = a.groupby("b", observed=True).agg(
            reward=(rew, "mean"),
            pct_AI=("verdict", lambda s: (s == "AI").mean()),
            conf=("conf", "mean"),
            answered=("answered", "mean"),
            inspects=("inspects", "mean"),
        ).round(3)
        print(t.to_string())
        print("\n  What to look for: pct_AI moving toward 0.50 (collapse correcting),")
        print("  conf falling below ~0.9 (learning to hedge), answered rising toward 1.0,")
        print("  inspects below the budget (efficiency). Reward alone can rise while all")
        print("  of them stay stuck — that was the entire story of GRPO run 1.")


if __name__ == "__main__":
    main()
