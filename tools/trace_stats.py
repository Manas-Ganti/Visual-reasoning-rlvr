"""Does a freshly distilled trace set teach what we wanted it to?

Run this BEFORE SFT. Distillation is cheap; SFT and GRPO are not.

1. FORMAT — the final turn carries a CASE and a P(fake), and no earlier turn
   states a number.
2. FINDINGS — all three tags get used. No NOT THERE means misses are being
   scored as CLEAN, i.e. as evidence for REAL.
3. FINAL COMMITMENT — a REAL trace ending near 0.0 asserts certainty from the
   absence of evidence.
4. SUPPORT — AI traces with no ARTIFACT finding were decided from something
   other than the evidence (with a revealed label, probably the label).

    python tools/trace_stats.py                          # $VRR_DATASET's traces
    python tools/trace_stats.py --traces path/to.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env import trajectory as tj  # noqa: E402
from training import common  # noqa: E402

def _labels(dataset: str) -> dict[int, str]:
    """index -> "AI"/"REAL". The env loads the manifest unfiltered, so a trace's
    index is the manifest line number."""
    path = common.manifest_path(dataset)
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                out[i] = tj.label_to_verdict(json.loads(line)["label"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=None)
    ap.add_argument("--dataset", default=common.DATASET)
    args = ap.parse_args()

    path = args.traces or os.path.join("data", args.dataset, "sft_traces.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"no traces at {path} — run data/build_sft_traces.py first")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    print(f"{len(rows)} traces from {path}\n")

    labels = _labels(args.dataset)
    if not labels:
        print(f"WARNING: no manifest for dataset '{args.dataset}', so the per-label section is "
              f"empty. Pass --dataset.\n")
    parsed = [(labels.get(r["index"]), [tj.parse_turn(a) for a in r["actions"]])
              for r in rows if r.get("actions")]
    n = max(len(parsed), 1)

    print("1. FORMAT")
    print(f"   final turn has a CASE       {sum(bool(t[-1].case) for _, t in parsed) / n:.1%}")
    print(f"   final turn has a P(fake)    {sum(t[-1].p_fake is not None for _, t in parsed) / n:.1%}")
    early = sum(any(e.p_fake is not None for e in t[:-1]) for _, t in parsed)
    print(f"   P(fake) before the end      {early / n:.1%}   (want 0%)\n")

    tags = [e.finding for _, t in parsed for e in t if e.finding]
    print("2. FINDINGS")
    for tag in (tj.ARTIFACT, tj.CLEAN, tj.NOT_THERE):
        print(f"   {tag:<10} {tags.count(tag):>6}  {tags.count(tag) / max(len(tags), 1):>6.1%}")
    print()

    print("3. FINAL COMMITMENT")
    for lab in ("AI", "REAL"):
        v = [t[-1].p_fake for l, t in parsed if l == lab and t[-1].p_fake is not None]
        if not v:
            continue
        rail = sum(x >= 0.95 if lab == "AI" else x <= 0.05 for x in v)
        print(f"   true {lab:<4} n={len(v):>4}  median {st.median(v):.3f}  at the rail {rail / len(v):.0%}")
    print()

    ai = [t for l, t in parsed if t[-1].verdict == tj.AI]
    bare = sum(not any(e.finding == tj.ARTIFACT for e in t) for t in ai)
    print("4. SUPPORT")
    print(f"   AI verdicts with no ARTIFACT finding   {bare / max(len(ai), 1):.1%}   (n={len(ai)})")


if __name__ == "__main__":
    main()
