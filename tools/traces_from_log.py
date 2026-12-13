"""Recover readable trajectories from a GRPO SLURM log.

TRL prints a sample of each step's rollouts as a rich table, so the completions
are in the ``.out`` file — wrapped into a 20-character column and interleaved
with the prompt, which makes them invisible to grep and unreadable by eye. The
run-2 log held 701 complete episodes that went unread until this existed.

The completions parquet under ``checkpoints/<ds>/<run>/completions/`` is the
better source when you have it (``tools/watch_grpo.py`` reads it). This is for
when you have a log and not the checkpoint — a killed run, or a job whose
output directory was lost.

    python tools/traces_from_log.py logs/slurm/grpo-123.out            # all
    python tools/traces_from_log.py grpo-123.out --step 40 --limit 3   # a few
    python tools/traces_from_log.py grpo-123.out --stats               # summary
"""

from __future__ import annotations

import argparse
import re

# rich draws each row as: │ │ <prompt 20> │ <completion 20> │ <reward 20> │ <adv 11> │ │
_ROW = re.compile(r"^│ │(.{20})│(.{20})│(.{20})│(.{11})│ │$")
_SEP = re.compile(r"^│ ├.*┤ │$")
_STEP = re.compile(r"Step (\d+) ")
_VERDICT = re.compile(r"VERDICT\s+(AI|REAL)", re.I)
_FINDING = re.compile(r"FINDING:\s*(NOT[\s_]*THERE|ARTIFACT|CLEAN)", re.I)


def parse_log(path: str) -> list[dict]:
    """Every rollout the log rendered, oldest first."""
    out: list[dict] = []
    cur: list[str] = []
    rew = adv = step = None
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if "╭" in line and (m := _STEP.search(line)):
                step = int(m.group(1))
            if _SEP.match(line):
                if cur:
                    out.append({"step": step, "reward": rew, "advantage": adv,
                                "text": "".join(cur)})
                cur, rew, adv = [], None, None
                continue
            if m := _ROW.match(line):
                cur.append(m.group(2).rstrip())
                if rew is None and m.group(3).strip():
                    rew = m.group(3).strip()
                if adv is None and m.group(4).strip():
                    adv = m.group(4).strip()
    if cur:
        out.append({"step": step, "reward": rew, "advantage": adv, "text": "".join(cur)})
    return out


def stats(eps: list[dict]) -> None:
    """Tag mix, and AI verdicts that no ARTIFACT finding supports. Read from the
    wrapped table text, so treat the counts as approximate."""
    tags, ai, bare = [], 0, 0
    for e in eps:
        found = [t.upper() for t in _FINDING.findall(e["text"])]
        tags += ["NOT THERE" if t.startswith("NOT") else t for t in found]
        verdicts = _VERDICT.findall(e["text"])
        if verdicts and verdicts[-1].upper() == "AI":
            ai += 1
            bare += "ARTIFACT" not in found
    print(f"{len(eps)} rollouts\n")
    if not tags:
        print("No FINDING tags: this log predates the evidence-ledger format.")
        return
    for tag in ("ARTIFACT", "CLEAN", "NOT THERE"):
        print(f"  {tag:<10} {tags.count(tag):>6}  {tags.count(tag) / max(len(tags), 1):>6.1%}")
    print(f"\nAI verdicts with no ARTIFACT finding  {bare / max(ai, 1):.1%}  (n={ai})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--step", type=int, help="Only this optimizer step.")
    ap.add_argument("--limit", type=int, default=0, help="At most N episodes.")
    ap.add_argument("--stats", action="store_true", help="Summary instead of text.")
    args = ap.parse_args()

    eps = parse_log(args.log)
    if not eps:
        raise SystemExit(f"no rollout tables found in {args.log} — is it a GRPO log?")
    if args.step is not None:
        eps = [e for e in eps if e["step"] == args.step]
    if args.limit:
        eps = eps[: args.limit]

    if args.stats:
        stats(eps)
        return
    for e in eps:
        print(f"\n{'=' * 78}\nstep {e['step']}  reward={e['reward']}  "
              f"advantage={e['advantage']}\n{'=' * 78}")
        print(e["text"])


if __name__ == "__main__":
    main()
