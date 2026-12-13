"""The verifiable reward.

Every term below is a mechanical function of the structured trajectory
(``env/trajectory.py``) and the ground-truth label. There is **no LLM judge**
anywhere, and the *prose* the agent writes is never scored for quality — only the
labelled fields (final P(fake), the committed verdict and confidence, the action
count) are read. Eloquence, detail, and length earn nothing.

The design intent, and the tension worth understanding before touching the
weights:

* ``verdict_correct`` carries the dominant weight so a right answer always beats a
  wrong one no matter how pretty the trajectory around it.
* ``belief_brier`` scores the final P(fake) with a proper scoring rule, so it is
  maximised by reporting one's actual belief.
* ``verdict_consistency`` pays for the verdict agreeing with that P(fake). It does
  NOT count FINDING tags: evidence here is asymmetric (one artifact can outweigh
  many clean cells), so a majority vote over findings would punish correct
  reasoning. It is ungated and deliberately weaker than ``verdict_correct``.
* ``action_cost`` makes exhaustive looking unprofitable, forcing hypothesis-driven
  inspection. ``confident_wrong`` is weighted 0.0 (see ``RewardConfig``).

The ``belief_coherence`` and ``prediction_tracking`` terms of the previous turn
format are gone: they read per-turn beliefs and reconciliation tags, which no
longer exist. The documented failure history is in
``results/reward_failure_history.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from env.trajectory import AI, REAL, Trajectory

_EPS = 0.02  # a P(fake) this close to 0.5 takes no side


@dataclass
class RewardConfig:
    """Reward weights. ``verdict_correct`` intentionally dominates; the process
    terms shape reasoning without ever overturning outcome."""

    # Positive terms
    w_correct: float = 1.0             # ±this on a right / wrong verdict
    # Was 0.40. At 0.40 the term was worth ~0.04 reward between an honest and an
    # overconfident belief, against a ±1 verdict swing, so GRPO's within-group
    # advantage never saw it; measured Brier on the B200 calibration (2026-11-14)
    # was 0.352, worse than always saying 0.5. Doubled, and it now carries ALL the
    # confidence pressure (c_confident_wrong is 0.0, below).
    w_belief_brier: float = 0.80       # proper scoring rule on the FINAL P(fake)
    w_verdict_consistency: float = 0.30  # verdict agrees with the final P(fake)

    # Cost / penalty terms (subtracted)
    c_action: float = 0.05             # per inspect — budget pressure
    # Was 0.50, now off. It charged confidence on a wrong verdict and paid nothing
    # for confidence on a right one, so whatever the policy's accuracy, expected
    # reward was highest at confidence 0: an improper rule that deflates stated
    # confidence instead of calibrating it, and the eval calibration curve reads
    # exactly this field. Brier on P(fake) is proper and now does the job alone.
    # The REAL multiplier below only matters if this is re-enabled; it was the
    # tool against run 1's REAL collapse, and recall is balanced now (0.57 AI /
    # 0.59 REAL on the calibration). Restore both if the AI-rate drifts low.
    c_confident_wrong: float = 0.0     # scaled by stated confidence on a wrong call
    # Evidence here is asymmetric: finding an artifact PROVES AI, while finding
    # none across a fraction of the grid proves very little. A confident REAL is
    # therefore a weaker claim than a confident AI and should cost more when it
    # is wrong. Run 1 answered REAL on 79% of episodes at a mean confidence of
    # 0.95 while scoring 53% — this is the term meant to make that expensive.
    c_confident_wrong_real_mult: float = 1.5
    no_answer_penalty: float = 1.00    # ran out of budget without committing

    # Confidence assumed when a verdict omits one (keeps confident_wrong defined).
    default_confidence: float = 0.5


# --------------------------------------------------------------------------- #
# Individual, independently-testable term scorers. Each returns a raw score
# (unweighted); ``compute_episode_reward`` applies the weights.
# --------------------------------------------------------------------------- #

def verdict_consistency_score(traj: Trajectory) -> float:
    """[0,1]: does the verdict follow from the final P(fake)? 1 if they agree
    (P(fake)>0.5 ⇒ AI), 0 if they contradict, 0.5 if there is no P(fake) or it
    takes no side, and 0 for an unanswered episode."""
    if not traj.answered:
        return 0.0
    p = traj.final_belief()
    if p is None or abs(p - 0.5) <= _EPS:
        return 0.5
    return 1.0 if (p > 0.5) == (traj.final_verdict == AI) else 0.0


def belief_brier_score(traj: Trajectory, ground_truth: str) -> float:
    """[-1, 1]: a proper scoring rule on the FINAL P(fake).

    Scoring only the binary verdict leaves honest uncertainty entirely unpaid:
    in run 1 the policy stated ~0.95 confidence on
    essentially every episode while scoring 53%, and no term made that expensive.

    Scored as ``1 - 2(p - y)^2`` so a confident correct call earns +1, a hedge at
    0.5 earns +0.5, and a confident wrong call earns -1. Being a proper scoring
    rule, it is maximised by reporting one's true belief — there is no way to
    profit by overstating. Returns 0.0 when no belief was recorded; there is
    nothing to score, and absence should not be rewarded.
    """
    p = traj.final_belief()
    if p is None:
        return 0.0
    y = 1.0 if ground_truth == AI else 0.0
    return 1.0 - 2.0 * (p - y) ** 2


def confident_wrong_penalty(traj: Trajectory, ground_truth: str, cfg: RewardConfig) -> float:
    """<=0: a wrong verdict is penalized in proportion to the confidence it was
    stated with, so the agent learns to hedge on indistinguishable images instead
    of guessing loudly. Right answers and non-answers incur nothing here."""
    if not traj.answered or traj.final_verdict == ground_truth:
        return 0.0
    conf = traj.final_confidence
    if conf is None:
        conf = cfg.default_confidence
    # A wrong REAL is the more culpable error: it was asserted on the absence of
    # evidence across cells that were never opened, whereas a wrong AI at least
    # rested on something the agent claims to have seen.
    mult = cfg.c_confident_wrong_real_mult if traj.final_verdict == REAL else 1.0
    return -cfg.c_confident_wrong * conf * mult


# --------------------------------------------------------------------------- #
# Episode aggregation
# --------------------------------------------------------------------------- #

def compute_episode_reward(
    traj: Trajectory, ground_truth: str, cfg: RewardConfig | None = None
) -> tuple[float, dict[str, float]]:
    """The authoritative episode reward. Returns ``(total, breakdown)`` where
    ``breakdown`` maps each term to its weighted contribution — the env credits
    ``total`` at episode end and logs ``breakdown`` for the trace/eval. Summing
    the breakdown reproduces ``total`` exactly.

    ``ground_truth`` is the canonical ``"AI"`` / ``"REAL"`` label.
    """
    cfg = cfg or RewardConfig()
    b: dict[str, float] = {}

    if traj.answered:
        b["verdict_correct"] = cfg.w_correct if traj.final_verdict == ground_truth else -cfg.w_correct
    else:
        b["verdict_correct"] = 0.0

    b["belief_brier"] = cfg.w_belief_brier * belief_brier_score(traj, ground_truth)
    b["verdict_consistency"] = cfg.w_verdict_consistency * verdict_consistency_score(traj)
    b["action_cost"] = -cfg.c_action * traj.num_inspects()
    b["confident_wrong"] = confident_wrong_penalty(traj, ground_truth, cfg)
    b["no_answer"] = 0.0 if traj.answered else -cfg.no_answer_penalty

    total = float(sum(b.values()))
    return total, b
