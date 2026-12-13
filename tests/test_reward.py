"""Edge-case tests for the verifiable reward. These are the tests CI runs."""

import pytest

from env.reward import (
    RewardConfig,
    belief_brier_score,
    compute_episode_reward,
    confident_wrong_penalty,
    verdict_consistency_score,
)
from env.trajectory import AI, REAL, Trajectory, TurnEntry, parse_turn


# --------------------------------------------------------------------------- #
# Trajectory builders
# --------------------------------------------------------------------------- #
def traj_from_texts(*texts) -> Trajectory:
    t = Trajectory()
    for x in texts:
        t.add(parse_turn(x))
    return t


def traj_from_entries(*entries) -> Trajectory:
    t = Trajectory()
    for e in entries:
        t.add(e)
    return t


OPEN = "OBSERVATION: blur\nHYPOTHESIS: h\nACTION: INSPECT 6"


def _verdict(p_fake, verdict, finding="ARTIFACT", confidence=0.9) -> str:
    belief = "" if p_fake is None else f"P(fake)={p_fake}\n"
    return (f"OBSERVATION: x\nFINDING: {finding}\nCASE: weighed.\n{belief}"
            f"ACTION: VERDICT {verdict} confidence={confidence}")


# --------------------------------------------------------------------------- #
# verdict_consistency
# --------------------------------------------------------------------------- #
def test_consistency_verdict_agrees_with_belief():
    assert verdict_consistency_score(traj_from_texts(OPEN, _verdict(0.85, AI))) == 1.0
    assert verdict_consistency_score(traj_from_texts(OPEN, _verdict(0.2, REAL))) == 1.0


def test_consistency_contradiction_zero():
    assert verdict_consistency_score(traj_from_texts(OPEN, _verdict(0.85, REAL))) == 0.0


def test_consistency_unanswered_zero():
    assert verdict_consistency_score(traj_from_texts(OPEN)) == 0.0


def test_consistency_no_signal_is_neutral():
    assert verdict_consistency_score(traj_from_texts(_verdict(0.5, AI))) == 0.5
    assert verdict_consistency_score(traj_from_texts(_verdict(None, AI))) == 0.5


def test_one_artifact_among_clean_cells_is_not_outvoted():
    # The evidence is asymmetric, so the term must not count tags.
    clean = "OBSERVATION: x\nFINDING: CLEAN\nHYPOTHESIS: h\nACTION: INSPECT 2"
    t = traj_from_texts(OPEN, clean, clean, clean, _verdict(0.9, AI, finding="CLEAN"))
    assert verdict_consistency_score(t) == 1.0


# --------------------------------------------------------------------------- #
# confident_wrong
# --------------------------------------------------------------------------- #
def test_confident_wrong_scaled_by_confidence():
    cfg = RewardConfig(c_confident_wrong=0.5)
    t = traj_from_entries(TurnEntry(action_type="verdict", verdict=AI, confidence=0.8))
    assert confident_wrong_penalty(t, REAL, cfg) == pytest.approx(-0.5 * 0.8)


def test_confident_wrong_zero_when_correct():
    cfg = RewardConfig()
    t = traj_from_entries(TurnEntry(action_type="verdict", verdict=AI, confidence=0.9))
    assert confident_wrong_penalty(t, AI, cfg) == 0.0


def test_confident_wrong_uses_default_confidence():
    cfg = RewardConfig(c_confident_wrong=0.5)
    t = traj_from_entries(TurnEntry(action_type="verdict", verdict=AI, confidence=None))
    assert confident_wrong_penalty(t, REAL, cfg) == pytest.approx(-0.5 * cfg.default_confidence)


# --------------------------------------------------------------------------- #
# compute_episode_reward — integration
# --------------------------------------------------------------------------- #
def test_breakdown_sums_to_total():
    total, b = compute_episode_reward(traj_from_texts(OPEN, _verdict(0.9, AI)), AI)
    assert total == pytest.approx(sum(b.values()))


def test_correct_beats_wrong_all_else_equal():
    good = traj_from_texts(OPEN, _verdict(0.85, AI))
    correct_total, _ = compute_episode_reward(good, AI)
    wrong_total, _ = compute_episode_reward(good, REAL)  # same traj, opposite truth
    assert correct_total > 0 > wrong_total


def test_confident_wrong_is_net_negative():
    total, b = compute_episode_reward(traj_from_texts(OPEN, _verdict(0.9, AI)), REAL)
    assert total < 0
    assert b["verdict_correct"] == -1.0
    # The cost of the confidence now comes from Brier, not confident_wrong.
    assert b["belief_brier"] < 0
    assert b["confident_wrong"] == 0.0


def test_no_answer_penalized():
    t = traj_from_texts(OPEN, "FINDING: ARTIFACT\nP(fake)=0.8\nACTION: INSPECT 8")
    total, b = compute_episode_reward(t, AI)
    assert b["no_answer"] == -RewardConfig().no_answer_penalty
    assert b["verdict_correct"] == 0.0
    assert b["belief_brier"] == 0.0  # an early number is never scored
    assert total < 0


def test_action_cost_scales_with_inspects():
    cfg = RewardConfig()
    _, b = compute_episode_reward(traj_from_texts(OPEN, _verdict(0.8, AI)), AI, cfg)
    assert b["action_cost"] == pytest.approx(-cfg.c_action * 1)


# --------------------------------------------------------------------------- #
# belief_brier — a proper scoring rule on the final P(fake)
# --------------------------------------------------------------------------- #
# GRPO run 1 stated ~0.95 confidence on essentially every episode while scoring
# 53%, because nothing in the reward read the probability the agent had already
# written down. These pin the properties that make that expensive.

def _traj_with_belief(p_fake: float, verdict: str) -> Trajectory:
    return traj_from_texts(OPEN, _verdict(p_fake, verdict))


def test_brier_rewards_a_confident_correct_belief():
    assert belief_brier_score(_traj_with_belief(1.0, AI), AI) == pytest.approx(1.0)


def test_brier_punishes_a_confident_wrong_belief():
    assert belief_brier_score(_traj_with_belief(1.0, AI), REAL) == pytest.approx(-1.0)


def test_brier_gives_partial_credit_for_an_honest_hedge():
    # 0.5 scores +0.5 either way — better than being confidently wrong, worse
    # than being confidently right. That asymmetry is the whole point.
    assert belief_brier_score(_traj_with_belief(0.5, AI), AI) == pytest.approx(0.5)
    assert belief_brier_score(_traj_with_belief(0.5, REAL), REAL) == pytest.approx(0.5)


def test_brier_hedge_beats_confident_wrong():
    hedge = belief_brier_score(_traj_with_belief(0.5, REAL), AI)
    loud = belief_brier_score(_traj_with_belief(0.02, REAL), AI)
    assert hedge > loud


def test_brier_is_zero_without_a_recorded_belief():
    t = traj_from_texts("OBSERVATION: a scene\nACTION: VERDICT AI confidence=0.9")
    assert belief_brier_score(t, AI) == 0.0


def test_brier_appears_in_the_breakdown_and_the_sum_still_reconciles():
    t = _traj_with_belief(0.9, AI)
    total, b = compute_episode_reward(t, AI)
    assert "belief_brier" in b
    assert total == pytest.approx(sum(b.values()))


# --------------------------------------------------------------------------- #
# confident_wrong is asymmetric by verdict
# --------------------------------------------------------------------------- #
# Finding an artifact proves AI; finding none across cells that were never opened
# proves very little. A wrong REAL is therefore the more culpable error.

def test_wrong_real_costs_more_than_wrong_ai_at_equal_confidence():
    cfg = RewardConfig(c_confident_wrong=0.5)
    wrong_real = confident_wrong_penalty(_traj_with_belief(0.1, REAL), AI, cfg)
    wrong_ai = confident_wrong_penalty(_traj_with_belief(0.9, AI), REAL, cfg)
    assert wrong_real < wrong_ai < 0
    assert wrong_real == pytest.approx(wrong_ai * cfg.c_confident_wrong_real_mult)


def test_correct_verdicts_still_pay_no_confidence_penalty():
    cfg = RewardConfig()
    assert confident_wrong_penalty(_traj_with_belief(0.9, AI), AI, cfg) == 0.0
    assert confident_wrong_penalty(_traj_with_belief(0.1, REAL), REAL, cfg) == 0.0


# --------------------------------------------------------------------------- #
# confidence is graded by a proper rule only (2026-11-15)
# --------------------------------------------------------------------------- #
def test_confident_wrong_is_off_by_default():
    # Charging confidence only when wrong makes confidence 0 optimal at every
    # accuracy: deflation, not calibration.
    t = _traj_with_belief(0.95, AI)
    assert confident_wrong_penalty(t, REAL, RewardConfig()) == 0.0


def test_expected_reward_peaks_at_the_true_probability():
    # The property the whole calibration argument rests on. If the evidence makes
    # the image AI with probability q, reporting q beats both hedging and
    # overclaiming, in expectation over the truth.
    def expected(p, q):
        r_ai, _ = compute_episode_reward(_traj_with_belief(p, AI), AI)
        r_real, _ = compute_episode_reward(_traj_with_belief(p, AI), REAL)
        return q * r_ai + (1 - q) * r_real

    for q in (0.6, 0.7, 0.9):
        grid = [i / 20 for i in range(10, 21)]          # beliefs 0.50 .. 1.00, verdict AI
        best = max(grid, key=lambda p: expected(p, q))
        assert best == pytest.approx(q, abs=0.05)


def test_confidence_pays_when_right():
    loud, _ = compute_episode_reward(_traj_with_belief(0.95, AI), AI)
    hedge, _ = compute_episode_reward(_traj_with_belief(0.6, AI), AI)
    assert loud - hedge > 0.2
