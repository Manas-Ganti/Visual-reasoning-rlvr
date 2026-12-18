"""Direct mode: full-resolution image, one verdict-first answer.

Pinned here: the parser reads the LEADING word as the verdict (a REASON that says
"the verdict is AI" must not override it), the ledger formats still parse exactly as
before, and the environment is one turn with no grid, no blur and a clean reward.
"""

import json

import pytest
from PIL import Image

from env import prompts
from env.environment import InvestigationEnv
from env.reward import RewardConfig, compute_episode_reward
from env.trajectory import AI, INVALID, REAL, VERDICT, parse_turn


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def test_leading_word_is_the_verdict():
    e = parse_turn("AI\nP(fake)=0.83\nREASON: the sign text is garbled")
    assert (e.action_type, e.verdict, e.p_fake) == (VERDICT, AI, 0.83)
    assert e.confidence == pytest.approx(0.83)


def test_real_confidence_is_the_probability_on_the_chosen_side():
    e = parse_turn("REAL\nP(fake)=0.2\nREASON: natural grain")
    assert e.verdict == REAL and e.confidence == pytest.approx(0.8)


def test_reason_mentioning_the_other_verdict_cannot_override_the_lead():
    e = parse_turn("REAL\nP(fake)=0.2\nREASON: I would not say the verdict is AI here")
    assert e.verdict == REAL


def test_case_and_emphasis_are_tolerated():
    assert parse_turn("  ai\nP(fake)=0.9").verdict == AI
    assert parse_turn("**REAL**\nP(fake)=0.1").verdict == REAL


def test_bare_word_without_probability_is_still_a_verdict():
    e = parse_turn("AI")
    assert e.action_type == VERDICT and e.p_fake is None and e.confidence is None


def test_prose_or_preamble_is_invalid():
    assert parse_turn("AI is likely").action_type == INVALID
    assert parse_turn("Let me think.\nREAL").action_type == INVALID
    assert parse_turn("").action_type == INVALID


def test_ledger_turns_parse_as_before():
    insp = parse_turn("OBSERVATION: x\nHYPOTHESIS: y\nACTION: INSPECT 4")
    assert insp.action_type == "inspect" and insp.cell == 4
    final = parse_turn("OBSERVATION: a\nP(fake)=0.3\nACTION: VERDICT REAL confidence=0.7")
    assert final.verdict == REAL and final.confidence == 0.7


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #
@pytest.fixture
def manifest(tmp_path):
    rows = []
    for i, label in enumerate((1, 0)):
        p = tmp_path / f"img_{i}.png"
        Image.new("RGB", (640, 480), (i * 10, 50, 90)).save(p)
        rows.append({"id": f"s{i}", "file_name": str(p), "label": label, "split": "test"})
    m = tmp_path / "manifest.jsonl"
    m.write_text("\n".join(json.dumps(r) for r in rows))
    return str(m)


def _env(manifest):
    return InvestigationEnv(manifest_path=manifest, shuffle=False, mode="direct")


def test_rejects_an_unknown_mode(manifest):
    with pytest.raises(ValueError):
        InvestigationEnv(manifest_path=manifest, mode="zoom")


def test_direct_env_shows_the_whole_image_and_the_direct_prompt(manifest):
    env = _env(manifest)
    obs, _ = env.reset(options={"index": 0})
    assert env.max_inspects == 0 and env.max_turns == 2
    assert len(obs["images"]) == 1 and obs["images"][0].size == (640, 480)  # unblurred
    system = obs["messages"][0]["content"][0]["text"]
    assert "INSPECT" not in system and "grid" not in system.lower()
    assert "verdict word FIRST" in system
    assert obs["messages"][1]["content"][1]["text"] == prompts.DIRECT_USER_TEXT


def test_a_correct_verdict_first_answer_ends_the_episode_with_reward(manifest):
    env = _env(manifest)
    env.reset(options={"index": 0})                          # label 1 = AI
    _, reward, terminated, truncated, info = env.step("AI\nP(fake)=0.9\nREASON: x")
    assert terminated and not truncated
    assert info["correct"] is True and info["predicted_verdict"] == AI
    assert reward > 1.5          # verdict 1.0 + belief_brier 0.8 * (1 - 0.01) + consistency
    assert info["reward_breakdown"]["verdict_correct"] == 1.0


def test_a_wrong_answer_scores_below_a_right_one(manifest):
    env = _env(manifest)
    env.reset(options={"index": 0})
    _, wrong, *_ = env.step("REAL\nP(fake)=0.1\nREASON: x")
    env.reset(options={"index": 0})
    _, right, *_ = env.step("AI\nP(fake)=0.9\nREASON: x")
    assert right > wrong


def test_one_retry_then_truncated_with_no_answer(manifest):
    env = _env(manifest)
    env.reset(options={"index": 0})
    _, _, t1, tr1, _ = env.step("Hmm, let me look closely.")
    assert not t1 and not tr1
    last_user = env.state["messages"][-1]["content"][0]["text"]
    assert last_user == prompts.DIRECT_INVALID_FEEDBACK       # no ledger wording
    _, reward, t2, tr2, info = env.step("INSPECT 3")           # there is no grid
    assert tr2 and info["reward_breakdown"]["no_answer"] < 0
    assert env.state["inspects_used"] == 0


def test_direct_prompt_is_substrate_aware_and_has_no_asymmetry_argument():
    text = prompts.direct_system_prompt("image")
    assert "real photograph" in text
    assert "at most" not in text and "WEAK evidence" not in text
    assert prompts.direct_system_prompt("face") != text


def test_investigate_mode_is_unchanged(manifest):
    env = InvestigationEnv(manifest_path=manifest, shuffle=False, max_inspects=4)
    obs, _ = env.reset(options={"index": 0})
    assert env.mode == "investigate" and env.max_turns == 7
    assert "INSPECT" in obs["messages"][0]["content"][0]["text"]
    assert RewardConfig().w_belief_brier == 0.80
