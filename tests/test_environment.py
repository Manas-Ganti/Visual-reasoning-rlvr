"""Environment transition / budget / grid tests. Uses a synthetic manifest so it
needs no dataset download (CI-friendly)."""

import json
import os

import pytest
from PIL import Image

from data import degradation as degrade
from env import grid
from env.environment import InvestigationEnv


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def manifest(tmp_path):
    rows = []
    for i, label in enumerate((1, 0)):
        img = Image.new("RGB", (300, 300), (i * 10, 50, 90))
        p = tmp_path / f"img_{i}.png"
        img.save(p)
        rows.append({"id": f"s{i}", "file_name": str(p), "label": label, "split": "test"})
    mpath = tmp_path / "manifest.jsonl"
    mpath.write_text("\n".join(json.dumps(r) for r in rows))
    return str(mpath)


def _env(manifest, **kw):
    return InvestigationEnv(manifest_path=manifest, shuffle=False, **kw)


# --------------------------------------------------------------------------- #
# Grid geometry
# --------------------------------------------------------------------------- #
def test_num_cells():
    assert grid.num_cells(4) == 16


def test_cell_bbox_covers_edges():
    # cell 16 (bottom-right) of a 4x4 grid must reach the true image edge.
    assert grid.cell_bbox(300, 300, 16, 4) == (225, 225, 300, 300)
    assert grid.cell_bbox(300, 300, 1, 4) == (0, 0, 75, 75)


def test_cell_bbox_out_of_range():
    with pytest.raises(ValueError):
        grid.cell_bbox(300, 300, 17, 4)


def test_point_to_cell():
    assert grid.point_to_cell(10, 10, 300, 300, 4) == 1
    assert grid.point_to_cell(290, 290, 300, 300, 4) == 16
    assert grid.point_to_cell(150, 10, 300, 300, 4) == 3


def test_crop_and_overview_sizes():
    img = Image.new("RGB", (300, 300))
    crop = grid.crop_cell(img, 6, grid=4, upscale_to=336)
    assert max(crop.size) == 336
    ov = grid.make_overview(img, long_edge=140, restore_to=300)
    assert max(ov.size) == 300  # restored size, but detail destroyed


# --------------------------------------------------------------------------- #
# Degradation
# --------------------------------------------------------------------------- #
def test_degradation_levels_run():
    img = Image.new("RGB", (300, 300), (120, 120, 120))
    for level in degrade.LEVELS:
        out = degrade.apply(img, level)
        assert out.size == (300, 300)
    with pytest.raises(ValueError):
        degrade.apply(img, "bogus")


# --------------------------------------------------------------------------- #
# Environment transitions
# --------------------------------------------------------------------------- #
def test_reset_shows_overview_only(manifest):
    env = _env(manifest)
    obs, info = env.reset(options={"index": 0})
    assert len(obs["images"]) == 1
    assert obs["inspects_remaining"] == 4
    assert info["ground_truth"] == "AI"  # label 1


def test_inspect_reveals_and_costs_budget(manifest):
    env = _env(manifest)
    env.reset(options={"index": 0})
    obs, r, term, trunc, info = env.step("HYPOTHESIS: x\nACTION: INSPECT 6")
    assert not term and not trunc
    assert len(obs["images"]) == 2
    assert obs["inspects_remaining"] == 3
    assert info["inspected_cells"] == [6]
    assert r == 0.0  # reward credited only at episode end


def test_repeated_inspect_wastes_no_budget(manifest):
    env = _env(manifest)
    env.reset(options={"index": 0})
    env.step("ACTION: INSPECT 6")
    obs, r, term, trunc, info = env.step("ACTION: INSPECT 6")
    assert obs["inspects_remaining"] == 3  # unchanged
    assert len(obs["images"]) == 2         # no new reveal


def test_correct_verdict_positive_reward(manifest):
    env = _env(manifest)
    env.reset(options={"index": 0})  # AI
    obs, r, term, trunc, info = env.step("ACTION: VERDICT AI confidence=0.8")
    assert term
    assert info["correct"] is True
    assert r > 0


def test_wrong_confident_verdict_negative_reward(manifest):
    env = _env(manifest)
    env.reset(options={"index": 0})  # AI
    obs, r, term, trunc, info = env.step("ACTION: VERDICT REAL confidence=0.9")
    assert term
    assert info["correct"] is False
    assert r < 0
    assert info["reward_breakdown"]["verdict_correct"] == -1.0
    # Confidence is graded by Brier on P(fake) now; confident_wrong is retired.
    assert info["reward_breakdown"]["confident_wrong"] == 0.0


def test_budget_exhaustion_then_truncation(manifest):
    env = _env(manifest, max_inspects=2)
    env.reset(options={"index": 0})
    term = trunc = False
    steps = 0
    # Never emit a verdict; env must truncate (no-answer) without hanging.
    while not (term or trunc) and steps < 20:
        obs, r, term, trunc, info = env.step(f"ACTION: INSPECT {steps % 16 + 1}")
        steps += 1
    assert trunc
    assert info["inspects_used"] <= 2  # budget respected
    assert info["reward_breakdown"]["no_answer"] < 0


def test_invalid_action_gives_feedback(manifest):
    env = _env(manifest)
    env.reset(options={"index": 0})
    obs, r, term, trunc, info = env.step("I am not sure.")
    assert info["action_type"] == "invalid"
    assert not term
    last = obs["messages"][-1]
    assert last["role"] == "user"


def test_get_trace_schema(manifest):
    env = _env(manifest)
    env.reset(options={"index": 0})
    env.step("HYPOTHESIS: iris\nACTION: INSPECT 6")
    env.step("FINDING: ARTIFACT\nCASE: cell 6 warps.\nP(fake)=0.8\nACTION: VERDICT AI confidence=0.7")
    trace = env.get_trace(global_step=3, phase="train")
    assert trace["answered"] and trace["prediction"] == "AI"
    assert trace["correct"] is True
    assert len(trace["turns"]) == 2
    assert trace["final_p_fake"] == 0.8
    assert trace["turns"][1]["finding"] == "artifact"
    assert set(["verdict_correct", "action_cost"]).issubset(trace["reward_breakdown"])


# --------------------------------------------------------------------------- #
# Overview resolution — the third difficulty axis
# --------------------------------------------------------------------------- #
@pytest.fixture
def textured_manifest(tmp_path):
    """The main fixture paints flat colour, which blur cannot degrade. These
    tests need actual high-frequency content to measure the loss of."""
    import numpy as np

    rng = np.random.default_rng(0)
    rows = []
    for i, label in enumerate((1, 0)):
        noise = rng.integers(0, 256, size=(600, 600, 3), dtype=np.uint8)
        p = tmp_path / f"tex_{i}.png"
        Image.fromarray(noise).save(p)
        rows.append({"id": f"t{i}", "file_name": str(p), "label": label, "split": "test"})
    mpath = tmp_path / "textured.jsonl"
    mpath.write_text("\n".join(json.dumps(r) for r in rows))
    return str(mpath)


def _overview_detail(manifest, long_edge):
    """Variance of the overview a policy actually receives. Blur destroys
    high-frequency content, so a blurrier overview has strictly less of it."""
    import numpy as np

    env = _env(manifest, overview_long_edge=long_edge)
    obs, _ = env.reset(options={"index": 0, "degradation": "clean"})
    arr = np.asarray(obs["images"][0].convert("L"), dtype=float)
    return float(np.var(np.diff(arr, axis=1)))


def test_lower_overview_long_edge_destroys_more_detail(textured_manifest):
    """The flag must change what the agent sees, or it is a knob wired to
    nothing — the whole point is trading overview legibility for INSPECT's
    zoom factor."""
    blurry = _overview_detail(textured_manifest, 70)
    sharper = _overview_detail(textured_manifest, 140)
    assert blurry < sharper, f"70 -> {blurry:.2f} should be below 140 -> {sharper:.2f}"


def test_overview_long_edge_is_recorded_on_the_env(manifest):
    env = _env(manifest, overview_long_edge=70)
    assert env.overview_long_edge == 70


def test_overview_default_is_unchanged(manifest):
    """140 is the documented default; changing it silently would move every
    published pass rate."""
    assert _env(manifest).overview_long_edge == 140


def test_inspect_reveal_is_unaffected_by_overview_setting(textured_manifest):
    """Blurring the overview must not touch the reveal — INSPECT's payoff comes
    from the *gap* between them, so the reveal has to stay at native detail."""
    import numpy as np

    crops = []
    for edge in (70, 140):
        env = _env(textured_manifest, overview_long_edge=edge, max_inspects=4)
        env.reset(options={"index": 0, "degradation": "clean"})
        obs, *_ = env.step("OBSERVATION: x\nREASONING: y\nHYPOTHESIS: z\nACTION: INSPECT 6")
        crops.append(np.asarray(obs["images"][-1].convert("L"), dtype=float))
    assert np.array_equal(crops[0], crops[1])


# --------------------------------------------------------------------------- #
# Final-turn warning
# --------------------------------------------------------------------------- #
# Gate 2 on the cycle-2 SFT checkpoint answered only 68.8% of episodes at budget
# 6. The env told the agent when its inspect BUDGET was gone but never that its
# TURNS were nearly gone, so a last response spent on a repeated cell or a
# malformed action ended the episode with no verdict and the -1.00 no-answer
# penalty. These lock in that the warning arrives, arrives exactly once, and
# never displaces the feedback that was already there.

def _last_user_text(env) -> str:
    for m in reversed(env.state["messages"]):
        if m["role"] == "user":
            return " ".join(p.get("text", "") for p in m["content"])
    return ""


def _drive_to_turn(env, n):
    """Spend n turns on invalid actions, which burn turns but never budget."""
    for _ in range(n):
        env.step("no action line here")


def test_final_turn_warning_on_last_response(manifest):
    env = InvestigationEnv(manifest_path=manifest, max_inspects=4, seed=0, shuffle=False)
    env.reset()
    # max_turns == 7; after turn 6 the agent has exactly one response left.
    _drive_to_turn(env, env.max_turns - 1)
    assert "LAST RESPONSE" in _last_user_text(env)


def test_no_warning_before_the_last_turn(manifest):
    env = InvestigationEnv(manifest_path=manifest, max_inspects=4, seed=0, shuffle=False)
    env.reset()
    _drive_to_turn(env, env.max_turns - 2)
    assert "LAST RESPONSE" not in _last_user_text(env)


def test_warning_does_not_add_a_second_user_message(manifest):
    """Consecutive user turns break the chat template; the warning must merge."""
    env = InvestigationEnv(manifest_path=manifest, max_inspects=4, seed=0, shuffle=False)
    env.reset()
    _drive_to_turn(env, env.max_turns - 1)
    roles = [m["role"] for m in env.state["messages"]]
    assert not any(a == b == "user" for a, b in zip(roles, roles[1:]))


def test_warning_preserves_existing_feedback(manifest):
    """The invalid-action guidance must survive the warning being appended."""
    env = InvestigationEnv(manifest_path=manifest, max_inspects=4, seed=0, shuffle=False)
    env.reset()
    _drive_to_turn(env, env.max_turns - 1)
    text = _last_user_text(env)
    assert "no valid ACTION line" in text and "LAST RESPONSE" in text


def test_answering_on_the_final_turn_still_terminates(manifest):
    env = InvestigationEnv(manifest_path=manifest, max_inspects=4, seed=0, shuffle=False)
    env.reset()
    _drive_to_turn(env, env.max_turns - 1)
    _, reward, terminated, truncated, _ = env.step("ACTION: VERDICT AI confidence=0.6")
    assert terminated and not truncated
    assert env.state["trajectory"].answered
