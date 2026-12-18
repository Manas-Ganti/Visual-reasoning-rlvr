"""Reporting tests: the collapse detector, the per-generator breakdown, and the
pre-GRPO group-variance gate.

All three are pure functions over episode-result dicts, so they are cheap to
test and worth testing — each exists to make a specific silent failure loud, and
a reporting function that quietly returns the wrong shape restores the silence.
"""

import sys

from env.reward import RewardConfig
from eval.harness import (class_breakdown, compute_metrics, evidence_report,
                          per_generator, probability_scores)

sys.path.insert(0, "tools")
from group_variance_probe import outcome_component, summarize, verdict_line  # noqa: E402


def ep(index, truth, pred, reward=0.0, answered=True):
    return {
        "index": index,
        "ground_truth": truth,
        "predicted": pred,
        "correct": pred == truth,
        "answered": answered,
        "episode_reward": reward,
        "inspects_used": 1,
        "confidence": 0.8,
    }


# --------------------------------------------------------------------------- #
# class_breakdown — the failure the face substrate hid
# --------------------------------------------------------------------------- #
def test_class_collapse_is_visible():
    """Answering REAL for everything: respectable accuracy, zero signal."""
    results = [ep(i, "AI", "REAL") for i in range(57)] + [ep(i, "REAL", "REAL") for i in range(43)]
    cb = class_breakdown(results)
    assert cb["AI"]["AI"] == 0          # zero recall on the positive class
    assert cb["AI"]["REAL"] == 57
    assert cb["predicted_AI_rate"] == 0.0
    # ... while the aggregate looks merely mediocre, which is the whole problem.
    assert compute_metrics(results)["accuracy"] == 0.43


def test_class_breakdown_counts_unanswered():
    results = [ep(0, "AI", None, answered=False), ep(1, "AI", "AI")]
    cb = class_breakdown(results)
    assert cb["AI"]["no_answer"] == 1
    assert cb["predicted_AI_rate"] == 1.0  # over ANSWERED episodes only


def test_class_breakdown_on_a_healthy_split():
    results = [ep(0, "AI", "AI"), ep(1, "AI", "REAL"), ep(2, "REAL", "REAL"), ep(3, "REAL", "AI")]
    cb = class_breakdown(results)
    assert cb["AI"] == {"n": 2, "AI": 1, "REAL": 1, "no_answer": 0}
    assert cb["predicted_AI_rate"] == 0.5


# --------------------------------------------------------------------------- #
# per_generator
# --------------------------------------------------------------------------- #
def test_per_generator_separates_strong_and_blind():
    records = [{"generator": "biggan"}] * 2 + [{"generator": "midjourney"}] * 2
    results = [ep(0, "AI", "AI"), ep(1, "AI", "AI"), ep(2, "AI", "REAL"), ep(3, "AI", "REAL")]
    rows = {r["generator"]: r for r in per_generator(results, records)}
    assert rows["biggan"]["recall"] == 1.0
    assert rows["midjourney"]["recall"] == 0.0


def test_per_generator_empty_without_the_field():
    records = [{}, {}]
    assert per_generator([ep(0, "AI", "AI"), ep(1, "REAL", "REAL")], records) == []


def test_per_generator_is_sorted():
    records = [{"generator": "wukong"}, {"generator": "adm"}]
    rows = per_generator([ep(0, "AI", "AI"), ep(1, "AI", "AI")], records)
    assert [r["generator"] for r in rows] == ["adm", "wukong"]


# --------------------------------------------------------------------------- #
# group variance — the pre-GRPO gate
# --------------------------------------------------------------------------- #
CFG = RewardConfig()


def _group(index, corrects, rewards=None):
    rewards = rewards or [0.0] * len(corrects)
    return [ep(index, "AI", "AI" if c else "REAL", reward=r) for c, r in zip(corrects, rewards)]


def test_all_wrong_groups_have_no_outcome_signal():
    """The face-substrate scenario: every rollout wrong, so the outcome term is
    constant and only the process terms move the advantage."""
    groups = {i: _group(i, [False] * 8, rewards=[0.1 * j for j in range(8)]) for i in range(10)}
    s = summarize(groups, CFG)
    assert s["all_wrong"] == 1.0
    assert s["usable_groups"] == 0.0
    assert s["mean_outcome_sd"] == 0.0     # dead
    assert s["mean_total_sd"] > 0.0        # but the gradient does NOT vanish
    assert "DO NOT LAUNCH" in verdict_line(s)
    assert "too hard" in verdict_line(s)


def test_all_correct_groups_are_also_dead():
    groups = {i: _group(i, [True] * 8) for i in range(10)}
    s = summarize(groups, CFG)
    assert s["all_correct"] == 1.0
    assert s["usable_groups"] == 0.0
    assert "too easy" in verdict_line(s)


def test_mixed_groups_are_usable():
    groups = {i: _group(i, [True, True, True, True, False, False, False, False]) for i in range(10)}
    s = summarize(groups, CFG)
    assert s["usable_groups"] == 1.0
    assert s["mean_pass_rate"] == 0.5
    assert s["mean_outcome_sd"] == CFG.w_correct  # maximal spread on a 50/50 split
    assert "HEALTHY" in verdict_line(s)


def test_thin_band_is_flagged_but_not_blocked():
    groups = {i: _group(i, [True] * 8) for i in range(8)}
    groups.update({i: _group(i, [True] * 6 + [False] * 2) for i in range(8, 10)})
    s = summarize(groups, CFG)
    assert s["usable_groups"] == 0.2
    assert "THIN" in verdict_line(s)


def test_outcome_component_is_symmetric():
    assert outcome_component(True, CFG) == CFG.w_correct
    assert outcome_component(False, CFG) == -CFG.w_correct


def test_summarize_counts_groups_and_rollouts():
    groups = {i: _group(i, [True, False]) for i in range(3)}
    s = summarize(groups, CFG)
    assert s["groups"] == 3 and s["rollouts"] == 6


# --------------------------------------------------------------------------- #
# Proper scores and the evidence ledger
# --------------------------------------------------------------------------- #
def test_always_half_scores_one_bit():
    s = probability_scores([{"p_fake": 0.5, "ground_truth": "AI"},
                            {"p_fake": 0.5, "ground_truth": "REAL"}])
    assert s["ignorance"] == 1.0 and s["brier"] == 0.25 and s["p_fake_coverage"] == 1.0


def test_ignorance_is_clipped_and_missing_beliefs_are_counted():
    s = probability_scores([{"p_fake": 0.0, "ground_truth": "AI"},
                            {"p_fake": None, "ground_truth": "AI"}])
    assert 6.6 < s["ignorance"] < 6.7          # -log2(0.01), not infinity
    assert s["brier"] == 1.0
    assert s["p_fake_coverage"] == 0.5


def test_no_beliefs_gives_no_scores():
    s = probability_scores([{"ground_truth": "AI"}])
    assert s["brier"] is None and s["ignorance"] is None


def test_evidence_report_flags_unsupported_ai_verdicts():
    rep = evidence_report([
        {"predicted": "AI", "findings": ["clean", "clean"]},
        {"predicted": "AI", "findings": ["not_there", "artifact"], "early_p_fake": True},
    ])
    assert rep["ai_without_artifact"] == 0.5
    assert rep["first_finding_agreement"] == 0.5   # NOT THERE is skipped
    assert rep["early_p_fake"] == 0.5
    assert rep["real_with_artifact"] is None


# --------------------------------------------------------------------------- #
# SFT: loss on assistant turns only, and the replay budget
# --------------------------------------------------------------------------- #
def test_sft_labels_cover_only_assistant_turns():
    from training.sft import assistant_only_labels

    head, end = [1, 2], 9
    #      system      user        assistant       user       assistant      pad
    ids = [5, 5, 9,  1, 7, 6, 9,  1, 2, 30, 31, 9,  1, 7, 9,  1, 2, 40, 9,  0, 0]
    kept = [(i, x) for i, x in enumerate(assistant_only_labels(ids, head, end)) if x != -100]
    assert kept == [(9, 30), (10, 31), (11, 9), (17, 40), (18, 9)]


def test_over_budget_traces_are_dropped_unless_they_are_many():
    import pytest

    from training.sft import drop_over_budget

    ok = {"actions": ["ACTION: INSPECT 1", "ACTION: VERDICT AI confidence=0.9"]}
    over = {"actions": [f"ACTION: INSPECT {i}" for i in range(1, 8)]}
    assert drop_over_budget([ok] * 19 + [over], 6) == [ok] * 19
    with pytest.raises(SystemExit):
        drop_over_budget([ok, over], 6)


def test_limit_takes_both_classes_from_a_class_sorted_manifest():
    from training.common import limit_balanced

    records = [{"label": 0}] * 100 + [{"label": 1}] * 100
    picked = limit_balanced(list(range(200)), records, 40)
    assert sum(records[i]["label"] for i in picked) == 20 and len(picked) == 40
    assert limit_balanced(list(range(200)), records, None) == list(range(200))
    # one class running out must not shorten the sample
    assert len(limit_balanced(list(range(103)), records[:103], 40)) == 40


def test_cell_choice_helpers(tmp_path):
    import json
    import random
    import sys

    sys.path.insert(0, "tools")
    from cell_choice_probe import load_agent_runs, matched_random, paired_bootstrap

    f = tmp_path / "ep.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [
        {"episode_id": "a", "phase": "eval-policy", "inspected_cells": [9, 2], "final_p_fake": 0.8},
        {"episode_id": "a", "phase": "eval-policy", "inspected_cells": [1], "final_p_fake": 0.1},
        {"episode_id": "b", "phase": "eval-base", "inspected_cells": [3]},
        {"episode_id": "c", "phase": "eval-policy", "degradation": "jpeg", "inspected_cells": [4]},
    ]))
    assert load_agent_runs(str(f), "eval-policy") == {"a": {"cells": [2, 9], "p_fake": 0.8}}
    assert load_agent_runs(str(f)).keys() == {"a", "b"}

    cells = matched_random(random.Random(0), 16, 6)
    assert len(cells) == len(set(cells)) == 6 and all(1 <= c <= 16 for c in cells)
    assert matched_random(random.Random(0), 16, 0) == []

    ids = [f"i{n}" for n in range(60)]
    labels = {i: n % 2 for n, i in enumerate(ids)}
    good = {i: 0.9 if labels[i] else 0.1 for i in ids}
    flat = {i: 0.5 for i in ids}
    lo, hi = paired_bootstrap(good, flat, labels, n=200)
    assert lo > 0.3 and hi <= 0.5 + 1e-9


def test_eval_logs_every_ranks_episodes(tmp_path, monkeypatch):
    import json

    from PIL import Image

    from env.environment import InvestigationEnv
    from eval import harness
    from training import common

    rows = []
    for i, label in enumerate((1, 0)):
        p = tmp_path / f"i{i}.png"
        Image.new("RGB", (300, 300), (i * 10, 50, 90)).save(p)
        rows.append({"id": f"s{i}", "file_name": str(p), "label": label, "split": "test"})
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows))

    class Policy:
        def act(self, obs, **_):
            return {"text": "OBSERVATION: x\nFINDING: CLEAN\nCASE:\nnone\nP(fake)=0.3\n"
                            "ACTION: VERDICT REAL confidence=0.7"}

    class Logger:
        def __init__(self):
            self.rows = []

        def log(self, episode, force=False):
            self.rows.append(episode)

    # Two ranks: this one runs the first job, the other runs the second.
    other = {"episode_id": "from-other-rank"}
    monkeypatch.setattr(common, "shard", lambda jobs: jobs[:1])
    monkeypatch.setattr(common, "gather_lists",
                        lambda local: local + [other if local and "episode_id" in local[0] else {"index": 1}])

    logger = Logger()
    results = harness.rollout_set(
        Policy(),
        lambda: InvestigationEnv(manifest_path=str(manifest), shuffle=False, max_inspects=2),
        [(0, "clean"), (1, "clean")], 5, 1, logger, "eval-policy")
    assert len(results) == 2
    assert [r["episode_id"] for r in logger.rows] == ["s0", "from-other-rank"]
