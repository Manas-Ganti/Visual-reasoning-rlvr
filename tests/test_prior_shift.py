"""prior_shift: the pure maths that decides what 'shifting the prior' means.

The tool exists to separate two things that accuracy conflates: how well the model
RANKS the images (AUC) and where it puts its decision threshold (the prior). The
properties worth pinning are the ones that keep them separate — an offset must not
move AUC, must hit the rate it was asked for, and must be fitted on val alone.
"""

import json
import math
import random
import subprocess
import sys

sys.path.insert(0, "tools")
import prior_shift as ps  # noqa: E402


def lean_real_scores(n=200, seed=0, shift=-3.0):
    """Two overlapping classes whose logits sit well below zero: a model that ranks
    fine and says REAL for nearly everything."""
    rng = random.Random(seed)
    z, y = [], []
    for i in range(n):
        label = i % 2
        z.append(rng.gauss(1.0 if label else -1.0, 1.0) + shift)
        y.append(label)
    return z, y


def test_logit_is_finite_at_saturation():
    assert math.isfinite(ps.logit(0.0)) and math.isfinite(ps.logit(1.0))
    assert ps.logit(0.5) == 0.0


def test_fit_offset_hits_the_requested_ai_call_rate():
    z, _ = lean_real_scores()
    for target in (0.25, 0.5, 0.7):
        b = ps.fit_offset_to_rate(z, target)
        rate = sum(1 for v in z if v + b > 0) / len(z)
        assert abs(rate - target) <= 1 / len(z)


def test_fit_offset_edge_targets():
    z = [-2.0, -1.0, 0.5, 3.0]
    assert all(v + ps.fit_offset_to_rate(z, 0.0) <= 0 for v in z)
    assert all(v + ps.fit_offset_to_rate(z, 1.0) > 0 for v in z)


def test_offset_does_not_change_auc_but_does_change_the_prior():
    z, y = lean_real_scores()
    before = ps.summarize(z, y)
    after = ps.summarize(z, y, offset=ps.fit_offset_to_rate(z, 0.5))
    assert before["auc"] == after["auc"]
    assert before["ai_call_rate"] < 0.1          # the lean toward REAL
    assert abs(after["ai_call_rate"] - 0.5) < 0.02
    assert after["acc"] > before["acc"] + 0.2    # all of the gain is threshold


def test_best_accuracy_threshold_beats_default_on_a_leaning_model():
    z, y = lean_real_scores()
    thr, acc = ps.best_accuracy_threshold(z, y)
    assert acc > ps.summarize(z, y)["acc"]
    assert thr < 0                                 # moved toward calling AI


def test_platt_recovers_known_parameters():
    rng = random.Random(1)
    true_a, true_c = 1.7, -0.8
    z = [rng.uniform(-3, 3) for _ in range(4000)]
    y = [1 if rng.random() < ps.sigmoid(true_a * v + true_c) else 0 for v in z]
    a, c = ps.fit_platt(z, y)
    assert abs(a - true_a) < 0.2 and abs(c - true_c) < 0.2


def test_platt_survives_perfectly_separable_data():
    z = [-2.0, -1.5, -1.0, 1.0, 1.5, 2.0]
    y = [0, 0, 0, 1, 1, 1]
    a, c = ps.fit_platt(z, y)
    assert math.isfinite(a) and math.isfinite(c) and a > 0


def test_platt_improves_brier_on_an_overconfident_model():
    rng = random.Random(2)
    z = [rng.gauss(0, 4) for _ in range(2000)]    # logits far too large
    y = [1 if rng.random() < ps.sigmoid(0.4 * v) else 0 for v in z]
    a, c = ps.fit_platt(z, y)
    raw = ps.summarize(z, y)["brier"]
    cal = ps.summarize(z, y, a=a, c=c)["brier"]
    assert cal < raw


def test_brier_and_ignorance_match_the_harness_anchors():
    labels = [1, 0, 1, 0]
    half = [0.5] * 4
    assert ps.brier(half, labels) == 0.25
    assert abs(ps.ignorance_bits(half, labels) - 1.0) < 1e-12
    assert ps.brier([1.0, 0.0, 1.0, 0.0], labels) == 0.0


def test_fit_uses_val_only_and_its_ai_fraction():
    val_z, val_y = lean_real_scores(100, seed=3)
    fit = ps.fit_all(val_z, val_y)
    assert fit["n"] == 100
    assert fit["ai_fraction"] == 0.5
    # the same fit applied to unseen data of the same distribution still shifts it
    test_z, test_y = lean_real_scores(100, seed=4)
    assert ps.summarize(test_z, test_y, offset=fit["offset"])["acc"] > \
        ps.summarize(test_z, test_y)["acc"] + 0.2


def test_cli_fits_from_a_saved_scores_file(tmp_path):
    """The CPU stage end to end, with no GPU and no model."""
    records = []
    for split, seed in (("val", 5), ("test", 6)):
        z, y = lean_real_scores(80, seed=seed)
        records += [{"id": f"{split}{i}", "split": split, "label": l,
                     "p_ai": ps.sigmoid(v), "logit": v} for i, (v, l) in enumerate(zip(z, y))]
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"meta": {"model": "fake"}, "records": records}))
    out = subprocess.run([sys.executable, "tools/prior_shift.py", "--scores-in", str(scores)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "=== TEST (report this)" in out.stdout and "offset to fit AI fraction" in out.stdout
    fit = json.loads((tmp_path / "scores_fit.json").read_text())
    assert fit["fit"]["n"] == 80


def test_platt_row_of_the_report_calls_AI_exactly_where_the_platt_probability_exceeds_half():
    """Regression: the report applied -c/a instead of +c/a, so the Platt row called almost
    nothing AI (accuracy 0.506, AI-call 0.6%) on real scores while its Brier was right."""
    z, y = lean_real_scores(300, seed=7)
    fit = ps.fit_all(z, y)
    assert fit["platt_c"] > 0 and fit["platt_a"] > 0           # a lean toward REAL needs +c
    text = ps.format_report(fit, [("TEST", z, y)])
    row = next(l for l in text.splitlines() if "platt" in l)
    expect = sum((fit["platt_a"] * v + fit["platt_c"] > 0) == bool(l) for v, l in zip(z, y)) / len(z)
    cols = row.split()
    got_acc = float(cols[-7])                                   # acc column
    assert abs(got_acc - expect) < 6e-4
    call = sum(fit["platt_a"] * v + fit["platt_c"] > 0 for v in z) / len(z)
    assert abs(float(cols[-6].rstrip("%")) / 100 - call) < 6e-4


def _records(split, n, seed):
    z, y = lean_real_scores(n, seed=seed)
    return [{"id": f"{split}{i}", "split": split, "label": l, "p_ai": ps.sigmoid(v), "logit": v}
            for i, (v, l) in enumerate(zip(z, y))]


def _run(tmp_path, files, *extra):
    return subprocess.run([sys.executable, "tools/prior_shift.py", "--scores-in", *map(str, files),
                           *extra], capture_output=True, text=True)


def test_fit_on_train_merges_files_and_shows_val_as_held_out(tmp_path):
    a, b = tmp_path / "vt.json", tmp_path / "tr.json"
    a.write_text(json.dumps({"meta": {"model": "fake"}, "records": _records("val", 60, 1) + _records("test", 60, 2)}))
    b.write_text(json.dumps({"meta": {}, "records": _records("train", 400, 3)}))
    out = _run(tmp_path, [a, b], "--fit-splits", "train")
    assert out.returncode == 0, out.stderr
    assert "fit on train only (n=400)" in out.stdout
    assert "VAL (held out from the fit)" in out.stdout and "FIT DATA (train)" in out.stdout
    fit = json.loads((tmp_path / "vt_fit.json").read_text())["fit"]
    assert fit["fit_splits"] == ["train"] and fit["n"] == 400


def test_the_test_split_can_never_be_fitted_on(tmp_path):
    a = tmp_path / "s.json"
    a.write_text(json.dumps({"meta": {}, "records": _records("val", 40, 1) + _records("test", 40, 2)}))
    out = _run(tmp_path, [a], "--fit-splits", "val,test")
    assert out.returncode != 0 and "must not include test" in (out.stderr + out.stdout)


def test_scores_without_the_fit_or_test_split_are_saved_not_fitted(tmp_path):
    a = tmp_path / "train_only.json"
    a.write_text(json.dumps({"meta": {}, "records": _records("train", 40, 1)}))
    out = _run(tmp_path, [a])                                    # default fit split = val
    assert out.returncode == 0 and "not fitting yet" in out.stdout
    assert not (tmp_path / "train_only_fit.json").exists()
