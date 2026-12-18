"""compare_arms: the paired comparison that decides whether an arm 'beats the baseline'.

What is pinned: the bootstrap is paired (same resamples for both arms), a gain too small
for n is reported as undetected and not as a win, the exact McNemar is right, arms
scored on different images are refused, and calibration is fitted per arm on the
requested split and never on test.
"""

import json
import random
import subprocess
import sys

import pytest

sys.path.insert(0, "tools")
import compare_arms as ca  # noqa: E402
from prior_shift import auc  # noqa: E402


def make_scores(strength, n=160, seed=0, shift=-3.0, ids=None, labels=None):
    """logit = shift + strength * (label ? +1 : -1) + noise. Same images every call."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        label = labels[i] if labels else i % 2
        z = shift + strength * (1 if label else -1) + rng.gauss(0, 1.5)
        out.append((ids[i] if ids else f"img{i}", label, z))
    return out


def records(rows, split):
    return [{"id": i, "split": split, "label": l, "logit": z, "p_ai": 0.5} for i, l, z in rows]


def write(tmp_path, name, strength, seed, splits=("val", "test"), n=160):
    recs = []
    for sp in splits:
        # SAME image ids and labels across arms, different noise per arm via the seed
        recs += records([(f"{sp}{i}", l, z) for i, l, z in make_scores(
            strength, n, seed=seed + {"val": 1, "test": 2}.get(sp, 3))], sp)
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps({"meta": {}, "records": recs}))
    return p


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def test_bootstrap_indices_are_shared_and_deterministic():
    a = ca.bootstrap_indices(20, 5, seed=1)
    assert a == ca.bootstrap_indices(20, 5, seed=1) and a != ca.bootstrap_indices(20, 5, seed=2)
    assert all(len(s) == 20 and max(s) < 20 for s in a)


def test_mcnemar_exact_values():
    assert ca.mcnemar_exact(0, 0) == 1.0
    assert ca.mcnemar_exact(5, 5) == 1.0
    assert ca.mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert ca.mcnemar_exact(23, 24) > 0.99                    # the GRPO-vs-base counts from the ledger run


def test_verdict_rule():
    assert ca.verdict(0.05, (0.02, 0.08), 0.03) == "WIN"
    assert "smaller" in ca.verdict(0.02, (0.005, 0.04), 0.03)
    assert ca.verdict(0.05, (-0.01, 0.10), 0.03).startswith("NO DIFFERENCE")
    assert ca.verdict(-0.06, (-0.1, -0.02), 0.03) == "LOSS"


def test_interval_ignores_nan_and_brackets_the_median():
    lo, hi = ca.interval([float("nan")] + [float(i) for i in range(100)])
    assert 0 <= lo < 50 < hi <= 99


def test_paired_difference_is_tighter_than_two_independent_intervals():
    """The reason to pair: two arms that move together have a small, tight difference."""
    rng = random.Random(0)
    y = [i % 2 for i in range(150)]
    z1 = [(2.0 if l else -2.0) + rng.gauss(0, 1.5) for l in y]
    z2 = [v + rng.gauss(0, 0.2) for v in z1]                   # nearly the same arm
    samples = ca.bootstrap_indices(150, 600, 0)
    diffs = [a - b for a, b in zip(ca.boot_metric(auc, z1, y, samples), ca.boot_metric(auc, z2, y, samples))]
    lo, hi = ca.interval(diffs)
    lo1, hi1 = ca.interval(ca.boot_metric(auc, z1, y, samples))
    assert (hi - lo) < (hi1 - lo1) / 2


# --------------------------------------------------------------------------- #
# alignment
# --------------------------------------------------------------------------- #
def test_align_refuses_arms_with_different_labels(tmp_path):
    a = {"test": {"x": (0.1, 1), "y": (0.2, 0)}}
    b = {"test": {"x": (0.3, 0), "y": (0.4, 0)}}
    with pytest.raises(SystemExit):
        ca.align({"a": a, "b": b}, "test")


def test_align_uses_the_intersection_and_says_so(capsys):
    a = {"test": {"x": (0.1, 1), "y": (0.2, 0), "z": (0.0, 1)}}
    b = {"test": {"x": (0.3, 1), "y": (0.4, 0)}}
    ids, logits, labels = ca.align({"a": a, "b": b}, "test")
    assert ids == ["x", "y"] and labels == [1, 0] and logits["a"] == [0.1, 0.2]
    assert "dropped" in capsys.readouterr().out


def test_align_refuses_disjoint_images():
    with pytest.raises(SystemExit):
        ca.align({"a": {"test": {"x": (0, 1)}}, "b": {"test": {"y": (0, 1)}}}, "test")


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
def test_calibration_is_fitted_on_the_requested_split_only():
    rng = random.Random(0)
    arm = {"val": {f"v{i}": (rng.gauss(2 if i % 2 else -2, 1), i % 2) for i in range(200)},
           "test": {f"t{i}": (-9.0, i % 2) for i in range(50)}}        # poison the test split
    ab = ca.calibration(arm, ["val"])
    assert ab is not None and ab[0] > 0 and abs(ab[1]) < 1.0
    assert ca.calibration(arm, ["train"]) is None                     # nothing to fit on


# --------------------------------------------------------------------------- #
# end to end
# --------------------------------------------------------------------------- #
def run(tmp_path, *args):
    return subprocess.run([sys.executable, "tools/compare_arms.py", *args],
                          capture_output=True, text=True)


def test_cli_detects_a_large_gain_and_not_a_null_one(tmp_path):
    zero = write(tmp_path, "zero", 1.0, seed=1)
    strong = write(tmp_path, "strong", 2.6, seed=1)
    twin = write(tmp_path, "twin", 1.0, seed=1)                        # identical process, same noise
    out = run(tmp_path, "--arm", f"zero-shot={zero}", "--arm", f"strong={strong}",
              "--arm", f"twin={twin}", "--draws", "400", "--json-out", str(tmp_path / "o.json"))
    assert out.returncode == 0, out.stderr
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["diffs"]["strong"]["verdict"] == "WIN"
    assert res["diffs"]["twin"]["verdict"].startswith("NO DIFFERENCE")
    assert res["arms"]["strong"]["auc"] > res["arms"]["zero-shot"]["auc"]
    assert "Paired differences vs 'zero-shot'" in out.stdout


def test_cli_never_calibrates_on_test_and_reports_when_it_cannot(tmp_path):
    zero = write(tmp_path, "zero", 1.0, seed=1, splits=("test",))      # no val scores at all
    other = write(tmp_path, "other", 2.0, seed=1, splits=("test",))
    out = run(tmp_path, "--arm", f"a={zero}", "--arm", f"b={other}", "--draws", "100")
    assert out.returncode == 0 and "n/a" in out.stdout
    bad = run(tmp_path, "--arm", f"a={zero}", "--fit-splits", "val,test")
    assert bad.returncode != 0
