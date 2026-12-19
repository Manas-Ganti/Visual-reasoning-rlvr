"""training/hard_examples.py: pick train images near the calibrated decision boundary."""
import json
import types

import pytest

from training import hard_examples as he


def _data():
    # label, logit. offset 6 -> boundary at logit -6.
    rows = [(0, -9.0), (0, -8.0), (0, -6.5), (0, -3.0), (0, -1.0), (0, -7.0),
            (1, -9.0), (1, -6.0), (1, -5.0), (1, 2.0), (1, -4.0), (1, 8.0)]
    recs = [{"id": f"x{i}", "split": "train", "label": lab, "file_name": f"{i}.png"}
            for i, (lab, _) in enumerate(rows)]
    recs += [{"id": "v0", "split": "val", "label": 0, "file_name": "v.png"}]
    scores = {f"x{i}": {"id": f"x{i}", "label": lab, "logit": lg} for i, (lab, lg) in enumerate(rows)}
    scores["v0"] = {"id": "v0", "label": 0, "logit": -6.0}
    return recs, scores


def test_keeps_only_images_within_band_of_the_boundary():
    recs, scores = _data()
    kept, rep = he.select_hard(recs, scores, offset=6.0, band=2.0, balance=False)
    ids = {recs[i]["id"] for i in kept}
    assert ids == {"x1", "x2", "x5", "x7", "x8", "x10"}    # |logit+6| <= 2 (x1 sits exactly on it)
    assert rep["kept"] == 6 and rep["unscored"] == 0


def test_never_selects_val_or_test():
    recs, scores = _data()
    kept, _ = he.select_hard(recs, scores, offset=6.0, band=99.0, balance=False)
    assert all(recs[i]["split"] == "train" for i in kept)
    with pytest.raises(ValueError, match="training images only"):
        he.select_hard(recs, scores, 6.0, 2.0, split="val")


def test_balance_drops_the_furthest_from_boundary_in_the_larger_class():
    recs, scores = _data()
    kept, rep = he.select_hard(recs, scores, offset=6.0, band=4.0, balance=True)
    assert rep["per_class"][0] == rep["per_class"][1]
    # class 0 within band 4: x2(0.5) x5(1) x1(2) x0? |-9+6|=3 -> yes x0(3) x3? |-3+6|=3 yes x4 |-1+6|=5 no
    # class 1 within band 4: x7(0) x8(1) x10(2) x6(3) ; x9 no
    assert rep["per_class"] == {0: 4, 1: 4}
    ids = {recs[i]["id"] for i in kept}
    assert {"x2", "x5", "x1"} <= ids                       # the closest class-0 images survive


def test_wrong_score_file_fails_loudly():
    recs, scores = _data()
    with pytest.raises(ValueError, match="none of the"):
        he.select_hard(recs, {"other": {"label": 0, "logit": 0}}, 6.0, 2.0)
    bad = {k: dict(v) for k, v in scores.items()}
    bad["x0"]["label"] = 1
    with pytest.raises(ValueError, match="label mismatch"):
        he.select_hard(recs, bad, 6.0, 2.0)


def test_empty_class_is_an_error_not_a_silent_one_class_run():
    recs, scores = _data()
    with pytest.raises(ValueError, match="empty"):
        he.select_hard(recs, scores, offset=6.0, band=0.1)


def test_apply_requires_offset_and_is_a_noop_without_scores(tmp_path):
    recs, scores = _data()
    idx = [i for i, r in enumerate(recs) if r["split"] == "train"]
    off = types.SimpleNamespace(hard_scores=None, hard_band=3.0)
    assert he.apply(off, recs, idx, None) == idx
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"records": list(scores.values())}))
    on = types.SimpleNamespace(hard_scores=[str(f)], hard_band=2.0)
    with pytest.raises(SystemExit, match="prior offset"):
        he.apply(on, recs, idx, None)
    kept = he.apply(on, recs, idx, 6.0)
    assert kept and set(kept) <= set(idx)


def test_merges_several_score_files(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"records": [{"id": "p", "label": 0, "logit": 1.0}]}))
    b.write_text(json.dumps({"records": [{"id": "q", "label": 1, "logit": 2.0}]}))
    assert set(he.load_scores([str(a), str(b)])) == {"p", "q"}
