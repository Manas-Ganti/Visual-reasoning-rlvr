"""prior_offset: the logit offset that moves the class prior at the first token.

The properties that matter: the shift is exactly ``offset`` on the AI-vs-REAL logit
difference, only at the position that predicts the answer's first token, identical
in a full-length training forward and a one-position generation forward, and it
stays differentiable so GRPO's log-probs see it. Torch-dependent tests skip where
torch is unavailable (the Mac's default python); they run on ARC.
"""

import json
import sys

import pytest

sys.path.insert(0, "tools")
from training import prior_offset as po  # noqa: E402


class FakeTok:
    """A tiny vocabulary with byte-level-BPE style space markers."""

    VOCAB = ["<pad>", "AI", "ĠAI", "REAL", "ĠREAL", "A", "R", "Real", "AIR",
             "the", "cat", "<|im_start|>", "assistant", "\n"]

    def get_vocab(self):
        return {t: i for i, t in enumerate(self.VOCAB)}

    def decode(self, ids):
        return "".join(self.VOCAB[i].replace("Ġ", " ") for i in ids)

    def encode(self, text, add_special_tokens=False):
        assert text == po.ASSISTANT_START
        v = self.get_vocab()
        return [v["<|im_start|>"], v["assistant"], v["\n"]]


# --------------------------------------------------------------------------- #
# pure
# --------------------------------------------------------------------------- #
def test_bucket_matches_the_probe_that_the_offset_was_fitted_on():
    from ceiling_probe import _bucket
    for t in ["AI", " AI", "REAL", " REAL", "A", "R", "Real", "AIR", "the", "", "cat", "REA"]:
        assert po.bucket(t) == _bucket(t), t


def test_bucket_token_ids():
    ai, real = po.bucket_token_ids(FakeTok())
    names = lambda ids: {FakeTok.VOCAB[i] for i in ids}
    assert names(ai) == {"AI", "ĠAI", "A", "AIR"}
    assert names(real) == {"REAL", "ĠREAL", "R", "Real"}


def test_first_token_positions():
    assert po.first_token_positions([9, 1, 2, 3, 7, 1, 2, 3], [1, 2, 3]) == [3, 7]
    assert po.first_token_positions([1, 2], [1, 2, 3]) == []
    assert po.first_token_positions([1, 2, 3], []) == []


def test_resolve_offset(tmp_path):
    assert po.resolve_offset(None) is None and po.resolve_offset("off") is None
    assert po.resolve_offset("-1.5") == -1.5
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps({"fit": {"offset": 2.25}}))
    assert po.resolve_offset(str(fit)) == 2.25
    d = tmp_path / "ckpt"
    assert po.resolve_offset("auto", str(d)) is None          # no file yet
    po.write_offset(str(d), 0.75)
    assert po.resolve_offset("auto", str(d)) == 0.75
    assert po.resolve_offset("auto", None) is None
    with pytest.raises(FileNotFoundError):
        po.resolve_offset(str(tmp_path / "missing.json"))
