"""prior_offset, the torch half: shifts the first-token logits in every forward path.

Skipped where torch is unavailable (the Mac's default python); runs on ARC. The pure
half (bucketing, positions, offset-file resolution) is tests/test_prior_offset.py.
"""

import pytest

torch = pytest.importorskip("torch")

from training import prior_offset as po  # noqa: E402
from test_prior_offset import FakeTok  # noqa: E402

V = len(FakeTok.VOCAB)
PATTERN = [11, 12, 13]  # <|im_start|> assistant \n


def _cfg():
    ai, real = po.bucket_token_ids(FakeTok())
    return dict(pattern=PATTERN, ai_ids=ai, real_ids=real)


def test_mask_marks_only_the_position_after_the_pattern():
    ids = torch.tensor([[9, 9, 11, 12, 13], [11, 12, 13, 9, 9]])
    m = po.first_token_mask(ids, PATTERN, 5)
    assert m.tolist() == [[False] * 4 + [True], [False, False, True, False, False]]


def test_mask_aligns_to_the_right_when_only_the_last_logits_are_kept():
    ids = torch.tensor([[9, 9, 11, 12, 13]])
    assert po.first_token_mask(ids, PATTERN, 1).tolist() == [[True]]      # logits_to_keep=1
    assert po.first_token_mask(ids, PATTERN, 2).tolist() == [[False, True]]


def test_a_cached_decode_step_matches_nothing():
    ids = torch.tensor([[1]])                    # one new token, shorter than the pattern
    assert not po.first_token_mask(ids, PATTERN, 1).any()


def test_offset_shifts_the_ai_vs_real_difference_by_exactly_b():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, V)
    ids = torch.tensor([[9, 9, 11, 12, 13], [11, 12, 13, 9, 9]])
    cfg = _cfg()
    out = po.apply_offset(logits, ids, offset=1.8, **cfg)

    def diff(x, b, t):  # renormalised bucket logit used by prior_shift: logsumexp(AI) - logsumexp(REAL)
        ai = torch.logsumexp(x[b, t, cfg["ai_ids"]], 0)
        re = torch.logsumexp(x[b, t, cfg["real_ids"]], 0)
        return (ai - re).item()

    for b, t in ((0, 4), (1, 2)):                                   # the first-token rows
        assert diff(out, b, t) - diff(logits, b, t) == pytest.approx(1.8, abs=1e-5)
    other = torch.ones(2, 5, dtype=torch.bool)
    other[0, 4] = other[1, 2] = False
    assert torch.equal(out[other], logits[other])                    # everything else untouched
    non_bucket = [i for i in range(V) if i not in cfg["ai_ids"] + cfg["real_ids"]]
    assert torch.equal(out[0, 4, non_bucket], logits[0, 4, non_bucket])


def test_zero_offset_is_a_noop_and_input_is_not_mutated():
    logits = torch.randn(1, 5, V)
    snap = logits.clone()
    ids = torch.tensor([[9, 9, 11, 12, 13]])
    assert po.apply_offset(logits, ids, offset=0.0, **_cfg()) is logits
    po.apply_offset(logits, ids, offset=2.0, **_cfg())
    assert torch.equal(logits, snap)


def test_offset_is_differentiable():
    logits = torch.randn(1, 5, V, requires_grad=True)
    ids = torch.tensor([[9, 9, 11, 12, 13]])
    out = po.apply_offset(logits, ids, offset=1.0, **_cfg())
    out[0, 4].logsumexp(0).backward()
    assert logits.grad is not None and logits.grad[0, 4].abs().sum() > 0


class Toy(torch.nn.Module):
    """A causal-LM stand-in: embeds ids, projects to the vocabulary, returns .logits."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.emb = torch.nn.Embedding(V, 8)
        self.head = torch.nn.Linear(8, V)

    def forward(self, input_ids=None, logits_to_keep=0, **kw):
        class Out:
            pass
        o = Out()
        o.logits = self.head(self.emb(input_ids))
        if logits_to_keep:
            o.logits = o.logits[:, -logits_to_keep:]
        return o


class Proc:
    tokenizer = FakeTok()


def test_installed_hook_changes_the_first_token_logits_in_every_forward_path():
    model = Toy()
    ids = torch.tensor([[9, 10, 11, 12, 13]])
    base_full = model(input_ids=ids).logits.detach()
    handle = po.install(model, Proc(), 2.0)
    assert handle is not None
    full = model(input_ids=ids).logits.detach()                       # training-style: all positions
    last = model(input_ids=ids, logits_to_keep=1).logits.detach()     # generate-style: last only
    assert not torch.equal(full[0, 4], base_full[0, 4])
    assert torch.equal(full[0, :4], base_full[0, :4])
    assert torch.equal(full[0, 4], last[0, 0])                         # the two paths agree
    cached = model(input_ids=ids[:, -1:]).logits.detach()              # one cached token
    assert torch.equal(cached, base_full[:, 4:5])
    handle.remove()
    assert torch.equal(model(input_ids=ids).logits, base_full)


def test_install_sees_through_a_peft_style_wrapper():
    class Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def get_base_model(self):
            return self.inner

        def forward(self, **kw):
            return self.inner(**kw)

    inner = Toy()
    ids = torch.tensor([[9, 10, 11, 12, 13]])
    ref = inner(input_ids=ids).logits.detach()
    wrapped = Wrapper(inner)
    po.install(wrapped, Proc(), 2.0)
    out = wrapped(input_ids=ids).logits.detach()
    assert not torch.equal(out[0, 4], ref[0, 4])      # fired once through the wrapper
    twice = po.apply_offset(ref.clone(), ids, offset=2.0, **_cfg())
    assert torch.allclose(out, twice)                   # exactly one application, not two


def test_no_offset_installs_nothing():
    assert po.install(Toy(), Proc(), None) is None
    assert po.install(Toy(), Proc(), 0.0) is None


def test_hf_first_token_logprobs_returns_decoded_top_k(monkeypatch):
    """HFPolicy.first_token_logprobs reads the LAST column (left padding) and decodes ids to text,
    so the AI/REAL bucketing is the same one the vLLM path feeds."""
    from training import common

    class Tok(FakeTok):
        def convert_tokens_to_ids(self, tok):
            return 0

    class Proc:
        tokenizer = Tok()

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, **kw):
            class O:
                pass
            o = O()
            logits = torch.full((2, 3, V), -10.0)
            logits[0, -1, 1] = 5.0       # row 0 favours "AI"
            logits[1, -1, 3] = 5.0       # row 1 favours "REAL"
            logits[:, 0, 9] = 50.0       # an earlier column must NOT be read
            o.logits = logits
            return o

    monkeypatch.setattr(common, "build_inputs_batch", lambda proc, obs, dev: {"input_ids": None})
    rows = common.HFPolicy(M(), Proc()).first_token_logprobs([{}, {}], top_k=3)
    assert max(rows[0], key=rows[0].get) == "AI"
    assert max(rows[1], key=rows[1].get) == "REAL"
    assert "the" not in rows[0] and len(rows[0]) <= 3
    from ceiling_probe import score_ai
    assert score_ai(rows[0]) > 0.9 and score_ai(rows[1]) < 0.1
