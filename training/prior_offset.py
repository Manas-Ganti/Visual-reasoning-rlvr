"""A fixed logit offset on the first token of the answer: moving the class prior.

Why this exists. The base model ranks these images well (one-shot AUC ~0.93) and
still answers REAL to most of them. That lean is a class prior, and GRPO cannot
move one: the advantage is computed inside a group on a single image, so the
pressure toward AI on AI images cancels the pressure toward REAL on real ones
(``results/what_we_know.md``). A policy that says REAL on an AI image in all G
samples gives zero advantage there. So the prior is moved first, by something that
is not GRPO.

``tools/prior_shift.py`` measures the lean and fits a constant ``b`` (in logits)
on the val split: the shift that makes the policy call AI on the val AI fraction
of images. This module applies it:

    logit(AI) - logit(REAL)  ->  that difference + b      (b/2 on each side)

at ONE position only, the first token the assistant writes. Direct mode puts the
verdict word there (``env/prompts.DIRECT_*``), which is what makes this a clean
intervention.

It is a forward hook on the model, so it is applied identically in

  * sampling (``generate``),
  * eval, and
  * the training forward pass that GRPO recomputes log-probs with.

The third is the point of doing it this way. Shifting only the sampler would make
the rollouts come from a different distribution than the one being optimised, and
the policy-gradient estimate would be biased. With the hook in the forward pass the
trained policy simply IS "model + offset": the log-softmax, the log-probs and the
gradient all see the shifted logits, including the normaliser's dependence on the
model's own AI/REAL logits.

The offset is not part of a saved LoRA adapter. It is written next to the
checkpoint as ``prior_offset.json`` and read back with ``--prior-offset auto``, so
an adapter trained under an offset is not silently evaluated without it.

Which tokens move is the SAME bucketing ``tools/ceiling_probe._bucket`` uses to
build the score the offset was fitted on, so what is fitted is what is shifted.
``tests/test_prior_offset.py`` pins the two to each other.
"""

from __future__ import annotations

import json
import os

OFFSET_FILE = "prior_offset.json"

# The chat template's start-of-assistant marker. The logits at its last token
# predict the first token of the answer.
ASSISTANT_START = "<|im_start|>assistant\n"


# --------------------------------------------------------------------------- #
# pure helpers (no torch)
# --------------------------------------------------------------------------- #
def bucket(token: str) -> str | None:
    """Which answer a first token votes for. Identical to tools/ceiling_probe._bucket."""
    t = (token or "").strip().upper()
    if not t:
        return None
    if t.startswith("AI") or t == "A":
        return "AI"
    if t.startswith("REA") or t == "R":
        return "REAL"
    return None


def first_token_positions(ids: list[int], pattern: list[int]) -> list[int]:
    """Indices t where ``pattern`` ends at t. The logits at t predict the answer's
    first token."""
    n = len(pattern)
    if n == 0 or len(ids) < n:
        return []
    return [t for t in range(n - 1, len(ids)) if ids[t - n + 1:t + 1] == pattern]


def bucket_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    """Vocabulary ids whose decoded text falls in the AI bucket and the REAL bucket.

    Prefiltered on the raw BPE string so the 150k-entry vocabulary is not decoded
    in full; only plausible candidates are decoded and run through ``bucket``.
    """
    ai_ids: list[int] = []
    real_ids: list[int] = []
    for raw, tid in tokenizer.get_vocab().items():
        u = raw.replace("Ġ", "").replace("Ċ", "").strip().upper()
        if not (u in ("A", "R") or u.startswith("AI") or u.startswith("REA")):
            continue
        b = bucket(tokenizer.decode([tid]))
        if b == "AI":
            ai_ids.append(tid)
        elif b == "REAL":
            real_ids.append(tid)
    return sorted(ai_ids), sorted(real_ids)


def resolve_offset(spec, adapter: str | None = None) -> float | None:
    """Turn a ``--prior-offset`` value into a float of logits, or None for "off".

    ``spec`` is a number ("-1.8"), a path to a ``tools/prior_shift.py`` fit file
    (its ``fit.offset`` is used) or to a ``prior_offset.json``, or ``"auto"`` to read
    ``<adapter>/prior_offset.json`` (None if there is no adapter or no file).
    """
    if spec is None or str(spec).strip().lower() in ("", "none", "off"):
        return None
    s = str(spec).strip()
    if s.lower() == "auto":
        if not adapter:
            return None
        path = os.path.join(adapter, OFFSET_FILE)
        return _read_offset(path) if os.path.exists(path) else None
    try:
        return float(s)
    except ValueError:
        pass
    if not os.path.exists(s):
        raise FileNotFoundError(f"--prior-offset {s!r} is neither a number nor a file")
    return _read_offset(s)


def _read_offset(path: str) -> float:
    with open(path) as f:
        d = json.load(f)
    if "offset" in d:
        return float(d["offset"])
    if isinstance(d.get("fit"), dict) and "offset" in d["fit"]:
        return float(d["fit"]["offset"])
    raise KeyError(f"{path} has no 'offset' (nor 'fit.offset')")


def write_offset(directory: str, offset: float, note: str = "") -> str:
    """Record the offset a checkpoint was trained or evaluated under."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, OFFSET_FILE)
    with open(path, "w") as f:
        json.dump({"offset": float(offset), "note": note}, f, indent=2)
    return path


# --------------------------------------------------------------------------- #
# torch
# --------------------------------------------------------------------------- #
def first_token_mask(input_ids, pattern: list[int], n_logits: int):
    """Bool [B, n_logits]: True where the logits predict an answer's first token.

    ``n_logits`` may be smaller than the sequence length: newer transformers keep
    only the last positions (``logits_to_keep``), and the mask is aligned to the
    right to match. A cached decode step has fewer ids than the pattern is long and
    matches nothing, which is right: it is not the first token.
    """
    import torch

    B, L = input_ids.shape
    n = len(pattern)
    if n == 0 or L < n:
        return torch.zeros(B, n_logits, dtype=torch.bool, device=input_ids.device)
    match = torch.ones(B, L, dtype=torch.bool, device=input_ids.device)
    for j, pid in enumerate(pattern):
        shift = n - 1 - j
        shifted = input_ids if shift == 0 else torch.nn.functional.pad(
            input_ids, (shift, 0), value=-1)[:, :L]
        match &= shifted == pid
    return match[:, L - n_logits:] if n_logits <= L else match


def apply_offset(logits, input_ids, *, pattern, ai_ids, real_ids, offset: float):
    """Add +offset/2 to the AI-bucket logits and -offset/2 to the REAL-bucket logits
    at every first-token position, leaving every other position untouched.
    Differentiable and out of place (the logits tensor is copied once; HF keeps only
    the answer positions during training and one position during generation, so the
    copy is small). The shifted logits are what the loss sees.
    """
    import torch

    if not offset:
        return logits
    mask = first_token_mask(input_ids, pattern, logits.shape[1])
    rows = mask.nonzero(as_tuple=False)
    if rows.numel() == 0:
        return logits
    bi, ti = rows[:, 0], rows[:, 1]
    half = offset / 2.0
    ai = torch.as_tensor(ai_ids, device=logits.device)
    real = torch.as_tensor(real_ids, device=logits.device)
    # Shift just the touched rows, then write them back.
    sel = logits[bi, ti]                                   # [R, V]
    sel = sel.index_add(1, ai, torch.full((len(bi), len(ai)), half, dtype=sel.dtype,
                                          device=sel.device))
    sel = sel.index_add(1, real, torch.full((len(bi), len(real)), -half, dtype=sel.dtype,
                                            device=sel.device))
    return logits.index_put((bi, ti), sel)


def install(model, processor, offset: float | None):
    """Hook ``model`` so the offset is applied in every forward pass. Returns the
    hook handle (``.remove()`` to undo), or None when ``offset`` is falsy.

    Install on the underlying HF model, before or after PEFT wrapping: the wrapper
    calls it through, so the hook fires either way and only once.
    """
    if not offset:
        return None
    tok = getattr(processor, "tokenizer", processor)
    pattern = tok.encode(ASSISTANT_START, add_special_tokens=False)
    ai_ids, real_ids = bucket_token_ids(tok)
    if not ai_ids or not real_ids:
        raise RuntimeError("prior offset: found no AI/REAL answer tokens in the vocabulary")
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = dict(pattern=pattern, ai_ids=ai_ids, real_ids=real_ids, offset=float(offset))

    def hook(module, args, kwargs, output):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        logits = getattr(output, "logits", None)
        if ids is None or logits is None or ids.dim() != 2:
            return output
        output.logits = apply_offset(logits, ids, **cfg)
        return output

    handle = inner.register_forward_hook(hook, with_kwargs=True)
    handle.prior_offset = float(offset)
    return handle
