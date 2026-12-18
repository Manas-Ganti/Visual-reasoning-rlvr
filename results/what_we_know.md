# What we know

*Running synthesis. §0 is current as of 2026-12-18; §1–§8 as of 2026-09-18 (cycle 3 complete: see `grpo_run3.md`). Written to
stop us re-running things that are already settled. Every number here was
measured; where something is untested it says so.*

Individual docs go deeper: [`geometry_confound.md`](geometry_confound.md),
[`substrate_synth1024.md`](substrate_synth1024.md),
[`grpo_run1.md`](grpo_run1.md),
[`reasoning_trace_analysis.md`](reasoning_trace_analysis.md),
[`reward_failure_history.md`](reward_failure_history.md),
[`faces_negative_result.md`](faces_negative_result.md).

---

## 0. Update 2026-12-18 — read this before §1 (supersedes it where they disagree)

§1–§8 below describe the old design (blurry overview, `P(fake)` on every turn,
budget 4). Everything in this section was measured on the **evidence-ledger
format** (`P(fake)` final turn only, budget 6) and on the one-shot probes. All on
the 156-image test split (78 AI / 78 REAL), so the noise is about **±4 points of
accuracy and ±0.04 AUC**.

### Measured

| run | acc | says AI | AI→AI | REAL→AI | Brier | ignorance (bits) |
|---|---|---|---|---|---|---|
| base, blurry overview, ledger | 0.590 | 17.9% | 21/78 | 7/78 | 0.342 | 1.536 |
| SFT (1163 traces, 2 epochs) | 0.615 | 38.5% | 39/78 | 21/78 | 0.303 | 1.368 |
| GRPO on SFT (30 steps, lr 1e-5, G=8) | 0.596 | 37.8% | 37/78 | 22/78 | 0.308 | 1.372 |
| base, **full-res image**, ledger | 0.596 | 14.7% | 19/78 | 4/78 | 0.329 | 1.434 |

- SFT vs base: McNemar p=0.665. GRPO vs base: 23 vs 24 discordant, p=1.0. GRPO is
  indistinguishable from SFT (3 images apart). Train accuracy over the 30 steps had
  no trend (0.566 / 0.611 / 0.553 over thirds). **A 30-step run is underpowered; it
  supports no claim about GRPO, for or against.**
- Calibration is unchanged by every run: with full-res, 144 of 156 episodes sit at
  confidence ≥0.9 with accuracy 0.611.
- **Zoom probe** (base model, one-shot first-token score, 1024 px overview,
  reveal 672 px, random cells, job 9579095):

  | budget | image zoomed | AUC | best acc |
  |---|---|---|---|
  | 0 | 0% | 0.929 | 0.872 |
  | 2 | 12% | 0.928 | 0.885 |
  | 4 | 25% | 0.937 | 0.885 |
  | 6 | 38% | 0.939 | 0.878 |

  "best acc" tunes the cutoff on the test labels, so it is **optimistic**. Budget 0
  reproduces the original ceiling probe (0.930 / 0.878).
- **Cell choice** (SFT eval, only 39 of 156 episodes were logged because of the
  rank-0 logging bug, so ±0.17): agent-chosen cells 0.795 AUC vs random matched
  cells 0.773 (difference +0.022, CI [−0.087, +0.094]); the agent's own written
  `P(fake)` on the same episodes scored **0.557**; the ARTIFACT-tag count scored
  0.592 (AI 2.21 vs REAL 1.40 per episode).
- **Distillation** (hinted teacher): 0 of 628 REAL traces contained any ARTIFACT
  finding vs 97% of 536 AI traces. The tags follow the label the teacher was shown,
  so the traces teach format, not perception.
- Group-variance gate on the SFT policy: 0.812 usable, but the pass rate was 0.559,
  so a near-chance policy also produces mixed groups. The gate passing is weak
  evidence.

### Zero-shot, direct prompt (base model, one-shot first-token score, val-fitted)

`JOB=prior PROMPT=direct`, 156 val + 156 test images, no training. All 312 images were
scored (no coverage warning): the base model opens with the verdict word under the
direct prompt, so no format SFT is needed.

| test split | acc | AI-call rate | recall AI | recall REAL | AUC |
|---|---|---|---|---|---|
| default cutoff | 0.590 | 9.0% | 0.179 | 1.000 | 0.917 |
| offset +6.94 logits, fitted on val | 0.827 | 59.6% | 0.923 | 0.731 | 0.917 |
| best-accuracy cutoff, fitted on val | 0.782 | 67.9% | 0.962 | 0.603 | 0.917 |

- Val AUC 0.922. On val the offset gives 0.846 at exactly 50% AI calls; on test it gave
  59.6%, about 2.4 standard errors off 50%, so the val-only offset is not stable.
  Refitting on train (1258 images, legitimate for a zero-shot model) is in progress.
- The best-accuracy cutoff fell from 0.859 (val) to 0.782 (test): it overfits 156
  images. Report the offset, not that cutoff.
- Calibration (Platt fitted on val, applied to test): **Brier 0.117, ignorance 0.546 bits**
  against 0.250 / 1.000 for always-0.5 and 0.30-0.34 / 1.4-1.5 for the ledger runs.
  The Platt row's *accuracy and AI-call columns in that first printout were wrong*
  (a sign error in the report, fixed in 5dcdd47 with a regression test); its Brier and
  ignorance were computed from the probability and are valid.
- So the honest zero-shot baseline is about **0.83 accuracy / 0.917 AUC** with no
  training, 20+ points above every ledger run. The class prior is a large threshold
  shift (the default answer says AI on 9% of images), not blindness.

### What this settles

1. **Partial observability was not the bottleneck.** Full resolution plus the
   ledger gives 0.596, the same as the blurry base (0.590).
2. **Zoom adds nothing measurable on this substrate once the full image is
   visible** (+0.010 AUC at budget 6, inside the noise). The signal is readable from
   the whole image.
3. **The signal is lost at the writing step, not the seeing step.** The same model
   reads these images one-shot at AUC ≈ 0.93 and, through the ledger, delivers 0.596
   accuracy; on the same cells, one-shot reading gave 0.795 AUC and the agent's
   written probability 0.557. Still to measure with matched readouts (below).
4. **The model's lean toward REAL is a threshold shift, not blindness.** Ranking is
   good (AUC 0.93) while the default answer is conservative. A cutoff or calibration
   curve fitted on val fixes this without RL.

### Caveats that apply to all of the above

- 0.878 / 0.872 accuracies come from a cutoff tuned on the test labels. A fair
  figure tunes on val and reports test; expect a few points lower. **Not yet run.**
- The zero-shot probes use the **base model**, so the vLLM-adapter suspicion at the
  top of §2 does not touch them. The SFT/GRPO rows above are HF-backend evals.
- The eval logs from jobs 1754531 and 1754900 hold only part of the 156 episodes
  (rank-0 shard) unless the logging fix in `eval/harness.py` was on ARC when they
  started. Printed summaries cover all 156.
- **What kind of signal the 0.93 is has not been established.** The substrate
  design assumed local artifacts (hands, text, fine structure). Zoom adding nothing
  and the tags carrying almost no information are what a *global, low-level
  generator fingerprint* would look like. That is a hypothesis, not a finding. Every
  fake is SDXL, so "detects SDXL" is not ruled out either (a held-out second
  generator was planned and never built).

### Tests that should come next (none need training)

1. **Degradation robustness:** rerun the one-shot probe on JPEG-compressed and
   downscaled copies (`data/degradation.py` exists). A fingerprint tends to collapse
   under mild JPEG or resizing; a semantic artifact survives it.
2. `python tools/manifest_stats.py --dataset synth1024` still reads 0.5 on every
   predictor.
3. **Matched comparison:** the same full-res images, same model, same AUC readout,
   once direct (first-token score) and once after a written reasoning trace, using
   AUC of the written `P(fake)`.
4. ~~A **val-tuned** cutoff and a post-hoc calibration fit as the zero-shot baseline.~~
   Done (see "Zero-shot, direct prompt" above); refit on train pending.
5. Hold out a second generator (FLUX) for evaluation only.
6. Read ~10 AI/REAL pairs by eye at full size.

### Headline for GRPO (proposed — nothing here has been run)

> **RL for calibrated, direct-answer detection.** Starting from the full-resolution
> one-shot read, can verifiable-reward GRPO beat (a) the calibrated zero-shot model
> and (b) a supervised fine-tune on the same labels, on held-out AUC, calibration
> and robustness?

What the RL would look like:

- **Environment.** One turn. Observation: the full-res image and one question.
  Action: a short free-text rationale (unscored) followed by one structured line,
  `P(fake)=x VERDICT AI|REAL confidence=c`. Zoom (`INSPECT n`, budget up to 6) is a
  switch that is **off by default**, kept as an ablation, because the zoom probe
  shows no measurable value. No analysis actions (FFT etc., see §5). The ledger tags
  go, or stay as an eval-only readout.
- **Reward** (reuse `env/reward.py`, reads only structured fields, never prose):
  verdict correct 1.0, Brier on `P(fake)` 0.8, no-answer penalty as now; action cost
  applies only when zoom is on. **Direct mode zeroes `verdict_consistency`**: it pays for
  the verdict agreeing with the stated `P(fake)` and never checks the truth, so a policy
  that never looks collected it (the "no-look" exploit found by the prime-hub audit). A
  constant `AI, P(fake)=0.52` policy averaged +0.70 per episode on balanced labels before,
  +0.40 now, which is the unavoidable Brier payout of an honest 0.5 hedge; a calibrated
  policy at 0.85 accuracy earns about 1.30 and a perfect one 2.08. Pinned by three
  tests that fail on the old reward. The investigate-mode reward is unchanged.
- **Training.** 8 samples per image form a group; GRPO raises the answers that beat
  the group mean and lowers the rest, updating a LoRA adapter. Class-balanced
  batches; checkpoints chosen on val.
- **Why the prior must be shifted first.** The advantage is computed inside a group
  on one image, so it cannot move a class prior (§2). A policy that answers REAL on
  an AI image in all 8 samples gives zero advantage there. Ways to put the policy
  near 50% AI calls, cheapest first: (1) class-balanced SFT on the direct answer;
  (2) a fixed logit offset fitted on val (the GRPO log-probs must include it);
  (3) class-balanced batches; (4) higher sampling temperature; (5) G=16; (6)
  oversample training images whose groups are mixed. The Brier term gives reward
  variance even when verdicts agree, but that teaches calibration more than
  discrimination.
- **What would count as a win** (superseded by the pre-registered criterion above): test AUC at least
  0.03 above the supervised fine-tune with the paired-bootstrap CI excluding 0;
  cutoffs and calibration tuned on val only; AUC is the headline because the prior
  distorts accuracy. At n=156 this is not detectable, so the test set needs about
  500 or more images (more pairs must be built).
- **Competitors.** The calibrated zero-shot baseline is free. The supervised
  fine-tune is the real one: it uses a dense label signal, and GRPO has to beat it
  with a sparse reward. Beating it on in-distribution AUC is a hard bar.
- **Where GRPO has the best argument:** robustness. Hypothesis: GRPO transfers
  better than supervised fine-tuning to a held-out generator and to JPEG /
  downscaled images, and stays calibrated under that shift. This needs the second
  generator and the degraded test sets.

### Pre-registered success criterion for the GRPO pilot (written 2026-12-18, before any direct-mode GRPO or supervised result exists)

This is fixed now so that no result can move it. If it is changed after a result is
seen, the pilot does not count as a test of the claim.

**Claim under test:** GRPO, run in direct mode from the base model under the fitted
logit offset, beats the calibrated zero-shot baseline, and (separately) the supervised
fine-tune on the same labels.

**Arms** (all scored the same way, `tools/prior_shift.py`, first-token P(AI) through the
HF backend, then `tools/compare_arms.py`):
- *zero-shot*: base model, offset fitted on train; calibration fitted on val.
- *supervised*: `training/sft_direct.py`, learning rate chosen by val AUC over a small
  sweep (2e-5 plus at least one other); never tuned on test.
- *grpo*: the checkpoint with the best val AUC. Checkpoints are scored on val only.

**Primary endpoint:** test AUC, paired bootstrap (2000 draws, seed 0, same resamples for
both arms), 95% interval on the difference.
- **WIN** against an arm = ΔAUC ≥ 0.03 **and** the whole interval above 0.
- Anything else is reported as it is: "better but smaller than 0.03", "no difference
  detected (interval includes 0)", or "loss". An interval that includes 0 at n=156 is
  "underpowered", not "no effect". At this n the interval on ΔAUC is roughly ±0.05, so
  a true gain near 0.03 will usually come back inconclusive.
- A claim of "GRPO beats the baseline" in any write-up requires WIN against the
  zero-shot arm. "GRPO beats supervised" requires WIN against that arm too, as its own
  claim.

**Secondary (descriptive, never the headline):** Brier and ignorance after each arm's own
Platt fit (fitted on val), McNemar on calibrated decisions, and the same comparison on the
JPEG and half-res-blur copies of test. No multiple-comparison correction is applied, which
is why these cannot carry the headline.

**Rules that keep it clean**
- Test is scored once per arm, at the end. No cutoff, calibration, learning rate, checkpoint
  or offset is chosen on test.
- Class prior: fitted offset on train; the same offset is applied in sampling and in the
  GRPO training forward pass (`training/prior_offset.py`).
- Gate before training: `tools/group_variance_probe.py` under the same mode and offset,
  reading mixed-group share and per-class pass rate, not just `usable_groups` (a
  near-chance policy also passes that number).
- If the pilot is positive but inconclusive, the next step is a larger test set
  (500+ images), not a re-run of the same 156 with a looser bar.

### Open questions added

- Is the 0.93 a generator fingerprint or a semantic artifact? (tests 1, 2, 6)
- Does a written trace lower AUC against a direct read under matched conditions?
  (test 3)
- Does the lean toward REAL come from pairing (fakes sharing their real twin's
  scene) or from the base model's prior? Earlier unpaired substrates showed the same
  lean (87% REAL on GenImage), which points to the prior; unmeasured here.
- Does the supervised fine-tune beat GRPO, and on what?

### Packaging note

An environment-only release (no results) could go on the Prime Intellect Environments
Hub as a `verifiers` package. Do it after the design above is settled, and check
the DIV2K redistribution licence first.

---

## 1. The one sentence version (OLD DESIGN — see §0)

The model **can** tell these images apart — 0.763 accuracy is reachable from its
own scores at budget 6 — and **delivers 0.455**, because it answers REAL to 87%
of everything. Three attempts to move that prior have failed. The cause is now
localised to a reasoning error we can point at in the trajectories, and cycle 3
is the first attempt that targets it.

## 2. What is settled — do not re-litigate

> **Suspect (2026-11-24).** vLLM 0.8.5 was found to drop the 192 vision-tower tensors
> in `sft-qwen2.5-vl-32b-c3`, and may have dropped the language tensors too
> (`vllm_backend.keys_vllm_drops`; check the key names). So every number scored
> **in vLLM with an adapter** may describe the base model more than the policy:
> the SFT/GRPO held-out accuracies, adapter group variance (0.938), adapter budget probes.
> Base-model numbers and HF rollouts (training accuracy, trajectories) are unaffected.
> Re-score with `EVAL_BACKEND=hf`. The GRPO c3 adapter was deleted on 2026-11-19 and cannot be.

### The substrate is sound
| gate | value | verdict |
|---|---|---|
| geometry predicts the label | 0.500 | clean (was **0.850** on GenImage) |
| ceiling, full image | 0.930 AUC | PASS (≥0.85) |
| floor, 56px overview | 0.591 AUC | PASS (≈0.5) |
| **available at budget 6, random cells** | **0.820 AUC / 0.763 acc** | the target |
| group variance on the SFT policy | 0.938 usable | PASS (≥0.40) |

`synth1024`: 1,570 paired 1024px images, DIV2K photographs vs SDXL renderings of
their own captions, geometry matched by construction. Three substrates were
rejected before it (faces, GenImage/Wukong, a survey of paired HF datasets).

**The gap between 0.763 available and 0.455 delivered is the whole problem.** It
is not a perception ceiling and not a substrate defect.

### GRPO cannot move a class prior
Run 1: 600 steps moved the marginal AI-rate **21.2% → 21.6%**. Structural, not a
tuning failure — the advantage is computed within a group of rollouts on ONE
image, so it pushes toward AI on AI images and REAL on real ones, and across
balanced data those pressures cancel. **Whatever prior SFT hands over is the
prior GRPO still has at the end.** Confirmed twice.

Corollary, and the reason the Brier term failed: **GRPO can only reinforce what
it samples.** A policy emitting 0.98 confidence on every rollout never produces a
hedge for the reward to pay for, however well the reward is shaped.

### GRPO does improve discrimination
Run 1 moved the separation gap **−3.4% → +15.8%** over 600 steps — from
anti-correlated to genuinely discriminating — while held-out accuracy stayed at
chance. The method works; it was pointed at the wrong bottleneck.

### The model's reasoning is good and its inference is not
From 701 recovered rollouts (`tools/traces_from_log.py`):
- Median P(fake) fell **0.50 → 0.20 → 0.10 → 0.05 → 0.01** across five
  inspections of a 16-cell grid. 65% of all belief changes were downward.
- It asserts 100-to-1 odds having seen **under a third of the image**.
- A mis-aimed inspection (cell doesn't contain the predicted feature) was counted
  as evidence *for* REAL.
- The verdict follows its own P(fake)>0.5 rule **99.4%** of the time.

So: not a broken decision rule on good beliefs — a faithful decision on a belief
that collapsed. **Finding an artifact proves AI; finding none in 6 of 16 cells
proves very little.** The policy weighted both the same.

## 3. What we tried that did not work

| attempt | result | what it taught |
|---|---|---|
| GRPO, 600 steps (cycle 1) | 0.545 vs 0.513 base, p=0.23 | discrimination improved, prior did not move |
| Brier term on P(fake), w=0.40 | confidence 0.92 → **0.98** | a proper scoring rule cannot teach hedging to a policy that never hedges. Retried 2026-11-15 at w=0.80 with `confident_wrong` off, because the gradient now sees the images and the policy now hedges within a group (confidence 0.5–0.98 on one image) |
| SFT class weighting at 65% AI | eval AI-rate **13.4%** vs 16.5% base | weighting the *training set* does not move the *policy's* prior |
| `prediction_tracking`, w=0.10 | 91% CONFIRMED | paid for a verbal tic; now 0.0 |
| `belief_coherence`, w=0.30 | 60.5% of CONFIRMED preceded a *falling* belief | the term and the policy disagreed on what the tag meant; it withheld 0.30 from 1,367 sound updates. Now 0.0 |
| budget 4 → 6 | 0.820 AUC at 6 vs 0.786 at 4 | genuinely better, but not the bottleneck |

## 4. What worked

| change | before | after |
|---|---|---|
| token cap 320 → 640 | 19.4% distillation keep | **77.2%** |
| `strip_emphasis` in the parser | `**ACTION:**` parsed INVALID | parses |
| final-turn warning | answer rate 0.688 | **99.8%** in training |
| evidence-asymmetry paragraph | traces ratcheted to 0.01 | hold 0.35–0.50 *(traces only — untested in a policy)* |
| tag definitions | CONFIRMED→rising 24.8% | **89.8%** *(traces only)* |
| teacher-hint floor on REAL | 88% at the rail | 60% *(partial)* |
| `--min-real-belief` filter | — | drops the remaining 255 *(in flight)* |

## 5. Rejected designs — and why, so they stay rejected

- **Analysis actions (FFT, lighting, geometry).** Return a global near-sufficient
  statistic, so the optimal policy is "call it once, verdict" and the
  investigation becomes decoration.
- **REAL-side tells in the prompt** (sensor grain, chromatic aberration). Same
  collapse by a different route: AI artifacts are *spatially localised*, which is
  what makes choosing a cell a real decision — grain is *uniform*, so one look
  anywhere settles it. It would also destroy the asymmetry the environment
  exists to study: AI is provable, REAL is only ever not-yet-disproved.
- **Forcing exhaustive inspection.** Contradicts partial observability, and the
  policy already spends 5.05 of its 6 inspections. Coverage was never the
  problem.
- **Full fine-tuning.** Out of scope; LoRA only.

## 6. Infrastructure — solved, but costly to rediscover

`--mem=0` blocks backfill for small jobs but is *correct* for full-node ones (a
300G cap caused a host OOM that killed run 2 at step 100 of 140, mid-save, with
no checkpoint written). ZeRO-3 does not shard on this stack; parameter-only
offload runs 32B SFT on 2×A100 in ~4h. Full offload forces `DeepSpeedCPUAdam`,
which needs an `nvcc` the compute nodes lack. GPU partitions are heterogeneous —
a 2-node request mixed a DGX and a standard node whose InfiniBand could not talk.
Three conda envs, and crossing them fails. **`VAR=x sbatch` never errors on a
name the launcher does not read** — `MAX_INSPECTS` was silently dropped twice,
and the `eval` branch still ignores it, so no policy has ever been evaluated at
the budget it trained on. Details in `docs/arc_runbook.md` and
`docs/arc_quickref.md`.

## 7. Open questions

- ~~**Does calibrated SFT move the prior?**~~ **ANSWERED, cycle 3: yes, and it did
  not matter.** Predicted-AI went 13.4% → 46.3% and held through GRPO. Held-out
  accuracy did not move (0.417 SFT, 0.385 GRPO, against 0.404 base). The prior was
  a symptom. Note the *base* model moved 16.5% → 50.4% on the prompt change alone —
  SFT added nothing on top.
- **Does the teacher hint poison the traces?** The teacher is shown the label and
  is right 98.4% of the time, so it has no reason to hedge. Dropping the hint
  entirely — accepting a much lower keep rate for genuinely earned conclusions —
  is the untried lever.
- **GRPO runs are underpowered.** With `G=8` on 8 ranks and `grad_accum=1`, each
  step is *one image*; 100 steps saw 100 images. Rollouts are sequential
  (`for prompt in prompts`), ~50s each, 401s/step. Batching the 8 group members
  through `generate()` together is a 4–6× speedup and the single highest-leverage
  engineering change available.
- **Eval at budget 6.** Never measured. `BUDGETS=2,4,6` from now on.

## 8. The rule that has paid off every time

Measure the cheap thing first. `manifest_stats` caught a confound that had
invalidated every prior number. The budget probe proved the signal survived SFT
before we spent a cycle on it. `trace_stats` rejected a trace set in five minutes
that would have cost 20 GPU-hours to reject at the eval.

Two cycles were lost by running the full pipeline and reading the result at the
end. Every stage now has a gate in front of it, and each gate is minutes against
the hours it protects.
