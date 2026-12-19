#!/usr/bin/env bash
# Offline inference on ARC: the two pre-training gates, trace distillation
# (Stage -1) and the eval harness. One node; vLLM holds a single tensor-parallel
# replica across its GPUs.
#
#   # --- gates: run these BEFORE spending a node on training -----------------
#   # Short and small — override the 8-GPU/8h defaults so they queue fast.
#   JOB=ceiling sbatch --gres=gpu:2 --time=00:30:00 scripts/arc_infer.slurm
#   JOB=floor   sbatch --gres=gpu:2 --time=00:30:00 scripts/arc_infer.slurm
#   # A failing ceiling is ambiguous: no signal, or signal the model won't commit
#   # to? AUC=1 scores the ranking instead of the sampled word and tells them apart.
#   JOB=ceiling AUC=1 sbatch --gres=gpu:1 --time=00:30:00 scripts/arc_infer.slurm
#   JOB=groupvar ADAPTER=checkpoints/genimage/sft-qwen2.5-vl-32b \
#     sbatch --gres=gpu:4 --time=02:00:00 scripts/arc_infer.slurm
#
#   # --- the expensive stages ------------------------------------------------
#   JOB=distill MODEL=72b sbatch scripts/arc_infer.slurm       # bigger teacher
#   JOB=eval ADAPTER=checkpoints/genimage/grpo-qwen2.5-vl-32b sbatch scripts/arc_infer.slurm
#   JOB=evidence sbatch scripts/arc_infer.slurm                # HF, rank-sharded
#
# Gate 1 (ceiling/floor) asks whether the SUBSTRATE is learnable: ceiling >=0.85
# at full resolution, floor ~chance through the env's overview. Gate 2 (groupvar)
# asks whether the POLICY sits where GRPO has a gradient — run it on the SFT
# checkpoint, want usable_groups >=0.40. Details in README "Before you train".
#
# vLLM tensor parallelism and torchrun rank-sharding are alternatives, never
# combined: the first puts one big model across the GPUs, the second puts one
# replica on each. Distill/eval default to vLLM; the evidence slice reads
# next-token logits, so it stays on the HF backend and shards by rank instead.
#SBATCH --job-name=vrr-infer
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --partition=a100_normal_q
#SBATCH --output=logs/slurm/infer-%j.out
#SBATCH --error=logs/slurm/infer-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
# Mail address is deliberately NOT hardcoded — this file is tracked in git.
# SLURM delivers to $USER@<MailDomain> when the cluster sets one (check with
# `scontrol show config | grep -i mail`); otherwise pass --mail-user on submit:
#   sbatch --mail-user=you@vt.edu scripts/arc_infer.slurm

set -euo pipefail
# EVAL_BACKEND=hf (JOB=eval, distill, groupvar or prior): one HF replica per GPU in the training
# env. Needed for adapters (vLLM drops part of them and now refuses them) and on
# B200, where only the training env has Blackwell kernels.
EVAL_BACKEND="${EVAL_BACKEND:-vllm}"
case "$EVAL_BACKEND" in
  vllm) ARC_STAGE_ENV="$HOME/miniconda3/envs/vrr" ;;        # VRR_ENV overrides
  hf)   ARC_STAGE_ENV="$HOME/.conda/envs/vrr-train"         # -b200 on B200, see arc_env.sh
        case "${JOB:-eval}" in eval|distill|groupvar|prior) ;; *) echo "EVAL_BACKEND=hf only supports JOB=eval, distill, groupvar or prior" >&2; exit 1 ;; esac ;;
  *) echo "EVAL_BACKEND must be vllm or hf" >&2; exit 1 ;;
esac
# SLURM copies the batch script to its spool dir, so ${BASH_SOURCE[0]} does NOT
# point into the repo — resolve against the submit dir instead.
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/arc_env.sh"
mkdir -p logs/slurm "logs/${VRR_DATASET}"
if [ "$EVAL_BACKEND" = hf ]; then arc_require transformers peft; else arc_require vllm; fi

# One launcher serves several stages, so a static #SBATCH --job-name makes
# every one of them look identical in squeue. Directives cannot read env
# vars, but a job may rename itself once it is running.
scontrol update jobid="${SLURM_JOB_ID}" name="vrr-${JOB:-eval}" >/dev/null 2>&1 || true

trap arc_notify_finish EXIT
arc_notify "<b>START</b> ${JOB:-eval} ${SLURM_JOB_ID:-?} · ${VRR_DATASET:-?} · ${SLURM_JOB_NODELIST:-?}"

JOB="${JOB:-eval}"
MODEL="${MODEL:-32b}"
TP="${TP:-$GPUS_PER_NODE}"
# HF batches per GPU; 8 is what GRPO rollouts run at.
if [ "$EVAL_BACKEND" = hf ]; then BATCH_EPISODES="${BATCH_EPISODES:-8}"; fi
BATCH_EPISODES="${BATCH_EPISODES:-32}"
LIMIT="${LIMIT:-}"

case "$JOB" in
  ceiling|floor)
    # Same probe, two conditions. The gap between them is the only room the
    # investigation has to work in, so both numbers are needed to read either.
    if [ "$JOB" = "ceiling" ]; then CONDITION=full; else CONDITION=overview; fi
    "$PY" tools/ceiling_probe.py \
      --model "$MODEL" --backend vllm --tensor-parallel-size "$TP" \
      --condition "$CONDITION" --limit "${LIMIT:-200}" \
      --overview-long-edge "$OVERVIEW_LONG_EDGE" \
      ${AUC:+--auc} \
      ${ADAPTER:+--adapter "$ADAPTER"} "$@"
    ;;
  budget)
    # The ceiling the AGENT faces, as a function of inspect budget. Budget 0 is
    # the floor, so floor, ceiling and gap all come from one job on one set of
    # images with one scorer. Run this BEFORE committing a substrate to training:
    # ceiling_probe --condition full measures the whole image, which the agent
    # never sees, and on synth1024 that gap was the entire story of GRPO run 1.
    "$PY" tools/budget_probe.py \
      --model "$MODEL" --backend vllm --tensor-parallel-size "$TP" \
      --budgets "${BUDGETS:-0,2,4,6,8}" --limit "${LIMIT:-200}" \
      --overview-long-edge "$OVERVIEW_LONG_EDGE" \
      --reveal-size "${REVEAL_SIZE:-336}" \
      ${AUC:+--auc} ${ADAPTER:+--adapter "$ADAPTER"} "$@"
    ;;
  cellchoice)
    # Do the cells an agent actually opened carry more signal than random cells in
    # the same number? Scores the BASE model one-shot (vLLM only: it needs first-token
    # logprobs), so run it on A100/H200 from a Tinkercliffs login node, not on B200.
    "$PY" tools/cell_choice_probe.py \
      --model "$MODEL" --backend vllm --tensor-parallel-size "$TP" --auc \
      --episodes "${EPISODES:?set EPISODES=<episode jsonl from an eval run>}" \
      ${PHASE:+--phase "$PHASE"} \
      --overview-long-edge "$OVERVIEW_LONG_EDGE" "$@"
    ;;
  prior)
    # Measure and move the class prior: one-shot first-token scores on val+test,
    # then offset / best-threshold / Platt fitted on val and reported on test. The
    # score stage runs on vLLM by default (A100/H200, from a Tinkercliffs login node);
    # EVAL_BACKEND=hf scores through HF instead, which is how an ADAPTER is scored on a
    # B200. DEGRADATION=jpeg|blur_downscale scores degraded copies (kept in a separate
    # scores file). Re-fit later on CPU with --scores-in.
    _deg=""; [ "${DEGRADATION:-clean}" != clean ] && _deg="_${DEGRADATION}"
    "$PY" tools/prior_shift.py \
      --model "$MODEL" --backend "$EVAL_BACKEND" --tensor-parallel-size "$TP" \
      --splits "${SPLITS:-val,test}" --fit-splits "${FIT_SPLITS:-val}" --prompt "${PROMPT:-classify}" \
      --degradation "${DEGRADATION:-clean}" \
      ${LIMIT:+--limit "$LIMIT"} \
      --scores-out "${SCORES_OUT:-results/${VRR_DATASET}/oneshot_scores${ADAPTER:+_adapter}${_deg}.json}" \
      ${ADAPTER:+--adapter "$ADAPTER"} "$@"
    ;;
  groupvar)
    if [ "$EVAL_BACKEND" = hf ]; then
      run_probe=(arc_torchrun tools/group_variance_probe.py --backend hf)
    else
      run_probe=("$PY" tools/group_variance_probe.py --backend vllm --tensor-parallel-size "$TP")
    fi
    "${run_probe[@]}" \
      --model "$MODEL" \
      --batch-episodes "$BATCH_EPISODES" \
      ${ADAPTER:+--adapter "$ADAPTER"} \
      --images "${IMAGES:-32}" -G "${G:-8}" \
      --degradation "${DEGRADATION:-clean}" \
      --max-inspects "${MAX_INSPECTS:-4}" \
      ${MODE:+--mode "$MODE"} ${PRIOR_OFFSET:+--prior-offset "$PRIOR_OFFSET"} \
      ${HARD_SCORES:+--hard-scores $HARD_SCORES} ${HARD_BAND:+--hard-band "$HARD_BAND"} \
      ${MAX_NEW_TOKENS:+--max-new-tokens "$MAX_NEW_TOKENS"} \
      --overview-long-edge "$OVERVIEW_LONG_EDGE" "$@"
    ;;
  distill)
    # SEED/APPEND accumulate traces across passes: episodes are sampled, so a
    # second pass over the same images explores different trajectories. Needed
    # whenever the keep rate is low enough that one pass underfeeds SFT.
    if [ "$EVAL_BACKEND" = hf ]; then
      run_distill=(arc_torchrun data/build_sft_traces.py --backend hf)
    else
      run_distill=("$PY" data/build_sft_traces.py --backend vllm --tensor-parallel-size "$TP")
    fi
    "${run_distill[@]}" \
      --model "$MODEL" \
      --batch-episodes "$BATCH_EPISODES" ${LIMIT:+--limit "$LIMIT"} \
      --seed "${SEED:-0}" ${APPEND:+--append} \
      --out "$TRACES" ${NO_HINT:+--no-hint} \
      ${DUMP_FAILURES:+--dump-failures "$DUMP_FAILURES"} \
      ${MAX_NEW_TOKENS:+--max-new-tokens "$MAX_NEW_TOKENS"} \
      ${MAX_INSPECTS:+--max-inspects "$MAX_INSPECTS"} \
      --overview-long-edge "$OVERVIEW_LONG_EDGE" "$@"
    ;;
  eval)
    if [ "$EVAL_BACKEND" = hf ]; then
      run_eval=(arc_torchrun eval/harness.py --backend hf)
    else
      run_eval=("$PY" eval/harness.py --backend vllm --tensor-parallel-size "$TP")
    fi
    "${run_eval[@]}" \
      --model "$MODEL" \
      --batch-episodes "$BATCH_EPISODES" \
      ${ADAPTER:+--adapter "$ADAPTER"} ${ADAPTER:+--compare-base} \
      --budgets "${BUDGETS:-2,4}" \
      --degradations "${DEGRADATIONS:-clean,jpeg,blur_downscale}" \
      ${MAX_NEW_TOKENS:+--max-new-tokens "$MAX_NEW_TOKENS"} \
      ${LIMIT:+--limit "$LIMIT"} \
      ${MODE:+--mode "$MODE"} ${PRIOR_OFFSET:+--prior-offset "$PRIOR_OFFSET"} \
      --trace-log "${TRACE_LOG:-logs/$VRR_DATASET/eval_episodes.jsonl}" \
      --overview-long-edge "$OVERVIEW_LONG_EDGE" "$@"
    ;;
  evidence)
    arc_torchrun data/build_evidence_slice.py \
      --model "$MODEL" --propose --limit "${LIMIT:-120}" --topk "${TOPK:-3}" \
      --overview-long-edge "$OVERVIEW_LONG_EDGE" "$@"
    ;;
  *)
    echo "JOB must be one of: ceiling | floor | budget | cellchoice | groupvar | distill | eval | evidence" >&2
    exit 2
    ;;
esac
