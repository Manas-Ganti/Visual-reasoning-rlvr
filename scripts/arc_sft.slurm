#!/usr/bin/env bash
# Stage 1 — SFT on ARC. Defaults: one 8-GPU node, Qwen2.5-VL-32B + LoRA, ZeRO-2.
#
#   sbatch scripts/arc_sft.slurm                        # 32B, 1 node
#   MODEL=72b DS=configs/deepspeed_zero3.json \
#     sbatch --nodes=2 scripts/arc_sft.slurm            # 72B, 2 nodes, ZeRO-3
#
# Partition/gres names differ per cluster (TinkerCliffs A100 vs Falcon H200) —
# confirm with `sinfo -o "%P %G %D %N"` and override PARTITION/--gres on submit.
#SBATCH --job-name=vrr-sft
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --partition=a100_normal_q
#SBATCH --output=logs/slurm/sft-%j.out
#SBATCH --error=logs/slurm/sft-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
# Mail address is deliberately NOT hardcoded — this file is tracked in git.
# SLURM delivers to $USER@<MailDomain> when the cluster sets one (check with
# `scontrol show config | grep -i mail`); otherwise pass --mail-user on submit:
#   sbatch --mail-user=you@vt.edu scripts/arc_infer.slurm

set -euo pipefail
ARC_STAGE_ENV="$HOME/.conda/envs/vrr-train"   # default env for this stage; CONDA_ENV overrides
# SLURM copies the batch script to its spool dir, so ${BASH_SOURCE[0]} does NOT
# point into the repo — resolve against the submit dir instead.
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/arc_env.sh"
mkdir -p logs/slurm "logs/${VRR_DATASET}"
arc_require trl.trainer.sft_trainer peft

trap arc_notify_finish EXIT
arc_notify "<b>START</b> sft ${SLURM_JOB_ID:-?} · ${VRR_DATASET:-?} · ${SLURM_JOB_NODELIST:-?}"

MODEL="${MODEL:-32b}"
DS="${DS:-configs/deepspeed_zero2.json}"          # zero3(+_offload) for 72B / full FT
EPOCHS="${EPOCHS:-2}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"               # multi-image contexts are big
GRAD_ACCUM="${GRAD_ACCUM:-8}"
# 32B goes to its own -ledger directory, which arc_grpo.slurm reads by default.
# (Not for STAGE=direct: that default would overwrite the ledger checkpoint.)
[ "$MODEL" = 32b ] && [ "${STAGE:-}" != direct ] && SFT_OUT="${SFT_OUT:-checkpoints/${VRR_DATASET}/sft-qwen2.5-vl-32b-ledger}"

# STAGE=direct trains the SUPERVISED BASELINE for direct mode (training/sft_direct.py):
# LoRA on the labels, reply = the verdict word, class-balanced. It is the arm GRPO has
# to beat, so sweep LR (default 2e-5) and pick on VAL.
#   STAGE=direct LR=2e-5 scripts/arc_submit.sh sft --b200 ...
if [ "${STAGE:-}" = direct ]; then
  arc_torchrun training/sft_direct.py \
    --model "$MODEL" \
    --deepspeed "$DS" \
    --output-dir "${SFT_OUT:-checkpoints/${VRR_DATASET}/sft-direct-${MODEL}${LR:+-lr$LR}}" \
    --epochs "$EPOCHS" \
    ${LR:+--learning-rate "$LR"} \
    --per-device-batch-size "$PER_DEVICE_BS" \
    --grad-accum "$GRAD_ACCUM" \
    --wandb-project "$WANDB_PROJECT" \
    "$@"
  exit 0
fi

# Effective batch = PER_DEVICE_BS × GRAD_ACCUM × (nodes × gpus/node).
arc_torchrun training/sft.py \
  --model "$MODEL" \
  --deepspeed "$DS" \
  --traces "$TRACES" \
  --max-inspects "$MAX_INSPECTS" \
  ${SFT_OUT:+--output-dir "$SFT_OUT"} \
  --epochs "$EPOCHS" \
  --per-device-batch-size "$PER_DEVICE_BS" \
  --grad-accum "$GRAD_ACCUM" \
  --wandb-project "$WANDB_PROJECT" \
  --overview-long-edge "$OVERVIEW_LONG_EDGE" \
  ${TARGET_AI_FRAC:+--target-ai-frac "$TARGET_AI_FRAC"} \
  ${MIN_REAL_BELIEF:+--min-real-belief "$MIN_REAL_BELIEF"} \
  "$@"
