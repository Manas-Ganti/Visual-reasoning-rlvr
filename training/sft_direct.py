"""The supervised baseline GRPO has to beat: LoRA fine-tune on the labels, direct mode.

GRPO's proposed claim is that verifiable-reward RL improves a calibrated detector.
The honest competitor is not the zero-shot model (that is free, and
``tools/prior_shift.py`` fits it) but plain supervised fine-tuning on the SAME
labels: it gets a dense signal on every image, where GRPO gets a sparse reward. If
GRPO cannot beat this, the claim does not stand, and a project that never ran the
baseline would not know.

What it trains. Each training image becomes one conversation: the direct-mode
system prompt and the full-resolution image (exactly what ``InvestigationEnv(
mode="direct")`` shows the agent), and the assistant's reply is the verdict word
alone, ``AI`` or ``REAL``. The loss is on that word and the end-of-turn token only
(``VisionSFTCollator`` masks everything else). So this is a classifier fine-tune
that keeps the first-token interface: it is scored the same way as every other arm,
by the first-token P(AI) (``tools/prior_shift.py``), which makes AUC comparable
across zero-shot, supervised and GRPO.

Class balance is exact: the minority class is repeated until the classes match, so
the prior the model ends up with comes from the data and not from a sampling ratio.

It is deliberately given a fair chance. A baseline trained at one arbitrary
learning rate would flatter whatever beats it, so ``--learning-rate`` is meant to
be swept and chosen on the **val** split, never on test.

    python training/sft_direct.py --dry-run                     # no model, no trl
    accelerate launch --config_file configs/accelerate_ds_zero2.yaml \\
        training/sft_direct.py --model 32b --learning-rate 2e-5

On ARC: ``scripts/arc_sft.slurm`` with ``STAGE=direct``.
"""

from __future__ import annotations

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.environment import InvestigationEnv
from env.trajectory import AI, REAL, label_to_verdict
from training import common


def train_indices(env: InvestigationEnv, split: str = "train") -> list[int]:
    return [i for i, r in enumerate(env.records) if r.get("split", "train") == split]


def balance_indices(indices: list[int], records: list[dict], seed: int = 0) -> list[int]:
    """Repeat the minority class until both classes have the same count, then shuffle.

    Deterministic given ``seed``. Nothing is dropped, so no majority-class image is
    thrown away; the repeats are drawn without replacement until a class is
    exhausted, so no image is repeated more than ceil(ratio) times.
    """
    rng = random.Random(seed)
    by_label: dict = {}
    for i in indices:
        by_label.setdefault(int(records[i]["label"]), []).append(i)
    if len(by_label) < 2:
        raise ValueError(f"need both classes to balance, got labels {sorted(by_label)}")
    target = max(len(v) for v in by_label.values())
    out: list[int] = []
    for members in by_label.values():
        pool: list[int] = []
        while len(pool) < target:
            chunk = members[:]
            rng.shuffle(chunk)
            pool += chunk
        out += pool[:target]
    rng.shuffle(out)
    return out


def build_conversations(env: InvestigationEnv, indices: list[int]) -> list[dict]:
    """(messages, images) per image, with the assistant's reply being the verdict word.

    The prompt is read from the environment itself, so it can never drift from what
    the agent is shown at eval and GRPO time.
    """
    if env.mode != "direct":
        raise ValueError("sft_direct trains on direct-mode conversations: build the env "
                         "with mode='direct'")
    conversations = []
    for idx in indices:
        obs, _ = env.reset(options={"index": idx})
        word = label_to_verdict(env.records[idx]["label"])
        assert word in (AI, REAL)
        messages = obs["messages"] + [
            {"role": "assistant", "content": [{"type": "text", "text": word}]}
        ]
        conversations.append({"messages": messages, "images": obs["images"], "index": idx})
    return conversations


def default_output_dir(model_name: str, dataset: str | None = None) -> str:
    return common.checkpoint_dir("sft-direct", model_name, dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=common.DEFAULT_MODEL,
                    help="HF repo id or registry alias (7b | 32b | 72b | auto).")
    ap.add_argument("--dataset", default=common.DATASET)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--output-dir", default=None,
                    help="Defaults to checkpoints/<dataset>/sft-direct-<model>.")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--learning-rate", type=float, default=2e-5,
                    help="Sweep this and pick on VAL (tools/prior_shift.py --splits val); "
                         "an untuned baseline makes GRPO look better than it is.")
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-device-batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--deepspeed", default=None)
    ap.add_argument("--gradient-checkpointing", action="store_true", default=True)
    ap.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing",
                    action="store_false")
    ap.add_argument("--dataloader-workers", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-target", choices=["attn", "all-linear"], default="all-linear")
    ap.add_argument("--wandb-project", default="visual-reasoning-rlvr")
    ap.add_argument("--dry-run", action="store_true",
                    help="Build the conversations and report, with no model or trl.")
    args = ap.parse_args()

    dist = common.dist_info()
    model_name = common.resolve_model(args.model)
    args.manifest = args.manifest or common.manifest_path(args.dataset)
    output_dir = args.output_dir or default_output_dir(model_name, args.dataset)
    common.record_run("sft-direct", f"model={model_name} out={output_dir} lr={args.learning_rate}",
                      args.dataset)

    env = InvestigationEnv(manifest_path=args.manifest, shuffle=False, dataset=args.dataset,
                           mode="direct")
    idx = balance_indices(train_indices(env), env.records, seed=args.seed)
    n_ai = sum(int(env.records[i]["label"]) for i in idx)
    common.rank0_print(f"sft-direct: {len(idx)} conversations from the train split "
                       f"({n_ai} AI / {len(idx) - n_ai} REAL after balancing)")
    conversations = build_conversations(env, idx)

    if args.dry_run:
        c = conversations[0]
        print(f"Sample: {len(c['messages'])} messages, {len(c['images'])} image(s), reply "
              f"{c['messages'][-1]['content'][0]['text']!r}")
        print(f"Model: {model_name} | world_size={dist.world_size} | effective batch="
              f"{args.per_device_batch_size * args.grad_accum * dist.world_size}")
        print("Dry run OK. Install trl/peft/accelerate/deepspeed/wandb + CUDA GPUs to train.")
        return

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    from training.sft import VisionSFTCollator

    common.warn_if_tight(model_name, training=True)
    wandb_run = common.wandb_init(
        args.wandb_project, "sft-direct", model_name, args,
        extra={"stage": "sft-direct", "num_conversations": len(conversations)})
    device = common.resolve_device("auto")
    dtype = common.resolve_dtype(device, use_bf16=True)

    # SFTConfig before the model, as in sft.py: with a DeepSpeed config this is what
    # lets ZeRO shard parameters during from_pretrained.
    training_args = SFTConfig(**common.supported_config_kwargs(SFTConfig, dict(
        output_dir=output_dir,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        bf16=common.is_cuda(device),
        tf32=common.is_cuda(device),
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        deepspeed=args.deepspeed,
        ddp_find_unused_parameters=False,
        dataloader_num_workers=args.dataloader_workers,
        dataloader_pin_memory=True,
        logging_steps=5,
        save_steps=100,
        save_total_limit=2,
        seed=args.seed,
        report_to=["wandb"] if wandb_run is not None else [],
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    )))
    model, processor = common.load_policy(
        model_name, adapter=None, device=device, dtype=dtype, trainable=True)
    common.rank0_print(
        f"Policy: {model_name} | world_size={dist.world_size} | effective batch="
        f"{args.per_device_batch_size * args.grad_accum * dist.world_size} "
        f"| LoRA r={args.lora_r} ({args.lora_target}) | lr={args.learning_rate}")

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(
            [{"messages": c["messages"], "images": c["images"]} for c in conversations]),
        processing_class=processor,
        data_collator=VisionSFTCollator(processor),
        peft_config=common.lora_config(r=args.lora_r, target=args.lora_target),
    )
    trainer.add_callback(common.progress_callback())
    trainer.train()
    trainer.save_model(output_dir)
    common.rank0_print(f"Saved direct-SFT checkpoint to {output_dir}")


if __name__ == "__main__":
    main()
