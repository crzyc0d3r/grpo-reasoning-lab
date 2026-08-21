"""Optional: real GRPO fine-tuning of a reasoning LLM with Unsloth + TRL.

This is the heavyweight path from the tutorial. It requires a CUDA GPU and the
packages in ``requirements-train.txt`` (unsloth, trl, torch, transformers,
datasets, peft). None of it is needed for the offline demo or the tests -- the
heavy imports happen lazily inside ``main`` so this module is safe to import
anywhere.

Pipeline (mirrors the tutorial):
  1. Load a base model (Qwen3-4B-Base) + tokenizer with Unsloth.
  2. Attach LoRA adapters (PEFT) so only a small % of weights are trained.
  3. Format the dataset into chat prompts with the reasoning system prompt.
  4. Score sampled groups with the deterministic reward functions.
  5. Optimise with TRL's ``GRPOTrainer`` / ``GRPOConfig``.

Upstream projects:
  * Unsloth -> https://github.com/unslothai/unsloth
  * TRL     -> https://github.com/huggingface/trl
  * Qwen3   -> https://github.com/QwenLM/Qwen3
"""
from __future__ import annotations

import argparse

from .dataset import sample_math_problems
from .rewards import ALL_REWARD_FUNCS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GRPO reasoning fine-tuning")
    parser.add_argument("--model", default="unsloth/Qwen3-4B-Base")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument(
        "--num-generations",
        type=int,
        default=4,
        help="Group size G: number of responses sampled per prompt.",
    )
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--output-dir", default="outputs/grpo-qwen3")
    parser.add_argument(
        "--use-open-r1",
        action="store_true",
        help="Use the Open R1 Math dataset instead of the built-in sample.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)

    # Heavy imports are deferred so this module stays import-safe offline.
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        fast_inference=True,  # vLLM-backed group sampling
        max_lora_rank=args.lora_rank,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_rank,
        use_gradient_checkpointing="unsloth",
    )

    if args.use_open_r1:
        from .dataset import load_open_r1_math

        rows = load_open_r1_math()
    else:
        rows = sample_math_problems()
    train_dataset = Dataset.from_list(rows)

    config = GRPOConfig(
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.num_generations,
        gradient_accumulation_steps=1,
        num_generations=args.num_generations,
        max_prompt_length=args.max_seq_length // 2,
        max_completion_length=args.max_seq_length // 2,
        max_steps=args.max_steps,
        logging_steps=1,
        output_dir=args.output_dir,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=ALL_REWARD_FUNCS,
        args=config,
        train_dataset=train_dataset,
    )
    trainer.train()
    model.save_lora(f"{args.output_dir}/lora")


if __name__ == "__main__":  # pragma: no cover
    main()
