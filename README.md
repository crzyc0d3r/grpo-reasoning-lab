# grpo-reasoning-lab

Turn a base LLM into a **reasoning** model with **GRPO** (Group Relative Policy
Optimization) — reinforcement fine-tuning driven by *deterministic reward
functions* instead of human labels or a learned reward model.

This repo separates the two ideas that make GRPO work and makes them runnable on
their own:

1. **Deterministic rewards** — cheap Python functions that grade a sampled answer
   (Is it in the required format? Is the number right? How close is it?).
2. **Group-relative advantages** — the critic-free trick at the heart of GRPO:
   score a *group* of samples for one prompt, then standardise the scores within
   the group to decide which samples to reinforce.

Both are pure Python / NumPy, so you can run, test, and understand them **with no
model, no GPU, and no network**. The exact same reward functions then plug into a
real [TRL](https://github.com/huggingface/trl) `GRPOTrainer` +
[Unsloth](https://github.com/unslothai/unsloth) training run (`grpo_reasoning/train.py`).

## Why GRPO?

Supervised fine-tuning teaches a model to imitate reference answers. Reinforcement
fine-tuning instead lets the model *generate* answers and rewards the good ones —
which is what you want for math and multi-step reasoning, where there are many
valid solution paths but a checkable final answer.

GRPO (introduced in [DeepSeekMath](https://arxiv.org/abs/2402.03300)) drops the
value network used by PPO. For each prompt it samples `G` candidate responses,
scores them, and computes each response's advantage relative to its own group:

```
A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
```

No critic, no labels — just a reward you can compute in code.

## The reward stack

For a math problem, a response is asked to look like:

```
<start_working_out> ... reasoning ... <end_working_out><SOLUTION>42</SOLUTION>
```

Four reward functions grade it (see `grpo_reasoning/rewards.py`):

| Reward function             | What it measures                                             |
| --------------------------- | ------------------------------------------------------------ |
| `match_format_exactly`      | Full reward if the whole reasoning+solution structure is present. |
| `match_format_approximately`| Partial credit for each required tag appearing exactly once. |
| `check_answer`              | Exact-match credit, plus ratio-based **proximity** credit for numerically-close answers. |
| `check_numbers`             | Extracts the final number and rewards an exact numeric match (comma-insensitive). |

Scores from all four are summed per response, then converted to group-relative
advantages (`grpo_reasoning/advantages.py`).

## Code map

```
grpo-reasoning-lab/
├── grpo_reasoning/
│   ├── __init__.py        # Public API re-exports.
│   ├── format_spec.py     # Reasoning tag scheme, system prompt, regex parsers
│   │                      #   (extract_solution / extract_number), response builder.
│   ├── rewards.py         # The 4 deterministic reward functions; TRL- and
│   │                      #   string-compatible. ALL_REWARD_FUNCS = the stack.
│   ├── advantages.py      # Group-relative advantage math (the GRPO core):
│   │                      #   aggregate_rewards, group_relative_advantages,
│   │                      #   grouped_advantages. NumPy only.
│   ├── dataset.py         # Offline sample math problems + chat formatting;
│   │                      #   optional Hugging Face "Open R1 Math" loader.
│   └── train.py           # OPTIONAL real fine-tuning: Unsloth + LoRA + TRL
│                          #   GRPOTrainer. Heavy imports are lazy (import-safe).
├── demo.py                # Offline end-to-end scoring demo (no model/GPU/network).
├── tests/
│   ├── test_format.py     # Format parsing / extraction.
│   ├── test_rewards.py    # Each reward function + TRL-style call shapes.
│   └── test_advantages.py # Advantage math, group independence, validation.
├── conftest.py            # Puts repo root on sys.path for pytest.
├── requirements.txt       # Light: numpy + pytest (offline path).
├── requirements-train.txt # Heavy/optional: unsloth, trl, torch, ... (GPU path).
└── .gitignore
```

## Architecture / data flow

```mermaid
flowchart TD
    A["Prompt<br/>(system + math question)"] --> B["Policy LLM<br/>samples a GROUP of G responses"]
    B --> C["Deterministic reward functions<br/>match_format_exactly · match_format_approximately<br/>check_answer · check_numbers"]
    C --> D["aggregate_rewards<br/>sum -> one reward per response"]
    D --> E["group_relative_advantages<br/>A_i = (r_i - mean) / (std + eps)"]
    E --> F["GRPO update<br/>push policy toward high-advantage responses"]
    F -. next step .-> B

    subgraph offline["Runs offline in this repo (no model needed)"]
        C
        D
        E
    end
    subgraph gpu["grpo_reasoning/train.py (needs GPU + TRL/Unsloth)"]
        B
        F
    end
```

The boxed **offline** stages are what `demo.py` and the test-suite exercise
directly. Wiring them to a real policy model (the **gpu** stages) is what
`train.py` does.

## Quickstart (offline, no API keys)

```bash
# 1. Install the light dependencies.
pip install -r requirements.txt

# 2. See the reward + advantage loop score a group of candidate answers.
python demo.py

# 3. Run the test-suite.
python -m pytest -q
```

Example `demo.py` output (scores a group of candidate answers for one problem and
shows which ones GRPO would reinforce):

```
candidate                     fmt=   fmt~    ans    num   total     adv
------------------------------------------------------------------------
perfect                        3.0    1.5    5.0    3.5    13.0    1.06
perfect (reworded)             3.0    1.5    5.0    3.5    13.0    1.06
formatted, close-but-wrong     3.0    1.5    2.0   -0.5     6.0   -0.02
correct value, no format       0.0   -1.5   -2.0   -0.5    -4.0   -1.56
formatted, far-off             3.0    1.5   -1.5   -0.5     2.5   -0.56
```

Positive advantage → the policy is nudged toward that response; negative →
nudged away. Note how the "correct value, no format" row is punished: without the
tags the answer can't be reliably extracted — which is exactly why the format
rewards exist.

## Real fine-tuning (optional, needs a GPU)

`grpo_reasoning/train.py` reproduces the full pipeline: load `Qwen3-4B-Base` with
Unsloth, attach LoRA adapters, format the dataset, and optimise with TRL's
`GRPOTrainer` using the reward functions above.

```bash
pip install -r requirements-train.txt

# Smoke run on the built-in sample problems:
python -m grpo_reasoning.train --max-steps 20 --num-generations 4

# Or train on the community Open R1 Math dataset:
python -m grpo_reasoning.train --use-open-r1 --max-steps 500
```

Key flags: `--model`, `--lora-rank`, `--num-generations` (the group size `G`),
`--max-steps`, `--learning-rate`, `--output-dir`. Trained LoRA adapters are saved
to `<output-dir>/lora`.

> No secrets are required. If you later pull gated models/datasets from the
> Hugging Face Hub, authenticate via the standard `HF_TOKEN` environment variable
> — never hard-code tokens in the source.

## Built on / references

- [Unsloth](https://github.com/unslothai/unsloth) — efficient LoRA fine-tuning and fast sampling.
- [TRL](https://github.com/huggingface/trl) — `GRPOTrainer` / `GRPOConfig`.
- [Qwen3](https://github.com/QwenLM/Qwen3) — base model family.
- [DeepSeekMath / GRPO paper](https://arxiv.org/abs/2402.03300) — the algorithm.
- [Open R1](https://huggingface.co/open-r1) — open math/reasoning datasets.

## License

Provided as-is for educational use. Upstream projects retain their own licenses.
