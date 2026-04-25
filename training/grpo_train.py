"""
training/grpo_train.py
LegalArgue RL — GRPO training loop using Unsloth + TRL.

Designed to run free on Google Colab T4 (16 GB VRAM).
Model: unsloth/Qwen2.5-1.5B-Instruct  (4-bit quantised, ~1.5 B params)
Algorithm: Group Relative Policy Optimisation (GRPO) via trl.GRPOTrainer

Reward function (passed to GRPOTrainer)
----------------------------------------
Pure Python — zero model inference inside reward_fn.
Regex-parses each completion to extract:
  CLAIM_ID, RULE, ARGUMENT
Then delegates to judge_rubric.score_prosecution() for a float scalar.
Parse failures are penalised -0.50 (same as hallucination).

Output artefacts
-----------------
./legalargue-grpo/          — HF checkpoint
./rewards_log.csv           — per-step reward log
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so that env.* and reward.* resolve
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from env.environment import LegalArgueEnv
from env.models import ArgumentAction
from reward.judge_rubric import JudgeRubric

# ---------------------------------------------------------------------------
# Training hyper-parameters
# ---------------------------------------------------------------------------
MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct"
OUTPUT_DIR = "./legalargue-grpo"
MAX_SEQ_LENGTH = 1024
LOAD_IN_4BIT = True
NUM_TRAIN_EPOCHS = 3
PER_DEVICE_TRAIN_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 5e-6
MAX_PROMPT_LENGTH = 512
MAX_COMPLETION_LENGTH = 256
NUM_GENERATIONS = 4          # GRPO group size (G)
WARMUP_RATIO = 0.05
SEED = 42
SCENARIOS_PATH = str(PROJECT_ROOT / "env" / "scenarios")
RULEBOOK_PATH = str(PROJECT_ROOT / "reward" / "rulebook.json")

# ---------------------------------------------------------------------------
# Rulebook summary helper (compact string for prompt)
# ---------------------------------------------------------------------------

def _build_rulebook_summary(rulebook: dict[str, str]) -> str:
    """Return a compact one-liner listing each rule ID and its first 8 words."""
    lines: list[str] = []
    for rule_id, rule_text in rulebook.items():
        words = rule_text.split()[:8]
        short = " ".join(words) + ("..." if len(rule_text.split()) > 8 else "")
        lines.append(f"{rule_id}: {short}")
    return " | ".join(lines)


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = """\
You are a prosecution lawyer.

Case facts: {facts}
Your goal: {prosecution_goal}
Available rules: {rulebook_summary}

Format your argument EXACTLY as follows, with no other text:
CLAIM_ID: C{turn_number}
RULE: R-XX
ARGUMENT: IF [relevant fact] THEN [legal consequence] BECAUSE [rule text]"""


def build_prompt(obs, rulebook_summary: str) -> str:
    return PROMPT_TEMPLATE.format(
        facts=obs.facts,
        prosecution_goal=obs.prosecution_goal,
        rulebook_summary=rulebook_summary,
        turn_number=obs.turn + 1,
    )


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def generate_dataset(
    env: LegalArgueEnv,
    rulebook_summary: str,
    n_samples: int = 60,
) -> list[dict[str, str]]:
    """Generate training samples by cycling through all scenarios.

    Each sample is a dict with ``{"prompt": str}`` as required by
    ``GRPOTrainer`` when using a list-of-dicts dataset.
    """
    dataset: list[dict[str, str]] = []
    scenario_count = len(env.scenarios)

    for i in range(n_samples):
        # Deterministically assign scenario by index for reproducibility
        env.scenario = env.scenarios[i % scenario_count]
        env.turn = 0
        env.history = []

        from env.models import LegalObservation
        obs = LegalObservation(
            scenario_id=env.scenario["id"],
            facts=env.scenario["facts"],
            prosecution_goal=env.scenario["prosecution_goal"],
            defence_goal=env.scenario["defence_goal"],
            turn=0,
            history=[],
        )
        prompt = build_prompt(obs, rulebook_summary)
        dataset.append({"prompt": prompt, "scenario_id": env.scenario["id"]})

    return dataset


# ---------------------------------------------------------------------------
# Reward function (passed to GRPOTrainer)
# ---------------------------------------------------------------------------

# Compile regexes once at module level (thread-safe, fast)
_RE_CLAIM = re.compile(r"CLAIM_ID:\s*(C\d+)", re.IGNORECASE)
_RE_RULE = re.compile(r"RULE:\s*(R-\d+)", re.IGNORECASE)
_RE_ARG = re.compile(r"ARGUMENT:\s*(.+)", re.IGNORECASE | re.DOTALL)

# Global judge instance — instantiated after rulebook is loaded
_judge: JudgeRubric | None = None

# CSV log file handle
_csv_writer: csv.DictWriter | None = None
_csv_file = None
_step_counter: list[int] = [0]  # mutable list so closure can mutate it


def _get_judge() -> JudgeRubric:
    global _judge
    if _judge is None:
        with open(RULEBOOK_PATH, "r") as fh:
            rb = json.load(fh)
        _judge = JudgeRubric(valid_rule_ids=set(rb.keys()))
    return _judge


def reward_fn(completions: list[str], **kwargs: Any) -> list[float]:
    """GRPO reward function — called by GRPOTrainer after each generation batch.

    Parameters
    ----------
    completions:
        List of raw completion strings from the model.
    **kwargs:
        GRPOTrainer may pass additional keyword arguments (e.g. prompts);
        these are safely ignored.

    Returns
    -------
    list[float]
        One float reward per completion.
    """
    judge = _get_judge()
    rewards: list[float] = []

    # Extract scenario_id list if passed via kwargs (for logging)
    scenario_ids: list[str] = list(kwargs.get("scenario_id", []))

    for idx, completion in enumerate(completions):
        step = _step_counter[0]
        _step_counter[0] += 1

        # ------------------------------------------------------------------
        # Regex parse
        # ------------------------------------------------------------------
        claim_match = _RE_CLAIM.search(completion)
        rule_match = _RE_RULE.search(completion)
        arg_match = _RE_ARG.search(completion)

        if not (claim_match and rule_match and arg_match):
            # Missing required field → parse failure penalty
            reward_val = -0.50
            claim_id = "PARSE_FAIL"
            cited_rule = "NONE"
        else:
            claim_id = claim_match.group(1).strip()
            cited_rule = rule_match.group(1).strip().upper()
            argument_text = arg_match.group(1).strip()

            action = ArgumentAction(
                claim_id=claim_id,
                argument_text=argument_text,
                cited_rule=cited_rule,
            )
            reward_val = judge.score_prosecution(action)

        rewards.append(reward_val)

        # ------------------------------------------------------------------
        # CSV logging
        # ------------------------------------------------------------------
        scenario_id = scenario_ids[idx] if idx < len(scenario_ids) else "unknown"
        _log_to_csv(step, scenario_id, claim_id, cited_rule, reward_val)

        # ------------------------------------------------------------------
        # Optional wandb logging (silent fail)
        # ------------------------------------------------------------------
        try:
            import wandb  # type: ignore
            if wandb.run is not None:
                wandb.log({"reward": reward_val, "step": step})
        except Exception:
            pass

    return rewards


def _log_to_csv(
    step: int,
    scenario_id: str,
    claim_id: str,
    cited_rule: str,
    reward: float,
) -> None:
    global _csv_writer, _csv_file
    if _csv_writer is None:
        _csv_file = open("rewards_log.csv", "w", newline="", encoding="utf-8")
        fieldnames = ["step", "scenario_id", "claim_id", "cited_rule", "reward"]
        _csv_writer = csv.DictWriter(_csv_file, fieldnames=fieldnames)
        _csv_writer.writeheader()

    _csv_writer.writerow(
        {
            "step": step,
            "scenario_id": scenario_id,
            "claim_id": claim_id,
            "cited_rule": cited_rule,
            "reward": round(reward, 4),
        }
    )
    _csv_file.flush()  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load model with Unsloth
    # ------------------------------------------------------------------
    print("[LegalArgue-RL] Loading model with Unsloth …")
    from unsloth import FastLanguageModel  # type: ignore

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=LOAD_IN_4BIT,
        dtype=None,           # auto-detect (bfloat16 on Ampere+, float16 on T4)
    )

    # Apply LoRA adapters for GRPO fine-tuning
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    # ------------------------------------------------------------------
    # 2. Build environment + dataset
    # ------------------------------------------------------------------
    print("[LegalArgue-RL] Building training dataset …")
    env = LegalArgueEnv(
        scenarios_path=SCENARIOS_PATH,
        rulebook_path=RULEBOOK_PATH,
        max_turns=5,
    )
    env.seed(SEED)

    with open(RULEBOOK_PATH, "r") as fh:
        rulebook = json.load(fh)

    rulebook_summary = _build_rulebook_summary(rulebook)
    raw_dataset = generate_dataset(env, rulebook_summary, n_samples=60)

    # Convert to HuggingFace Dataset
    from datasets import Dataset  # type: ignore

    # GRPOTrainer expects only the "prompt" column (extra columns are ignored)
    hf_dataset = Dataset.from_list(raw_dataset)

    # ------------------------------------------------------------------
    # 3. GRPO Trainer config
    # ------------------------------------------------------------------
    from trl import GRPOConfig, GRPOTrainer  # type: ignore

    training_args = GRPOConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        gradient_checkpointing=True,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        max_prompt_length=MAX_PROMPT_LENGTH,
        max_completion_length=MAX_COMPLETION_LENGTH,
        num_generations=NUM_GENERATIONS,
        seed=SEED,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        report_to="none",            # disable HF hub reporting by default
        bf16=False,                  # T4 does not support bfloat16
        fp16=True,
        remove_unused_columns=False,
    )

    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=hf_dataset,
        reward_funcs=reward_fn,
        processing_class=tokenizer,
    )

    # ------------------------------------------------------------------
    # 4. Optional wandb init (silent fail)
    # ------------------------------------------------------------------
    try:
        import wandb  # type: ignore
        wandb.init(
            project="legalargue-rl",
            name="grpo-qwen2.5-1.5b",
            config={
                "model": MODEL_NAME,
                "epochs": NUM_TRAIN_EPOCHS,
                "batch_size": PER_DEVICE_TRAIN_BATCH_SIZE,
                "max_seq_len": MAX_SEQ_LENGTH,
            },
        )
    except Exception:
        pass

    # ------------------------------------------------------------------
    # 5. Train
    # ------------------------------------------------------------------
    print("[LegalArgue-RL] Starting GRPO training …")
    trainer.train()

    # ------------------------------------------------------------------
    # 6. Save
    # ------------------------------------------------------------------
    print(f"[LegalArgue-RL] Saving checkpoint to {OUTPUT_DIR} …")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    if _csv_file is not None:
        _csv_file.close()

    print("[LegalArgue-RL] Training complete.  Checkpoint saved.")

    try:
        import wandb  # type: ignore
        if wandb.run is not None:
            wandb.finish()
    except Exception:
        pass


if __name__ == "__main__":
    main()
