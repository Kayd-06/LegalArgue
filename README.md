# ⚖️ LegalArgue RL

LegalArgue RL is a novel reinforcement learning environment where two LLM agents — **Prosecution** and **Defence** — argue adversarially against each other in structured legal debate rounds. Built on the **OpenEnv** protocol and trained with **GRPO** (Group Relative Policy Optimisation) using Unsloth's quantised Qwen2.5-1.5B, the system rewards agents purely for argument quality: valid rule citation, logical coherence (IF-THEN-BECAUSE structure), and the ability to directly address the opposing claim. Neither agent is given any hardcoded strategy; emergent rhetorical behaviour arises entirely from reward-shaped training.

---

## Why this is novel

- **Not retrieval — strategy.** Harvey, Westlaw, and CoCounsel retrieve statutes and case law from databases. LegalArgue trains agents to *construct* adversarial arguments from scratch, shaped by a reward signal that rewards both legal accuracy and rhetorical structure simultaneously.
- **Emergent adversarial dynamics.** Because both agents are scored independently and the defence is rewarded specifically for addressing the prosecution's exact claim ID, agents develop targeted counter-arguing behaviour that was never explicitly programmed — it emerges from the reward gradient.
- **Zero human judgment, infinite scalability.** Every reward is a deterministic string operation on the model output. There is no human annotator, no LLM judge, and no API call in the reward function. The environment can run millions of steps per day on a single GPU.

---

## OpenEnv compatibility

LegalArgue RL conforms fully to the **OpenEnv** protocol (pip install openenv). The environment class `LegalArgueEnv` inherits from `openenv.core.env_server.Environment` and implements the standard typed interface: `reset() → LegalObservation`, `step(ArgumentAction, CounterAction) → LegalObservation`, and `state() → LegalState`. All actions and observations are typed dataclasses that inherit from `openenv.core.Action`, `Observation`, and `State`. Wrapping the environment in a standard REST API requires a single line: `app = create_fastapi_app(env)` — making it immediately compatible with any OpenEnv evaluation harness, multi-agent orchestrator, or third-party RL client.

---

## Reward design (100% objective)

Every reward is computed as a sum of deterministic string checks. There is no LLM judge, no human rater, and no model inference in the reward path.

```
reward = rule_citation_score     # +0.30  if cited_rule ∈ valid_rule_ids
                                  # -0.50  if cited_rule ∉ valid_rule_ids  (hallucination penalty)
       + coherence_score          # +0.40  if "IF" AND "THEN" AND "BECAUSE" all present (case-insensitive)
                                  # +0.20  if exactly two of the three present
                                  # +0.00  if one or zero present
       + counter_addressal        # +0.30  if prosecution claim_id appears as substring in counter_text
                                  #        (defence agent only)

Max prosecution reward per turn  : +0.70
Max defence reward per turn      : +1.00
Hallucination (no valid rule)    : -0.50 (fires first, summed with other checks)
```

**Why zero human judgment?** Check 1 is a set membership test. Check 2 is a substring search. Check 3 is a keyword count. All three are deterministic, instant, and produce identical results on every run — no annotator drift, no prompt sensitivity, no API cost.

---

## Results

![Reward Curve](reward_curve.png)

| Metric                | Untrained | Trained (GRPO) |
|-----------------------|-----------|----------------|
| Avg reward            | computed  | computed       |
| Rule hallucination %  | computed  | computed       |
| Citation valid %      | computed  | computed       |
| Counter-addressal %   | N/A (prosecution only) | N/A (prosecution only) |

> *Values above are populated at runtime by `training/eval.py` and printed to stdout. Run Cell 5 of `demo.ipynb` to generate actual numbers.*

---

## Quickstart

```bash
git clone https://github.com/your-team/legalargue-rl
cd legalargue-rl
pip install -r hf_space/requirements.txt
python server/app.py
```

The OpenEnv server starts at `http://localhost:8000`.  
The HF Space dashboard runs at `http://localhost:7860` via `python hf_space/app.py`.

---

## File structure

```
legalargue-rl/
├── env/
│   ├── models.py              # ArgumentAction, CounterAction, LegalObservation, LegalState
│   ├── environment.py         # LegalArgueEnv (OpenEnv-compatible)
│   └── scenarios/
│       ├── scenario_1.json    # S-001: Breach of contract / partial delivery
│       ├── scenario_2.json    # S-002: Fraud / misrepresentation
│       ├── scenario_3.json    # S-003: Force majeure (pandemic)
│       ├── scenario_4.json    # S-004: Minor's agreement
│       └── scenario_5.json    # S-005: Oral contract validity
├── reward/
│   ├── judge_rubric.py        # 100% deterministic reward · zero ML inference
│   └── rulebook.json          # 20 legal rules (R-01 … R-20)
├── training/
│   ├── grpo_train.py          # GRPO loop · Unsloth · Colab T4 compatible
│   └── eval.py                # Before/after eval · reward_curve.png · comparison table
├── server/
│   └── app.py                 # OpenEnv server (create_fastapi_app wrapper)
├── hf_space/
│   ├── app.py                 # HF Space live debate dashboard (FastAPI + inline HTML)
│   └── requirements.txt       # All dependencies with minimum versions
├── demo.ipynb                 # 6-cell Colab-ready notebook
└── README.md
```

---

## Team

| Name              | Role                  |
|-------------------|-----------------------|
| Aneek Das     | RL Engineer           |
| Priyanshu Dwivedi      | Backend Engineer      |
| Kunal Dadlani      | Frontend/Demo Engineer|
