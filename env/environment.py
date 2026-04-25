"""
env/environment.py
LegalArgue RL — OpenEnv-compatible adversarial legal debate environment.

The environment orchestrates turn-based debate between a Prosecution agent
and a Defence agent.  Each ``step()`` call accepts one action from each
agent, delegates scoring to the deterministic ``JudgeRubric``, accumulates
rewards, and returns the next ``LegalObservation``.

OpenEnv compatibility
---------------------
* Inherits from ``openenv.core.env_server.Environment`` (or the local
  fallback base class when the package is absent).
* Implements ``reset()``, ``step()``, ``state()``, ``render()``, ``seed()``.
* Fully compatible with ``create_fastapi_app`` from
  ``openenv.core.env_server``.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# OpenEnv base class — with graceful fallback
# ---------------------------------------------------------------------------
try:
    from openenv.core.env_server import Environment  # type: ignore
except ImportError:
    class Environment:  # type: ignore
        """Minimal stub so the module stays importable without openenv."""
        pass

# ---------------------------------------------------------------------------
# Project-local imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.models import (
    ArgumentAction,
    CounterAction,
    LegalObservation,
    LegalState,
)
from reward.judge_rubric import JudgeRubric


class LegalArgueEnv(Environment):
    """
    Adversarial legal debate environment.

    Two agents — Prosecution and Defence — alternate arguments across
    ``max_turns`` turns.  A deterministic ``JudgeRubric`` scores each turn
    based on rule-citation validity, logical coherence (IF-THEN-BECAUSE
    structure), and counter-addressal quality.

    Parameters
    ----------
    scenarios_path:
        Path to a directory containing ``scenario_N.json`` files.
    rulebook_path:
        Path to ``rulebook.json`` with rule IDs as top-level keys.
    max_turns:
        Number of debate turns per episode (default 5).
    """

    # -----------------------------------------------------------------------
    # Construction
    # -----------------------------------------------------------------------

    def __init__(
        self,
        scenarios_path: str = "./env/scenarios",
        rulebook_path: str = "./reward/rulebook.json",
        max_turns: int = 5,
    ) -> None:
        self.scenarios_path = Path(scenarios_path)
        self.rulebook_path = Path(rulebook_path)
        self.max_turns = max_turns

        # Load all scenario JSON files
        self.scenarios: list[dict[str, Any]] = []
        for json_file in sorted(self.scenarios_path.glob("*.json")):
            with open(json_file, "r", encoding="utf-8") as fh:
                self.scenarios.append(json.load(fh))

        if not self.scenarios:
            raise FileNotFoundError(
                f"No scenario JSON files found in {self.scenarios_path}"
            )

        # Load rulebook
        with open(self.rulebook_path, "r", encoding="utf-8") as fh:
            self.rulebook: dict[str, str] = json.load(fh)

        valid_rule_ids = set(self.rulebook.keys())

        # Instantiate the fully deterministic judge
        self.judge = JudgeRubric(valid_rule_ids=valid_rule_ids)

        # Episode state — will be properly initialised on reset()
        self.scenario: dict[str, Any] = {}
        self.turn: int = 0
        self.history: list[dict[str, Any]] = []
        self.prosecution_total: float = 0.0
        self.defence_total: float = 0.0
        self.last_p_reward: float = 0.0
        self.last_d_reward: float = 0.0
        self._rng = random.Random()

    # -----------------------------------------------------------------------
    # OpenEnv protocol methods
    # -----------------------------------------------------------------------

    def reset(self) -> LegalObservation:
        """Start a new episode.

        Randomly selects a scenario, resets all counters, and returns the
        initial ``LegalObservation``.

        Returns
        -------
        LegalObservation
            Observation at the start of the new episode (turn=0, empty history).
        """
        self.scenario = self._rng.choice(self.scenarios)
        self.turn = 0
        self.history = []
        self.prosecution_total = 0.0
        self.defence_total = 0.0
        self.last_p_reward = 0.0
        self.last_d_reward = 0.0

        return LegalObservation(
            scenario_id=self.scenario["id"],
            facts=self.scenario["facts"],
            prosecution_goal=self.scenario["prosecution_goal"],
            defence_goal=self.scenario["defence_goal"],
            turn=0,
            history=[],
        )

    def step(
        self,
        prosecution_action: ArgumentAction,
        defence_action: CounterAction,
    ) -> LegalObservation:
        """Advance the environment by one turn.

        Scores both actions, appends the result to ``self.history``,
        accumulates totals, increments ``self.turn``, and returns the
        updated observation.

        Parameters
        ----------
        prosecution_action:
            The prosecution agent's ``ArgumentAction`` for this turn.
        defence_action:
            The defence agent's ``CounterAction`` for this turn.

        Returns
        -------
        LegalObservation
            Observation after this turn has been resolved.
        """
        p_reward = self.judge.score_prosecution(prosecution_action)
        d_reward = self.judge.score_defence(
            defence_action, prosecution_action.claim_id
        )

        self.last_p_reward = p_reward
        self.last_d_reward = d_reward

        turn_record: dict[str, Any] = {
            "turn": self.turn,
            "prosecution_action": prosecution_action.to_dict(),
            "defence_action": defence_action.to_dict(),
            "p_reward": round(p_reward, 4),
            "d_reward": round(d_reward, 4),
        }
        self.history.append(turn_record)

        self.prosecution_total += p_reward
        self.defence_total += d_reward
        self.turn += 1

        return LegalObservation(
            scenario_id=self.scenario["id"],
            facts=self.scenario["facts"],
            prosecution_goal=self.scenario["prosecution_goal"],
            defence_goal=self.scenario["defence_goal"],
            turn=self.turn,
            history=list(self.history),
        )

    def state(self) -> LegalState:
        """Return the full serialisable state of the environment.

        Returns
        -------
        LegalState
            Snapshot of the current episode including cumulative rewards and
            the ``done`` flag.
        """
        done = self.turn >= self.max_turns
        return LegalState(
            scenario=self.scenario,
            turn=self.turn,
            history=list(self.history),
            done=done,
            prosecution_total_reward=round(self.prosecution_total, 4),
            defence_total_reward=round(self.defence_total, 4),
        )

    def render(self, mode: str = "text") -> None:
        """Print a human-readable summary of the last completed turn.

        Parameters
        ----------
        mode:
            Render mode (only ``"text"`` is supported; ignored otherwise).
        """
        sep = "=" * 70
        print(sep)
        print(f"  TURN {self.turn - 1}  |  Scenario: {self.scenario.get('id', '?')}")
        print(sep)

        if self.history:
            last = self.history[-1]
            pa = last["prosecution_action"]
            da = last["defence_action"]
            print(
                f"\n[PROSECUTION]  Claim: {pa['claim_id']}  Rule: {pa['cited_rule']}"
            )
            print(f"  {pa['argument_text']}\n")
            print(
                f"[DEFENCE]  Addresses: {da['addressed_claim_id']}  "
                f"Rule: {da['cited_rule']}"
            )
            print(f"  {da['counter_text']}\n")
            print(
                f"  Prosecution reward this turn : {last['p_reward']:+.2f}"
            )
            print(
                f"  Defence reward this turn     : {last['d_reward']:+.2f}"
            )
        else:
            print("  (no turns completed yet)")

        print(sep)
        print(
            f"  Cumulative — Prosecution: {self.prosecution_total:+.2f} | "
            f"Defence: {self.defence_total:+.2f}"
        )
        print(sep)

    def seed(self, seed_value: int | None = None) -> None:
        """Seed the environment's internal RNG for reproducibility.

        Parameters
        ----------
        seed_value:
            Integer seed or ``None`` for a random seed.
        """
        random.seed(seed_value)
        self._rng = random.Random(seed_value)
