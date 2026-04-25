"""
env/models.py
LegalArgue RL — Typed models conforming to the OpenEnv protocol.

openenv.core.Action / Observation / State are Pydantic BaseModels.
We extend them using standard Pydantic field syntax (NOT @dataclass).
"""

from __future__ import annotations

from typing import Any, Dict, List

try:
    from openenv.core import Action, Observation, State  # type: ignore
    from openenv.core.env_server import Environment      # type: ignore
    _OPENENV = True
except ImportError:
    from pydantic import BaseModel as _Base  # type: ignore

    class Action(_Base):           # type: ignore[no-redef]
        metadata: Dict[str, Any] = {}

    class Observation(_Base):      # type: ignore[no-redef]
        metadata: Dict[str, Any] = {}

    class State(_Base):            # type: ignore[no-redef]
        metadata: Dict[str, Any] = {}

    class Environment:             # type: ignore[no-redef]
        pass

    _OPENENV = False


# ---------------------------------------------------------------------------
# Action subclasses
# ---------------------------------------------------------------------------

class ArgumentAction(Action):
    """Prosecution agent's action for one debate turn.

    Fields
    ------
    claim_id:
        Unique claim identifier for this turn, e.g. ``"C1"``.
    argument_text:
        Free-form prosecution argument that must contain IF, THEN, BECAUSE.
    cited_rule:
        Rule ID that must exist in rulebook.json, e.g. ``"R-03"``.
    """

    claim_id: str = ""
    argument_text: str = ""
    cited_rule: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "argument_text": self.argument_text,
            "cited_rule": self.cited_rule,
        }


class CounterAction(Action):
    """Defence agent's action for one debate turn.

    Fields
    ------
    addressed_claim_id:
        Must match the ``claim_id`` from the prosecution's ``ArgumentAction``.
        The reward rubric checks for this as a substring of ``counter_text``.
    counter_text:
        Free-form defence counter-argument (IF-THEN-BECAUSE structure scored).
    cited_rule:
        Rule ID that must exist in rulebook.json, e.g. ``"R-09"``.
    """

    addressed_claim_id: str = ""
    counter_text: str = ""
    cited_rule: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "addressed_claim_id": self.addressed_claim_id,
            "counter_text": self.counter_text,
            "cited_rule": self.cited_rule,
        }


# ---------------------------------------------------------------------------
# Observation subclass
# ---------------------------------------------------------------------------

class LegalObservation(Observation):
    """What both agents receive at reset and after each step.

    Fields
    ------
    scenario_id:
        e.g. ``"S-001"``
    facts:
        Neutral factual description of the case.
    prosecution_goal:
        What the prosecution must prove.
    defence_goal:
        What the defence must establish.
    turn:
        Current 0-based turn index.
    history:
        List of dicts from all completed turns, each containing
        ``turn``, ``prosecution_action``, ``defence_action``,
        ``p_reward``, ``d_reward``.
    """

    scenario_id: str = ""
    facts: str = ""
    prosecution_goal: str = ""
    defence_goal: str = ""
    turn: int = 0
    history: List[Dict[str, Any]] = []

    model_config = {"arbitrary_types_allowed": True}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "facts": self.facts,
            "prosecution_goal": self.prosecution_goal,
            "defence_goal": self.defence_goal,
            "turn": self.turn,
            "history": self.history,
        }


# ---------------------------------------------------------------------------
# State subclass
# ---------------------------------------------------------------------------

class LegalState(State):
    """Full serialisable environment state for the OpenEnv ``state()`` endpoint.

    Fields
    ------
    scenario:
        Raw scenario dict loaded from the scenario JSON file.
    turn:
        Current 0-based turn index.
    history:
        Same list as in ``LegalObservation``.
    done:
        ``True`` when ``turn >= max_turns``.
    prosecution_total_reward:
        Cumulative prosecution reward across completed turns.
    defence_total_reward:
        Cumulative defence reward across completed turns.
    """

    scenario: Dict[str, Any] = {}
    turn: int = 0
    history: List[Dict[str, Any]] = []
    done: bool = False
    prosecution_total_reward: float = 0.0
    defence_total_reward: float = 0.0

    model_config = {"arbitrary_types_allowed": True}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario,
            "turn": self.turn,
            "history": self.history,
            "done": self.done,
            "prosecution_total_reward": self.prosecution_total_reward,
            "defence_total_reward": self.defence_total_reward,
        }
