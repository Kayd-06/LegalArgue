"""
reward/judge_rubric.py
LegalArgue RL — Fully deterministic reward rubric.

CRITICAL DESIGN CONSTRAINT
---------------------------
This module MUST NOT import torch, transformers, huggingface_hub, or any
other ML framework.  It MUST NOT execute any model inference.  Every reward
signal is computed as a pure Python string operation so that env.step() can
be called thousands of times per second during GRPO training without
introducing latency or GPU contention.

Reward structure (per turn, per agent)
---------------------------------------
Check 1 — Rule citation validity (binary)
    cited_rule in valid_rule_ids  →  +0.30
    cited_rule not in valid_rule_ids  →  -0.50  (hallucination penalty)
    The -0.50 fires FIRST and is SUMMED with all other check results.

Check 2 — Counter-addressal (defence only)
    prosecution_claim_id appears as substring in counter_text  →  +0.30
    otherwise  →  +0.00

Check 3 — Logical coherence (case-insensitive substring match)
    All three of "IF", "THEN", "BECAUSE" present  →  +0.40
    Exactly two of the three present  →  +0.20
    One or zero present  →  +0.00

Max prosecution reward per turn:  0.30 + 0.40 = +0.70
Max defence reward per turn:      0.30 + 0.30 + 0.40 = +1.00
Minimum (hallucination, no structure):  -0.50
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# Project-local imports (standard library only here — no ML imports)
# ---------------------------------------------------------------------------
# We use TYPE_CHECKING to avoid circular imports at runtime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from env.models import ArgumentAction, CounterAction  # pragma: no cover


# ---------------------------------------------------------------------------
# Reward constants
# ---------------------------------------------------------------------------
_CITATION_VALID_SCORE: float = 0.30
_HALLUCINATION_PENALTY: float = -0.50
_COUNTER_ADDRESSAL_SCORE: float = 0.30
_COHERENCE_FULL_SCORE: float = 0.40
_COHERENCE_PARTIAL_SCORE: float = 0.20
_COHERENCE_ZERO_SCORE: float = 0.00

# The three required coherence keywords (checked case-insensitively)
_COHERENCE_KEYWORDS: tuple[str, ...] = ("IF", "THEN", "BECAUSE")


class JudgeRubric:
    """Deterministic reward calculator for the LegalArgue RL environment.

    All scoring is pure Python — no model inference, no network calls.

    Parameters
    ----------
    valid_rule_ids:
        A ``set`` of rule ID strings accepted as valid citations,
        e.g. ``{"R-01", "R-02", ..., "R-20"}``.
    """

    def __init__(self, valid_rule_ids: set[str]) -> None:
        self.valid_rule_ids: frozenset[str] = frozenset(valid_rule_ids)

    # -----------------------------------------------------------------------
    # Internal check helpers
    # -----------------------------------------------------------------------

    def _check_citation(self, cited_rule: str) -> float:
        """Check 1 — Rule citation validity.

        Returns ``+0.30`` for a valid rule ID, ``-0.50`` for an invalid one.
        """
        return (
            _CITATION_VALID_SCORE
            if cited_rule in self.valid_rule_ids
            else _HALLUCINATION_PENALTY
        )

    @staticmethod
    def _check_coherence(text: str) -> float:
        """Check 3 — Logical coherence via case-insensitive keyword match.

        Counts how many of the required keywords (IF, THEN, BECAUSE) appear
        in *text* and returns the corresponding partial or full score.
        """
        upper_text = text.upper()
        count = sum(
            1 for kw in _COHERENCE_KEYWORDS if kw in upper_text
        )
        if count == 3:
            return _COHERENCE_FULL_SCORE
        if count == 2:
            return _COHERENCE_PARTIAL_SCORE
        return _COHERENCE_ZERO_SCORE

    @staticmethod
    def _check_counter_addressal(
        counter_text: str, prosecution_claim_id: str
    ) -> float:
        """Check 2 — Counter-addressal (defence only).

        Returns ``+0.30`` if *prosecution_claim_id* is a substring of
        *counter_text*, otherwise ``+0.00``.
        """
        if prosecution_claim_id and prosecution_claim_id in counter_text:
            return _COUNTER_ADDRESSAL_SCORE
        return 0.0

    # -----------------------------------------------------------------------
    # Public scoring API
    # -----------------------------------------------------------------------

    def score_prosecution(self, action: "ArgumentAction") -> float:
        """Score a prosecution ``ArgumentAction``.

        Applies Check 1 (citation validity) and Check 3 (coherence).

        Parameters
        ----------
        action:
            The prosecution agent's action for the current turn.

        Returns
        -------
        float
            Combined reward for this prosecution action.
        """
        citation_score = self._check_citation(action.cited_rule)
        coherence_score = self._check_coherence(action.argument_text)
        return round(citation_score + coherence_score, 4)

    def score_defence(
        self,
        action: "CounterAction",
        prosecution_claim_id: str,
    ) -> float:
        """Score a defence ``CounterAction``.

        Applies Check 1 (citation validity), Check 2 (counter-addressal),
        and Check 3 (coherence).

        Parameters
        ----------
        action:
            The defence agent's action for the current turn.
        prosecution_claim_id:
            The ``claim_id`` from the prosecution's action in the same turn,
            used for the counter-addressal check.

        Returns
        -------
        float
            Combined reward for this defence action.
        """
        citation_score = self._check_citation(action.cited_rule)
        addressal_score = self._check_counter_addressal(
            action.counter_text, prosecution_claim_id
        )
        coherence_score = self._check_coherence(action.counter_text)
        return round(citation_score + addressal_score + coherence_score, 4)

    def score_episode(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute per-episode summary statistics from a completed history.

        Parameters
        ----------
        history:
            List of turn dicts as stored in ``LegalArgueEnv.history``.  Each
            dict must have ``"p_reward"`` and ``"d_reward"`` keys.

        Returns
        -------
        dict with keys:
            ``prosecution_total``, ``defence_total``, ``turns``,
            ``prosecution_per_turn`` (list[float]),
            ``defence_per_turn`` (list[float]).
        """
        p_total: float = 0.0
        d_total: float = 0.0
        p_per_turn: list[float] = []
        d_per_turn: list[float] = []

        for turn_record in history:
            pr = float(turn_record.get("p_reward", 0.0))
            dr = float(turn_record.get("d_reward", 0.0))
            p_total += pr
            d_total += dr
            p_per_turn.append(round(pr, 4))
            d_per_turn.append(round(dr, 4))

        return {
            "prosecution_total": round(p_total, 4),
            "defence_total": round(d_total, 4),
            "turns": len(history),
            "prosecution_per_turn": p_per_turn,
            "defence_per_turn": d_per_turn,
        }
