"""
server/app.py
LegalArgue RL — OpenEnv server wrapper.

Wraps LegalArgueEnv in the standard OpenEnv FastAPI protocol via
create_fastapi_app, then adds a /health endpoint and CORS middleware.

Run locally:
    python server/app.py
    # → http://localhost:8000
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from env.environment import LegalArgueEnv
from env.models import ArgumentAction, CounterAction

# ---------------------------------------------------------------------------
# Instantiate environment
# ---------------------------------------------------------------------------
env = LegalArgueEnv(
    scenarios_path=str(PROJECT_ROOT / "env" / "scenarios"),
    rulebook_path=str(PROJECT_ROOT / "reward" / "rulebook.json"),
    max_turns=5,
)

# ---------------------------------------------------------------------------
# Wrap with OpenEnv FastAPI app (or build a minimal FastAPI app as fallback)
# ---------------------------------------------------------------------------
try:
    from openenv.core.env_server import create_fastapi_app  # type: ignore
    app: FastAPI = create_fastapi_app(env)
except ImportError:
    # Graceful fallback: build a minimal FastAPI app exposing the same
    # env methods so the server still works without openenv installed.
    import json
    from typing import Any

    from fastapi import HTTPException
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel

    app = FastAPI(
        title="LegalArgue RL",
        description="Adversarial legal debate RL environment (OpenEnv-compatible)",
        version="1.0",
    )

    class StepRequest(BaseModel):
        prosecution_claim_id: str
        prosecution_argument_text: str
        prosecution_cited_rule: str
        defence_addressed_claim_id: str
        defence_counter_text: str
        defence_cited_rule: str

    @app.post("/reset")
    def api_reset() -> dict[str, Any]:
        obs = env.reset()
        return obs.to_dict()

    @app.post("/step")
    def api_step(req: StepRequest) -> dict[str, Any]:
        p_action = ArgumentAction(
            claim_id=req.prosecution_claim_id,
            argument_text=req.prosecution_argument_text,
            cited_rule=req.prosecution_cited_rule,
        )
        d_action = CounterAction(
            addressed_claim_id=req.defence_addressed_claim_id,
            counter_text=req.defence_counter_text,
            cited_rule=req.defence_cited_rule,
        )
        obs = env.step(p_action, d_action)
        return {
            "observation": obs.to_dict(),
            "p_reward": env.last_p_reward,
            "d_reward": env.last_d_reward,
        }

    @app.get("/state")
    def api_state() -> dict[str, Any]:
        return env.state().to_dict()


# ---------------------------------------------------------------------------
# CORS — allow all origins for hackathon demo
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Custom /health endpoint
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "env": "LegalArgueRL",
        "version": "1.0",
        "framework": "OpenEnv",
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
