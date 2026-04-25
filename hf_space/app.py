"""
hf_space/app.py  —  LegalArgue RL · Hugging Face Space demo dashboard
FastAPI + inline HTML/CSS/JS single-page app.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from env.environment import LegalArgueEnv
from env.models import ArgumentAction, CounterAction
from reward.judge_rubric import JudgeRubric

# ── Environment ────────────────────────────────────────────────────────────
env = LegalArgueEnv(
    scenarios_path=str(PROJECT_ROOT / "env" / "scenarios"),
    rulebook_path=str(PROJECT_ROOT / "reward" / "rulebook.json"),
    max_turns=5,
)

with open(PROJECT_ROOT / "reward" / "rulebook.json") as fh:
    _rulebook: dict[str, str] = json.load(fh)

judge = JudgeRubric(valid_rule_ids=set(_rulebook.keys()))

# ── FastAPI app ─────────────────────────────────────────────────────────────
app = FastAPI(title="LegalArgue RL", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── HTML dashboard (inline) ────────────────────────────────────────────────
_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>LegalArgue RL — Live Debate Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root{--bg:#0d1117;--card:#161b22;--border:#30363d;--red:#e74c3c;--blue:#3498db;
        --green:#2ecc71;--text:#e6edf3;--sub:#8b949e;--accent:#f0a500;}
  *{box-sizing:border-box;margin:0;padding:0;}
  body{background:var(--bg);color:var(--text);font-family:'Segoe UI',system-ui,sans-serif;min-height:100vh;}
  header{background:linear-gradient(135deg,#1a1f35,#0d1117);border-bottom:1px solid var(--border);
         padding:18px 32px;display:flex;align-items:center;gap:14px;}
  header h1{font-size:1.5rem;background:linear-gradient(90deg,#f0a500,#e74c3c);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
  header span{color:var(--sub);font-size:.85rem;}
  .badge{background:#f0a50022;color:var(--accent);border:1px solid var(--accent);
         border-radius:20px;padding:3px 12px;font-size:.75rem;font-weight:600;}
  .layout{display:grid;grid-template-columns:320px 1fr;gap:0;height:calc(100vh - 61px);}
  .sidebar{background:var(--card);border-right:1px solid var(--border);padding:24px;
           display:flex;flex-direction:column;gap:18px;overflow-y:auto;}
  .main{display:flex;flex-direction:column;overflow:hidden;}
  .tabs{display:flex;border-bottom:1px solid var(--border);background:var(--card);}
  .tab{padding:12px 22px;cursor:pointer;font-size:.9rem;color:var(--sub);border-bottom:2px solid transparent;transition:.2s;}
  .tab.active{color:var(--text);border-bottom-color:var(--accent);}
  .panel{display:none;flex:1;overflow-y:auto;padding:24px;}
  .panel.active{display:flex;flex-direction:column;gap:16px;}
  label{font-size:.8rem;color:var(--sub);display:block;margin-bottom:5px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;}
  select,input,textarea{width:100%;background:#0d1117;border:1px solid var(--border);border-radius:8px;
    color:var(--text);padding:10px 12px;font-size:.9rem;outline:none;transition:border .2s;}
  select:focus,input:focus,textarea:focus{border-color:var(--accent);}
  textarea{resize:vertical;min-height:80px;font-family:inherit;}
  .btn{width:100%;padding:12px;border-radius:8px;border:none;cursor:pointer;font-size:.95rem;
       font-weight:700;transition:all .2s;letter-spacing:.03em;}
  .btn-primary{background:linear-gradient(135deg,#f0a500,#e67e22);color:#000;}
  .btn-primary:hover{opacity:.88;transform:translateY(-1px);}
  .btn-primary:disabled{opacity:.4;cursor:not-allowed;transform:none;}
  .scenario-card{background:#0d1117;border:1px solid var(--border);border-radius:10px;padding:16px;}
  .scenario-card h3{font-size:.95rem;color:var(--accent);margin-bottom:8px;}
  .scenario-card p{font-size:.82rem;color:var(--sub);line-height:1.55;}
  .tag{display:inline-block;background:#30363d;border-radius:4px;padding:2px 8px;
       font-size:.72rem;color:var(--sub);margin:2px;}
  .feed{display:flex;flex-direction:column;gap:12px;}
  .bubble{max-width:72%;border-radius:12px;padding:14px 18px;font-size:.88rem;line-height:1.6;position:relative;}
  .bubble.prosecution{align-self:flex-start;background:#e74c3c18;border:1px solid #e74c3c55;border-radius:12px 12px 12px 2px;}
  .bubble.defence{align-self:flex-end;background:#3498db18;border:1px solid #3498db55;border-radius:12px 12px 2px 12px;}
  .bubble .who{font-size:.72rem;font-weight:700;margin-bottom:6px;text-transform:uppercase;letter-spacing:.06em;}
  .bubble.prosecution .who{color:var(--red);}
  .bubble.defence .who{color:var(--blue);}
  .reward-chip{display:inline-block;padding:2px 8px;border-radius:12px;font-size:.72rem;font-weight:700;margin-top:6px;}
  .reward-chip.pos{background:#2ecc7122;color:var(--green);border:1px solid #2ecc7155;}
  .reward-chip.neg{background:#e74c3c22;color:var(--red);border:1px solid #e74c3c55;}
  .chart-wrap{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:20px;}
  .arch{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:28px;font-family:monospace;font-size:.82rem;line-height:2;color:var(--sub);}
  .arch .hl{color:var(--accent);}
  .metric-row{display:grid;grid-template-columns:1fr 1fr;gap:12px;}
  .metric{background:#0d1117;border:1px solid var(--border);border-radius:10px;padding:14px;text-align:center;}
  .metric .val{font-size:1.6rem;font-weight:700;color:var(--accent);}
  .metric .lbl{font-size:.75rem;color:var(--sub);margin-top:4px;}
  .spinner{display:inline-block;width:16px;height:16px;border:2px solid #fff3;border-top-color:#fff;
           border-radius:50%;animation:spin .6s linear infinite;vertical-align:middle;margin-right:6px;}
  @keyframes spin{to{transform:rotate(360deg);}}
  .empty-feed{color:var(--sub);font-size:.9rem;text-align:center;padding:40px;opacity:.6;}
  ::-webkit-scrollbar{width:6px;} ::-webkit-scrollbar-track{background:transparent;}
  ::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px;}
</style>
</head>
<body>
<header>
  <span style="font-size:1.6rem;">⚖️</span>
  <h1>LegalArgue RL</h1>
  <span>Adversarial Legal Debate · GRPO-Trained Agents</span>
  <div style="margin-left:auto;display:flex;gap:8px;">
    <span class="badge">OpenEnv</span>
    <span class="badge">GRPO</span>
    <span class="badge">Qwen2.5-1.5B</span>
  </div>
</header>

<div class="layout">
  <!-- Sidebar -->
  <aside class="sidebar">
    <div>
      <label>Scenario</label>
      <select id="scenarioSelect" onchange="loadScenario()">
        <option value="S-001">S-001 · Breach of Contract</option>
        <option value="S-002">S-002 · Fraud / Misrepresentation</option>
        <option value="S-003">S-003 · Force Majeure</option>
        <option value="S-004">S-004 · Minor's Agreement</option>
        <option value="S-005">S-005 · Oral Contract</option>
      </select>
    </div>
    <div id="scenarioCard" class="scenario-card" style="display:none;"></div>
    <hr style="border-color:var(--border);"/>
    <div>
      <label>Prosecution Argument</label>
      <textarea id="proArgText" placeholder="IF [fact] THEN [consequence] BECAUSE [rule]" rows="4"></textarea>
    </div>
    <div>
      <label>Cited Rule</label>
      <input id="proRule" placeholder="e.g. R-03" maxlength="5"/>
    </div>
    <div>
      <label>Claim ID</label>
      <input id="claimId" placeholder="e.g. C1" maxlength="4"/>
    </div>
    <button class="btn btn-primary" id="runBtn" onclick="runEpisodeTurn()">▶ Run Debate Turn</button>
    <button class="btn" style="background:var(--border);color:var(--text);" onclick="resetDebate()">↺ Reset Episode</button>

    <div class="metric-row">
      <div class="metric"><div class="val" id="mPros">—</div><div class="lbl">Prosecution Σ</div></div>
      <div class="metric"><div class="val" id="mDef">—</div><div class="lbl">Defence Σ</div></div>
    </div>
  </aside>

  <!-- Main area -->
  <div class="main">
    <div class="tabs">
      <div class="tab active" onclick="switchTab('debate',this)">💬 Live Debate</div>
      <div class="tab" onclick="switchTab('chart',this)">📊 Reward Chart</div>
      <div class="tab" onclick="switchTab('arch',this)">🏗 Architecture</div>
    </div>

    <div id="tab-debate" class="panel active">
      <div id="feed" class="feed">
        <p class="empty-feed">Select a scenario and click <strong>Run Debate Turn</strong> to start.</p>
      </div>
    </div>

    <div id="tab-chart" class="panel">
      <div class="chart-wrap"><canvas id="rewardChart" height="120"></canvas></div>
    </div>

    <div id="tab-arch" class="panel">
      <div class="arch">
<span class="hl">LegalArgue RL — System Architecture</span>

┌─────────────────────────────────────────────────────┐
│                   HF Space / Browser                │
│   User selects scenario → clicks Run Debate Turn    │
└───────────────────┬─────────────────────────────────┘
                    │ POST /argue
┌───────────────────▼─────────────────────────────────┐
│              <span class="hl">hf_space/app.py</span>  (FastAPI)              │
│  • Constructs ArgumentAction + CounterAction         │
│  • Calls JudgeRubric.score_prosecution()             │
│  • Calls JudgeRubric.score_defence()                 │
│  • Returns breakdown JSON                            │
└───────────────────┬─────────────────────────────────┘
                    │ imports
┌───────────────────▼─────────────────────────────────┐
│           <span class="hl">reward/judge_rubric.py</span>                     │
│  Check 1: cited_rule ∈ valid_rule_ids (+0.30/-0.50) │
│  Check 2: claim_id ⊆ counter_text     (+0.30)        │
│  Check 3: IF+THEN+BECAUSE present     (+0.40/+0.20)  │
│  ZERO model inference · pure Python strings          │
└─────────────────────────────────────────────────────┘

Training pipeline (offline, Colab T4):

┌─────────────────────────────────────────────────────┐
│         <span class="hl">training/grpo_train.py</span>                     │
│  LegalArgueEnv → generates 60 prosecution prompts   │
│  Unsloth Qwen2.5-1.5B-Instruct (4-bit LoRA)         │
│  GRPOTrainer (trl) · NUM_GENERATIONS=4              │
│  reward_fn() → regex parse → JudgeRubric            │
│  Saves checkpoint → ./legalargue-grpo               │
└─────────────────────────────────────────────────────┘

OpenEnv protocol:

┌─────────────────────────────────────────────────────┐
│  <span class="hl">env/environment.py</span> : LegalArgueEnv(Environment)   │
│    reset() → LegalObservation                       │
│    step(ArgumentAction, CounterAction)              │
│           → LegalObservation                        │
│    state() → LegalState                             │
│                                                     │
│  <span class="hl">server/app.py</span> : create_fastapi_app(env)            │
│    → OpenEnv-standard REST API on :8000             │
└─────────────────────────────────────────────────────┘
      </div>
    </div>
  </div>
</div>

<script>
// ── State ──────────────────────────────────────────────────────────────────
let prosTotal = 0, defTotal = 0;
let prosHistory = [], defHistory = [];
let chart = null;

// ── Tab switching ───────────────────────────────────────────────────────────
function switchTab(name, el) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  el.classList.add('active');
  if (name === 'chart') renderChart();
}

// ── Load scenario ───────────────────────────────────────────────────────────
async function loadScenario() {
  const id = document.getElementById('scenarioSelect').value;
  const card = document.getElementById('scenarioCard');
  try {
    const res = await fetch('/scenario/' + id);
    if (!res.ok) { card.style.display='none'; return; }
    const s = await res.json();
    card.style.display = 'block';
    card.innerHTML = `
      <h3>📋 ${s.title}</h3>
      <p style="margin-bottom:10px;">${s.facts}</p>
      <p><strong style="color:#e74c3c;">Prosecution:</strong> ${s.prosecution_goal}</p>
      <p style="margin-top:6px;"><strong style="color:#3498db;">Defence:</strong> ${s.defence_goal}</p>
      <div style="margin-top:10px;">${s.relevant_rules.map(r=>`<span class="tag">${r}</span>`).join('')}</div>`;
    // Pre-fill claim id
    document.getElementById('claimId').value = s.seed_claim_ids[prosHistory.length] || 'C1';
  } catch(e) { card.style.display='none'; }
}

// ── Run a debate turn ───────────────────────────────────────────────────────
async function runEpisodeTurn() {
  const btn = document.getElementById('runBtn');
  const argText = document.getElementById('proArgText').value.trim();
  const rule = document.getElementById('proRule').value.trim();
  const claimId = document.getElementById('claimId').value.trim();

  if (!argText || !rule || !claimId) {
    alert('Please fill in Prosecution Argument, Cited Rule, and Claim ID.');
    return;
  }

  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Judging…';

  try {
    const res = await fetch('/argue', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        scenario_id: document.getElementById('scenarioSelect').value,
        prosecution_arg: argText,
        cited_rule: rule,
        claim_id: claimId
      })
    });
    const data = await res.json();
    addBubble('prosecution', claimId, rule, argText, data.prosecution_reward, data.judge_breakdown);
    addBubble('defence', claimId, rule,
      `[Auto-counter] Addressing claim ${claimId}: The defence contests the prosecution's argument by invoking the same rule principle.`,
      data.defence_reward, data.judge_breakdown);

    prosTotal += data.prosecution_reward;
    defTotal  += data.defence_reward;
    prosHistory.push(+(prosTotal.toFixed(2)));
    defHistory.push(+(defTotal.toFixed(2)));

    document.getElementById('mPros').textContent = prosTotal.toFixed(2);
    document.getElementById('mDef').textContent  = defTotal.toFixed(2);

    // Auto-advance claim id
    const nextN = prosHistory.length + 1;
    document.getElementById('claimId').value = 'C' + nextN;
    document.getElementById('proArgText').value = '';
  } catch(e) {
    alert('Error contacting server: ' + e.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = '▶ Run Debate Turn';
  }
}

function addBubble(side, claimId, rule, text, reward, breakdown) {
  const feed = document.getElementById('feed');
  // Remove empty placeholder
  const empty = feed.querySelector('.empty-feed');
  if (empty) empty.remove();

  const div = document.createElement('div');
  div.className = 'bubble ' + side;
  const who = side === 'prosecution' ? '⚔️ PROSECUTION' : '🛡 DEFENCE';
  const rClass = reward >= 0 ? 'pos' : 'neg';
  const sign = reward >= 0 ? '+' : '';

  let breakdownHtml = '';
  if (breakdown) {
    const cv = breakdown.citation_valid ? '✅' : '❌';
    const ca = breakdown.counter_addressal ? '✅' : '—';
    const hp = breakdown.hallucination_penalty_applied ? '⚠️ -0.50' : '';
    breakdownHtml = `<div style="font-size:.72rem;color:var(--sub);margin-top:6px;">
      Citation ${cv} &nbsp;|&nbsp; Addressal ${ca} &nbsp;|&nbsp; Coherence ${breakdown.coherence_score.toFixed(2)} ${hp}
    </div>`;
  }

  div.innerHTML = `
    <div class="who">${who} · ${claimId} · ${rule}</div>
    <div>${text}</div>
    ${breakdownHtml}
    <span class="reward-chip ${rClass}">Reward: ${sign}${reward.toFixed(2)}</span>`;
  feed.appendChild(div);
  feed.scrollTop = feed.scrollHeight;
}

function resetDebate() {
  prosTotal = 0; defTotal = 0;
  prosHistory = []; defHistory = [];
  document.getElementById('mPros').textContent = '—';
  document.getElementById('mDef').textContent  = '—';
  document.getElementById('feed').innerHTML = '<p class="empty-feed">Episode reset. Ready for new debate.</p>';
  document.getElementById('claimId').value = 'C1';
  document.getElementById('proArgText').value = '';
  document.getElementById('proRule').value = '';
  if (chart) { chart.destroy(); chart = null; }
}

// ── Chart ───────────────────────────────────────────────────────────────────
function renderChart() {
  const ctx = document.getElementById('rewardChart').getContext('2d');
  if (chart) chart.destroy();
  const labels = prosHistory.map((_,i) => 'Turn ' + (i+1));
  chart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: labels.length ? labels : ['—'],
      datasets: [
        { label: 'Prosecution Cumulative', data: prosHistory, borderColor: '#e74c3c',
          backgroundColor: '#e74c3c22', tension: 0.3, fill: true, pointRadius: 5 },
        { label: 'Defence Cumulative', data: defHistory, borderColor: '#3498db',
          backgroundColor: '#3498db22', tension: 0.3, fill: true, pointRadius: 5 }
      ]
    },
    options: {
      responsive: true,
      plugins: { legend: { labels: { color: '#e6edf3' } },
                 title: { display: true, text: 'Cumulative Reward Per Turn', color: '#e6edf3', font: { size: 15 } } },
      scales: {
        x: { ticks: { color: '#8b949e' }, grid: { color: '#30363d' } },
        y: { ticks: { color: '#8b949e' }, grid: { color: '#30363d' } }
      }
    }
  });
}

// ── Init ────────────────────────────────────────────────────────────────────
window.onload = () => loadScenario();
</script>
</body>
</html>"""


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=_HTML)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "env": "LegalArgueRL", "version": "1.0"}


class ArgueRequest(BaseModel):
    scenario_id: str
    prosecution_arg: str
    cited_rule: str
    claim_id: str


@app.post("/argue")
def argue(req: ArgueRequest) -> dict[str, Any]:
    p_action = ArgumentAction(
        claim_id=req.claim_id,
        argument_text=req.prosecution_arg,
        cited_rule=req.cited_rule.upper().strip(),
    )
    counter_text = f"addressing {req.claim_id}: The defence contests the cited rule and presents counter-evidence. IF the prosecution's claim is unsupported THEN liability should not attach BECAUSE the evidentiary standard has not been met under {req.cited_rule}."
    d_action = CounterAction(
        addressed_claim_id=req.claim_id,
        counter_text=counter_text,
        cited_rule=req.cited_rule.upper().strip(),
    )

    p_reward = judge.score_prosecution(p_action)
    d_reward = judge.score_defence(d_action, req.claim_id)

    citation_valid = req.cited_rule.upper().strip() in judge.valid_rule_ids
    coherence_score = judge._check_coherence(req.prosecution_arg)
    counter_addressal = req.claim_id in counter_text
    hallucination = not citation_valid

    return {
        "prosecution_reward": round(p_reward, 4),
        "defence_reward": round(d_reward, 4),
        "judge_breakdown": {
            "citation_valid": citation_valid,
            "coherence_score": coherence_score,
            "counter_addressal": counter_addressal,
            "hallucination_penalty_applied": hallucination,
        },
    }


@app.get("/scenario/{sid}")
def get_scenario(sid: str) -> dict[str, Any]:
    for sc in env.scenarios:
        if sc["id"] == sid:
            return sc
    raise HTTPException(status_code=404, detail={"error": "not found"})


@app.get("/rulebook")
def get_rulebook() -> dict[str, str]:
    return _rulebook


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
