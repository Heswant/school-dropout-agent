"""
School Dropout Prevention Agent — FastAPI Server
================================================
POST /reset     — start a new episode
POST /step      — execute one action
GET  /state     — current episode metadata
GET  /health    — health check
GET  /tasks     — list all 3 tasks + action schema
GET  /grader    — score for current episode (0.0–1.0)
GET  /baseline  — run greedy agent on all 3 tasks

Run:  uvicorn app:app --host 0.0.0.0 --port 7860 --reload
Docs: http://localhost:7860/docs
"""

from collections import deque
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional

from environment import (
    SchoolDropoutEnvironment, InterventionAction,
    ActionType, Direction, RiskLevel, ZoneType,
)

app = FastAPI(
    title="School Dropout Prevention Agent",
    description=(
        "AI agent that delivers educational interventions "
        "to prevent student dropouts across a district. "
        "15M children drop out yearly in India — this agent helps fix that."
    ),
    version="1.0.0",
)

env = SchoolDropoutEnvironment(scenario_name="budget_crisis", rng_seed=42)


# ── Request models ─────────────────────────────────────────────
class ResetRequest(BaseModel):
    scenario: Optional[str] = None
    seed: Optional[int] = None

class StepRequest(BaseModel):
    action: InterventionAction


# ══════════════════════════════════════════════════════════════
# STANDARD ENDPOINTS
# ══════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    return {"status": "ok", "project": "School Dropout Prevention Agent"}


@app.post("/reset")
async def reset(req: ResetRequest = None):
    """Start a new episode. Choose scenario: rural_support | budget_crisis | monsoon_emergency"""
    global env
    scenario = (req.scenario if req else None) or "budget_crisis"
    seed     = (req.seed     if req else None) or 42
    env = SchoolDropoutEnvironment(scenario_name=scenario, rng_seed=seed)
    obs = await env.reset()
    return obs.model_dump()


@app.post("/step")
async def step(req: StepRequest):
    """Execute one action. Must call /reset first."""
    if env._grid is None:
        raise HTTPException(400, "Call /reset before /step")
    obs, reward, done, info = await env.step(req.action)
    return {"observation": obs.model_dump(), "reward": reward, "done": done, "info": info}


@app.get("/state")
async def get_state():
    """Current episode metadata."""
    return env.state


# ══════════════════════════════════════════════════════════════
# HACKATHON ENDPOINTS
# ══════════════════════════════════════════════════════════════

TASKS = [
    {
        "task_id": "easy",
        "name": "Rural Government School Support",
        "scenario": "rural_support",
        "difficulty": "easy",
        "max_steps": 70,
        "description": (
            "5 schools in open terrain. Agent learns to deliver scholarships, "
            "teachers, counselors and devices. No road blockages. "
            "Based on PM POSHAN & Samagra Shiksha Abhiyan."
        ),
        "real_world_context": "600M rural Indians depend on govt schools",
    },
    {
        "task_id": "medium",
        "name": "Mid-Year Budget Crisis",
        "description": (
            "Government cuts education budget mid-year. 9 schools, 2 CRITICAL, "
            "resource centers pushed to far corners. Agent must prioritize "
            "under severe resource constraints."
        ),
        "scenario": "budget_crisis",
        "difficulty": "medium",
        "max_steps": 50,
        "real_world_context": "India spends only 2.9% of GDP on education (UNESCO target: 6%)",
    },
    {
        "task_id": "hard",
        "name": "Monsoon + Poverty Emergency",
        "description": (
            "Monsoon floods block roads. 3 CRITICAL schools lose students "
            "every step. Device shortage (digital divide). Agent must navigate "
            "around floods while prioritizing life-critical interventions."
        ),
        "scenario": "monsoon_emergency",
        "difficulty": "hard",
        "max_steps": 60,
        "real_world_context": "Assam floods 2022 disrupted 900+ schools, 300K students",
    },
]

ACTION_SCHEMA = {
    "move": {
        "required": ["action_type", "direction"],
        "direction": ["north", "south", "east", "west"],
        "description": "Move officer one cell in given direction",
    },
    "intervene": {
        "required": ["action_type", "target_zone_id", "intervention_type", "quantity"],
        "intervention_type": ["scholarship", "teacher", "counselor", "device"],
        "quantity": "1-100",
        "description": "Deliver intervention to a school (officer must be at that school)",
    },
    "restock": {
        "required": ["action_type"],
        "description": "Restock officer inventory at a Resource Center",
    },
    "wait": {
        "required": ["action_type"],
        "description": "Skip turn (penalized — students worsen while waiting)",
    },
}

INTERVENTION_GUIDE = {
    "scholarship": "Addresses poverty — #1 dropout cause (40% of dropouts)",
    "teacher":     "Addresses quality — poor teaching drives 25% of dropouts",
    "counselor":   "Addresses social issues — abuse, mental health, peer pressure",
    "device":      "Addresses digital divide — critical for post-COVID learning",
}


@app.get("/tasks")
async def get_tasks():
    return {
        "tasks": TASKS,
        "action_schema": ACTION_SCHEMA,
        "intervention_guide": INTERVENTION_GUIDE,
        "total_tasks": len(TASKS),
        "impact": "15 million children drop out yearly in India — this agent prevents that",
    }


@app.get("/grader")
async def get_grader():
    """Normalized score 0.0–1.0. Score = 80% retention + 20% speed."""
    s = env.state
    cov   = s["coverage_percent"] / 100.0
    max_s = env._scenario["max_steps"] if env._scenario else 60
    speed = max(0.0, 1.0 - s["step_count"] / max_s)
    score = round(0.8 * cov + 0.2 * speed, 4)
    return {
        "score": score,
        "coverage_percent": s["coverage_percent"],
        "students_retained": s["students_retained"],
        "students_dropped_out": s["students_dropped_out"],
        "steps_used": s["step_count"],
        "is_complete": s["is_complete"],
        "mission_success": s["mission_success"],
        "breakdown": {
            "retention_component": round(0.8 * cov, 4),
            "speed_component":     round(0.2 * speed, 4),
        },
    }


@app.get("/baseline")
async def get_baseline():
    """Run greedy agent on all 3 tasks. Returns reproducible baseline scores."""
    results = {}
    for task in TASKS:
        score, retained, dropped = await _greedy_episode(task["scenario"], task["max_steps"])
        results[task["task_id"]] = {
            "score": score,
            "difficulty": task["difficulty"],
            "students_retained": retained,
            "students_dropped_out": dropped,
        }
    return {
        "baseline_scores": results,
        "policy": "BFS greedy — nearest critical school first",
        "seed": 42,
        "note": "LLM agent should significantly outperform greedy on medium/hard",
    }


# ── Greedy baseline agent ──────────────────────────────────────

async def _greedy_episode(scenario: str, max_steps: int):
    e = SchoolDropoutEnvironment(scenario_name=scenario, rng_seed=42)
    obs = await e.reset()
    for _ in range(max_steps):
        if obs.is_complete: break
        obs, _, done, _ = await e.step(_greedy_action(obs))
        if done: break
    s = e.state
    cov   = s["coverage_percent"] / 100.0
    speed = max(0.0, 1.0 - s["step_count"] / max_steps)
    score = round(0.8 * cov + 0.2 * speed, 4)
    return score, s["students_retained"], s["students_dropped_out"]


def _greedy_action(obs) -> InterventionAction:
    officer = obs.officer
    cur = next((z for z in obs.zones if z.zone_id == officer.current_zone_id), None)

    # Intervene if at a school with needs
    if cur and cur.zone_type == ZoneType.SCHOOL:
        for item, needed in cur.needs.items():
            left  = needed - cur.interventions_given.get(item, 0)
            avail = officer.inventory.get(item, 0)
            if left > 0 and avail > 0:
                return InterventionAction(
                    action_type=ActionType.INTERVENE,
                    target_zone_id=cur.zone_id,
                    intervention_type=item,
                    quantity=min(left, avail, 50),
                )

    total_inv = sum(officer.inventory.values())
    total_cap = total_inv + officer.capacity_remaining
    low = (total_inv / total_cap < 0.25) if total_cap > 0 else False

    # Restock if at resource center and low
    if cur and cur.zone_type == ZoneType.RESOURCE_CENTER and low:
        return InterventionAction(action_type=ActionType.RESTOCK)

    # Navigate to nearest resource center if critically low
    if low and obs.accessible_resource_centers:
        dx, dy = _coords(min(obs.accessible_resource_centers,
                             key=lambda z: _dist(officer.x, officer.y, *_coords(z))))
        return InterventionAction(action_type=ActionType.MOVE,
                                  direction=_bfs(obs, officer.x, officer.y, dx, dy))

    # Navigate to nearest at-risk school (critical first)
    for level in [RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MODERATE, RiskLevel.LOW]:
        targets = [z for z in obs.zones if z.zone_type == ZoneType.SCHOOL
                   and z.risk_level == level and z.is_accessible]
        if targets:
            best = min(targets, key=lambda z: _dist(officer.x, officer.y, z.x, z.y))
            return InterventionAction(action_type=ActionType.MOVE,
                                      direction=_bfs(obs, officer.x, officer.y, best.x, best.y))

    return InterventionAction(action_type=ActionType.WAIT)


def _dist(x1, y1, x2, y2): return abs(x1-x2) + abs(y1-y2)
def _coords(zid): _, x, y = zid.split("_"); return int(x), int(y)

def _bfs(obs, fx, fy, tx, ty) -> Direction:
    passable = {(z.x, z.y) for z in obs.zones if z.is_accessible}
    passable.add((fx, fy))
    moves = [(0,-1,Direction.NORTH),(0,1,Direction.SOUTH),
             (1,0,Direction.EAST),(-1,0,Direction.WEST)]
    q, seen = deque([(fx, fy, None)]), {(fx, fy)}
    while q:
        x, y, first = q.popleft()
        if x == tx and y == ty: return first or Direction.NORTH
        for dx, dy, d in moves:
            nx, ny = x+dx, y+dy
            if (nx,ny) not in seen and (nx,ny) in passable:
                seen.add((nx,ny)); q.append((nx, ny, first or d))
    dx, dy = tx-fx, ty-fy
    if abs(dx) >= abs(dy): return Direction.EAST if dx>0 else Direction.WEST
    return Direction.SOUTH if dy>0 else Direction.NORTH


# ══════════════════════════════════════════════════════════════
# INTERACTIVE DASHBOARD
# ══════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return HTMLResponse(content="""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>School Dropout Prevention Agent</title>
<style>
  :root {
    --bg: #0f1117; --panel: #1a1d2e; --border: #2e3250;
    --text: #e2e8f0; --muted: #8892b0;
    --critical: #ff4757; --high: #ff6b35; --moderate: #ffa502;
    --low: #2ed573; --none: #1e3a5f; --resource: #00d2d3;
    --blocked: #2d2d2d; --officer: #a29bfe; --empty: #161929;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; min-height: 100vh; }

  header {
    background: linear-gradient(135deg, #1a1d2e 0%, #0f1117 100%);
    border-bottom: 1px solid var(--border);
    padding: 16px 24px;
    display: flex; align-items: center; gap: 12px;
  }
  header h1 { font-size: 1.3rem; font-weight: 700; }
  header p  { font-size: 0.8rem; color: var(--muted); margin-top: 2px; }
  .badge { background: #ff4757; color: #fff; font-size: 0.65rem; padding: 2px 8px; border-radius: 20px; font-weight: 700; letter-spacing: 0.05em; }

  .layout { display: grid; grid-template-columns: 260px 1fr 280px; gap: 16px; padding: 16px; height: calc(100vh - 70px); }

  /* LEFT PANEL */
  .left-panel { display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }

  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
  .card h3 { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); margin-bottom: 10px; }

  select, button {
    width: 100%; padding: 9px 12px; border-radius: 8px; font-size: 0.85rem;
    border: 1px solid var(--border); background: #232640; color: var(--text); cursor: pointer;
  }
  select { margin-bottom: 8px; }
  button { font-weight: 600; transition: all 0.2s; }
  .btn-primary { background: linear-gradient(135deg, #6c63ff, #a29bfe); border: none; color: #fff; margin-bottom: 6px; }
  .btn-primary:hover { opacity: 0.85; transform: translateY(-1px); }
  .btn-success { background: linear-gradient(135deg, #00b894, #00d2d3); border: none; color: #fff; margin-bottom: 6px; }
  .btn-success:hover { opacity: 0.85; }
  .btn-danger  { background: linear-gradient(135deg, #d63031, #ff4757); border: none; color: #fff; }
  .btn-danger:hover  { opacity: 0.85; }
  button:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }

  .stat-row { display: flex; justify-content: space-between; align-items: center; padding: 5px 0; border-bottom: 1px solid var(--border); }
  .stat-row:last-child { border-bottom: none; }
  .stat-label { font-size: 0.78rem; color: var(--muted); }
  .stat-value { font-size: 0.9rem; font-weight: 700; }
  .stat-value.good  { color: #2ed573; }
  .stat-value.warn  { color: #ffa502; }
  .stat-value.bad   { color: #ff4757; }

  .progress-bar { background: var(--border); border-radius: 99px; height: 8px; margin-top: 8px; overflow: hidden; }
  .progress-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #6c63ff, #2ed573); transition: width 0.5s ease; }

  .inv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .inv-item { background: #232640; border-radius: 8px; padding: 8px; text-align: center; }
  .inv-item .inv-count { font-size: 1.1rem; font-weight: 700; color: #a29bfe; }
  .inv-item .inv-name  { font-size: 0.65rem; color: var(--muted); text-transform: uppercase; margin-top: 2px; }

  .speed-row { display: flex; align-items: center; gap: 8px; margin-top: 8px; }
  .speed-row label { font-size: 0.78rem; color: var(--muted); white-space: nowrap; }
  input[type=range] { flex: 1; accent-color: #6c63ff; }

  /* GRID */
  .center-panel { display: flex; flex-direction: column; gap: 10px; }
  .grid-wrap { flex: 1; display: flex; align-items: center; justify-content: center; }
  #grid { display: grid; grid-template-columns: repeat(10, 1fr); gap: 3px; width: 100%; max-width: 560px; aspect-ratio: 1; }
  .cell {
    border-radius: 6px; position: relative; cursor: default;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.55rem; font-weight: 700; text-align: center;
    transition: transform 0.15s, box-shadow 0.15s;
    padding: 2px; line-height: 1.2;
  }
  .cell:hover { transform: scale(1.15); z-index: 10; box-shadow: 0 4px 20px rgba(0,0,0,0.5); }
  .cell.empty    { background: var(--empty); }
  .cell.blocked  { background: var(--blocked); }
  .cell.resource { background: #003d3e; border: 2px solid var(--resource); color: var(--resource); }
  .cell.school-critical { background: #3d0a0a; border: 2px solid var(--critical); color: var(--critical); }
  .cell.school-high     { background: #3d1a00; border: 2px solid var(--high);     color: var(--high); }
  .cell.school-moderate { background: #3d2e00; border: 2px solid var(--moderate); color: var(--moderate); }
  .cell.school-low      { background: #0a2e16; border: 2px solid var(--low);      color: var(--low); }
  .cell.school-none     { background: #0d2040; border: 2px solid #2ed573;          color: #2ed573; }
  .cell.officer-here { box-shadow: 0 0 0 3px var(--officer), 0 0 20px var(--officer); }
  .officer-dot { position: absolute; top: 3px; right: 3px; width: 8px; height: 8px; border-radius: 50%; background: var(--officer); box-shadow: 0 0 6px var(--officer); }

  /* LEGEND */
  .legend { display: flex; flex-wrap: wrap; gap: 8px; padding: 10px 14px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; }
  .legend-item { display: flex; align-items: center; gap: 5px; font-size: 0.7rem; color: var(--muted); }
  .legend-dot { width: 10px; height: 10px; border-radius: 3px; }

  /* RIGHT PANEL */
  .right-panel { display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }

  #log {
    flex: 1; overflow-y: auto; font-size: 0.72rem; font-family: monospace;
    background: #0a0c15; border-radius: 8px; padding: 10px;
    display: flex; flex-direction: column; gap: 4px;
    max-height: 320px;
  }
  .log-entry { padding: 4px 6px; border-radius: 4px; border-left: 3px solid; }
  .log-entry.info    { border-color: #6c63ff; color: #c9d1e0; }
  .log-entry.success { border-color: #2ed573; color: #2ed573; }
  .log-entry.warn    { border-color: #ffa502; color: #ffa502; }
  .log-entry.error   { border-color: #ff4757; color: #ff4757; }
  .log-entry.step    { border-color: #2d3561; color: #8892b0; }

  .school-list { display: flex; flex-direction: column; gap: 6px; max-height: 280px; overflow-y: auto; }
  .school-item { padding: 8px 10px; border-radius: 8px; border-left: 4px solid; background: #12152a; }
  .school-item.critical { border-color: var(--critical); }
  .school-item.high     { border-color: var(--high); }
  .school-item.moderate { border-color: var(--moderate); }
  .school-item.low      { border-color: var(--low); }
  .school-item.none     { border-color: #2ed573; opacity: 0.5; }
  .school-name { font-size: 0.78rem; font-weight: 600; }
  .school-meta { font-size: 0.65rem; color: var(--muted); margin-top: 2px; }
  .risk-tag { display: inline-block; font-size: 0.6rem; padding: 1px 6px; border-radius: 20px; font-weight: 700; text-transform: uppercase; margin-left: 6px; }
  .risk-tag.critical { background: #ff4757; color: #fff; }
  .risk-tag.high     { background: #ff6b35; color: #fff; }
  .risk-tag.moderate { background: #ffa502; color: #000; }
  .risk-tag.low      { background: #2ed573; color: #000; }
  .risk-tag.none     { background: #1e3a5f; color: #7ec8e3; }

  .pulse { animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.4; } }

  .score-big { text-align: center; padding: 16px 0 8px; }
  .score-big .score-num { font-size: 2.8rem; font-weight: 800; background: linear-gradient(135deg, #6c63ff, #2ed573); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .score-big .score-label { font-size: 0.75rem; color: var(--muted); margin-top: 2px; }

  ::-webkit-scrollbar { width: 4px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 99px; }
</style>
</head>
<body>

<header>
  <div>
    <h1>🎓 School Dropout Prevention Agent</h1>
    <p>AI Education Officer delivering interventions across a district grid</p>
  </div>
  <span class="badge" id="status-badge">IDLE</span>
</header>

<div class="layout">

  <!-- LEFT PANEL -->
  <div class="left-panel">

    <div class="card">
      <h3>Scenario</h3>
      <select id="scenario-select">
        <option value="budget_crisis">💰 Budget Crisis (Medium)</option>
        <option value="rural_support">🌾 Rural Support (Easy)</option>
        <option value="monsoon_emergency">🌊 Monsoon Emergency (Hard)</option>
      </select>
      <button class="btn-primary" id="btn-reset" onclick="resetEnv()">▶ Start / Reset</button>
      <button class="btn-success" id="btn-step" onclick="stepOnce()" disabled>⏭ Step Once</button>
      <button class="btn-success" id="btn-auto" onclick="toggleAuto()" disabled>⚡ Auto Play</button>
      <div class="speed-row">
        <label>Speed</label>
        <input type="range" id="speed-slider" min="100" max="1500" value="700" step="100">
      </div>
    </div>

    <div class="card">
      <h3>Mission Stats</h3>
      <div class="stat-row">
        <span class="stat-label">Step</span>
        <span class="stat-value" id="s-step">—</span>
      </div>
      <div class="stat-row">
        <span class="stat-label">Retention</span>
        <span class="stat-value good" id="s-retention">—</span>
      </div>
      <div class="stat-row">
        <span class="stat-label">Retained</span>
        <span class="stat-value good" id="s-retained">—</span>
      </div>
      <div class="stat-row">
        <span class="stat-label">Dropped Out</span>
        <span class="stat-value bad" id="s-dropped">—</span>
      </div>
      <div class="stat-row">
        <span class="stat-label">Critical Schools</span>
        <span class="stat-value bad pulse" id="s-critical">—</span>
      </div>
      <div class="progress-bar"><div class="progress-fill" id="retention-bar" style="width:0%"></div></div>
    </div>

    <div class="card">
      <h3>Score</h3>
      <div class="score-big">
        <div class="score-num" id="score-num">—</div>
        <div class="score-label">80% retention + 20% speed</div>
      </div>
    </div>

    <div class="card">
      <h3>Officer Inventory</h3>
      <div class="inv-grid">
        <div class="inv-item"><div class="inv-count" id="inv-scholarship">—</div><div class="inv-name">📚 Scholarship</div></div>
        <div class="inv-item"><div class="inv-count" id="inv-teacher">—</div><div class="inv-name">👩‍🏫 Teacher</div></div>
        <div class="inv-item"><div class="inv-count" id="inv-counselor">—</div><div class="inv-name">🧠 Counselor</div></div>
        <div class="inv-item"><div class="inv-count" id="inv-device">—</div><div class="inv-name">💻 Device</div></div>
      </div>
    </div>

  </div>

  <!-- CENTER PANEL -->
  <div class="center-panel">
    <div class="grid-wrap">
      <div id="grid"></div>
    </div>
    <div class="legend">
      <div class="legend-item"><div class="legend-dot" style="background:#ff4757"></div>Critical</div>
      <div class="legend-item"><div class="legend-dot" style="background:#ff6b35"></div>High</div>
      <div class="legend-item"><div class="legend-dot" style="background:#ffa502"></div>Moderate</div>
      <div class="legend-item"><div class="legend-dot" style="background:#2ed573"></div>Low / Safe</div>
      <div class="legend-item"><div class="legend-dot" style="background:#00d2d3"></div>Resource Center</div>
      <div class="legend-item"><div class="legend-dot" style="background:#2d2d2d"></div>Blocked</div>
      <div class="legend-item"><div class="legend-dot" style="background:#a29bfe; border-radius:50%"></div>Officer</div>
    </div>
  </div>

  <!-- RIGHT PANEL -->
  <div class="right-panel">

    <div class="card" style="flex:0 0 auto">
      <h3>At-Risk Schools</h3>
      <div class="school-list" id="school-list">
        <div style="color:var(--muted);font-size:0.8rem;text-align:center;padding:20px">Press Start to begin</div>
      </div>
    </div>

    <div class="card" style="flex:1;display:flex;flex-direction:column;min-height:0">
      <h3>Action Log</h3>
      <div id="log">
        <div class="log-entry info">Waiting to start...</div>
      </div>
    </div>

  </div>
</div>

<script>
let autoInterval = null;
let isRunning = false;
let episodeDone = false;
let lastObs = null;

// ── Greedy action logic (mirrors Python) ──────────────────────
function greedyAction(obs) {
  const officer = obs.officer;
  const cur = obs.zones.find(z => z.zone_id === officer.current_zone_id);

  // Intervene if at school with needs
  if (cur && cur.zone_type === 'school') {
    for (const [item, needed] of Object.entries(cur.needs)) {
      const given = cur.interventions_given[item] || 0;
      const left  = needed - given;
      const avail = officer.inventory[item] || 0;
      if (left > 0 && avail > 0) {
        return { action_type:'intervene', target_zone_id: cur.zone_id, intervention_type: item, quantity: Math.min(left, avail, 50) };
      }
    }
  }

  const totalInv = Object.values(officer.inventory).reduce((a,b)=>a+b,0);
  const totalCap = totalInv + officer.capacity_remaining;
  const low = totalCap > 0 && (totalInv / totalCap < 0.25);

  if (cur && cur.zone_type === 'resource_center' && low) return { action_type:'restock' };

  if (low && obs.accessible_resource_centers.length > 0) {
    const target = closest(obs.accessible_resource_centers, officer.x, officer.y);
    const [tx, ty] = coordsOf(target);
    return { action_type:'move', direction: bfsDir(obs, officer.x, officer.y, tx, ty) };
  }

  for (const level of ['critical','high','moderate','low']) {
    const targets = obs.zones.filter(z => z.zone_type==='school' && z.risk_level===level && z.is_accessible);
    if (targets.length > 0) {
      const best = targets.reduce((a,b) => dist(officer.x,officer.y,a.x,a.y) <= dist(officer.x,officer.y,b.x,b.y) ? a : b);
      return { action_type:'move', direction: bfsDir(obs, officer.x, officer.y, best.x, best.y) };
    }
  }
  return { action_type:'wait' };
}

function dist(x1,y1,x2,y2) { return Math.abs(x1-x2)+Math.abs(y1-y2); }
function coordsOf(zid) { const p=zid.split('_'); return [parseInt(p[1]),parseInt(p[2])]; }
function closest(ids, ox, oy) { return ids.reduce((a,b) => { const [ax,ay]=coordsOf(a),[bx,by]=coordsOf(b); return dist(ox,oy,ax,ay)<=dist(ox,oy,bx,by)?a:b; }); }

function bfsDir(obs, fx, fy, tx, ty) {
  const passable = new Set(obs.zones.filter(z=>z.is_accessible).map(z=>`${z.x},${z.y}`));
  passable.add(`${fx},${fy}`);
  const moves = [[0,-1,'north'],[0,1,'south'],[1,0,'east'],[-1,0,'west']];
  const queue = [[fx,fy,null]];
  const seen  = new Set([`${fx},${fy}`]);
  while (queue.length) {
    const [x,y,first] = queue.shift();
    if (x===tx && y===ty) return first || 'north';
    for (const [dx,dy,d] of moves) {
      const nx=x+dx, ny=y+dy, key=`${nx},${ny}`;
      if (!seen.has(key) && passable.has(key)) { seen.add(key); queue.push([nx,ny,first||d]); }
    }
  }
  const dx=tx-fx, dy=ty-fy;
  if (Math.abs(dx)>=Math.abs(dy)) return dx>0?'east':'west';
  return dy>0?'south':'north';
}

// ── API calls ─────────────────────────────────────────────────
async function resetEnv() {
  stopAuto();
  episodeDone = false;
  const scenario = document.getElementById('scenario-select').value;
  setBadge('LOADING', '#ffa502');
  addLog('info', `Starting scenario: ${scenario}...`);
  try {
    const r = await fetch('/reset', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({scenario}) });
    const obs = await r.json();
    lastObs = obs;
    isRunning = true;
    document.getElementById('btn-step').disabled = false;
    document.getElementById('btn-auto').disabled = false;
    setBadge('RUNNING', '#2ed573');
    addLog('success', `Mission started! Scenario: ${obs.scenario_name}`);
    renderAll(obs);
  } catch(e) {
    addLog('error', 'Reset failed: ' + e.message);
    setBadge('ERROR', '#ff4757');
  }
}

async function stepOnce() {
  if (!isRunning || episodeDone) return;
  const action = greedyAction(lastObs);
  try {
    const r = await fetch('/step', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({action}) });
    const data = await r.json();
    lastObs = data.observation;
    const result = data.observation.last_action_result;
    const reward = data.reward;
    const aType  = action.action_type;

    if (aType === 'intervene') addLog('success', `[${data.observation.step_number}] ${result}`);
    else if (aType === 'move') addLog('step', `[${data.observation.step_number}] ${result}`);
    else if (aType === 'restock') addLog('info', `[${data.observation.step_number}] ${result}`);
    else addLog('warn', `[${data.observation.step_number}] Waited — penalty applied`);

    renderAll(data.observation);

    if (data.done) {
      episodeDone = true;
      stopAuto();
      const msg = data.observation.mission_success
        ? '🎉 MISSION SUCCESS — 90%+ students retained!'
        : `Mission ended after ${data.observation.step_number} steps`;
      addLog(data.observation.mission_success ? 'success' : 'warn', msg);
      setBadge(data.observation.mission_success ? 'SUCCESS' : 'DONE', data.observation.mission_success ? '#2ed573' : '#ffa502');
      await updateScore();
    }
  } catch(e) {
    addLog('error', 'Step failed: ' + e.message);
  }
}

async function updateScore() {
  const r = await fetch('/grader');
  const d = await r.json();
  document.getElementById('score-num').textContent = d.score.toFixed(3);
}

function toggleAuto() {
  if (autoInterval) { stopAuto(); return; }
  const btn = document.getElementById('btn-auto');
  btn.textContent = '⏹ Stop';
  btn.className = 'btn-danger';
  const delay = () => 1600 - parseInt(document.getElementById('speed-slider').value);
  autoInterval = setInterval(() => {
    if (episodeDone) { stopAuto(); return; }
    stepOnce();
  }, delay());
  // Re-read speed every tick
  const watcher = setInterval(() => {
    if (!autoInterval) { clearInterval(watcher); return; }
    clearInterval(autoInterval);
    if (!episodeDone) {
      autoInterval = setInterval(() => { if (episodeDone) { stopAuto(); return; } stepOnce(); }, delay());
    }
  }, 500);
}

function stopAuto() {
  if (autoInterval) { clearInterval(autoInterval); autoInterval = null; }
  const btn = document.getElementById('btn-auto');
  btn.textContent = '⚡ Auto Play';
  btn.className = 'btn-success';
}

// ── Rendering ─────────────────────────────────────────────────
function renderAll(obs) {
  renderGrid(obs);
  renderStats(obs);
  renderInventory(obs);
  renderSchools(obs);
}

function renderGrid(obs) {
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  const ox = obs.officer.x, oy = obs.officer.y;
  for (let y = 0; y < 10; y++) {
    for (let x = 0; x < 10; x++) {
      const z = obs.zones.find(z => z.x===x && z.y===y);
      const cell = document.createElement('div');
      cell.className = 'cell';
      let label = '';
      if (!z || z.zone_type === 'empty') {
        cell.classList.add('empty');
      } else if (z.zone_type === 'blocked') {
        cell.classList.add('blocked'); label = '🚫';
      } else if (z.zone_type === 'resource_center') {
        cell.classList.add('resource'); label = '🏪';
      } else if (z.zone_type === 'school') {
        cell.classList.add(`school-${z.risk_level}`);
        label = z.risk_level === 'critical' ? '🔴' : z.risk_level === 'high' ? '🟠' : z.risk_level === 'moderate' ? '🟡' : z.risk_level === 'none' ? '✅' : '🟢';
        const short = z.school_name.split(' ').map(w=>w[0]).join('').slice(0,3);
        label += `<br>${short}`;
      }
      cell.innerHTML = label;
      if (x === ox && y === oy) {
        cell.classList.add('officer-here');
        cell.innerHTML += '<div class="officer-dot"></div>';
      }
      const tooltip = z ? `(${x},${y}) ${z.zone_type}${z.school_name ? ' — ' + z.school_name : ''}${z.risk_level && z.risk_level !== 'none' ? ' [' + z.risk_level + ']' : ''}` : `(${x},${y}) empty`;
      cell.title = tooltip;
      grid.appendChild(cell);
    }
  }
}

function renderStats(obs) {
  const pct = obs.coverage_percent;
  document.getElementById('s-step').textContent      = `${obs.step_number} / ${obs.max_steps}`;
  document.getElementById('s-retention').textContent = `${pct.toFixed(1)}%`;
  document.getElementById('s-retained').textContent  = obs.students_retained.toLocaleString();
  document.getElementById('s-dropped').textContent   = obs.students_dropped_out.toLocaleString();
  const critCount = obs.zones.filter(z=>z.zone_type==='school'&&z.risk_level==='critical').length;
  document.getElementById('s-critical').textContent  = critCount;
  document.getElementById('retention-bar').style.width = `${pct}%`;
  const retEl = document.getElementById('s-retention');
  retEl.className = 'stat-value ' + (pct >= 70 ? 'good' : pct >= 40 ? 'warn' : 'bad');
}

function renderInventory(obs) {
  const inv = obs.officer.inventory;
  document.getElementById('inv-scholarship').textContent = inv.scholarship ?? 0;
  document.getElementById('inv-teacher').textContent     = inv.teacher     ?? 0;
  document.getElementById('inv-counselor').textContent   = inv.counselor   ?? 0;
  document.getElementById('inv-device').textContent      = inv.device      ?? 0;
}

function renderSchools(obs) {
  const list = document.getElementById('school-list');
  const schools = obs.zones
    .filter(z => z.zone_type === 'school')
    .sort((a,b) => {
      const order = {critical:0,high:1,moderate:2,low:3,none:4};
      return (order[a.risk_level]??9) - (order[b.risk_level]??9);
    });
  list.innerHTML = schools.map(z => {
    const remaining = Object.entries(z.needs)
      .map(([k,v]) => `${k}: ${v - (z.interventions_given[k]||0)}`)
      .filter(s => !s.endsWith(': 0'))
      .join(', ') || 'Fully served ✅';
    return `<div class="school-item ${z.risk_level}">
      <div class="school-name">${z.school_name || z.zone_id} <span class="risk-tag ${z.risk_level}">${z.risk_level}</span></div>
      <div class="school-meta">📍 (${z.x},${z.y}) · 👥 ${z.student_count} students</div>
      <div class="school-meta">Needs: ${remaining}</div>
    </div>`;
  }).join('');
}

function addLog(type, msg) {
  const log = document.getElementById('log');
  const el = document.createElement('div');
  el.className = `log-entry ${type}`;
  el.textContent = msg;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  if (log.children.length > 80) log.removeChild(log.firstChild);
}

function setBadge(text, color) {
  const b = document.getElementById('status-badge');
  b.textContent = text;
  b.style.background = color;
}
</script>
</body>
</html>""")

