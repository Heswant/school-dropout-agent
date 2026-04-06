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
    --bg: #0b0d16; --panel: #131625; --border: #252847;
    --text: #e2e8f0; --muted: #7a85a3;
    --critical: #ff4757; --high: #ff6b35; --moderate: #ffa502;
    --low: #2ed573; --resource: #00d2d3;
    --blocked: #1e1e1e; --officer: #a29bfe; --empty: #0e1020;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; height: 100vh; overflow: hidden; display: flex; flex-direction: column; }

  /* HEADER */
  header {
    background: linear-gradient(90deg, #1a1d2e 0%, #131625 100%);
    border-bottom: 1px solid var(--border);
    padding: 10px 20px;
    display: flex; align-items: center; justify-content: space-between; flex-shrink: 0;
  }
  .header-left { display: flex; align-items: center; gap: 10px; }
  header h1 { font-size: 1.15rem; font-weight: 700; }
  header p  { font-size: 0.75rem; color: var(--muted); margin-top: 1px; }
  .badge { color: #fff; font-size: 0.65rem; padding: 3px 10px; border-radius: 20px; font-weight: 700; letter-spacing: 0.06em; transition: background 0.3s; }
  .header-score { display: flex; align-items: center; gap: 20px; }
  .hscore { text-align: center; }
  .hscore-val { font-size: 1.4rem; font-weight: 800; background: linear-gradient(135deg, #a29bfe, #2ed573); -webkit-background-clip: text; -webkit-text-fill-color: transparent; line-height: 1; }
  .hscore-lbl { font-size: 0.6rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }

  /* LAYOUT */
  .layout { display: grid; grid-template-columns: 240px 1fr 290px; gap: 12px; padding: 12px; flex: 1; min-height: 0; }

  /* CARDS */
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .card h3 { font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.12em; color: var(--muted); margin-bottom: 8px; }

  /* LEFT PANEL */
  .left-panel { display: flex; flex-direction: column; gap: 10px; overflow: hidden; }

  select {
    width: 100%; padding: 8px 10px; border-radius: 7px; font-size: 0.82rem;
    border: 1px solid var(--border); background: #1a1d2e; color: var(--text); cursor: pointer; margin-bottom: 8px;
  }
  .btn-row { display: flex; gap: 6px; margin-bottom: 6px; }
  button {
    flex: 1; padding: 8px 6px; border-radius: 7px; font-size: 0.8rem; font-weight: 600;
    border: none; cursor: pointer; transition: all 0.18s;
  }
  .btn-primary { background: linear-gradient(135deg, #6c63ff, #a29bfe); color: #fff; width: 100%; margin-bottom: 6px; padding: 9px; }
  .btn-primary:hover { opacity: 0.85; transform: translateY(-1px); }
  .btn-step    { background: linear-gradient(135deg, #00b894, #00d2d3); color: #fff; }
  .btn-auto    { background: linear-gradient(135deg, #00b894, #00d2d3); color: #fff; }
  .btn-stop    { background: linear-gradient(135deg, #d63031, #ff4757); color: #fff; }
  button:disabled { opacity: 0.35; cursor: not-allowed; transform: none !important; }
  .speed-row { display: flex; align-items: center; gap: 8px; margin-top: 4px; }
  .speed-row label { font-size: 0.72rem; color: var(--muted); white-space: nowrap; }
  input[type=range] { flex: 1; accent-color: #6c63ff; }

  /* STATS */
  .stat-row { display: flex; justify-content: space-between; align-items: center; padding: 4px 0; border-bottom: 1px solid var(--border); }
  .stat-row:last-child { border-bottom: none; }
  .stat-label { font-size: 0.75rem; color: var(--muted); }
  .stat-value { font-size: 0.88rem; font-weight: 700; }
  .good { color: #2ed573; } .warn { color: #ffa502; } .bad { color: #ff4757; }

  .prog-wrap { margin-top: 6px; }
  .prog-label { display: flex; justify-content: space-between; font-size: 0.65rem; color: var(--muted); margin-bottom: 3px; }
  .progress-bar { background: var(--border); border-radius: 99px; height: 6px; overflow: hidden; }
  .progress-fill { height: 100%; border-radius: 99px; transition: width 0.5s ease; }
  .fill-retention { background: linear-gradient(90deg, #6c63ff, #2ed573); }
  .fill-steps     { background: linear-gradient(90deg, #ffa502, #ff4757); }

  /* INVENTORY */
  .inv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .inv-item { background: #1a1d2e; border-radius: 7px; padding: 7px 6px; text-align: center; border: 1px solid var(--border); }
  .inv-count { font-size: 1rem; font-weight: 700; color: #a29bfe; }
  .inv-name  { font-size: 0.6rem; color: var(--muted); text-transform: uppercase; margin-top: 1px; }
  .inv-low   { border-color: #ff4757 !important; }

  /* CENTER PANEL */
  .center-panel { display: flex; flex-direction: column; gap: 8px; min-height: 0; }
  .grid-wrap { flex: 1; display: flex; align-items: center; justify-content: center; min-height: 0; }
  #grid { display: grid; grid-template-columns: repeat(10, 1fr); gap: 3px; width: min(100%, 56vh); aspect-ratio: 1; }
  .cell {
    border-radius: 5px; position: relative; cursor: default;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-size: 0.5rem; font-weight: 700; text-align: center;
    transition: transform 0.12s, box-shadow 0.12s;
    overflow: hidden; line-height: 1.1;
  }
  .cell:hover { transform: scale(1.18); z-index: 10; box-shadow: 0 6px 24px rgba(0,0,0,0.6); }
  .cell-icon { font-size: 0.9rem; line-height: 1; }
  .cell-name { font-size: 0.42rem; font-weight: 700; letter-spacing: 0.02em; margin-top: 1px; opacity: 0.9; }
  .cell.empty    { background: var(--empty); }
  .cell.blocked  { background: #191919; border: 1px solid #2a2a2a; }
  .cell.resource { background: #002a2b; border: 2px solid var(--resource); color: var(--resource); }
  .cell.school-critical { background: #2e0608; border: 2px solid var(--critical); color: var(--critical); }
  .cell.school-high     { background: #2e1200; border: 2px solid var(--high);     color: var(--high); }
  .cell.school-moderate { background: #2e2200; border: 2px solid var(--moderate); color: var(--moderate); }
  .cell.school-low      { background: #07280f; border: 2px solid var(--low);      color: var(--low); }
  .cell.school-none     { background: #071a30; border: 2px solid #2ed573;          color: #2ed573; }
  .cell.officer-here { box-shadow: 0 0 0 3px var(--officer), 0 0 16px var(--officer); }
  .officer-pip { position: absolute; top: 2px; right: 2px; width: 7px; height: 7px; border-radius: 50%; background: var(--officer); box-shadow: 0 0 5px var(--officer); }

  /* LEGEND */
  .legend { display: flex; flex-wrap: wrap; gap: 10px; padding: 8px 12px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; justify-content: center; }
  .legend-item { display: flex; align-items: center; gap: 4px; font-size: 0.68rem; color: var(--muted); }
  .legend-dot { width: 9px; height: 9px; border-radius: 2px; flex-shrink: 0; }

  /* RIGHT PANEL */
  .right-panel { display: flex; flex-direction: column; gap: 10px; min-height: 0; }
  .school-list { display: flex; flex-direction: column; gap: 5px; overflow-y: auto; flex: 1; }
  .school-item { padding: 7px 9px; border-radius: 7px; border-left: 3px solid; background: #0e1120; flex-shrink: 0; }
  .school-item.critical { border-color: var(--critical); }
  .school-item.high     { border-color: var(--high); }
  .school-item.moderate { border-color: var(--moderate); }
  .school-item.low      { border-color: var(--low); }
  .school-item.none     { border-color: #2ed573; opacity: 0.45; }
  .school-name  { font-size: 0.78rem; font-weight: 600; display: flex; align-items: center; justify-content: space-between; }
  .school-meta  { font-size: 0.63rem; color: var(--muted); margin-top: 2px; }
  .school-pbar  { margin-top: 4px; }
  .risk-tag { font-size: 0.56rem; padding: 1px 5px; border-radius: 20px; font-weight: 700; text-transform: uppercase; flex-shrink: 0; }
  .risk-tag.critical { background: #ff4757; color: #fff; }
  .risk-tag.high     { background: #ff6b35; color: #fff; }
  .risk-tag.moderate { background: #ffa502; color: #000; }
  .risk-tag.low      { background: #2ed573; color: #000; }
  .risk-tag.none     { background: #1e3a5f; color: #7ec8e3; }

  /* LOG */
  #log {
    flex: 1; overflow-y: auto; font-size: 0.76rem; font-family: 'Consolas', monospace;
    background: #07080f; border-radius: 7px; padding: 8px;
    display: flex; flex-direction: column; gap: 3px; min-height: 120px;
  }
  .log-entry { padding: 3px 6px; border-radius: 3px; border-left: 3px solid; line-height: 1.4; }
  .log-entry.info    { border-color: #6c63ff; color: #b0bbd4; }
  .log-entry.success { border-color: #2ed573; color: #2ed573; }
  .log-entry.warn    { border-color: #ffa502; color: #ffa502; }
  .log-entry.error   { border-color: #ff4757; color: #ff4757; }
  .log-entry.step    { border-color: #252847; color: #606880; }

  /* TOAST */
  #toast {
    display: none; position: fixed; top: 50%; left: 50%; transform: translate(-50%,-50%);
    background: #131625; border: 2px solid; border-radius: 16px; padding: 28px 40px;
    text-align: center; z-index: 100; box-shadow: 0 20px 60px rgba(0,0,0,0.8);
    animation: popIn 0.3s ease;
  }
  #toast.success-toast { border-color: #2ed573; }
  #toast.fail-toast    { border-color: #ffa502; }
  @keyframes popIn { from { transform: translate(-50%,-50%) scale(0.85); opacity:0; } to { transform: translate(-50%,-50%) scale(1); opacity:1; } }
  #toast .toast-icon  { font-size: 2.5rem; }
  #toast .toast-title { font-size: 1.3rem; font-weight: 800; margin: 8px 0 4px; }
  #toast .toast-sub   { font-size: 0.85rem; color: var(--muted); }
  #toast .toast-score { font-size: 2rem; font-weight: 800; margin: 10px 0; }
  #toast button { background: var(--border); color: var(--text); padding: 8px 20px; border-radius: 8px; font-size: 0.85rem; margin-top: 12px; width: auto; flex: none; }

  .pulse { animation: pulse 1s infinite; }
  @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.3; } }

  ::-webkit-scrollbar { width: 4px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 99px; }
</style>
</head>
<body>

<!-- HEADER -->
<header>
  <div class="header-left">
    <div>
      <h1>🎓 School Dropout Prevention Agent</h1>
      <p>AI Education Officer · district grid · 15M children at risk in India</p>
    </div>
  </div>
  <div class="header-score">
    <div class="hscore">
      <div class="hscore-val" id="h-score">—</div>
      <div class="hscore-lbl">Score</div>
    </div>
    <div class="hscore">
      <div class="hscore-val" id="h-retention" style="font-size:1rem">—</div>
      <div class="hscore-lbl">Retention</div>
    </div>
    <div class="hscore">
      <div class="hscore-val" id="h-officer" style="font-size:1rem;color:#a29bfe;-webkit-text-fill-color:#a29bfe">—</div>
      <div class="hscore-lbl">Officer Pos</div>
    </div>
    <span class="badge" id="status-badge" style="background:#555">IDLE</span>
  </div>
</header>

<!-- MISSION COMPLETE TOAST -->
<div id="toast">
  <div class="toast-icon" id="toast-icon">🎉</div>
  <div class="toast-title" id="toast-title">Mission Complete</div>
  <div class="toast-sub" id="toast-sub"></div>
  <div class="toast-score" id="toast-score"></div>
  <button onclick="document.getElementById('toast').style.display='none'">Continue</button>
</div>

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
      <button class="btn-primary" onclick="resetEnv()">▶ Start / Reset</button>
      <div class="btn-row">
        <button class="btn-step" id="btn-step" onclick="stepOnce()" disabled>⏭ Step</button>
        <button class="btn-auto" id="btn-auto" onclick="toggleAuto()" disabled>⚡ Auto</button>
      </div>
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
      <div class="prog-wrap">
        <div class="prog-label"><span>Steps used</span><span id="step-pct">0%</span></div>
        <div class="progress-bar"><div class="progress-fill fill-steps" id="step-bar" style="width:0%"></div></div>
      </div>
      <div class="stat-row" style="margin-top:8px">
        <span class="stat-label">Retention</span>
        <span class="stat-value" id="s-retention">—</span>
      </div>
      <div class="prog-wrap">
        <div class="prog-label"><span>Students retained</span><span id="ret-pct">0%</span></div>
        <div class="progress-bar"><div class="progress-fill fill-retention" id="retention-bar" style="width:0%"></div></div>
      </div>
      <div class="stat-row" style="margin-top:8px">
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
    </div>

    <div class="card">
      <h3>Officer Inventory</h3>
      <div class="inv-grid">
        <div class="inv-item" id="inv-box-scholarship"><div class="inv-count" id="inv-scholarship">—</div><div class="inv-name">📚 Scholarship</div></div>
        <div class="inv-item" id="inv-box-teacher"><div class="inv-count" id="inv-teacher">—</div><div class="inv-name">👩‍🏫 Teacher</div></div>
        <div class="inv-item" id="inv-box-counselor"><div class="inv-count" id="inv-counselor">—</div><div class="inv-name">🧠 Counselor</div></div>
        <div class="inv-item" id="inv-box-device"><div class="inv-count" id="inv-device">—</div><div class="inv-name">💻 Device</div></div>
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
      <div class="legend-item"><div class="legend-dot" style="background:#2ed573"></div>Low/Safe</div>
      <div class="legend-item"><div class="legend-dot" style="background:#00d2d3"></div>Resource</div>
      <div class="legend-item"><div class="legend-dot" style="background:#1e1e1e;border:1px solid #444"></div>Blocked</div>
      <div class="legend-item"><div class="legend-dot" style="background:#a29bfe;border-radius:50%"></div>Officer</div>
    </div>
  </div>

  <!-- RIGHT PANEL -->
  <div class="right-panel">

    <div class="card" style="flex:1;display:flex;flex-direction:column;min-height:0">
      <h3>At-Risk Schools</h3>
      <div class="school-list" id="school-list">
        <div style="color:var(--muted);font-size:0.8rem;text-align:center;padding:24px 0">Press Start to begin</div>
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

// ── Greedy action (mirrors Python) ───────────────────────────
function greedyAction(obs) {
  const officer = obs.officer;
  const cur = obs.zones.find(z => z.zone_id === officer.current_zone_id);
  if (cur && cur.zone_type === 'school') {
    for (const [item, needed] of Object.entries(cur.needs)) {
      const left = needed - (cur.interventions_given[item] || 0);
      const avail = officer.inventory[item] || 0;
      if (left > 0 && avail > 0)
        return { action_type:'intervene', target_zone_id: cur.zone_id, intervention_type: item, quantity: Math.min(left, avail, 50) };
    }
  }
  const totalInv = Object.values(officer.inventory).reduce((a,b)=>a+b,0);
  const totalCap = totalInv + officer.capacity_remaining;
  const low = totalCap > 0 && (totalInv / totalCap < 0.25);
  if (cur && cur.zone_type === 'resource_center' && low) return { action_type:'restock' };
  if (low && obs.accessible_resource_centers.length > 0) {
    const [tx,ty] = coordsOf(closest(obs.accessible_resource_centers, officer.x, officer.y));
    return { action_type:'move', direction: bfsDir(obs, officer.x, officer.y, tx, ty) };
  }
  for (const level of ['critical','high','moderate','low']) {
    const targets = obs.zones.filter(z => z.zone_type==='school' && z.risk_level===level && z.is_accessible);
    if (targets.length) {
      const best = targets.reduce((a,b) => dist(officer.x,officer.y,a.x,a.y) <= dist(officer.x,officer.y,b.x,b.y) ? a : b);
      return { action_type:'move', direction: bfsDir(obs, officer.x, officer.y, best.x, best.y) };
    }
  }
  return { action_type:'wait' };
}
function dist(x1,y1,x2,y2) { return Math.abs(x1-x2)+Math.abs(y1-y2); }
function coordsOf(zid) { const p=zid.split('_'); return [parseInt(p[1]),parseInt(p[2])]; }
function closest(ids,ox,oy) { return ids.reduce((a,b)=>{ const [ax,ay]=coordsOf(a),[bx,by]=coordsOf(b); return dist(ox,oy,ax,ay)<=dist(ox,oy,bx,by)?a:b; }); }
function bfsDir(obs,fx,fy,tx,ty) {
  const passable = new Set(obs.zones.filter(z=>z.is_accessible).map(z=>`${z.x},${z.y}`));
  passable.add(`${fx},${fy}`);
  const moves=[[0,-1,'north'],[0,1,'south'],[1,0,'east'],[-1,0,'west']];
  const q=[[fx,fy,null]], seen=new Set([`${fx},${fy}`]);
  while(q.length){
    const [x,y,first]=q.shift();
    if(x===tx&&y===ty) return first||'north';
    for(const [dx,dy,d] of moves){
      const nx=x+dx,ny=y+dy,k=`${nx},${ny}`;
      if(!seen.has(k)&&passable.has(k)){seen.add(k);q.push([nx,ny,first||d]);}
    }
  }
  const dx=tx-fx,dy=ty-fy;
  return Math.abs(dx)>=Math.abs(dy)?(dx>0?'east':'west'):(dy>0?'south':'north');
}

// ── API ───────────────────────────────────────────────────────
async function resetEnv() {
  stopAuto(); episodeDone = false;
  document.getElementById('toast').style.display = 'none';
  const scenario = document.getElementById('scenario-select').value;
  setBadge('LOADING','#ffa502');
  addLog('info', `Starting: ${scenario}...`);
  try {
    const r = await fetch('/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scenario})});
    const obs = await r.json(); lastObs = obs; isRunning = true;
    document.getElementById('btn-step').disabled = false;
    document.getElementById('btn-auto').disabled = false;
    setBadge('RUNNING','#2ed573');
    addLog('success', `Mission started — ${obs.scenario_name}`);
    renderAll(obs); updateHeaderScore(0);
  } catch(e) { addLog('error','Reset failed: '+e.message); setBadge('ERROR','#ff4757'); }
}

async function stepOnce() {
  if (!isRunning || episodeDone) return;
  const action = greedyAction(lastObs);
  try {
    const r = await fetch('/step',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action})});
    const data = await r.json(); lastObs = data.observation;
    const aType = action.action_type, result = data.observation.last_action_result;
    if (aType==='intervene')     addLog('success',`[${data.observation.step_number}] ${result}`);
    else if (aType==='move')     addLog('step',   `[${data.observation.step_number}] ${result}`);
    else if (aType==='restock')  addLog('info',   `[${data.observation.step_number}] ${result}`);
    else                         addLog('warn',   `[${data.observation.step_number}] Waited — penalty!`);
    renderAll(data.observation);
    if (data.done) {
      episodeDone = true; stopAuto();
      const gr = await (await fetch('/grader')).json();
      updateHeaderScore(gr.score);
      showToast(data.observation.mission_success, gr);
      setBadge(data.observation.mission_success?'SUCCESS':'DONE', data.observation.mission_success?'#2ed573':'#ffa502');
    }
  } catch(e) { addLog('error','Step failed: '+e.message); }
}

function updateHeaderScore(score) {
  document.getElementById('h-score').textContent = typeof score==='number' ? score.toFixed(3) : '—';
}

function showToast(success, gr) {
  const t = document.getElementById('toast');
  t.className = success ? 'success-toast' : 'fail-toast';
  document.getElementById('toast-icon').textContent  = success ? '🎉' : '⏱️';
  document.getElementById('toast-title').textContent = success ? 'Mission Success!' : 'Mission Complete';
  document.getElementById('toast-sub').textContent   = success
    ? `${gr.students_retained.toLocaleString()} students retained · ${gr.steps_used} steps`
    : `${gr.coverage_percent}% retention · ${gr.students_dropped_out} dropped out`;
  const scoreEl = document.getElementById('toast-score');
  scoreEl.textContent = gr.score.toFixed(3);
  scoreEl.style.color = success ? '#2ed573' : '#ffa502';
  t.style.display = 'block';
}

function toggleAuto() {
  if (autoInterval) { stopAuto(); return; }
  const btn = document.getElementById('btn-auto');
  btn.textContent = '⏹ Stop'; btn.className = 'btn-stop';
  const delay = () => Math.max(50, 1600 - parseInt(document.getElementById('speed-slider').value));
  function tick() {
    if (episodeDone) { stopAuto(); return; }
    stepOnce();
    autoInterval = setTimeout(tick, delay());
  }
  autoInterval = setTimeout(tick, delay());
}
function stopAuto() {
  if (autoInterval) { clearTimeout(autoInterval); autoInterval = null; }
  const btn = document.getElementById('btn-auto');
  btn.textContent = '⚡ Auto'; btn.className = 'btn-auto';
}

// ── Render ────────────────────────────────────────────────────
function renderAll(obs) {
  renderGrid(obs); renderStats(obs); renderInventory(obs); renderSchools(obs);
  document.getElementById('h-retention').textContent = obs.coverage_percent.toFixed(1) + '%';
  document.getElementById('h-officer').textContent   = `(${obs.officer.x},${obs.officer.y})`;
}

function renderGrid(obs) {
  const grid = document.getElementById('grid'); grid.innerHTML = '';
  const ox=obs.officer.x, oy=obs.officer.y;
  for (let y=0;y<10;y++) for (let x=0;x<10;x++) {
    const z = obs.zones.find(z=>z.x===x&&z.y===y);
    const cell = document.createElement('div'); cell.className='cell';
    let icon='', name='';
    if (!z||z.zone_type==='empty') {
      cell.classList.add('empty');
    } else if (z.zone_type==='blocked') {
      cell.classList.add('blocked'); icon='⛔';
    } else if (z.zone_type==='resource_center') {
      cell.classList.add('resource'); icon='🏪'; name='DEPOT';
    } else if (z.zone_type==='school') {
      cell.classList.add(`school-${z.risk_level}`);
      const icons={critical:'🔴',high:'🟠',moderate:'🟡',low:'🟢',none:'✅'};
      icon = icons[z.risk_level]||'🏫';
      name = z.school_name.split(' ').map(w=>w[0]).join('').slice(0,4);
    }
    cell.innerHTML = `<span class="cell-icon">${icon}</span><span class="cell-name">${name}</span>`;
    if (x===ox&&y===oy) { cell.classList.add('officer-here'); cell.innerHTML+='<div class="officer-pip"></div>'; }
    cell.title = z ? `(${x},${y}) ${z.zone_type}${z.school_name?' — '+z.school_name:''}${z.risk_level&&z.risk_level!=='none'?' ['+z.risk_level+']':''}` : `(${x},${y}) empty`;
    grid.appendChild(cell);
  }
}

function renderStats(obs) {
  const pct=obs.coverage_percent, stepPct=Math.round(obs.step_number/obs.max_steps*100);
  document.getElementById('s-step').textContent      = `${obs.step_number} / ${obs.max_steps}`;
  document.getElementById('s-retention').textContent = `${pct.toFixed(1)}%`;
  document.getElementById('s-retained').textContent  = obs.students_retained.toLocaleString();
  document.getElementById('s-dropped').textContent   = obs.students_dropped_out.toLocaleString();
  const crit = obs.zones.filter(z=>z.zone_type==='school'&&z.risk_level==='critical').length;
  document.getElementById('s-critical').textContent  = crit;
  document.getElementById('retention-bar').style.width = `${pct}%`;
  document.getElementById('step-bar').style.width       = `${stepPct}%`;
  document.getElementById('ret-pct').textContent  = pct.toFixed(1)+'%';
  document.getElementById('step-pct').textContent = stepPct+'%';
  const retEl = document.getElementById('s-retention');
  retEl.className = 'stat-value '+(pct>=70?'good':pct>=40?'warn':'bad');
}

function renderInventory(obs) {
  const inv=obs.officer.inventory, cap=obs.officer.capacity_remaining;
  const total=Object.values(inv).reduce((a,b)=>a+b,0)+cap;
  for (const [k,v] of Object.entries(inv)) {
    document.getElementById(`inv-${k}`).textContent = v;
    const box=document.getElementById(`inv-box-${k}`);
    box.classList.toggle('inv-low', v < 20);
  }
}

function renderSchools(obs) {
  const list=document.getElementById('school-list');
  const schools=obs.zones.filter(z=>z.zone_type==='school')
    .sort((a,b)=>({critical:0,high:1,moderate:2,low:3,none:4}[a.risk_level]??9)-({critical:0,high:1,moderate:2,low:3,none:4}[b.risk_level]??9));
  list.innerHTML=schools.map(z=>{
    const total=Object.values(z.needs).reduce((a,b)=>a+b,0);
    const given=Object.entries(z.needs).reduce((a,[k,v])=>a+(z.interventions_given[k]||0),0);
    const pct=total>0?Math.round(given/total*100):100;
    const remaining=Object.entries(z.needs).filter(([k,v])=>v-(z.interventions_given[k]||0)>0)
      .map(([k,v])=>`${k}:${v-(z.interventions_given[k]||0)}`).join(' · ')||'Served ✅';
    const barColor={critical:'#ff4757',high:'#ff6b35',moderate:'#ffa502',low:'#2ed573',none:'#2ed573'}[z.risk_level]||'#2ed573';
    return `<div class="school-item ${z.risk_level}">
      <div class="school-name">${z.school_name||z.zone_id}<span class="risk-tag ${z.risk_level}">${z.risk_level}</span></div>
      <div class="school-meta">📍(${z.x},${z.y}) · 👥${z.student_count} · ${remaining}</div>
      <div class="school-pbar">
        <div class="progress-bar" style="height:4px;margin-top:3px"><div class="progress-fill" style="width:${pct}%;background:${barColor}"></div></div>
      </div>
    </div>`;
  }).join('');
}

function addLog(type, msg) {
  const log=document.getElementById('log');
  const el=document.createElement('div'); el.className=`log-entry ${type}`; el.textContent=msg;
  log.appendChild(el); log.scrollTop=log.scrollHeight;
  if(log.children.length>100) log.removeChild(log.firstChild);
}
function setBadge(text,color) {
  const b=document.getElementById('status-badge'); b.textContent=text; b.style.background=color;
}
</script>
</body>
</html>""")

