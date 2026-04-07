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
    """Normalized score strictly between 0 and 1. Score = 80% retention + 20% speed."""
    s = env.state
    cov   = s["coverage_percent"] / 100.0
    max_s = max(1, env._scenario["max_steps"] if env._scenario else 60)
    speed = max(0.0, 1.0 - s["step_count"] / max_s)
    score = round(0.8 * cov + 0.2 * speed, 4)
    score = max(0.0001, min(0.9999, score))
    ret_comp = max(0.0001, min(0.9999, round(0.8 * cov, 4)))
    spd_comp = max(0.0001, min(0.9999, round(0.2 * speed, 4)))
    return {
        "score": score,
        "coverage_percent": s["coverage_percent"],
        "students_retained": s["students_retained"],
        "students_dropped_out": s["students_dropped_out"],
        "steps_used": s["step_count"],
        "is_complete": s["is_complete"],
        "mission_success": s["mission_success"],
        "breakdown": {
            "retention_component": ret_comp,
            "speed_component":     spd_comp,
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
    max_steps = max(1, max_steps)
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
    score = max(0.0001, min(0.9999, score))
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
    return HTMLResponse(content=r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>School Dropout Prevention Agent — AI for Education</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🎓</text></svg>"/>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
  :root {
    --bg:#07090f; --panel:#0f1221; --panel2:#141728; --border:#1e2340;
    --text:#e8eaf0; --muted:#6b7490; --accent:#6c63ff;
    --critical:#ff4757; --high:#ff6b35; --moderate:#ffa502;
    --low:#2ed573; --resource:#00d2d3; --officer:#a29bfe;
    --blocked:#181818; --empty:#0b0d18;
  }
  *{box-sizing:border-box;margin:0;padding:0;}
  body{background:var(--bg);color:var(--text);font-family:'Inter',system-ui,sans-serif;min-height:100vh;overflow-x:hidden;}

  /* ── WELCOME SCREEN ── */
  #welcome{display:flex;flex-direction:column;min-height:100vh;}
  .hero{background:linear-gradient(135deg,#0f1221 0%,#1a1040 50%,#0f1221 100%);padding:48px 24px 36px;text-align:center;position:relative;overflow:hidden;}
  .hero::before{content:'';position:absolute;inset:0;background:radial-gradient(ellipse 80% 60% at 50% 0%,rgba(108,99,255,0.18) 0%,transparent 70%);}
  .hero-badge{display:inline-flex;align-items:center;gap:6px;background:rgba(108,99,255,0.15);border:1px solid rgba(108,99,255,0.4);color:#a29bfe;font-size:0.72rem;font-weight:600;padding:4px 14px;border-radius:20px;margin-bottom:20px;letter-spacing:0.06em;text-transform:uppercase;}
  .hero h1{font-size:clamp(1.8rem,4vw,2.8rem);font-weight:900;line-height:1.1;margin-bottom:14px;background:linear-gradient(135deg,#fff 0%,#a29bfe 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
  .hero p{font-size:1rem;color:var(--muted);max-width:560px;margin:0 auto 32px;line-height:1.6;}
  .impact-row{display:flex;justify-content:center;gap:32px;flex-wrap:wrap;margin-bottom:36px;position:relative;z-index:1;}
  .impact-card{background:rgba(255,255,255,0.04);border:1px solid var(--border);border-radius:12px;padding:14px 24px;text-align:center;min-width:130px;}
  .impact-num{font-size:1.6rem;font-weight:800;color:#a29bfe;}
  .impact-lbl{font-size:0.68rem;color:var(--muted);margin-top:3px;text-transform:uppercase;letter-spacing:0.06em;}

  .section-title{font-size:0.7rem;text-transform:uppercase;letter-spacing:0.12em;color:var(--muted);margin-bottom:16px;text-align:center;}

  /* SCENARIO CARDS */
  .scenarios{padding:36px 24px;max-width:1000px;margin:0 auto;width:100%;}
  .scenario-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px;}
  .sc-card{background:var(--panel);border:1px solid var(--border);border-radius:16px;padding:20px;cursor:pointer;transition:all 0.2s;position:relative;overflow:hidden;}
  .sc-card::before{content:'';position:absolute;inset:0;opacity:0;transition:opacity 0.2s;border-radius:16px;}
  .sc-card.easy::before{background:linear-gradient(135deg,rgba(46,213,115,0.08),transparent);}
  .sc-card.medium::before{background:linear-gradient(135deg,rgba(255,165,2,0.08),transparent);}
  .sc-card.hard::before{background:linear-gradient(135deg,rgba(255,71,87,0.08),transparent);}
  .sc-card:hover::before{opacity:1;}
  .sc-card:hover{transform:translateY(-3px);box-shadow:0 12px 40px rgba(0,0,0,0.4);}
  .sc-card.selected{border-color:var(--accent);box-shadow:0 0 0 2px rgba(108,99,255,0.3);}
  .sc-header{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;}
  .sc-icon{font-size:1.8rem;}
  .sc-diff{font-size:0.6rem;font-weight:700;padding:3px 10px;border-radius:20px;text-transform:uppercase;letter-spacing:0.06em;}
  .sc-diff.easy{background:rgba(46,213,115,0.15);color:#2ed573;border:1px solid rgba(46,213,115,0.3);}
  .sc-diff.medium{background:rgba(255,165,2,0.15);color:#ffa502;border:1px solid rgba(255,165,2,0.3);}
  .sc-diff.hard{background:rgba(255,71,87,0.15);color:#ff4757;border:1px solid rgba(255,71,87,0.3);}
  .sc-name{font-size:1rem;font-weight:700;margin-bottom:6px;}
  .sc-desc{font-size:0.78rem;color:var(--muted);line-height:1.5;margin-bottom:14px;}
  .sc-meta{display:flex;gap:12px;flex-wrap:wrap;}
  .sc-tag{display:flex;align-items:center;gap:4px;font-size:0.68rem;color:var(--muted);background:rgba(255,255,255,0.04);padding:3px 8px;border-radius:6px;}

  /* HOW IT WORKS */
  .how-it-works{padding:0 24px 36px;max-width:1000px;margin:0 auto;width:100%;}
  .steps-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;}
  .step-card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;display:flex;flex-direction:column;gap:8px;}
  .step-num{width:28px;height:28px;border-radius:50%;background:rgba(108,99,255,0.2);border:1px solid rgba(108,99,255,0.4);color:#a29bfe;font-size:0.75rem;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0;}
  .step-title{font-size:0.85rem;font-weight:600;}
  .step-desc{font-size:0.72rem;color:var(--muted);line-height:1.5;}

  /* INTERVENTIONS GUIDE */
  .guide{padding:0 24px 48px;max-width:1000px;margin:0 auto;width:100%;}
  .guide-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;}
  .guide-card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px 14px;display:flex;gap:10px;align-items:flex-start;}
  .guide-icon{font-size:1.4rem;flex-shrink:0;}
  .guide-name{font-size:0.82rem;font-weight:600;margin-bottom:2px;}
  .guide-desc{font-size:0.7rem;color:var(--muted);line-height:1.4;}

  /* START BUTTON */
  .start-wrap{text-align:center;padding:0 24px 48px;}
  .btn-start{background:linear-gradient(135deg,#6c63ff,#a29bfe);color:#fff;border:none;padding:14px 48px;border-radius:12px;font-size:1rem;font-weight:700;cursor:pointer;transition:all 0.2s;box-shadow:0 8px 32px rgba(108,99,255,0.35);}
  .btn-start:hover{transform:translateY(-2px);box-shadow:0 12px 40px rgba(108,99,255,0.5);}
  .start-hint{font-size:0.75rem;color:var(--muted);margin-top:10px;}

  /* ── DASHBOARD SCREEN ── */
  #dashboard{display:none;flex-direction:column;height:100vh;}

  header{background:linear-gradient(90deg,#0f1221,#0b0d18);border-bottom:1px solid var(--border);padding:8px 16px;display:flex;align-items:center;justify-content:space-between;flex-shrink:0;}
  .hdr-left{display:flex;align-items:center;gap:10px;}
  .hdr-back{background:rgba(255,255,255,0.06);border:1px solid var(--border);color:var(--muted);padding:5px 12px;border-radius:7px;font-size:0.75rem;cursor:pointer;transition:all 0.15s;}
  .hdr-back:hover{color:var(--text);background:rgba(255,255,255,0.1);}
  header h1{font-size:1rem;font-weight:700;}
  header p{font-size:0.68rem;color:var(--muted);}
  .hdr-right{display:flex;align-items:center;gap:16px;}
  .hdr-stat{text-align:center;}
  .hdr-val{font-size:1.2rem;font-weight:800;line-height:1;}
  .hdr-lbl{font-size:0.58rem;color:var(--muted);text-transform:uppercase;letter-spacing:0.06em;margin-top:1px;}
  .badge{color:#fff;font-size:0.6rem;padding:3px 10px;border-radius:20px;font-weight:700;letter-spacing:0.06em;transition:background 0.3s;}

  .layout{display:grid;grid-template-columns:220px 1fr 270px;gap:10px;padding:10px;flex:1;min-height:0;}

  /* CARDS */
  .card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px;}
  .card h3{font-size:0.62rem;text-transform:uppercase;letter-spacing:0.12em;color:var(--muted);margin-bottom:8px;}

  /* LEFT PANEL */
  .left-panel{display:flex;flex-direction:column;gap:8px;overflow:hidden;}
  .scenario-info{background:var(--panel2);border-radius:8px;padding:10px;margin-bottom:2px;}
  .sc-active-name{font-size:0.88rem;font-weight:700;margin-bottom:2px;}
  .sc-active-desc{font-size:0.68rem;color:var(--muted);line-height:1.4;}

  .btn-row{display:flex;gap:5px;margin-bottom:5px;}
  button{flex:1;padding:8px 6px;border-radius:7px;font-size:0.78rem;font-weight:600;border:none;cursor:pointer;transition:all 0.18s;}
  .btn-primary{background:linear-gradient(135deg,#6c63ff,#a29bfe);color:#fff;width:100%;margin-bottom:5px;padding:9px;}
  .btn-primary:hover{opacity:0.85;transform:translateY(-1px);}
  .btn-step{background:linear-gradient(135deg,#00b894,#00d2d3);color:#fff;}
  .btn-auto{background:linear-gradient(135deg,#00b894,#00d2d3);color:#fff;}
  .btn-stop{background:linear-gradient(135deg,#d63031,#ff4757);color:#fff;}
  button:disabled{opacity:0.3;cursor:not-allowed;transform:none!important;}
  .speed-row{display:flex;align-items:center;gap:6px;margin-top:4px;}
  .speed-row label{font-size:0.68rem;color:var(--muted);white-space:nowrap;}
  input[type=range]{flex:1;accent-color:#6c63ff;}

  .stat-row{display:flex;justify-content:space-between;align-items:center;padding:4px 0;border-bottom:1px solid var(--border);}
  .stat-row:last-child{border-bottom:none;}
  .stat-label{font-size:0.72rem;color:var(--muted);}
  .stat-value{font-size:0.85rem;font-weight:700;}
  .good{color:#2ed573;} .warn{color:#ffa502;} .bad{color:#ff4757;}

  .prog-wrap{margin-top:5px;}
  .prog-label{display:flex;justify-content:space-between;font-size:0.62rem;color:var(--muted);margin-bottom:2px;}
  .progress-bar{background:var(--border);border-radius:99px;height:5px;overflow:hidden;}
  .progress-fill{height:100%;border-radius:99px;transition:width 0.5s ease;}
  .fill-ret{background:linear-gradient(90deg,#6c63ff,#2ed573);}
  .fill-step{background:linear-gradient(90deg,#ffa502,#ff4757);}

  .inv-grid{display:grid;grid-template-columns:1fr 1fr;gap:4px;}
  .inv-item{background:var(--panel2);border-radius:7px;padding:6px;text-align:center;border:1px solid var(--border);transition:border-color 0.2s;}
  .inv-count{font-size:0.95rem;font-weight:700;color:#a29bfe;}
  .inv-name{font-size:0.58rem;color:var(--muted);text-transform:uppercase;margin-top:1px;}
  .inv-low{border-color:#ff4757!important;}
  .inv-low .inv-count{color:#ff4757;}

  /* CENTER */
  .center-panel{display:flex;flex-direction:column;gap:8px;min-height:0;}
  .grid-wrap{flex:1;display:flex;align-items:center;justify-content:center;min-height:0;}
  #grid{display:grid;grid-template-columns:repeat(10,1fr);gap:2px;width:min(100%,54vh);aspect-ratio:1;}
  .cell{border-radius:5px;position:relative;cursor:default;display:flex;flex-direction:column;align-items:center;justify-content:center;font-size:0.48rem;font-weight:700;text-align:center;transition:transform 0.12s,box-shadow 0.12s;overflow:hidden;line-height:1.1;}
  .cell:hover{transform:scale(1.2);z-index:10;box-shadow:0 6px 24px rgba(0,0,0,0.7);}
  .cell-icon{font-size:0.85rem;line-height:1;}
  .cell-name{font-size:0.4rem;font-weight:700;margin-top:1px;opacity:0.85;}
  .cell.empty{background:var(--empty);}
  .cell.blocked{background:#141414;border:1px solid #222;}
  .cell.resource{background:#002526;border:2px solid var(--resource);color:var(--resource);}
  .cell.school-critical{background:#280507;border:2px solid var(--critical);color:var(--critical);}
  .cell.school-high{background:#281000;border:2px solid var(--high);color:var(--high);}
  .cell.school-moderate{background:#281e00;border:2px solid var(--moderate);color:var(--moderate);}
  .cell.school-low{background:#062310;border:2px solid var(--low);color:var(--low);}
  .cell.school-none{background:#061628;border:2px solid #2ed573;color:#2ed573;}
  .cell.officer-here{box-shadow:0 0 0 2px var(--officer),0 0 14px var(--officer);}
  .officer-pip{position:absolute;top:2px;right:2px;width:6px;height:6px;border-radius:50%;background:var(--officer);box-shadow:0 0 4px var(--officer);}

  .legend{display:flex;flex-wrap:wrap;gap:8px;padding:7px 12px;background:var(--panel);border:1px solid var(--border);border-radius:8px;justify-content:center;}
  .legend-item{display:flex;align-items:center;gap:4px;font-size:0.65rem;color:var(--muted);}
  .legend-dot{width:8px;height:8px;border-radius:2px;flex-shrink:0;}

  /* RIGHT PANEL */
  .right-panel{display:flex;flex-direction:column;gap:8px;min-height:0;}

  /* TABS */
  .tabs{display:flex;gap:4px;margin-bottom:6px;}
  .tab{flex:1;padding:5px;border-radius:6px;font-size:0.68rem;font-weight:600;text-align:center;cursor:pointer;border:1px solid var(--border);background:transparent;color:var(--muted);transition:all 0.15s;}
  .tab.active{background:rgba(108,99,255,0.2);border-color:rgba(108,99,255,0.5);color:#a29bfe;}

  .school-list{display:flex;flex-direction:column;gap:5px;overflow-y:auto;flex:1;}
  .school-item{padding:7px 9px;border-radius:7px;border-left:3px solid;background:#0a0c1a;flex-shrink:0;}
  .school-item.critical{border-color:var(--critical);}
  .school-item.high{border-color:var(--high);}
  .school-item.moderate{border-color:var(--moderate);}
  .school-item.low{border-color:var(--low);}
  .school-item.none{border-color:#2ed573;opacity:0.4;}
  .school-name{font-size:0.76rem;font-weight:600;display:flex;align-items:center;justify-content:space-between;}
  .school-meta{font-size:0.62rem;color:var(--muted);margin-top:2px;}
  .school-pbar{margin-top:3px;}
  .risk-tag{font-size:0.55rem;padding:1px 5px;border-radius:20px;font-weight:700;text-transform:uppercase;}
  .risk-tag.critical{background:#ff4757;color:#fff;}
  .risk-tag.high{background:#ff6b35;color:#fff;}
  .risk-tag.moderate{background:#ffa502;color:#000;}
  .risk-tag.low{background:#2ed573;color:#000;}
  .risk-tag.none{background:#1e3a5f;color:#7ec8e3;}

  /* LOG */
  #log{flex:1;overflow-y:auto;font-size:0.73rem;font-family:'Consolas',monospace;background:#060810;border-radius:7px;padding:8px;display:flex;flex-direction:column;gap:3px;min-height:100px;}
  .log-entry{padding:4px 7px;border-radius:4px;border-left:3px solid;line-height:1.45;}
  .log-entry.info{border-color:#6c63ff;color:#a0aec0;}
  .log-entry.success{border-color:#2ed573;color:#2ed573;}
  .log-entry.warn{border-color:#ffa502;color:#ffa502;}
  .log-entry.error{border-color:#ff4757;color:#ff4757;}
  .log-entry.step{border-color:#1e2340;color:#515878;}

  /* TOAST */
  #toast{display:none;position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);background:#0f1221;border:2px solid;border-radius:18px;padding:32px 44px;text-align:center;z-index:200;box-shadow:0 24px 80px rgba(0,0,0,0.9);animation:popIn 0.3s ease;}
  #toast.win{border-color:#2ed573;}
  #toast.lose{border-color:#ffa502;}
  @keyframes popIn{from{transform:translate(-50%,-50%) scale(0.8);opacity:0;}to{transform:translate(-50%,-50%) scale(1);opacity:1;}}
  .t-icon{font-size:3rem;margin-bottom:8px;}
  .t-title{font-size:1.4rem;font-weight:800;margin-bottom:4px;}
  .t-sub{font-size:0.82rem;color:var(--muted);margin-bottom:12px;}
  .t-score{font-size:2.6rem;font-weight:900;margin-bottom:16px;}
  .t-rows{display:flex;gap:20px;justify-content:center;margin-bottom:16px;}
  .t-stat{text-align:center;}
  .t-stat-val{font-size:1.2rem;font-weight:700;}
  .t-stat-lbl{font-size:0.65rem;color:var(--muted);margin-top:2px;}
  #toast button{background:rgba(255,255,255,0.1);color:var(--text);padding:8px 24px;border-radius:8px;font-size:0.85rem;cursor:pointer;width:auto;flex:none;border:1px solid var(--border);}

  .pulse{animation:pulse 1s infinite;}
  @keyframes pulse{0%,100%{opacity:1;}50%{opacity:0.25;}}

  ::-webkit-scrollbar{width:3px;}
  ::-webkit-scrollbar-track{background:transparent;}
  ::-webkit-scrollbar-thumb{background:var(--border);border-radius:99px;}
</style>
</head>
<body>

<!-- ═══════════════════ WELCOME SCREEN ═══════════════════ -->
<div id="welcome">

  <!-- HERO -->
  <div class="hero">
    <div class="hero-badge">🤖 AI for Social Good · OpenEnv Hackathon</div>
    <h1>School Dropout<br>Prevention Agent</h1>
    <p>An AI Education Officer navigates a district grid, delivering scholarships, teachers, counselors & devices to at-risk schools — before students drop out forever.</p>
    <div class="impact-row">
      <div class="impact-card">
        <div class="impact-num">15M</div>
        <div class="impact-lbl">Children dropout<br>yearly in India</div>
      </div>
      <div class="impact-card">
        <div class="impact-num">30%</div>
        <div class="impact-lbl">Dropout reduction<br>with intervention</div>
      </div>
      <div class="impact-card">
        <div class="impact-num">$300K</div>
        <div class="impact-lbl">Lifetime earnings<br>lost per dropout</div>
      </div>
      <div class="impact-card">
        <div class="impact-num">2.9%</div>
        <div class="impact-lbl">India's GDP on<br>education (need 6%)</div>
      </div>
    </div>
  </div>

  <!-- CHOOSE SCENARIO -->
  <div class="scenarios">
    <div class="section-title">Choose a Scenario</div>
    <div class="scenario-grid">
      <div class="sc-card easy selected" onclick="selectScenario('rural_support',this)">
        <div class="sc-header">
          <span class="sc-icon">🌾</span>
          <span class="sc-diff easy">Easy</span>
        </div>
        <div class="sc-name">Rural Government School Support</div>
        <div class="sc-desc">Open terrain, 5 government schools around a central resource center. Learn the basic move → intervene → restock loop. Based on PM POSHAN & Samagra Shiksha Abhiyan.</div>
        <div class="sc-meta">
          <span class="sc-tag">🏫 5 Schools</span>
          <span class="sc-tag">⏱ 70 Steps</span>
          <span class="sc-tag">🚫 No Blockages</span>
        </div>
      </div>
      <div class="sc-card medium" onclick="selectScenario('budget_crisis',this)">
        <div class="sc-header">
          <span class="sc-icon">💰</span>
          <span class="sc-diff medium">Medium</span>
        </div>
        <div class="sc-name">Mid-Year Budget Crisis</div>
        <div class="sc-desc">Government cuts education funding mid-year. 9 schools with 2 CRITICAL dropout risks. Resource centers pushed to far corners. Prioritize under severe constraints.</div>
        <div class="sc-meta">
          <span class="sc-tag">🏫 9 Schools</span>
          <span class="sc-tag">⏱ 50 Steps</span>
          <span class="sc-tag">🔴 2 Critical</span>
        </div>
      </div>
      <div class="sc-card hard" onclick="selectScenario('monsoon_emergency',this)">
        <div class="sc-header">
          <span class="sc-icon">🌊</span>
          <span class="sc-diff hard">Hard</span>
        </div>
        <div class="sc-name">Monsoon + Poverty Emergency</div>
        <div class="sc-desc">Floods block roads. 3 CRITICAL schools lose students every step. Device shortage from digital divide. Navigate floods while prioritising life-critical interventions.</div>
        <div class="sc-meta">
          <span class="sc-tag">🏫 9 Schools</span>
          <span class="sc-tag">⏱ 60 Steps</span>
          <span class="sc-tag">🌊 Flood Blocks</span>
        </div>
      </div>
    </div>
  </div>

  <!-- HOW IT WORKS -->
  <div class="how-it-works">
    <div class="section-title">How It Works</div>
    <div class="steps-grid">
      <div class="step-card">
        <div class="step-num">1</div>
        <div class="step-title">Choose a Scenario</div>
        <div class="step-desc">Pick Easy, Medium, or Hard. Each represents a real education crisis in India.</div>
      </div>
      <div class="step-card">
        <div class="step-num">2</div>
        <div class="step-title">Watch the AI Move</div>
        <div class="step-desc">Press Auto Play. The AI officer navigates a 10×10 district grid using BFS pathfinding.</div>
      </div>
      <div class="step-card">
        <div class="step-num">3</div>
        <div class="step-title">Deliver Interventions</div>
        <div class="step-desc">The officer delivers scholarships, teachers, counselors, and devices to at-risk schools.</div>
      </div>
      <div class="step-card">
        <div class="step-num">4</div>
        <div class="step-title">Prevent Dropouts</div>
        <div class="step-desc">Schools turn from red → green as students are retained. Target: 90%+ retention rate.</div>
      </div>
      <div class="step-card">
        <div class="step-num">5</div>
        <div class="step-title">Score = Impact</div>
        <div class="step-desc">Final score = 80% retention + 20% speed. Max score is 1.0 — can you reach it?</div>
      </div>
    </div>
  </div>

  <!-- INTERVENTION GUIDE -->
  <div class="guide">
    <div class="section-title">What the Agent Delivers</div>
    <div class="guide-grid">
      <div class="guide-card">
        <div class="guide-icon">📚</div>
        <div><div class="guide-name">Scholarship</div><div class="guide-desc">Addresses poverty — the #1 dropout cause (40% of cases). Provides financial support to keep students enrolled.</div></div>
      </div>
      <div class="guide-card">
        <div class="guide-icon">👩‍🏫</div>
        <div><div class="guide-name">Teacher</div><div class="guide-desc">Addresses quality — poor teaching causes 25% of dropouts. Extra teachers improve learning outcomes.</div></div>
      </div>
      <div class="guide-card">
        <div class="guide-icon">🧠</div>
        <div><div class="guide-name">Counselor</div><div class="guide-desc">Addresses social issues — abuse, mental health, peer pressure. Early counseling prevents school abandonment.</div></div>
      </div>
      <div class="guide-card">
        <div class="guide-icon">💻</div>
        <div><div class="guide-name">Device</div><div class="guide-desc">Addresses digital divide — critical post-COVID. Laptops/tablets ensure students keep up with digital learning.</div></div>
      </div>
    </div>
  </div>

  <!-- START BUTTON -->
  <div class="start-wrap">
    <button class="btn-start" onclick="startMission()">▶ Start Mission</button>
    <div class="start-hint">The AI agent will run automatically — watch it prevent dropouts in real time</div>
  </div>

</div>

<!-- ═══════════════════ DASHBOARD ═══════════════════ -->
<div id="dashboard">

  <header>
    <div class="hdr-left">
      <button class="hdr-back" onclick="goBack()">← Back</button>
      <div>
        <h1 id="hdr-scenario-name">School Dropout Prevention Agent</h1>
        <p id="hdr-scenario-desc">AI Education Officer · 10×10 district grid</p>
      </div>
    </div>
    <div class="hdr-right">
      <div class="hdr-stat">
        <div class="hdr-val" id="h-score" style="background:linear-gradient(135deg,#a29bfe,#2ed573);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">—</div>
        <div class="hdr-lbl">Score</div>
      </div>
      <div class="hdr-stat">
        <div class="hdr-val good" id="h-retention">—</div>
        <div class="hdr-lbl">Retention</div>
      </div>
      <div class="hdr-stat">
        <div class="hdr-val" style="color:#a29bfe;" id="h-officer">—</div>
        <div class="hdr-lbl">Officer</div>
      </div>
      <span class="badge" id="status-badge" style="background:#444">IDLE</span>
    </div>
  </header>

  <!-- MISSION COMPLETE TOAST -->
  <div id="toast">
    <div class="t-icon" id="t-icon">🎉</div>
    <div class="t-title" id="t-title">Mission Complete</div>
    <div class="t-sub" id="t-sub"></div>
    <div class="t-score" id="t-score"></div>
    <div class="t-rows">
      <div class="t-stat"><div class="t-stat-val good" id="t-retained">—</div><div class="t-stat-lbl">Students Retained</div></div>
      <div class="t-stat"><div class="t-stat-val bad" id="t-dropped">—</div><div class="t-stat-lbl">Dropped Out</div></div>
      <div class="t-stat"><div class="t-stat-val" id="t-steps">—</div><div class="t-stat-lbl">Steps Used</div></div>
    </div>
    <button onclick="document.getElementById('toast').style.display='none'">View Results</button>
  </div>

  <div class="layout">

    <!-- LEFT PANEL -->
    <div class="left-panel">

      <div class="card">
        <div class="scenario-info" id="sc-info-box">
          <div class="sc-active-name" id="sc-active-name">—</div>
          <div class="sc-active-desc" id="sc-active-desc">Press Start to begin the mission</div>
        </div>
        <button class="btn-primary" onclick="resetEnv()">▶ Start / Reset</button>
        <div class="btn-row">
          <button class="btn-step" id="btn-step" onclick="stepOnce()" disabled>⏭ Step</button>
          <button class="btn-auto" id="btn-auto" onclick="toggleAuto()" disabled>⚡ Auto Play</button>
        </div>
        <div class="speed-row">
          <label>Speed</label>
          <input type="range" id="speed-slider" min="100" max="1500" value="700" step="100">
        </div>
      </div>

      <div class="card">
        <h3>Mission Progress</h3>
        <div class="stat-row">
          <span class="stat-label">Step</span>
          <span class="stat-value" id="s-step">—</span>
        </div>
        <div class="prog-wrap">
          <div class="prog-label"><span>Steps used</span><span id="step-pct">0%</span></div>
          <div class="progress-bar"><div class="progress-fill fill-step" id="step-bar" style="width:0%"></div></div>
        </div>
        <div class="stat-row" style="margin-top:7px">
          <span class="stat-label">Retention Rate</span>
          <span class="stat-value" id="s-retention">—</span>
        </div>
        <div class="prog-wrap">
          <div class="prog-label"><span>Students safe</span><span id="ret-pct">0%</span></div>
          <div class="progress-bar"><div class="progress-fill fill-ret" id="retention-bar" style="width:0%"></div></div>
        </div>
        <div class="stat-row" style="margin-top:7px">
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
          <div class="inv-item" id="ib-scholarship"><div class="inv-count" id="inv-scholarship">—</div><div class="inv-name">📚 Scholarship</div></div>
          <div class="inv-item" id="ib-teacher"><div class="inv-count" id="inv-teacher">—</div><div class="inv-name">👩‍🏫 Teacher</div></div>
          <div class="inv-item" id="ib-counselor"><div class="inv-count" id="inv-counselor">—</div><div class="inv-name">🧠 Counselor</div></div>
          <div class="inv-item" id="ib-device"><div class="inv-count" id="inv-device">—</div><div class="inv-name">💻 Device</div></div>
        </div>
      </div>

    </div>

    <!-- CENTER PANEL -->
    <div class="center-panel">
      <div class="grid-wrap"><div id="grid"></div></div>
      <div class="legend">
        <div class="legend-item"><div class="legend-dot" style="background:#ff4757"></div>Critical</div>
        <div class="legend-item"><div class="legend-dot" style="background:#ff6b35"></div>High</div>
        <div class="legend-item"><div class="legend-dot" style="background:#ffa502"></div>Moderate</div>
        <div class="legend-item"><div class="legend-dot" style="background:#2ed573"></div>Low/Safe</div>
        <div class="legend-item"><div class="legend-dot" style="background:#00d2d3"></div>Resource</div>
        <div class="legend-item"><div class="legend-dot" style="background:#1e1e1e;border:1px solid #333"></div>Blocked</div>
        <div class="legend-item"><div class="legend-dot" style="background:#a29bfe;border-radius:50%"></div>Officer</div>
      </div>
    </div>

    <!-- RIGHT PANEL -->
    <div class="right-panel">

      <div class="card" style="flex:1;display:flex;flex-direction:column;min-height:0;">
        <div class="tabs">
          <button class="tab active" id="tab-schools" onclick="switchTab('schools')">🏫 Schools</button>
          <button class="tab" id="tab-log" onclick="switchTab('log')">📋 Action Log</button>
        </div>
        <div id="panel-schools" style="flex:1;display:flex;flex-direction:column;min-height:0;overflow:hidden;">
          <div class="school-list" id="school-list">
            <div style="color:var(--muted);font-size:0.78rem;text-align:center;padding:28px 0;">Press Start to begin</div>
          </div>
        </div>
        <div id="panel-log" style="flex:1;display:none;flex-direction:column;min-height:0;">
          <div id="log"><div class="log-entry info">Waiting to start...</div></div>
        </div>
      </div>

    </div>
  </div>
</div>

<script>
let autoInterval=null, isRunning=false, episodeDone=false, lastObs=null;
let selectedScenario='rural_support';
const SCENARIO_META={
  rural_support:{name:'Rural Government School Support',desc:'🌾 Easy · 5 schools · Open terrain · 70 steps'},
  budget_crisis:{name:'Mid-Year Budget Crisis',desc:'💰 Medium · 9 schools · 2 Critical · 50 steps'},
  monsoon_emergency:{name:'Monsoon + Poverty Emergency',desc:'🌊 Hard · 9 schools · Flood blockages · 60 steps'},
};

function selectScenario(id,el){
  selectedScenario=id;
  document.querySelectorAll('.sc-card').forEach(c=>c.classList.remove('selected'));
  el.classList.add('selected');
  startMission();
}

function startMission(){
  document.getElementById('welcome').style.display='none';
  document.getElementById('dashboard').style.display='flex';
  const m=SCENARIO_META[selectedScenario];
  document.getElementById('sc-active-name').textContent=m.name;
  document.getElementById('sc-active-desc').textContent=m.desc;
  document.getElementById('hdr-scenario-name').textContent=m.name;
  resetEnv();
}

function goBack(){
  stopAuto(); isRunning=false; episodeDone=false;
  document.getElementById('dashboard').style.display='none';
  document.getElementById('welcome').style.display='flex';
  document.getElementById('toast').style.display='none';
}

function switchTab(t){
  document.getElementById('tab-schools').classList.toggle('active',t==='schools');
  document.getElementById('tab-log').classList.toggle('active',t==='log');
  document.getElementById('panel-schools').style.display=t==='schools'?'flex':'none';
  document.getElementById('panel-log').style.display=t==='log'?'flex':'none';
}

// ── Greedy action ─────────────────────────────────────────────
function greedyAction(obs){
  const o=obs.officer, cur=obs.zones.find(z=>z.zone_id===o.current_zone_id);
  if(cur&&cur.zone_type==='school'){
    for(const [item,needed] of Object.entries(cur.needs)){
      const left=needed-(cur.interventions_given[item]||0), avail=o.inventory[item]||0;
      if(left>0&&avail>0) return{action_type:'intervene',target_zone_id:cur.zone_id,intervention_type:item,quantity:Math.min(left,avail,50)};
    }
  }
  const tot=Object.values(o.inventory).reduce((a,b)=>a+b,0), cap=tot+o.capacity_remaining;
  const low=cap>0&&tot/cap<0.25;
  if(cur&&cur.zone_type==='resource_center'&&low) return{action_type:'restock'};
  if(low&&obs.accessible_resource_centers.length){
    const[tx,ty]=coordsOf(closest(obs.accessible_resource_centers,o.x,o.y));
    return{action_type:'move',direction:bfsDir(obs,o.x,o.y,tx,ty)};
  }
  for(const lvl of['critical','high','moderate','low']){
    const t=obs.zones.filter(z=>z.zone_type==='school'&&z.risk_level===lvl&&z.is_accessible);
    if(t.length){const b=t.reduce((a,b)=>dist(o.x,o.y,a.x,a.y)<=dist(o.x,o.y,b.x,b.y)?a:b);return{action_type:'move',direction:bfsDir(obs,o.x,o.y,b.x,b.y)};}
  }
  return{action_type:'wait'};
}
const dist=(x1,y1,x2,y2)=>Math.abs(x1-x2)+Math.abs(y1-y2);
const coordsOf=zid=>{const p=zid.split('_');return[+p[1],+p[2]];};
const closest=(ids,ox,oy)=>ids.reduce((a,b)=>{const[ax,ay]=coordsOf(a),[bx,by]=coordsOf(b);return dist(ox,oy,ax,ay)<=dist(ox,oy,bx,by)?a:b;});
function bfsDir(obs,fx,fy,tx,ty){
  const pass=new Set(obs.zones.filter(z=>z.is_accessible).map(z=>`${z.x},${z.y}`));pass.add(`${fx},${fy}`);
  const mv=[[0,-1,'north'],[0,1,'south'],[1,0,'east'],[-1,0,'west']],q=[[fx,fy,null]],seen=new Set([`${fx},${fy}`]);
  while(q.length){const[x,y,f]=q.shift();if(x===tx&&y===ty)return f||'north';for(const[dx,dy,d]of mv){const nx=x+dx,ny=y+dy,k=`${nx},${ny}`;if(!seen.has(k)&&pass.has(k)){seen.add(k);q.push([nx,ny,f||d]);}}}
  const dx=tx-fx,dy=ty-fy;return Math.abs(dx)>=Math.abs(dy)?(dx>0?'east':'west'):(dy>0?'south':'north');
}

// ── API ───────────────────────────────────────────────────────
async function resetEnv(){
  stopAuto(); episodeDone=false;
  document.getElementById('toast').style.display='none';
  setBadge('LOADING','#ffa502');
  addLog('info',`Starting scenario: ${selectedScenario}...`);
  try{
    const r=await fetch('/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({scenario:selectedScenario})});
    const obs=await r.json(); lastObs=obs; isRunning=true;
    document.getElementById('btn-step').disabled=false;
    document.getElementById('btn-auto').disabled=false;
    setBadge('RUNNING','#2ed573');
    addLog('success',`Mission started — ${obs.scenario_name}`);
    addLog('info','Critical schools need immediate intervention. Auto Play to begin.');
    renderAll(obs); setHeaderScore(0);
  }catch(e){addLog('error','Failed to start: '+e.message);setBadge('ERROR','#ff4757');}
}

async function stepOnce(){
  if(!isRunning||episodeDone) return;
  const action=greedyAction(lastObs);
  try{
    const r=await fetch('/step',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action})});
    const data=await r.json(); lastObs=data.observation;
    const aType=action.action_type, res=data.observation.last_action_result;
    if(aType==='intervene')    addLog('success',`[${data.observation.step_number}] ${res}`);
    else if(aType==='move')    addLog('step',   `[${data.observation.step_number}] ${res}`);
    else if(aType==='restock') addLog('info',   `[${data.observation.step_number}] ${res}`);
    else                       addLog('warn',   `[${data.observation.step_number}] Officer waited — students at risk!`);
    renderAll(data.observation);
    if(data.done){
      episodeDone=true; stopAuto();
      const gr=await(await fetch('/grader')).json();
      setHeaderScore(gr.score);
      showToast(data.observation.mission_success,gr,data.observation);
      setBadge(data.observation.mission_success?'SUCCESS':'DONE',data.observation.mission_success?'#2ed573':'#ffa502');
    }
  }catch(e){addLog('error','Step error: '+e.message);}
}

function setHeaderScore(s){document.getElementById('h-score').textContent=typeof s==='number'?s.toFixed(3):'—';}

function showToast(success,gr,obs){
  const t=document.getElementById('toast');
  t.className=success?'win':'lose';
  document.getElementById('t-icon').textContent=success?'🎉':'⏱️';
  document.getElementById('t-title').textContent=success?'Mission Success!':'Mission Complete';
  document.getElementById('t-sub').textContent=success?'90%+ students retained — outstanding performance!':'Time ran out before full retention was achieved.';
  const sc=document.getElementById('t-score');sc.textContent=gr.score.toFixed(3);sc.style.color=success?'#2ed573':'#ffa502';
  document.getElementById('t-retained').textContent=obs.students_retained.toLocaleString();
  document.getElementById('t-dropped').textContent=obs.students_dropped_out.toLocaleString();
  document.getElementById('t-steps').textContent=obs.step_number+' / '+obs.max_steps;
  t.style.display='block';
}

function toggleAuto(){
  if(autoInterval){stopAuto();return;}
  const btn=document.getElementById('btn-auto');btn.textContent='⏹ Stop';btn.className='btn-stop';
  const delay=()=>Math.max(80,1600-+document.getElementById('speed-slider').value);
  function tick(){if(episodeDone){stopAuto();return;}stepOnce();autoInterval=setTimeout(tick,delay());}
  autoInterval=setTimeout(tick,delay());
}
function stopAuto(){
  if(autoInterval){clearTimeout(autoInterval);autoInterval=null;}
  const btn=document.getElementById('btn-auto');btn.textContent='⚡ Auto Play';btn.className='btn-auto';
}

// ── Render ────────────────────────────────────────────────────
function renderAll(obs){
  renderGrid(obs);renderStats(obs);renderInventory(obs);renderSchools(obs);
  document.getElementById('h-retention').textContent=obs.coverage_percent.toFixed(1)+'%';
  document.getElementById('h-officer').textContent=`(${obs.officer.x},${obs.officer.y})`;
  const retEl=document.getElementById('h-retention');retEl.className='hdr-val '+(obs.coverage_percent>=70?'good':obs.coverage_percent>=40?'warn':'bad');
}

function renderGrid(obs){
  const grid=document.getElementById('grid');grid.innerHTML='';
  const ox=obs.officer.x,oy=obs.officer.y;
  for(let y=0;y<10;y++) for(let x=0;x<10;x++){
    const z=obs.zones.find(z=>z.x===x&&z.y===y);
    const cell=document.createElement('div');cell.className='cell';
    let icon='',name='';
    if(!z||z.zone_type==='empty'){cell.classList.add('empty');}
    else if(z.zone_type==='blocked'){cell.classList.add('blocked');icon='⛔';}
    else if(z.zone_type==='resource_center'){cell.classList.add('resource');icon='🏪';name='DEPOT';}
    else if(z.zone_type==='school'){
      cell.classList.add(`school-${z.risk_level}`);
      icon={critical:'🔴',high:'🟠',moderate:'🟡',low:'🟢',none:'✅'}[z.risk_level]||'🏫';
      name=z.school_name.split(' ').map(w=>w[0]).join('').slice(0,4);
    }
    cell.innerHTML=`<span class="cell-icon">${icon}</span><span class="cell-name">${name}</span>`;
    if(x===ox&&y===oy){cell.classList.add('officer-here');cell.innerHTML+='<div class="officer-pip"></div>';}
    cell.title=z?`(${x},${y}) ${z.zone_type}${z.school_name?' — '+z.school_name:''}${z.risk_level&&z.risk_level!=='none'?' ['+z.risk_level+']':''}`:`(${x},${y})`;
    grid.appendChild(cell);
  }
}

function renderStats(obs){
  const pct=obs.coverage_percent,sp=Math.round(obs.step_number/obs.max_steps*100);
  document.getElementById('s-step').textContent=`${obs.step_number} / ${obs.max_steps}`;
  document.getElementById('s-retention').textContent=`${pct.toFixed(1)}%`;
  document.getElementById('s-retained').textContent=obs.students_retained.toLocaleString();
  document.getElementById('s-dropped').textContent=obs.students_dropped_out.toLocaleString();
  const crit=obs.zones.filter(z=>z.zone_type==='school'&&z.risk_level==='critical').length;
  document.getElementById('s-critical').textContent=crit;
  document.getElementById('retention-bar').style.width=`${pct}%`;
  document.getElementById('step-bar').style.width=`${sp}%`;
  document.getElementById('ret-pct').textContent=pct.toFixed(1)+'%';
  document.getElementById('step-pct').textContent=sp+'%';
  document.getElementById('s-retention').className='stat-value '+(pct>=70?'good':pct>=40?'warn':'bad');
}

function renderInventory(obs){
  const inv=obs.officer.inventory;
  for(const[k,v] of Object.entries(inv)){
    const el=document.getElementById(`inv-${k}`);if(el)el.textContent=v;
    const box=document.getElementById(`ib-${k}`);if(box)box.classList.toggle('inv-low',v<20);
  }
}

function renderSchools(obs){
  const list=document.getElementById('school-list');
  const order={critical:0,high:1,moderate:2,low:3,none:4};
  const schools=obs.zones.filter(z=>z.zone_type==='school').sort((a,b)=>(order[a.risk_level]??9)-(order[b.risk_level]??9));
  list.innerHTML=schools.map(z=>{
    const total=Object.values(z.needs).reduce((a,b)=>a+b,0);
    const given=Object.entries(z.needs).reduce((a,[k,v])=>a+(z.interventions_given[k]||0),0);
    const pct=total>0?Math.round(given/total*100):100;
    const remaining=Object.entries(z.needs).filter(([k,v])=>v-(z.interventions_given[k]||0)>0).map(([k,v])=>`${k}:${v-(z.interventions_given[k]||0)}`).join(' · ')||'Fully served ✅';
    const col={critical:'#ff4757',high:'#ff6b35',moderate:'#ffa502',low:'#2ed573',none:'#2ed573'}[z.risk_level]||'#2ed573';
    return `<div class="school-item ${z.risk_level}">
      <div class="school-name">${z.school_name||z.zone_id}<span class="risk-tag ${z.risk_level}">${z.risk_level}</span></div>
      <div class="school-meta">📍 (${z.x},${z.y}) · 👥 ${z.student_count} students</div>
      <div class="school-meta" style="margin-top:2px">${remaining}</div>
      <div class="school-pbar"><div class="progress-bar" style="height:4px;margin-top:3px"><div class="progress-fill" style="width:${pct}%;background:${col}"></div></div></div>
    </div>`;
  }).join('');
}

function addLog(type,msg){
  const log=document.getElementById('log');
  const el=document.createElement('div');el.className=`log-entry ${type}`;el.textContent=msg;
  log.appendChild(el);log.scrollTop=log.scrollHeight;
  if(log.children.length>120)log.removeChild(log.firstChild);
}
function setBadge(text,color){const b=document.getElementById('status-badge');b.textContent=text;b.style.background=color;}
</script>
</body>
</html>""")