"""
inference.py — LLM Agent for School Dropout Prevention
=======================================================
Runs an LLM as an AI Education Policy Advisor across all 3 tasks.
Falls back to greedy policy when LLM fails.

Required env vars:
  API_BASE_URL  — OpenAI-compatible endpoint
  MODEL_NAME    — e.g. llama-3.1-8b-instant
  HF_TOKEN      — your API key (no default)

Usage: python inference.py
"""

import asyncio, json, os, sys, textwrap
from collections import deque
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

import httpx
from openai import OpenAI
from environment import (
    SchoolDropoutEnvironment, InterventionAction,
    ActionType, Direction, RiskLevel, ZoneType,
)

# ── Config ─────────────────────────────────────────────────────
API_BASE_URL     = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME       = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN         = os.getenv("HF_TOKEN")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")
RNG_SEED         = int(os.getenv("RNG_SEED", "42"))

TASKS = [
    ("easy",   "rural_support"),
    ("medium", "budget_crisis"),
    ("hard",   "monsoon_emergency"),
]

# All LLM calls use the OpenAI client configured via these variables
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN,
    http_client=httpx.Client(verify=False),
)

# ── Logging (required hackathon format) ───────────────────────
def log_start(task, model):
    print(f"[START] task={task} env=school_dropout model={model}", flush=True)

def log_step(step, action, reward, done, error=None):
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error or 'null'}", flush=True)

def log_end(success, steps, score, rewards):
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={','.join(f'{r:.2f}' for r in rewards)}", flush=True)


# ── System prompt (AI Education Policy Advisor) ───────────────
SYSTEM = textwrap.dedent("""
    You are an AI Education Policy Advisor controlling an Education Officer
    on a 10x10 district grid. Your mission: prevent student dropouts by
    delivering the right interventions to the right schools.

    INTERVENTION TYPES:
    - scholarship: Addresses POVERTY (top dropout cause — 40% of cases)
    - teacher:     Addresses QUALITY (poor teaching — 25% of cases)
    - counselor:   Addresses SOCIAL issues (abuse, mental health, peer pressure)
    - device:      Addresses DIGITAL DIVIDE (critical post-COVID)

    DECISION RULES:
    1. CRITICAL schools lose students every step — go there FIRST
    2. Match intervention to school need (don't waste scholarships where teacher needed)
    3. Restock when inventory < 25% of capacity
    4. Use BFS thinking — don't move into blocked zones
    5. Never WAIT when critical schools need help

    Return ONLY valid JSON — no explanation, no markdown:
      {"action_type": "move",      "direction": "north|south|east|west"}
      {"action_type": "intervene", "target_zone_id": "Z_X_Y", "intervention_type": "scholarship|teacher|counselor|device", "quantity": N}
      {"action_type": "restock"}
      {"action_type": "wait"}
""").strip()


def _prompt(obs) -> str:
    officer = obs.officer
    at_risk = sorted(
        [z for z in obs.zones if z.zone_type == ZoneType.SCHOOL
         and z.risk_level != RiskLevel.NONE],
        key=lambda z: [RiskLevel.CRITICAL, RiskLevel.HIGH,
                       RiskLevel.MODERATE, RiskLevel.LOW].index(z.risk_level)
                      if z.risk_level in [RiskLevel.CRITICAL, RiskLevel.HIGH,
                                          RiskLevel.MODERATE, RiskLevel.LOW] else 9
    )
    school_lines = "\n".join(
        f"  {z.zone_id} [{z.risk_level.value.upper()}] {z.school_name} pos=({z.x},{z.y}) "
        f"needs={{{', '.join(f'{k}:{z.needs[k]-z.interventions_given.get(k,0)}' for k in z.needs if z.needs[k]-z.interventions_given.get(k,0)>0)}}}"
        for z in at_risk[:8]
    ) or "  (all schools stabilized!)"

    centers = ", ".join(obs.accessible_resource_centers[:4]) or "none"

    return (
        f"Step {obs.step_number}/{obs.max_steps} | Retention: {obs.coverage_percent:.1f}%\n"
        f"Dropped out so far: {obs.students_dropped_out} students\n"
        f"Officer: pos=({officer.x},{officer.y}) zone={officer.current_zone_id}\n"
        f"  inventory={dict(officer.inventory)} capacity_left={officer.capacity_remaining}\n\n"
        f"At-risk schools (priority order):\n{school_lines}\n\n"
        f"Resource centers: {centers}\n\n"
        f"What is the single best action to prevent the most dropouts?"
    )


def _llm_action(obs) -> tuple[InterventionAction, Optional[str]]:
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user",   "content": _prompt(obs)},
            ],
            max_tokens=120, temperature=0.0,
        )
        raw = resp.choices[0].message.content.strip().strip("```json").strip("```").strip()
        return InterventionAction(**json.loads(raw)), None
    except Exception as e:
        return _greedy_fallback(obs), str(e)


def _greedy_fallback(obs) -> InterventionAction:
    officer = obs.officer
    cur = next((z for z in obs.zones if z.zone_id == officer.current_zone_id), None)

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

    total = sum(officer.inventory.values())
    cap   = total + officer.capacity_remaining
    low   = (total / cap < 0.25) if cap > 0 else False

    if cur and cur.zone_type == ZoneType.RESOURCE_CENTER and low:
        return InterventionAction(action_type=ActionType.RESTOCK)

    if low and obs.accessible_resource_centers:
        dx, dy = _coords(min(obs.accessible_resource_centers,
                             key=lambda z: _dist(officer.x, officer.y, *_coords(z))))
        return InterventionAction(action_type=ActionType.MOVE,
                                  direction=_bfs(obs, officer.x, officer.y, dx, dy))

    for level in [RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MODERATE, RiskLevel.LOW]:
        targets = [z for z in obs.zones if z.zone_type == ZoneType.SCHOOL
                   and z.risk_level == level and z.is_accessible]
        if targets:
            best = min(targets, key=lambda z: _dist(officer.x, officer.y, z.x, z.y))
            return InterventionAction(action_type=ActionType.MOVE,
                                      direction=_bfs(obs, officer.x, officer.y, best.x, best.y))

    return InterventionAction(action_type=ActionType.WAIT)


def _dist(x1,y1,x2,y2): return abs(x1-x2)+abs(y1-y2)
def _coords(zid): _,x,y=zid.split("_"); return int(x),int(y)

def _bfs(obs, fx, fy, tx, ty) -> Direction:
    passable = {(z.x,z.y) for z in obs.zones if z.is_accessible}
    passable.add((fx,fy))
    moves = [(0,-1,Direction.NORTH),(0,1,Direction.SOUTH),
             (1,0,Direction.EAST),(-1,0,Direction.WEST)]
    q, seen = deque([(fx,fy,None)]), {(fx,fy)}
    while q:
        x,y,first = q.popleft()
        if x==tx and y==ty: return first or Direction.NORTH
        for dx,dy,d in moves:
            nx,ny=x+dx,y+dy
            if (nx,ny) not in seen and (nx,ny) in passable:
                seen.add((nx,ny)); q.append((nx,ny,first or d))
    dx,dy=tx-fx,ty-fy
    if abs(dx)>=abs(dy): return Direction.EAST if dx>0 else Direction.WEST
    return Direction.SOUTH if dy>0 else Direction.NORTH


# ── Episode runner ─────────────────────────────────────────────
async def run_episode(task_id: str, scenario: str) -> float:
    log_start(task_id, MODEL_NAME)
    env = SchoolDropoutEnvironment(scenario_name=scenario, rng_seed=RNG_SEED)
    rewards: List[float] = []
    steps = 0

    try:
        obs = await env.reset()
        for step_num in range(1, obs.max_steps + 1):
            if obs.is_complete: break
            action, err = _llm_action(obs)
            obs, reward, done, _ = await env.step(action)
            rewards.append(reward)
            steps = step_num
            log_step(step_num, action.action_type.value, reward, done, err)
            if done: break

        s = env.state
        cov        = s["coverage_percent"] / 100.0
        max_steps  = max(1, obs.max_steps)
        speed      = max(0.0, 1.0 - s["step_count"] / max_steps)
        score      = round(0.8*cov + 0.2*speed, 4)
        score      = max(0.0001, min(0.9999, score))
        log_end(score >= 0.5, steps, score, rewards)
        return score

    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        log_end(False, steps, 0.0001, rewards)
        return 0.0001


async def main():
    if not HF_TOKEN:
        print("ERROR: HF_TOKEN environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    scores = []
    for task_id, scenario in TASKS:
        scores.append(await run_episode(task_id, scenario))

    avg = round(sum(scores)/len(scores), 3)
    print(f"\n[SUMMARY] average_score={avg:.3f} scores={','.join(f'{s:.3f}' for s in scores)}")
    print(f"[IMPACT]  LLM agent retained students across all 3 crisis scenarios")

if __name__ == "__main__":
    asyncio.run(main())
