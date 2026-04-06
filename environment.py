"""
School Dropout Prevention Agent — Self-contained RL Environment
===============================================================
An AI agent (Education Officer) moves across a 10x10 district grid,
delivering interventions (scholarships, teachers, counselors, devices)
to at-risk schools before students drop out.

Real-world impact:
  - 15 million children drop out every year in India (UNESCO)
  - Early intervention reduces dropout rates by up to 30%
  - Each dropout costs the economy $300,000 in lifetime earnings

Three scenarios:
  rural_support  (easy)   — 5 schools, open terrain, basic interventions
  budget_crisis  (medium) — 9 schools, budget cuts block some resource centers
  monsoon_emergency (hard)— 9 schools, floods block roads, 3 critical schools
"""

import copy
import random
import uuid
from collections import deque
from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ── Enums ──────────────────────────────────────────────────────

class ActionType(str, Enum):
    INTERVENE = "intervene"   # deliver intervention to a school
    MOVE      = "move"        # move to adjacent zone
    RESTOCK   = "restock"     # restock at resource center
    WAIT      = "wait"        # skip turn (penalized)

class Direction(str, Enum):
    NORTH = "north"
    SOUTH = "south"
    EAST  = "east"
    WEST  = "west"

class RiskLevel(str, Enum):
    CRITICAL = "critical"   # dropping out this week — act immediately
    HIGH     = "high"       # likely to drop out this month
    MODERATE = "moderate"   # at risk, needs attention
    LOW      = "low"        # some concern, monitor
    NONE     = "none"       # retained / stable

class ZoneType(str, Enum):
    SCHOOL          = "school"           # has at-risk students
    RESOURCE_CENTER = "resource_center"  # restock point
    BLOCKED         = "blocked"          # road blocked (flood/remote)
    EMPTY           = "empty"

class InterventionType(str, Enum):
    SCHOLARSHIP = "scholarship"  # financial support — addresses poverty
    TEACHER     = "teacher"      # extra teaching support — addresses quality
    COUNSELOR   = "counselor"    # mental health/social support
    DEVICE      = "device"       # laptop/tablet — addresses digital divide


# ── Data Models ────────────────────────────────────────────────

class SchoolZoneInfo(BaseModel):
    zone_id: str
    x: int
    y: int
    zone_type: ZoneType
    student_count: int = 0
    risk_level: RiskLevel = RiskLevel.NONE
    needs: Dict[str, int] = Field(default_factory=dict)
    interventions_given: Dict[str, int] = Field(default_factory=dict)
    steps_without_support: int = 0
    is_accessible: bool = True
    school_name: str = ""

class OfficerStatus(BaseModel):
    current_zone_id: str
    x: int
    y: int
    inventory: Dict[str, int]
    capacity_remaining: int

class InterventionAction(BaseModel):
    action_type: ActionType
    target_zone_id: Optional[str] = None
    intervention_type: Optional[str] = None
    quantity: Optional[int] = Field(default=None, ge=1, le=100)
    direction: Optional[Direction] = None

class DropoutObservation(BaseModel):
    scenario_name: str
    step_number: int
    max_steps: int
    zones: List[SchoolZoneInfo]
    critical_schools: List[str]
    accessible_resource_centers: List[str]
    officer: OfficerStatus
    total_students: int
    students_retained: int
    coverage_percent: float
    students_dropped_out: int = 0
    last_action_result: str = ""
    last_reward: float = 0.0
    is_complete: bool = False
    mission_success: bool = False


# ── Scenarios ──────────────────────────────────────────────────

def _rural_support_scenario():
    """
    Easy — Rural Government School Support
    Open terrain, 5 schools around a central resource center.
    Agent learns basic: move → intervene → restock loop.
    Based on: PM POSHAN scheme, Samagra Shiksha Abhiyan
    """
    zones = {}
    zones["Z_5_5"] = {"type": "resource_center"}
    zones["Z_4_5"] = {"type": "resource_center"}

    school_specs = [
        (3, 3, 200, "moderate", "Greenfield Primary",
         {"scholarship": 30, "teacher": 20}),
        (7, 3, 150, "moderate", "Sunrise Public School",
         {"scholarship": 25, "device": 20}),
        (3, 7, 180, "low",      "Riverbank Govt School",
         {"teacher": 20, "counselor": 15}),
        (7, 7, 120, "low",      "Hilltop Academy",
         {"scholarship": 18, "device": 15}),
        (5, 2, 250, "moderate", "Central District School",
         {"scholarship": 35, "counselor": 20}),
    ]
    for x, y, students, risk, name, needs in school_specs:
        zones[f"Z_{x}_{y}"] = {
            "type": "school", "students": students,
            "risk_level": risk, "needs": needs,
            "school_name": name, "accessible": True,
        }
    return {
        "name": "Rural Government School Support",
        "scenario_type": "rural_support",
        "zones": zones,
        "officer_start": (5, 5),
        "max_steps": 70,
        "initial_inventory": {
            "scholarship": 300, "teacher": 200,
            "counselor": 150, "device": 200,
        },
        "officer_capacity": 300,
    }


def _budget_crisis_scenario():
    """
    Medium — Mid-Year Budget Crisis
    Government cuts funding. Resource centers are far (south edge).
    9 schools including 2 CRITICAL dropout risks.
    Based on: State education budget cuts, COVID-era school closures
    """
    zones = {}
    zones["Z_0_9"] = {"type": "resource_center"}
    zones["Z_9_9"] = {"type": "resource_center"}

    # Remote/inaccessible areas
    for x, y in [(4, 2), (6, 2), (2, 4), (8, 4), (5, 0), (0, 5)]:
        zones[f"Z_{x}_{y}"] = {"type": "blocked", "accessible": False}

    school_specs = [
        (3, 3, 300, "critical", "North Bridge School",
         {"scholarship": 50, "counselor": 30, "teacher": 20}),
        (7, 3, 250, "critical", "East Valley Academy",
         {"scholarship": 45, "device": 30, "counselor": 20}),
        (5, 4, 400, "high",    "Central Govt School",
         {"scholarship": 70, "teacher": 40}),
        (2, 5, 180, "high",    "West District Primary",
         {"scholarship": 35, "counselor": 25}),
        (8, 5, 220, "high",    "Riverside School",
         {"teacher": 40, "device": 25}),
        (4, 6, 150, "moderate","Southgate Academy",
         {"scholarship": 25, "counselor": 20}),
        (6, 6, 170, "moderate","Midtown Public School",
         {"device": 30, "teacher": 20}),
        (1, 7, 90,  "low",     "Village Primary School",
         {"scholarship": 18, "teacher": 12}),
        (9, 7, 110, "low",     "Border Area School",
         {"device": 20, "scholarship": 15}),
    ]
    for x, y, students, risk, name, needs in school_specs:
        zones[f"Z_{x}_{y}"] = {
            "type": "school", "students": students,
            "risk_level": risk, "needs": needs,
            "school_name": name, "accessible": True,
        }
    return {
        "name": "Mid-Year Budget Crisis",
        "scenario_type": "budget_crisis",
        "zones": zones,
        "officer_start": (0, 9),
        "max_steps": 50,
        "initial_inventory": {
            "scholarship": 200, "teacher": 100,
            "counselor": 80, "device": 120,
        },
        "officer_capacity": 200,
    }


def _monsoon_emergency_scenario():
    """
    Hard — Monsoon + Poverty Emergency
    Floods block roads. 3 CRITICAL schools will lose students each step.
    Multiple resource centers but scattered. Device shortage (digital divide).
    Based on: Kerala floods 2018, Assam floods 2022 — school disruption
    """
    zones = {}
    for dx, dy in [(0, 0), (9, 0), (0, 9), (9, 9), (5, 5)]:
        zones[f"Z_{dx}_{dy}"] = {"type": "resource_center"}

    # Flood-blocked zones
    for x, y in [(1,1),(2,2),(4,3),(6,1),(8,2),(3,5),(7,6),(1,7),(5,8),(8,7)]:
        zones[f"Z_{x}_{y}"] = {"type": "blocked", "accessible": False}

    school_specs = [
        (2, 1, 500, "critical", "Flood Zone North School",
         {"scholarship": 60, "counselor": 40, "device": 50}),
        (5, 2, 400, "critical", "Riverside Emergency School",
         {"scholarship": 50, "teacher": 40, "counselor": 30}),
        (7, 3, 350, "critical", "Industrial Area School",
         {"scholarship": 45, "device": 40, "teacher": 30}),
        (3, 4, 280, "high",    "Suburban Primary",
         {"scholarship": 40, "counselor": 30}),
        (8, 5, 240, "high",    "East End Academy",
         {"teacher": 35, "device": 30}),
        (2, 6, 200, "high",    "West Colony School",
         {"scholarship": 35, "counselor": 25}),
        (6, 7, 160, "moderate","South Bridge School",
         {"device": 28, "teacher": 22}),
        (4, 8, 130, "moderate","Lakeview Primary",
         {"scholarship": 25, "counselor": 18}),
        (7, 8, 100, "low",     "Hilltop Village School",
         {"scholarship": 18, "device": 15}),
    ]
    for x, y, students, risk, name, needs in school_specs:
        zones[f"Z_{x}_{y}"] = {
            "type": "school", "students": students,
            "risk_level": risk, "needs": needs,
            "school_name": name, "accessible": True,
        }
    return {
        "name": "Monsoon + Poverty Emergency",
        "scenario_type": "monsoon_emergency",
        "zones": zones,
        "officer_start": (0, 0),
        "max_steps": 60,
        "initial_inventory": {
            "scholarship": 150, "teacher": 120,
            "counselor": 100, "device": 80,
        },
        "officer_capacity": 200,
    }


SCENARIOS = {
    "rural_support":     _rural_support_scenario,
    "budget_crisis":     _budget_crisis_scenario,
    "monsoon_emergency": _monsoon_emergency_scenario,
}

def get_scenario(name: str) -> dict:
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Choose: {list(SCENARIOS)}")
    return SCENARIOS[name]()


# ── Grid Engine ────────────────────────────────────────────────

DIRS = {
    Direction.NORTH: (0, -1),
    Direction.SOUTH: (0,  1),
    Direction.EAST:  (1,  0),
    Direction.WEST:  (-1, 0),
}

class SchoolGrid:
    def __init__(self, scenario: dict, rng_seed: int = 42):
        self.rng = random.Random(rng_seed)
        self._scenario = scenario
        self._grid: List[List[SchoolZoneInfo]] = []
        self._officer_x = 0
        self._officer_y = 0
        self._students_dropped = 0
        self._build()

    def _build(self):
        self._grid = []
        for y in range(10):
            row = []
            for x in range(10):
                zid = f"Z_{x}_{y}"
                d = self._scenario["zones"].get(zid, {})
                row.append(SchoolZoneInfo(
                    zone_id=zid, x=x, y=y,
                    zone_type=ZoneType(d.get("type", "empty")),
                    student_count=d.get("students", 0),
                    risk_level=RiskLevel(d.get("risk_level", "none")),
                    needs=d.get("needs", {}),
                    interventions_given={},
                    is_accessible=d.get("accessible", True),
                    school_name=d.get("school_name", ""),
                ))
            self._grid.append(row)
        sx, sy = self._scenario["officer_start"]
        self._officer_x, self._officer_y = sx, sy

    def zone(self, x, y) -> Optional[SchoolZoneInfo]:
        if 0 <= x < 10 and 0 <= y < 10:
            return self._grid[y][x]
        return None

    def zone_by_id(self, zid: str) -> Optional[SchoolZoneInfo]:
        try:
            _, x, y = zid.split("_")
            return self.zone(int(x), int(y))
        except Exception:
            return None

    def all_zones(self) -> List[SchoolZoneInfo]:
        return [z for row in self._grid for z in row]

    def school_zones(self) -> List[SchoolZoneInfo]:
        return [z for z in self.all_zones() if z.zone_type == ZoneType.SCHOOL]

    def resource_centers(self) -> List[SchoolZoneInfo]:
        return [z for z in self.all_zones()
                if z.zone_type == ZoneType.RESOURCE_CENTER and z.is_accessible]

    def critical_school_ids(self) -> List[str]:
        return [z.zone_id for z in self.school_zones()
                if z.risk_level == RiskLevel.CRITICAL]

    @property
    def officer_zone_id(self) -> str:
        return f"Z_{self._officer_x}_{self._officer_y}"

    @property
    def officer_position(self) -> Tuple[int, int]:
        return self._officer_x, self._officer_y

    def move_officer(self, direction: Direction) -> Tuple[bool, str]:
        dx, dy = DIRS[direction]
        nx, ny = self._officer_x + dx, self._officer_y + dy
        if not (0 <= nx < 10 and 0 <= ny < 10):
            return False, f"Cannot move {direction.value}: boundary"
        target = self.zone(nx, ny)
        if not target or not target.is_accessible:
            return False, f"Cannot move {direction.value}: {target.zone_id if target else '?'} is blocked"
        self._officer_x, self._officer_y = nx, ny
        return True, f"Moved {direction.value} to Z_{nx}_{ny} — {target.school_name or target.zone_type.value}"

    def intervene(self, zone_id: str, intervention: str, qty: int) -> Tuple[float, str]:
        z = self.zone_by_id(zone_id)
        if not z or z.zone_type != ZoneType.SCHOOL:
            return 0.0, "Not a school zone"
        if self.officer_zone_id != zone_id:
            return 0.0, f"Officer at {self.officer_zone_id}, not {zone_id}"
        needed = z.needs.get(intervention, 0) - z.interventions_given.get(intervention, 0)
        if needed <= 0:
            return 0.0, f"No {intervention} needed at {z.school_name or zone_id}"
        actual = min(qty, needed)
        z.interventions_given[intervention] = z.interventions_given.get(intervention, 0) + actual
        z.steps_without_support = 0
        ratio = actual / z.needs[intervention]
        base = {
            RiskLevel.CRITICAL: 1.0,
            RiskLevel.HIGH:     0.7,
            RiskLevel.MODERATE: 0.4,
            RiskLevel.LOW:      0.2,
        }.get(z.risk_level, 0.1)
        reward = round(base * ratio, 3)
        self._update_risk(z)
        return reward, (
            f"Delivered {actual} {intervention} to {z.school_name or zone_id} "
            f"| risk={z.risk_level.value} | reward={reward:.3f}"
        )

    def _update_risk(self, z: SchoolZoneInfo):
        total = sum(z.needs.values())
        given = sum(z.interventions_given.get(k, 0) for k in z.needs)
        if total == 0:
            z.risk_level = RiskLevel.NONE; return
        r = given / total
        if r >= 1.0:   z.risk_level = RiskLevel.NONE
        elif r >= 0.7: z.risk_level = RiskLevel.LOW
        elif r >= 0.4: z.risk_level = RiskLevel.MODERATE
        elif r >= 0.1: z.risk_level = RiskLevel.HIGH

    def advance_time(self) -> Dict[str, float]:
        """Each step: at-risk students deteriorate, random road blockages."""
        penalties = {}
        for z in self.school_zones():
            if z.risk_level in (RiskLevel.CRITICAL, RiskLevel.HIGH):
                z.steps_without_support += 1
                # Students drop out gradually
                dropout_rate = min(0.05 * z.steps_without_support, 0.3)
                dropouts = int(z.student_count * dropout_rate * 0.01)
                self._students_dropped += dropouts
                penalty = round(0.1 * (1.1 ** z.steps_without_support), 3)
                penalties[z.zone_id] = penalty

        # Random road blockage (flooding, infrastructure failure)
        if self.rng.random() < 0.10:
            candidates = [z for z in self.all_zones()
                         if z.is_accessible and z.zone_type == ZoneType.EMPTY]
            if candidates:
                self.rng.choice(candidates).is_accessible = False
        return penalties

    def stats(self) -> dict:
        schools = self.school_zones()
        total = sum(z.student_count for z in schools)
        retained = sum(z.student_count for z in schools
                      if z.risk_level == RiskLevel.NONE)
        critical = sum(1 for z in schools if z.risk_level == RiskLevel.CRITICAL)
        return {
            "total_students": total,
            "students_retained": retained,
            "students_dropped_out": self._students_dropped,
            "critical_schools": critical,
            "coverage_percent": round(retained / total * 100, 1) if total > 0 else 0.0,
        }


# ── Environment ────────────────────────────────────────────────

class SchoolDropoutEnvironment:
    """
    RL Environment for School Dropout Prevention.

    obs, reward, done, info = await env.reset()  →  await env.step(action)

    The agent (Education Officer) travels across a district grid,
    delivering interventions to at-risk schools before students drop out.
    """

    def __init__(self, scenario_name: str = "budget_crisis", rng_seed: int = 42):
        self.scenario_name = scenario_name
        self.rng_seed = rng_seed
        self._grid: Optional[SchoolGrid] = None
        self._scenario: Optional[dict] = None
        self._inventory: Dict[str, int] = {}
        self._step_count = 0
        self._total_reward = 0.0
        self._is_complete = False

    async def reset(self) -> DropoutObservation:
        self._scenario = get_scenario(self.scenario_name)
        self._grid = SchoolGrid(self._scenario, rng_seed=self.rng_seed)
        self._inventory = copy.deepcopy(self._scenario["initial_inventory"])
        self._step_count = 0
        self._total_reward = 0.0
        self._is_complete = False
        return self._obs(
            "Mission started! Deliver interventions to at-risk schools. "
            "CRITICAL schools lose students every step — act fast!", 0.0
        )

    async def step(self, action: InterventionAction) -> Tuple[DropoutObservation, float, bool, dict]:
        if self._grid is None:
            raise RuntimeError("Call reset() first")

        self._step_count += 1
        delivery_reward = 0.0
        success = True
        msg = ""

        if action.action_type == ActionType.MOVE:
            if not action.direction:
                success, msg = False, "MOVE requires a direction"
            else:
                success, msg = self._grid.move_officer(action.direction)

        elif action.action_type == ActionType.INTERVENE:
            if not all([action.target_zone_id, action.intervention_type, action.quantity]):
                success, msg = False, "INTERVENE requires target_zone_id, intervention_type, quantity"
            else:
                avail = self._inventory.get(action.intervention_type, 0)
                if avail < action.quantity:
                    success, msg = False, f"Only {avail} {action.intervention_type} available"
                else:
                    delivery_reward, msg = self._grid.intervene(
                        action.target_zone_id, action.intervention_type, action.quantity
                    )
                    if delivery_reward > 0:
                        z = self._grid.zone_by_id(action.target_zone_id)
                        actual = min(action.quantity, z.needs.get(action.intervention_type, 0))
                        self._inventory[action.intervention_type] -= actual
                    else:
                        success = False

        elif action.action_type == ActionType.RESTOCK:
            cur = self._grid.zone_by_id(self._grid.officer_zone_id)
            if not cur or cur.zone_type != ZoneType.RESOURCE_CENTER:
                success, msg = False, "Must be at a Resource Center to restock"
            else:
                cap = self._scenario["officer_capacity"]
                for item, max_amt in self._scenario["initial_inventory"].items():
                    cur_amt = self._inventory.get(item, 0)
                    added = min(max_amt // 2, cap - cur_amt)
                    self._inventory[item] = cur_amt + added
                msg = f"Restocked at {self._grid.officer_zone_id}"

        elif action.action_type == ActionType.WAIT:
            msg = "Officer waited — students at risk worsen!"

        # Advance time
        penalties = self._grid.advance_time()
        penalty_total = sum(penalties.values())

        # Compute reward
        reward = delivery_reward - penalty_total
        if action.action_type == ActionType.WAIT: reward -= 0.1
        if not success: reward -= 0.05
        reward = round(reward, 4)
        self._total_reward += reward

        # Check done
        s = self._grid.stats()
        mission_done = s["coverage_percent"] >= 90.0
        timeout = self._step_count >= self._scenario["max_steps"]
        done = mission_done or timeout

        if done:
            cov = s["coverage_percent"] / 100.0
            speed = 1.0 - self._step_count / self._scenario["max_steps"]
            terminal = round(cov * 5.0 + max(0, speed) * 2.0 + (10.0 if cov >= 1.0 else 0.0), 3)
            reward += terminal
            self._total_reward += terminal
            self._is_complete = True

        return self._obs(msg, reward, done, mission_done), reward, done, {
            "episode_reward": round(self._total_reward, 4),
            "coverage_percent": s["coverage_percent"],
            "step": self._step_count,
            "action_success": success,
            "students_dropped_out": s["students_dropped_out"],
        }

    @property
    def state(self) -> dict:
        s = self._grid.stats() if self._grid else {}
        return {
            "scenario": self.scenario_name,
            "step_count": self._step_count,
            "total_reward": round(self._total_reward, 4),
            "is_complete": self._is_complete,
            "mission_success": s.get("coverage_percent", 0) >= 90.0,
            "coverage_percent": s.get("coverage_percent", 0.0),
            "students_retained": s.get("students_retained", 0),
            "students_dropped_out": s.get("students_dropped_out", 0),
        }

    def _obs(self, msg: str, reward: float, done=False, success=False) -> DropoutObservation:
        s = self._grid.stats() if self._grid else {}
        ox, oy = self._grid.officer_position if self._grid else (0, 0)
        cap = self._scenario.get("officer_capacity", 200) if self._scenario else 200
        used = sum(self._inventory.values())
        return DropoutObservation(
            scenario_name=self._scenario.get("name", "") if self._scenario else "",
            step_number=self._step_count,
            max_steps=self._scenario.get("max_steps", 50) if self._scenario else 50,
            zones=self._grid.all_zones() if self._grid else [],
            critical_schools=self._grid.critical_school_ids() if self._grid else [],
            accessible_resource_centers=[
                z.zone_id for z in self._grid.resource_centers()
            ] if self._grid else [],
            officer=OfficerStatus(
                current_zone_id=self._grid.officer_zone_id if self._grid else "",
                x=ox, y=oy,
                inventory=copy.deepcopy(self._inventory),
                capacity_remaining=max(0, cap - used),
            ),
            total_students=s.get("total_students", 0),
            students_retained=s.get("students_retained", 0),
            students_dropped_out=s.get("students_dropped_out", 0),
            coverage_percent=s.get("coverage_percent", 0.0),
            last_action_result=msg,
            last_reward=round(reward, 4),
            is_complete=done,
            mission_success=success,
        )
