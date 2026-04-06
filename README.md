---
title: School Dropout Prevention Agent
emoji: 🎓
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# School Dropout Prevention Agent

An AI agent (Education Officer) that navigates a 10×10 district grid delivering interventions — scholarships, teachers, counselors, and devices — to prevent student dropouts.

**Real-world impact:**
- 15 million children drop out every year in India (UNESCO)
- Early intervention reduces dropout rates by up to 30%
- Each dropout costs the economy $300,000 in lifetime earnings

## Scenarios

| ID | Name | Difficulty | Max Steps |
|----|------|------------|-----------|
| `rural_support` | Rural Government School Support | Easy | 70 |
| `budget_crisis` | Mid-Year Budget Crisis | Medium | 50 |
| `monsoon_emergency` | Monsoon + Poverty Emergency | Hard | 60 |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/reset` | Start a new episode |
| `POST` | `/step` | Execute one action |
| `GET` | `/state` | Current episode metadata |
| `GET` | `/tasks` | List all 3 tasks + action schema |
| `GET` | `/grader` | Normalized score 0.0–1.0 |
| `GET` | `/baseline` | Greedy baseline scores for all tasks |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Interactive API docs (Swagger) |

## Actions

```json
{"action_type": "move", "direction": "north|south|east|west"}
{"action_type": "intervene", "target_zone_id": "Z_X_Y", "intervention_type": "scholarship|teacher|counselor|device", "quantity": 30}
{"action_type": "restock"}
{"action_type": "wait"}
```

## Setup

### Local

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860 --reload
```

### Docker

```bash
docker build -t school-dropout-agent .
docker run -p 7860:7860 school-dropout-agent
```

### Run Inference Agent

```bash
cp .env.example .env
# Fill in HF_TOKEN in .env
python inference.py
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `HF_TOKEN` | Yes | — | HuggingFace API token |
| `API_BASE_URL` | No | `https://router.huggingface.co/v1` | OpenAI-compatible endpoint |
| `MODEL_NAME` | No | `Qwen/Qwen2.5-72B-Instruct` | LLM model name |
| `RNG_SEED` | No | `42` | Random seed for reproducibility |

## Scoring

**Score = 80% retention + 20% speed** (normalized 0.0–1.0)

- `GET /grader` returns the current episode score
- Mission success threshold: ≥ 90% student retention
