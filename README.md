# SQLAgentEval

SQLAgentEval is a project for building an AI agent that uses natural language to interact with relational databases, analyze data, and carry out multi-step tasks. The agent can inspect schemas, execute SQL queries, investigate results, and perform controlled data modifications.

The project investigates how different agent workflows and LLMs affect task success, reliability, latency, and cost, while exploring how to design and implement a reliable evaluation system for agentic applications.

The project focuses on two goals:
- Learning how to design and implement a reliable evaluation system for an agentic applications, including task design, outcome verification, grading, and failure analysis.
- Investigating how different agent workflows and different LLMs affect task success, reliability, latency, and cost.

## Project Structure

```
sql-agent-eval/
├── src/               # Backend API (FastAPI + LangGraph)
│   ├── sql_agent/
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   └── pyproject.toml
├── interface/         # Frontend (Streamlit)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── pyproject.toml
├── databases/         # DB schemas and seed scripts
├── docker-compose.yaml
└── .env
```

## Setup

Each sub-project has its own virtual environment.

**Backend:**
```bash
cd src
uv venv
uv sync
```

**Frontend:**
```bash
cd interface
uv venv
uv sync
```

## Running with Docker

Copy `.env.example` to `.env` and fill in the required values, then:

```bash
docker compose up --build
```

| Service   | URL                    |
|-----------|------------------------|
| API       | http://localhost:8000  |
| Interface | http://localhost:8501  |

## Environment Variables

| Variable           | Description                        |
|--------------------|------------------------------------|
| `PG_DB_NAME`       | Postgres database name             |
| `PG_DB_USER`       | Postgres username                  |
| `PG_DB_PASS`       | Postgres password                  |
| `SQL_AGENT_API_URL`| API URL seen by the interface (default: `http://api:8000`) |
