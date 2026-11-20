# Deep Agent — Multi-agent RAG Assistant

An orchestrator agent that plans each request and routes it to document search or specialist
subagents (weather, currency, public holidays). Documents are indexed into Pinecone with
**hybrid retrieval**, and PDF charts, diagrams and tables are read with **Gemini vision** and
shown alongside answers.

**Live demo:** _add your Render URL here_

## Architecture

```
React (Vite) UI ──SSE──▶ FastAPI ──▶ DeepAgents / LangGraph orchestrator
                                      ├─ query_rag_pipeline ──▶ Pinecone
                                      │     dense  (Mistral embeddings)  ┐ Reciprocal
                                      │     sparse (pinecone-sparse)     ┘ Rank Fusion
                                      ├─ weather / currency / holiday tools + subagents
                                      └─ chat memory ──▶ Postgres (Neon) checkpointer

Upload ──▶ PyMuPDF text per page ──▶ chunks ──▶ Pinecone
       └─▶ scanned / visual pages ──▶ Gemini: OCR + summary + bounding boxes
                                       └─▶ PyMuPDF crops figures for display
```

## Features

- **Agentic planning** — DeepAgents orchestrator with `write_todos` planning and specialist subagents.
- **Hybrid RAG** — dense (Mistral `mistral-embed`) + sparse keyword vectors (Pinecone-hosted), merged with RRF.
- **Multimodal PDFs** — text via PyMuPDF (free, exact); only pages with charts/tables/images or no text layer go to Gemini, which returns OCR, a summary and a bounding box per figure.
- **Grounded answers** — cites source file and page; figures from the best-matching page are attached automatically.
- **Streaming UI** — agent steps stream to the browser over Server-Sent Events.
- **Resilient LLM routing** — LiteLLM router: Gemini → Groq → OpenRouter fallback on rate limits.
- **Free-tier friendly** — no local models; ~350 MB RAM; per-IP daily quotas and upload limits protect API keys.

## Tech stack

Python · FastAPI · LangGraph · DeepAgents · LangChain · LiteLLM · Pinecone · Mistral · Gemini ·
PyMuPDF · PostgreSQL (Neon) · React · TypeScript · Vite · Docker · Render

## Run locally

```bash
# Backend
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements-dev.txt
cp .env.example .env                                  # fill in your keys
uvicorn api.main:app --reload --port 8000

# Frontend (new terminal)
cd frontend
npm install
npm run dev                                           # http://localhost:5173
```

Or run the backend in Docker:

```bash
docker build -t deep-agent-api .
docker run --env-file .env -p 8000:8000 deep-agent-api
```

`langgraph dev` opens the graph in LangGraph Studio. Without `POSTGRES_DB_URI` the app falls
back to in-memory chat memory.

Test document: `test_docs/rag_test.pdf` (text, raster chart, table, vector chart and a scanned
page). `python test_docs/check_rag.py` indexes it and runs one question per page type.

## Deploy (Render free tier)

1. Push to GitHub, then in Render choose **New → Blueprint** and select the repo.
2. Render reads `render.yaml` and creates two services:
   - `deep-agent-api` — FastAPI in Docker (free web service; sleeps after 15 min idle).
   - `deep-agent-ui` — React static site (free, always on).
3. Enter the secret env vars when prompted (Gemini, Groq, OpenRouter, Mistral, Pinecone, Postgres).
4. If the API URL differs from `https://deep-agent-api.onrender.com`, update `VITE_API_URL` on
   the UI service and redeploy it.

## Configuration

See `.env.example`. Notable limits: `MAX_PDF_PAGES` (30), `MAX_VISION_PAGES` (10),
`MAX_MESSAGES_PER_DAY` (40 per IP), `MAX_UPLOADS_PER_DAY` (5 per IP), `MAX_UPLOAD_MB` (10).

## Keeping the demo awake (optional)

Free Render services sleep after 15 minutes idle; the first request then takes about a minute.
A free uptime monitor (e.g. UptimeRobot or cron-job.org) pinging
`https://deep-agent-api.onrender.com/health` every 10 minutes avoids cold starts.

## Updating dependencies

Edit `requirements.txt`, install locally, then regenerate the Linux lockfile used by Docker:

```bash
pip freeze > constraints.txt
uv pip compile requirements.txt -c constraints.txt --python-platform x86_64-manylinux_2_28   --python-version 3.13 --only-binary :all: -o requirements.lock --no-header
```
