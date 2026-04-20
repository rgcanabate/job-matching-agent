# job-matching-agent

An AI agent that searches for AI/LLM job offers in Barcelona daily, 
scores them against my profile, and sends a summary via Telegram.

Built while actively using it to find my next role.

## How it works

Three LangGraph nodes running in sequence:
```
fetch_jobs → score_jobs → send_summary
```

1. **fetch_jobs** — queries 5 sources (Adzuna, Himalayas, Remotive, 
   RemoteOK, Arbeitnow) with "Agentic AI" and "AI Engineer", 
   deduplicates and interleaves results via round-robin
2. **score_jobs** — sends top 50 offers to Claude Haiku, which scores 
   each one 1-10 based on stack fit, location, and role type
3. **send_summary** — formats the top 10 and delivers them via Telegram

## Stack

- **LangGraph** — agent orchestration and state management
- **Claude Haiku** (Anthropic) — job scoring and analysis
- **Adzuna, Himalayas, Remotive, RemoteOK, Arbeitnow** — job listing sources
- **Telegram Bot API** — daily delivery
- **Python** + python-dotenv

## Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install langgraph langchain-anthropic requests python-dotenv
```

Create a `.env` file:
```
ANTHROPIC_API_KEY=your_key
ADZUNA_APP_ID=your_id
ADZUNA_APP_KEY=your_key
TELEGRAM_BOT_TOKEN=your_token
TELEGRAM_CHAT_ID=your_chat_id
```
```bash
python3 job_matching.py
```

## What I learned

- LangGraph's StateGraph makes multi-step agent pipelines explicit 
  and easy to reason about
- Structured LLM output requires defensive parsing — always strip 
  markdown wrappers before JSON.loads()
- Deduplication across multiple API queries is essential to avoid 
  noise in the scoring step
- Running without Telegram configured falls back gracefully to console

## Status

Working. Running daily. Looking for the next role.