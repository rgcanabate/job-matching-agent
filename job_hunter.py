"""
Job Matching Agent — LangGraph + Adzuna + Claude + Telegram
Busca ofertas de AI/LLM en Barcelona, las puntúa según tu perfil y te manda
un resumen diario por Telegram.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import time
from typing import Any, TypedDict

import requests
from dotenv import load_dotenv

load_dotenv(override=True)

import langsmith  # noqa: F401, E402 — registra tracing antes de que LangGraph/LangChain se inicialicen
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph

# ── Configuración ────────────────────────────────────────────────────────────

ADZUNA_APP_ID = os.environ.get("ADZUNA_APP_ID")
ADZUNA_APP_KEY = os.environ.get("ADZUNA_APP_KEY")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

PROFILE = """
Perfil del candidato:
- SRE en transición a Agentic AI / LLM Engineer
- Stack: n8n, Ollama, LangGraph, MCP, Python, Azure AI
- Objetivo: startups early-stage o product companies en Barcelona
- Keywords clave: LangGraph, LangChain, MCP, RAG, agents, agentic workflows,
  LLM, prompt engineering, vector databases, fine-tuning
"""

# ── State ────────────────────────────────────────────────────────────────────


class JobHunterState(TypedDict):
    raw_jobs: list[dict[str, Any]]
    scored_jobs: list[dict[str, Any]]
    summary_sent: bool


# ── Nodo 1: fetch_jobs ──────────────────────────────────────────────────────


SEARCH_QUERIES = [
    "Agentic AI",
    "AI Engineer",
]

MAX_DAYS_OLD = 30  # Solo ofertas de los últimos N días


def _normalize_job(
    title: str,
    company: str,
    description: str,
    location: str,
    url: str,
    source: str,
    salary_min: float | None = None,
    salary_max: float | None = None,
    created: str = "",
) -> dict[str, Any]:
    """Normaliza una oferta de cualquier fuente a un formato común."""
    return {
        "title": title.strip(),
        "company": company.strip(),
        "description": description.strip(),
        "location": location.strip(),
        "url": url,
        "source": source,
        "salary_min": salary_min,
        "salary_max": salary_max,
        "created": created,
    }


# ── Fuente: Adzuna ───────────────────────────────────────────────────────────


def _fetch_adzuna(query: str) -> list[dict]:
    url = f"https://api.adzuna.com/v1/api/jobs/es/search/1"
    params = {
        "app_id": ADZUNA_APP_ID,
        "app_key": ADZUNA_APP_KEY,
        "results_per_page": 50,
        "what": query,
        "where": "Barcelona",
        "sort_by": "date",
        "max_days_old": MAX_DAYS_OLD,
        "content-type": "application/json",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    results = []
    for job in resp.json().get("results", []):
        results.append(
            _normalize_job(
                title=job.get("title", ""),
                company=job.get("company", {}).get("display_name", ""),
                description=job.get("description", ""),
                location=job.get("location", {}).get("display_name", ""),
                url=job.get("redirect_url", ""),
                source="Adzuna",
                salary_min=job.get("salary_min"),
                salary_max=job.get("salary_max"),
                created=job.get("created", ""),
            )
        )
    return results


# ── Fuente: Himalayas ────────────────────────────────────────────────────────


def _fetch_himalayas(query: str) -> list[dict]:
    url = "https://himalayas.app/jobs/api"
    params = {"limit": 50}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    results = []
    query_lower = query.lower()
    for job in resp.json().get("jobs", []):
        title = job.get("title", "")
        desc = job.get("excerpt", "") or job.get("description", "")
        if query_lower not in title.lower() and query_lower not in desc.lower():
            continue
        results.append(
            _normalize_job(
                title=title,
                company=job.get("companyName", ""),
                description=desc,
                location=", ".join(job.get("locationRestrictions", [])) or "Remote",
                url=f"https://himalayas.app/jobs/{job.get('slug', '')}",
                source="Himalayas",
                salary_min=job.get("minSalary"),
                salary_max=job.get("maxSalary"),
            )
        )
    return results


# ── Fuente: Remotive ─────────────────────────────────────────────────────────


def _fetch_remotive(query: str) -> list[dict]:
    url = "https://remotive.com/api/remote-jobs"
    params = {"search": query, "limit": 50}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    results = []
    for job in resp.json().get("jobs", []):
        results.append(
            _normalize_job(
                title=job.get("title", ""),
                company=job.get("company_name", ""),
                description=job.get("description", ""),
                location=job.get("candidate_required_location", "Remote"),
                url=job.get("url", ""),
                source="Remotive",
                created=job.get("publication_date", ""),
            )
        )
    return results


# ── Fuente: RemoteOK ─────────────────────────────────────────────────────────


def _fetch_remoteok(query: str) -> list[dict]:
    url = "https://remoteok.com/api"
    headers = {"User-Agent": "JobHunterAgent/1.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    # Primer elemento es aviso legal, lo saltamos
    jobs = data[1:] if len(data) > 1 else []
    results = []
    query_lower = query.lower()
    for job in jobs:
        title = job.get("position", "")
        tags = " ".join(job.get("tags", []))
        desc = job.get("description", "")
        if (
            query_lower not in title.lower()
            and query_lower not in tags.lower()
            and query_lower not in desc.lower()
        ):
            continue
        results.append(
            _normalize_job(
                title=title,
                company=job.get("company", ""),
                description=desc,
                location=job.get("location", "Remote"),
                url=job.get("apply_url") or job.get("url", ""),
                source="RemoteOK",
                salary_min=job.get("salary_min") or None,
                salary_max=job.get("salary_max") or None,
                created=job.get("date", ""),
            )
        )
    return results


# ── Fuente: Arbeitnow ────────────────────────────────────────────────────────


def _fetch_arbeitnow(query: str) -> list[dict]:
    url = "https://www.arbeitnow.com/api/job-board-api"
    params = {"search": query}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    results = []
    for job in resp.json().get("data", []):
        results.append(
            _normalize_job(
                title=job.get("title", ""),
                company=job.get("company_name", ""),
                description=job.get("description", ""),
                location=job.get("location", ""),
                url=job.get("url", ""),
                source="Arbeitnow",
            )
        )
    return results


# ── Orquestador multi-fuente ─────────────────────────────────────────────────

SOURCES = [
    ("Adzuna", _fetch_adzuna),
    ("Himalayas", _fetch_himalayas),
    ("Remotive", _fetch_remotive),
    ("RemoteOK", _fetch_remoteok),
    ("Arbeitnow", _fetch_arbeitnow),
]


def fetch_jobs(state: JobHunterState) -> dict:
    """Busca ofertas en múltiples fuentes y devuelve ofertas deduplicadas."""
    seen_keys: set[str] = set()
    raw_jobs: list[dict[str, Any]] = []

    print("🔍 Buscando ofertas en 5 fuentes...")
    print(f"   Queries: {', '.join(SEARCH_QUERIES)}")
    print()

    for source_name, fetcher in SOURCES:
        source_total = 0
        for query in SEARCH_QUERIES:
            try:
                jobs = fetcher(query)
                new_count = 0
                for job in jobs:
                    # Dedup por título+empresa normalizado
                    dedup_key = f"{job['title']}||{job['company']}".lower().strip()
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                    new_count += 1
                    raw_jobs.append(job)
                source_total += new_count
                if jobs:
                    print(f"   {source_name} '{query}': {len(jobs)} encontradas, {new_count} nuevas")
            except Exception as e:
                print(f"   ⚠️  {source_name} '{query}': error ({e})")
            # Respeta rate limits entre queries a la misma fuente
            time.sleep(0.5)

        print(f"   ✅ {source_name}: {source_total} ofertas únicas")
        print()

    print(f"📊 Total global: {len(raw_jobs)} ofertas únicas de {len(SOURCES)} fuentes")
    return {"raw_jobs": raw_jobs}


# ── Nodo 2: score_jobs ─────────────────────────────────────────────────────


def score_jobs(state: JobHunterState) -> dict:
    """Usa Claude para puntuar cada oferta del 1 al 10 según el perfil."""
    raw_jobs = state["raw_jobs"]
    if not raw_jobs:
        print("⚠️  No hay ofertas que puntuar")
        return {"scored_jobs": []}

    if not ANTHROPIC_API_KEY:
        raise RuntimeError("Falta ANTHROPIC_API_KEY")

    llm = ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        api_key=ANTHROPIC_API_KEY,
        max_tokens=8192,
    )

    # Mezclar fuentes con round-robin para que todas tengan representación
    by_source: dict[str, list] = {}
    for job in raw_jobs:
        by_source.setdefault(job.get("source", ""), []).append(job)
    interleaved = [
        job
        for group in itertools.zip_longest(*by_source.values())
        for job in group
        if job is not None
    ]
    jobs_to_score = interleaved[:50]
    print(f"   Enviando {len(jobs_to_score)} ofertas al LLM para scoring...")

    # Preparar las ofertas para el prompt
    jobs_text = ""
    for i, job in enumerate(jobs_to_score):
        salary = ""
        if job["salary_min"] or job["salary_max"]:
            salary = f"  Salario: {job['salary_min'] or '?'} - {job['salary_max'] or '?'} EUR"
        jobs_text += (
            f"\n--- Oferta {i + 1} ---\n"
            f"  Título: {job['title']}\n"
            f"  Empresa: {job['company']}\n"
            f"  Ubicación: {job['location']}\n"
            f"  Fuente: {job.get('source', 'N/A')}\n"
            f"  Descripción: {job['description'][:300]}\n"
            f"{salary}\n"
        )

    prompt = f"""Eres un asistente experto en recruiting tech. Analiza estas ofertas de trabajo
y puntúa cada una del 1 al 10 según el encaje con este perfil:

{PROFILE}

Ofertas a analizar:
{jobs_text}

Responde EXCLUSIVAMENTE con un JSON array. Sin texto adicional, sin markdown, solo el JSON.
Cada elemento debe tener exactamente estos campos:
- "index": número de la oferta (empezando en 1)
- "score": puntuación del 1 al 10
- "title": título del puesto
- "company": nombre de la empresa
- "key_stack": lista de tecnologías relevantes mencionadas (máximo 5)
- "reason": una frase corta explicando la puntuación

Ejemplo de formato:
[{{"index": 1, "score": 8, "title": "AI Engineer", "company": "Acme", "key_stack": ["LangChain", "RAG", "Python"], "reason": "Encaje alto por RAG y agentes"}}]
"""

    print("🤖 Analizando ofertas con Claude...")
    response = llm.invoke([HumanMessage(content=prompt)])

    # Parsear la respuesta JSON
    content = response.content.strip()
    # Limpiar posible markdown wrapping
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    try:
        scored = json.loads(content)
    except json.JSONDecodeError:
        print("⚠️  Error parseando respuesta del LLM. Respuesta raw:")
        print(content[:500])
        return {"scored_jobs": []}

    # Enriquecer con la URL original
    for item in scored:
        idx = item.get("index", 0) - 1
        if 0 <= idx < len(jobs_to_score):
            item["url"] = jobs_to_score[idx]["url"]
            item["source"] = jobs_to_score[idx].get("source", "")
            item["salary_min"] = jobs_to_score[idx]["salary_min"]
            item["salary_max"] = jobs_to_score[idx]["salary_max"]

    # Ordenar por score descendente y coger top 5
    scored.sort(key=lambda x: x.get("score", 0), reverse=True)
    top = scored[:10]

    print(f"   Top 10 ofertas puntuadas (mejor: {top[0]['score']}/10)")
    return {"scored_jobs": top}


# ── Nodo 3: send_summary ───────────────────────────────────────────────────


def send_summary(state: JobHunterState) -> dict:
    """Formatea el top 5 y lo envía por Telegram."""
    scored_jobs = state["scored_jobs"]

    if not scored_jobs:
        print("⚠️  No hay ofertas puntuadas para enviar")
        return {"summary_sent": False}

    # Construir mensaje en HTML (más robusto que MarkdownV2 para Telegram)
    lines = ["🤖 <b>Job Matching — Resumen Diario</b>\n"]

    for i, job in enumerate(scored_jobs, 1):
        score = job.get("score", 0)
        stars = "⭐" * min(score, 10)
        stack = ", ".join(job.get("key_stack", []))
        salary = ""
        if job.get("salary_min") or job.get("salary_max"):
            s_min = f"{job['salary_min']:,.0f}" if job.get("salary_min") else "?"
            s_max = f"{job['salary_max']:,.0f}" if job.get("salary_max") else "?"
            salary = f"\n   💰 {s_min} - {s_max} EUR"

        source = job.get("source", "")
        source_tag = f" [{source}]" if source else ""
        lines.append(
            f"<b>{i}. {_escape_html(job.get('title', 'N/A'))}</b>\n"
            f"   🏢 {_escape_html(job.get('company', 'N/A'))}{source_tag}\n"
            f"   {stars} <b>{score}/10</b>{salary}\n"
            f"   🛠 {_escape_html(stack)}\n"
            f"   💬 <i>{_escape_html(job.get('reason', ''))}</i>\n"
            f'   🔗 <a href="{job.get("url", "")}">Ver oferta</a>\n'
        )

    message = "\n".join(lines)

    # Enviar por Telegram o imprimir si no hay credenciales
    telegram_sent = False
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        try:
            _send_telegram(message)
            print("📨 Resumen enviado por Telegram")
            telegram_sent = True
        except Exception as e:
            print(f"⚠️  Telegram falló ({e}), mostrando en consola")

    if not telegram_sent:
        print("📋 Resumen (Telegram no configurado, mostrando en consola):\n")
        # Imprimir versión limpia sin escape de markdown
        for i, job in enumerate(scored_jobs, 1):
            score = job.get("score", 0)
            stack = ", ".join(job.get("key_stack", []))
            print(f"  {i}. [{score}/10] {job.get('title')} @ {job.get('company')} [{job.get('source', '')}]")
            print(f"     Stack: {stack}")
            print(f"     Razón: {job.get('reason')}")
            print(f"     URL: {job.get('url', 'N/A')}")
            print()

    return {"summary_sent": True}


def _escape_html(text: str) -> str:
    """Escapa caracteres especiales para Telegram HTML."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _send_telegram(text: str) -> None:
    """Envía un mensaje por Telegram Bot API."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=10)
    if not resp.ok:
        print(f"⚠️  Error Telegram ({resp.status_code}): {resp.text}")
        resp.raise_for_status()


# ── Grafo LangGraph ─────────────────────────────────────────────────────────


def build_graph() -> StateGraph:
    """Construye y compila el grafo del agente."""
    graph = StateGraph(JobHunterState)

    graph.add_node("fetch_jobs", fetch_jobs)
    graph.add_node("score_jobs", score_jobs)
    graph.add_node("send_summary", send_summary)

    graph.set_entry_point("fetch_jobs")
    graph.add_edge("fetch_jobs", "score_jobs")
    graph.add_edge("score_jobs", "send_summary")
    graph.add_edge("send_summary", END)

    return graph.compile()


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    print("=" * 60)
    print("  🏹 Job Matching Agent — LangGraph")
    print("  Buscando ofertas AI/LLM en Barcelona...")
    print("=" * 60)
    print()

    app = build_graph()

    result = app.invoke(
        {
            "raw_jobs": [],
            "scored_jobs": [],
            "summary_sent": False,
        }
    )

    if result["summary_sent"]:
        print("\n✅ Pipeline completado con éxito")
    else:
        print("\n❌ Pipeline completado pero no se pudo enviar resumen")


if __name__ == "__main__":
    main()
