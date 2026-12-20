"""Порівняння LangGraph і CrewAI на однакових запитах."""
import asyncio
import json
import sys
import time

from config import OUTPUT_DIR, ROOT
from mas_crewai import QUERIES
from mas_langgraph import ask, open_mas
from observability import CostTracker


def loc(path) -> int:
    """Рядки коду без порожніх і коментарів (docstring'и рахуються — вони теж частина коду)."""
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.strip().startswith("#"))


async def run_langgraph() -> list[dict]:
    rows = []
    async with open_mas() as app:
        for query in QUERIES:
            tracker = CostTracker()
            res = await ask(app, query, f"cmp-{time.strftime('%H%M%S')}-{len(rows)}", callbacks=[tracker])
            rows.append({"query": query, "answer": res["answer"], "latency_ms": res["latency_ms"],
                         "usage": tracker.as_dict(),
                         "agents": list(dict.fromkeys(s["agent_name"] for s in res["trajectory"]))})
    return rows


def main():
    crew = json.loads((OUTPUT_DIR / "crewai_results.json").read_text(encoding="utf-8"))
    graph = asyncio.run(run_langgraph())
    table = []
    for g, c in zip(graph, crew):
        table.append({"query": g["query"],
                      "langgraph": {"latency_ms": g["latency_ms"], "llm_calls": g["usage"]["llm_calls"],
                                    "tokens": g["usage"]["total_tokens"], "cost_usd": g["usage"]["cost_usd"]},
                      "crewai": {"latency_ms": c["latency_ms"], "llm_calls": c["usage"].get("successful_requests"),
                                 "tokens": c["usage"].get("total_tokens")}})
    report = {"loc": {"langgraph": loc(ROOT / "mas_langgraph.py"), "crewai": loc(ROOT / "mas_crewai.py")},
              "per_query": table, "langgraph_answers": graph}
    (OUTPUT_DIR / "framework_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print(f"LOC: LangGraph {report['loc']['langgraph']}, CrewAI {report['loc']['crewai']}\n")
    print("| Запит | LangGraph: час, с / викликів LLM / токенів | CrewAI: час, с / викликів LLM / токенів |")
    print("|---|---|---|")
    for row in table:
        g, c = row["langgraph"], row["crewai"]
        print(f"| {row['query'][:45]}… | {g['latency_ms'] / 1000:.1f} / {g['llm_calls']} / {g['tokens']} "
              f"| {c['latency_ms'] / 1000:.1f} / {c['llm_calls']} / {c['tokens']} |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
