"""Трейсинг LangSmith, облік токенів і вартості."""
import asyncio
import json
import os
import sys
import time
import warnings

from langchain_core.callbacks import BaseCallbackHandler

from config import OUTPUT_DIR


def tracing_status() -> dict:
    """Чи ввімкнено трейсинг і куди йдуть трейси."""
    return {"enabled": os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY")),
            "project": os.getenv("LANGSMITH_PROJECT"), "endpoint": os.getenv("LANGSMITH_ENDPOINT")}


class CostTracker(BaseCallbackHandler):
    """Сумує токени й вартість усіх викликів LLM. OpenRouter повертає cost у token_usage."""

    def __init__(self):
        self.calls = self.input_tokens = self.output_tokens = 0
        self.cost_usd = 0.0

    def on_llm_end(self, response, **kwargs):
        for generations in response.generations:
            for gen in generations:
                msg = getattr(gen, "message", None)
                usage = (getattr(msg, "response_metadata", None) or {}).get("token_usage") or {}
                self.calls += 1
                self.input_tokens += usage.get("prompt_tokens", 0)
                self.output_tokens += usage.get("completion_tokens", 0)
                self.cost_usd += usage.get("cost", 0.0) or 0.0

    def as_dict(self) -> dict:
        return {"llm_calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens, "cost_usd": round(self.cost_usd, 6)}


def export_last_trace(run_name: str = "investor_mas", path=OUTPUT_DIR / "langsmith_trace.json") -> dict | None:
    """Завантажує останній трейс з LangSmith і зберігає дерево span'ів (назва, тип, час, токени)."""
    from langsmith import Client

    warnings.filterwarnings("ignore", message=".*deprecated.*")   # list_runs працює, нове API ще в бета

    client = Client()
    project = os.getenv("LANGSMITH_PROJECT")
    roots = list(client.list_runs(project_name=project, is_root=True, filter=f'eq(name, "{run_name}")', limit=1))
    if not roots:
        return None
    root = roots[0]
    runs = list(client.list_runs(project_name=project, trace_id=root.trace_id))
    by_parent: dict = {}
    for r in runs:
        by_parent.setdefault(str(r.parent_run_id) if r.parent_run_id else None, []).append(r)

    def node(r) -> dict:
        latency = (r.end_time - r.start_time).total_seconds() if r.end_time and r.start_time else None
        children = sorted(by_parent.get(str(r.id), []), key=lambda c: c.start_time)
        return {"name": r.name, "run_type": r.run_type, "latency_s": round(latency, 3) if latency else None,
                "total_tokens": r.total_tokens or None, "error": r.error, "children": [node(c) for c in children]}

    tree = {"trace_url": f"{client.get_run_url(run=root, project_name=project)}", "trace": node(root)}
    path.write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")
    return tree


async def _demo():
    from mas_langgraph import ask, open_mas

    print("Трейсинг:", tracing_status())
    tracker = CostTracker()
    async with open_mas() as app:
        res = await ask(app, "Порівняй P/E компаній AAPL і MSFT і поясни, що означає P/E.",
                        f"trace-{time.strftime('%H%M%S')}", callbacks=[tracker])
    print("Відповідь:", res["answer"][:300])
    print("Токени й вартість:", tracker.as_dict())
    time.sleep(10)   # LangSmith приймає span'и асинхронно — даємо їм долетіти
    tree = export_last_trace()
    print("Трейс:", tree["trace_url"] if tree else "не знайдено")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(_demo())
