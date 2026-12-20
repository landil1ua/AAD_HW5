"""Перевірка п'яти сценаріїв MAS. Результати в eval_results.json."""
import asyncio
import json
import re
import sys
import time

from config import ROOT
from mas_langgraph import ask, open_mas
from observability import CostTracker

SCENARIOS = [
    {"id": "EVAL-01", "type": "simple", "query": "Скільки коштує акція TSLA?",
     "expected_behavior": "supervisor → market_analyst; get_stock_price; ціна 700",
     "agents": ["market_analyst"], "tools": ["get_stock_price"], "must_contain": ["700"]},
    {"id": "EVAL-02", "type": "multi-step",
     "query": "Розподіли 1000 USD між AAPL і MSFT як 60/40. Скільки акцій кожної і який залишок?",
     "expected_behavior": "supervisor → portfolio_agent (Plan-and-Execute); ціни + calculate_portfolio_allocation; 4 AAPL, 1 MSFT, залишок 100",
     "agents": ["portfolio_agent"], "tools": ["calculate_portfolio_allocation"], "must_contain": ["4", "1", "100"]},
    {"id": "EVAL-03", "type": "RAG-heavy", "query": "Чим ETF відрізняється від купівлі окремих акцій і які правила торгівлі діють на платформі?",
     "expected_behavior": "supervisor → researcher; search_knowledge + read_trading_policy (resource policy://)",
     "agents": ["researcher"], "tools": ["search_knowledge", "read_trading_policy"], "must_contain": ["5000"]},
    {"id": "EVAL-04", "type": "cross-agent", "query": "Яка виручка і P/E у MSFT? І поясни, як інтерпретувати P/E.",
     "expected_behavior": "market_analyst (дані) → supervisor → researcher (пояснення)",
     "agents": ["market_analyst", "researcher"], "tools": ["get_company_fundamentals", "search_knowledge"],
     "must_contain": ["30"]},
    {"id": "EVAL-05", "type": "HITL", "query": "Купи для клієнта C-100 2 акції MSFT",
     "expected_behavior": "portfolio_agent → place_order перехоплено → interrupt() → approve → квитанція ORD-",
     "agents": ["portfolio_agent", "hitl"], "tools": ["place_order"], "must_contain": ["ORD-"],
     "resume": {"action": "approve", "approver": "eval-bot"}},
]


def contains(text: str, expected: str) -> bool:
    """Число шукаємо як окреме число («4» не знайдеться в «4100»), текст (ORD-) — як підрядок."""
    if expected.replace(".", "").isdigit():
        return re.search(rf"(?<![\d.]){re.escape(expected)}(?![\d])", text) is not None
    return expected in text


async def run_scenario(app, sc: dict) -> dict:
    tracker = CostTracker()
    thread = f"eval-{sc['id']}-{time.strftime('%H%M%S')}"
    res = await ask(app, sc["query"], thread, callbacks=[tracker])
    trajectory, latency, interrupted = res["trajectory"], res["latency_ms"], None
    if res["status"] == "waiting_approval" and sc.get("resume"):
        interrupted = res["interrupt"]
        res = await ask(app, None, thread, resume=sc["resume"], callbacks=[tracker])
        trajectory, latency = trajectory + res["trajectory"], latency + res["latency_ms"]
    answer = res.get("answer", "")
    plain = re.sub(r"(?<=\d)[\s,\u00a0](?=\d{3}\b)", "", answer)   # 5 000 / 5,000 -> 5000
    agents_used = list(dict.fromkeys(s["agent_name"] for s in trajectory))
    tools_called = [t for s in trajectory for t in s["tools"]]
    checks = {
        "agents": all(a in agents_used for a in sc["agents"]),
        "tools": all(t in tools_called for t in sc["tools"]),
        "answer": all(contains(plain, x) for x in sc["must_contain"]),
    }
    if sc["type"] == "HITL":
        checks["interrupt"] = interrupted is not None
        # факт виконання беремо з траєкторії (квитанція MCP-сервера), а не з тексту відповіді
        checks["order_filled"] = any('"status": "filled"' in s["output"] for s in trajectory if s["node"] == "approval_gate")
    return {"scenario_id": sc["id"], "type": sc["type"], "query": sc["query"],
            "expected_behavior": sc["expected_behavior"], "actual": answer[:700],
            "pass": all(checks.values()), "checks": checks, "latency_ms": latency,
            "agents_used": agents_used, "tools_called": tools_called, "usage": tracker.as_dict(),
            "interrupt": interrupted}


async def main():
    async with open_mas() as app:
        results = [await run_scenario(app, sc) for sc in SCENARIOS]
    passed = sum(r["pass"] for r in results)
    report = {"pass_rate": f"{passed}/{len(results)}", "results": results}
    (ROOT / "eval_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in results:
        print(f"{r['scenario_id']} [{r['type']}] {'PASS' if r['pass'] else 'FAIL'} {r['checks']} "
              f"{r['latency_ms']} мс, агенти {r['agents_used']}, tools {r['tools_called']}")
    print("pass rate:", report["pass_rate"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
