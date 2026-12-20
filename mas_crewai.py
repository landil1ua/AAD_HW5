"""Версія помічника інвестора на CrewAI з підключенням MCP."""
import json
import logging
import os
import sys
import time

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from crewai_tools import MCPServerAdapter
from mcp import StdioServerParameters

from config import MCP_SERVER_PATH, OPENROUTER_BASE_URL, OUTPUT_DIR
from guardrails import input_guardrail, output_guardrail
from knowledge import get_vectorstore

logging.getLogger("crewai").setLevel(logging.ERROR)   # приглушуємо попередження про приблизний підрахунок токенів

# CrewAI працює з OpenAI-сумісним API напряму (без litellm): префікс openai/ + base_url OpenRouter
llm = LLM(model="openai/" + os.getenv("LLM_MODEL", "deepseek/deepseek-v4-flash"),
          base_url=OPENROUTER_BASE_URL, api_key=os.getenv("OPENROUTER_API_KEY"), temperature=0)

retriever = get_vectorstore().as_retriever(search_kwargs={"k": 3})


@tool("search_knowledge")
def search_knowledge(query: str) -> str:
    """Пошук у базі знань інвестора: терміни й правила (P/E, диверсифікація, ETF, ризики, податки)."""
    return "\n---\n".join(f"[{d.metadata.get('source')}] {d.page_content}" for d in retriever.invoke(query))


def build_crew(mcp_tools: dict) -> Crew:
    market = Agent(role="Market Analyst", goal="Дати точні ціни й показники компаній лише з інструментів",
                   backstory="Аналітик ринку. Не вигадує чисел і не пояснює терміни.",
                   tools=[mcp_tools["get_stock_price"], mcp_tools["get_company_fundamentals"]],
                   llm=llm, allow_delegation=False, verbose=False)
    researcher = Agent(role="Researcher", goal="Пояснювати терміни й правила лише за базою знань, з джерелом",
                       backstory="Довідник інвестора, відповідає на основі знайдених фрагментів.",
                       tools=[search_knowledge], llm=llm, allow_delegation=False, verbose=False)
    portfolio = Agent(role="Portfolio Agent", goal="Розраховувати розподіл бюджету між акціями інструментами",
                      backstory="Рахує кількість акцій і залишок лише через calculate_portfolio_allocation.",
                      tools=[mcp_tools["get_stock_price"], mcp_tools["calculate_portfolio_allocation"],
                             mcp_tools["get_client_portfolio"]],
                      llm=llm, allow_delegation=False, verbose=False)
    manager = Agent(role="Supervisor", goal="Визначити, кому з команди передати запит, і повернути цілісну відповідь",
                    backstory="Координатор помічника інвестора. Сам інструментів не має, лише делегує.",
                    llm=llm, allow_delegation=True, verbose=False)
    task = Task(description="Оброби запит інвестора: {query}\nДелегуй потрібним спеціалістам і поверни відповідь українською.",
                expected_output="Коротка відповідь українською з точними числами з інструментів.")
    return Crew(agents=[market, researcher, portfolio], tasks=[task], process=Process.hierarchical,
                manager_agent=manager, verbose=False)


QUERIES = [
    "Скільки зараз коштує акція MSFT і який у неї P/E?",
    "Що таке диверсифікація і навіщо вона інвестору?",
    "Розподіли 1500 USD між AAPL і MSFT як 60/40. Скільки акцій кожної і який залишок?",
]


def main():
    params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)])
    results = []
    with MCPServerAdapter(params, "get_stock_price", "get_company_fundamentals", "calculate_portfolio_allocation",
                          "get_client_portfolio") as tools:
        mcp_tools = {t.name: t for t in tools}
        for query in QUERIES:
            safe, text = input_guardrail(query)          # ті самі guardrails, що й у LangGraph
            if not safe:
                results.append({"query": query, "answer": f"Заблоковано: {text}"})
                continue
            crew = build_crew(mcp_tools)
            t0 = time.perf_counter()
            before = llm.get_token_usage_summary().model_dump()   # лічильник LLM накопичувальний
            output = crew.kickoff(inputs={"query": query})
            answer, _ = output_guardrail(str(output.raw))
            after = llm.get_token_usage_summary().model_dump()
            usage = {k: after[k] - before.get(k, 0) for k in after if isinstance(after[k], int)}
            results.append({"query": query, "answer": answer, "latency_ms": round((time.perf_counter() - t0) * 1000),
                            "usage": usage})
            print(f"\n[{query}]\n{answer[:500]}\nlatency={results[-1]['latency_ms']} мс, usage={usage}")
    (OUTPUT_DIR / "crewai_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
