"""Контракт planner → executor: крок плану — об'єкт з tool і args, а виконання звіряється з ним кодом."""
from mas_langgraph import ReactResult, check_step
from tools_legacy import PlanStep


def test_step_ok_only_when_planned_tool_called_with_planned_args():
    step = PlanStep(description="Ціна AAPL", tool="get_stock_price", args={"ticker": "AAPL"})
    ok = ReactResult(answer="150", observations=[{"tool": "get_stock_price", "args": {"ticker": "aapl"},
                                                  "output": '{"price": 150.0}'}])
    assert check_step(step, ok)[0] == "ok"
    wrong_tool = ReactResult(answer="150", observations=[{"tool": "get_company_fundamentals",
                                                          "args": {"ticker": "AAPL"}, "output": "{}"}])
    assert check_step(step, wrong_tool)[0] == "missing_tool_result"      # текст відповіді фактом не вважається
    error = ReactResult(answer="—", observations=[{"tool": "get_stock_price", "args": {"ticker": "AAPL"},
                                                   "output": '{"error": "not found"}'}])
    assert check_step(step, error)[0] == "tool_error"


def test_order_quantity_from_plan_cannot_be_changed_before_hitl():
    step = PlanStep(description="Ордер", tool="place_order",
                    args={"client_id": "C-100", "ticker": "TSLA", "side": "buy", "quantity": 10})
    changed = ReactResult(answer="", pending={"client_id": "C-100", "ticker": "TSLA", "side": "buy", "quantity": 7})
    assert check_step(step, changed)[0] == "args_mismatch"               # модель «підігнала» кількість під ліміт
    same = ReactResult(answer="", pending={"client_id": "C-100", "ticker": "TSLA", "side": "buy", "quantity": 10})
    assert check_step(step, same)[0] == "ok"
