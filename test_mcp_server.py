"""Async-тести MCP-сервера: виклики йдуть через API FastMCP (list_tools / call_tool / resources / prompts)."""
import json

from mcp_server import mcp


async def call(name: str, args: dict) -> dict:
    """Викликає tool так, як це робить MCP-клієнт, і розбирає JSON з першого блоку."""
    result = await mcp.call_tool(name, args)
    blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(blocks[0].text)


async def test_all_tools_registered():
    names = {t.name for t in await mcp.list_tools()}
    assert names == {"get_stock_price", "get_company_fundamentals", "calculate_portfolio_allocation",
                     "get_client_portfolio", "place_order"}


async def test_stock_price_known_and_unknown_ticker():
    assert (await call("get_stock_price", {"ticker": "aapl"}))["price"] == 150.0
    assert "error" in await call("get_stock_price", {"ticker": "NVDA"})
    assert "error" in await call("get_stock_price", {"ticker": "АПЛ"})   # кирилиця не проходить валідацію


async def test_allocation_validates_weights():
    ok = await call("calculate_portfolio_allocation",
                    {"budget_usd": 1000, "weights": {"AAPL": 0.6, "MSFT": 0.4}, "prices": {"AAPL": 150, "MSFT": 300}})
    assert ok["allocation"] == {"AAPL": 4, "MSFT": 1} and ok["remaining_budget"] == 100.0
    bad = await call("calculate_portfolio_allocation",
                     {"budget_usd": 1000, "weights": {"AAPL": 0.7, "MSFT": 0.7}, "prices": {"AAPL": 150, "MSFT": 300}})
    assert "error" in bad


async def test_client_portfolio_never_returns_pii():
    data = await call("get_client_portfolio", {"client_id": "C-100"})
    assert data["holdings"] == {"AAPL": 10, "MSFT": 2}
    assert not {"email", "phone", "iban"} & set(data)


async def test_place_order_business_rules():
    ok = await call("place_order", {"client_id": "C-100", "ticker": "AAPL", "side": "buy", "quantity": 2})
    assert ok["status"] == "filled" and ok["total_usd"] == 300.0
    over_limit = await call("place_order", {"client_id": "C-100", "ticker": "TSLA", "side": "buy", "quantity": 10})
    assert "ліміт" in over_limit["error"]
    no_cash = await call("place_order", {"client_id": "C-200", "ticker": "MSFT", "side": "buy", "quantity": 4})
    assert "коштів" in no_cash["error"]


async def test_resources_available():
    uris = {str(r.uri) for r in await mcp.list_resources()}
    assert {"market://tickers", "policy://trading-limits"} <= uris
    contents = await mcp.read_resource("policy://trading-limits")
    assert json.loads(list(contents)[0].content)["max_order_usd"] == 5000


async def test_client_reply_prompt():
    assert "client_reply" in [p.name for p in await mcp.list_prompts()]
    prompt = await mcp.get_prompt("client_reply", {"client_name": "Олена", "topic": "ціна AAPL", "tone": "concise"})
    text = prompt.messages[0].content.text
    assert "Олена" in text and "стисло" in text
