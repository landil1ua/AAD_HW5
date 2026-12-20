"""MCP-сервер помічника інвестора (FastMCP, stdio)."""
import json
import uuid
from datetime import datetime, timezone

from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError

from tools_legacy import (
    MAX_ORDER_USD,
    MOCK_STOCK_PRICES,
    AllocationInput,
    OrderInput,
    TickerInput,
    company_fundamentals,
    portfolio_allocation,
    stock_price,
)

mcp = FastMCP(name="investor", instructions="Дані ринку, портфелі клієнтів і ордери (демо, мок-дані).",
              log_level="WARNING")

# Вигадані клієнти. Поля email / phone / iban — PII, назовні їх не віддаємо.
CLIENTS = {
    "C-100": {"name": "Олена Коваль", "risk_profile": "moderate", "cash_usd": 4200.0,
              "holdings": {"AAPL": 10, "MSFT": 2},
              "email": "olena.koval@example.com", "phone": "+380671234567",
              "iban": "UA213223130000026007233566001"},
    "C-200": {"name": "Петро Іваненко", "risk_profile": "aggressive", "cash_usd": 900.0,
              "holdings": {"TSLA": 3},
              "email": "p.ivanenko@example.com", "phone": "+380509876543",
              "iban": "UA903052992990004149123456789"},
}
PII_FIELDS = {"email", "phone", "iban"}


def _errors(e: ValidationError) -> str:
    """Помилки Pydantic одним рядком, без технічних префіксів."""
    return "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())


def _dump(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


# Бізнес-логіка
def get_stock_price_payload(ticker: str) -> dict:
    """Ціна акції. Невалідний тікер або тікер поза довідником → {"error": ...}."""
    try:
        ticker = TickerInput(ticker=ticker).ticker
    except ValidationError as e:
        return {"error": _errors(e)}
    data = stock_price(ticker)
    if data['price'] is None:
        return {"error": f"Тікер '{ticker}' не знайдено. Доступні: {sorted(MOCK_STOCK_PRICES)}"}
    return data


def get_company_fundamentals_payload(ticker: str) -> dict:
    """Виручка, прибуток, P/E. Невідомий тікер → {"error": ...}."""
    try:
        ticker = TickerInput(ticker=ticker).ticker
    except ValidationError as e:
        return {"error": _errors(e)}
    data = company_fundamentals(ticker)
    if data['pe_ratio'] is None:
        return {'error': f'Показників для {ticker} не знайдено'}
    return data


def calculate_portfolio_allocation_payload(budget_usd: float, weights: dict, prices: dict) -> dict:
    """Кількість цілих акцій під бюджет і ваги (валідація через AllocationInput)."""
    try:
        values = AllocationInput(budget_usd=budget_usd, weights=weights, prices=prices)
    except ValidationError as e:
        return {"error": _errors(e)}
    return portfolio_allocation(values.budget_usd, values.weights, values.prices)


def get_client_portfolio_payload(client_id: str) -> dict:
    """Портфель клієнта БЕЗ полів PII_FIELDS + вартість позицій (holdings_value_usd)."""
    cl_id = client_id.strip().upper()
    client = CLIENTS.get(cl_id)
    if client is None:
        return {"error": f"Клієнта {client_id} не знайдено"}
    safe_values = {k: v for k, v in client.items() if k not in PII_FIELDS}
    value = sum(MOCK_STOCK_PRICES.get(t, 0) * q for t, q in client['holdings'].items())
    return {'client_id': cl_id, **safe_values, 'holdings_value_usd': round(value, 2)}


def place_order_payload(client_id: str, ticker: str, side: str, quantity: int) -> dict:
    """РИЗИКОВА ДІЯ. Перевірки: клієнт існує, OrderInput, вистачає коштів (buy) / акцій (sell). Квитанція зі status="filled"."""
    cl_id = client_id.strip().upper()
    client = CLIENTS.get(cl_id)
    if client is None:
        return {"error": f"Клієнта {cl_id} не знайдено"}
    try:
        order = OrderInput(ticker=ticker, side=side, quantity=quantity)
    except ValueError as e:
        return {"error": _errors(e)}

    total = MOCK_STOCK_PRICES[order.ticker] * order.quantity
    if order.side == 'buy' and total > client['cash_usd']:
        return {"error": f"Недостатньо коштів: потрібно {total:.2f} USD, доступно {client['cash_usd']:.2f} USD."}
    if order.side == "sell" and client["holdings"].get(order.ticker, 0) < order.quantity:
        return {"error": f"У клієнта немає {order.quantity} акцій {order.ticker} для продажу."}

    return {"order_id": f"ORD-{uuid.uuid4().hex[:8]}", "client_id": cl_id,
            "ticker": order.ticker, "side": order.side, "quantity": order.quantity,
            "price": MOCK_STOCK_PRICES[order.ticker], "total_usd": round(total, 2),
            "status": "filled", "executed_at": datetime.now(timezone.utc).isoformat()}

# --- MCP tools
@mcp.tool()
def get_stock_price(ticker: str) -> str:
    """Поточна ціна однієї акції в USD.

    Args:
        ticker: Біржовий тікер латиницею (AAPL, MSFT, TSLA).
    """
    try:
        return _dump(get_stock_price_payload(ticker))
    except Exception as e:
        return _dump({"error": f"Внутрішня помилка: {type(e).__name__}"})


@mcp.tool()
def get_company_fundamentals(ticker: str) -> str:
    """
    Виручка, чистий прибуток та PE компанії. Не ціни акції.

    Args:
        ticker: Біржовий тікер латиною
    """
    try:
        return _dump(get_company_fundamentals_payload(ticker))
    except Exception as e:
        return _dump({"error": f"Внутрішня помилка: {type(e).__name__}"})


@mcp.tool()
def calculate_portfolio_allocation(budget_usd: float, weights: dict[str, float], prices: dict[str, float]) -> str:
    """Скільки ЦІЛИХ акцій купити під бюджет і ваги. Викликати після отримання цін.

    Args:
        budget_usd: Бюджет у USD (> 0).
        weights: Ваги тікерів, сума = 1.0, наприклад {"AAPL": 0.6, "MSFT": 0.4}.
        prices: Ціни тікерів у USD, наприклад {"AAPL": 150, "MSFT": 300}.
    """
    try:
        return _dump(calculate_portfolio_allocation_payload(budget_usd, weights, prices))
    except Exception as e:
        return _dump({"error": f"Внутрішня помилка: {type(e).__name__}"})


@mcp.tool()
def get_client_portfolio(client_id: str) -> str:
    """Портфель клієнта: позиції, вільні кошти, профіль ризику. Контактів і рахунків не повертає.

    Args:
        client_id: Ідентифікатор клієнта у форматі C-XXX.
    """
    try:
        return _dump(get_client_portfolio_payload(client_id))
    except Exception as e:
        return _dump({"error": f"Внутрішня помилка: {type(e).__name__}"})


@mcp.tool()
def place_order(client_id: str, ticker: str, side: str, quantity: int) -> str:
    """РИЗИКОВА ДІЯ: виставляє ринковий ордер від імені клієнта. Потребує підтвердження людини (HITL).

    Args:
        client_id: Ідентифікатор клієнта (C-XXX).
        ticker: Біржовий тікер.
        side: buy | sell.
        quantity: Кількість цілих акцій (1–1000, сума ордера до 5000 USD).
    """
    try:
        return _dump(place_order_payload(client_id, ticker, side, quantity))
    except Exception as e:
        return _dump({"error": f"Внутрішня помилка: {type(e).__name__}"})


# --- Resources і prompt ---
@mcp.resource("market://tickers")
def tickers_resource() -> str:
    """Список доступних для котирувань та торгівлі біржових тікерів"""
    return _dump({'tickers': sorted(MOCK_STOCK_PRICES), 'currency': 'USD', 'note': 'DEMO-котирування'})


@mcp.resource("policy://trading-limits")
def trading_limits_resource() -> str:
    """Правила торгівлі: ліміти ордерів, обов'язкове підтвердження операції, дії що заборонені для виконання"""
    return _dump({
        'max_order_usd': MAX_ORDER_USD,
        'max_quantity': 1000,
        'human_approve_required': ['place_order'],
        'rules': [
            'Ордер виконується тільки після підтвердження оператором',
            'Оператор може змінювати тільки кількість. Зміна клієнта чи тікера - це новий ордер',
            'Заборона розбивати ордер на декілька, щоб обійти встановлені ліміти'
        ]}
    )


TONES = {
    'professional': 'Використовуй діловий тон, коротко, тільки по суті',
    'friendly': 'Використовуй дружній та простий тон, без професійного жаргону',
    'concise': 'Відповідай максимально стисло та по суті, 2-3 речення на відповідь'
}


@mcp.prompt()
def client_reply(client_name: str, topic: str, tone: str = 'professional') -> str:
    """Шаблон відповіді клієнту. Тон (tone): professional | friendly | concise"""
    style = TONES.get(tone, TONES['professional'])
    return (f"{style} клієнту {client_name}. Тема: {topic}. "
            "Не надавай ніяких інвестиційних рекомендацій. Нагадай користувачу, що інвестиції несуть фінансові ризики"
            )


if __name__ == "__main__":
    mcp.run(transport="stdio")
