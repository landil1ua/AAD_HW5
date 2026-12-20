"""Мок-дані, схеми, розрахунки та LoopDetector з попередніх ДЗ."""
import json
from decimal import ROUND_DOWN, Decimal
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

# --- Мок-дані (з ДЗ №1) ---
MOCK_STOCK_PRICES = {"AAPL": 150.00, "MSFT": 300.00, "TSLA": 700.00}

MOCK_FUNDAMENTALS = {
    "AAPL": {"revenue": 1_000_000_000, "profit": 200_000_000, "pe_ratio": 25.0},
    "MSFT": {"revenue": 1_500_000_000, "profit": 300_000_000, "pe_ratio": 30.0},
    "TSLA": {"revenue": 2_000_000_000, "profit": 400_000_000, "pe_ratio": 35.0},
}

# Демо-ліміт брокера на вартість одного ордера (з ДЗ №2)
MAX_ORDER_USD = 5_000


# --- Схеми вхідних даних (з ДЗ №1) ---
class TickerInput(BaseModel):
    """Один біржовий тікер латиницею."""

    ticker: str = Field(..., description="Біржовий тікер латиницею, наприклад AAPL.")

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value: str) -> str:
        value = value.strip().upper()
        # isalpha() пропускає й кирилицю, тому додатково перевіряємо isascii()
        if not (value.isascii() and value.isalpha() and 1 <= len(value) <= 5):
            raise ValueError("Тікер — від 1 до 5 латинських літер (наприклад, AAPL).")
        return value


class AllocationInput(BaseModel):
    """Бюджет, ваги й ціни для розрахунку портфеля."""

    budget_usd: float = Field(..., gt=0, description="Бюджет у USD (> 0).")
    weights: Dict[str, float] = Field(..., description="Ваги тікерів, сума = 1.0.")
    prices: Dict[str, float] = Field(..., description="Ціни тікерів у USD.")

    @field_validator("weights", "prices")
    @classmethod
    def normalize_keys(cls, mapping: Dict[str, float]) -> Dict[str, float]:
        if not mapping:
            raise ValueError("Словник не може бути порожнім.")
        return {k.strip().upper(): v for k, v in mapping.items()}

    @model_validator(mode="after")
    def check_portfolio(self) -> "AllocationInput":
        weight_tickers = set(self.weights)
        price_tickers = set(self.prices)

        # перевірка на пропущені ціни
        missing_prices = sorted(weight_tickers - price_tickers)
        if missing_prices:
            raise ValueError(f"Немає цін для тікерів: {', '.join(missing_prices)}.")

        # Перевірка значень
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:  # допуск лише на похибку float
            raise ValueError("Сума ваг повинна дорівнювати 1.0.")
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("Ваги не можуть бути від'ємними.")
        if any(p <= 0 for p in self.prices.values()):
            raise ValueError("Ціни мають бути додатними.")
        return self


class OrderInput(TickerInput):
    """Ордер на купівлю/продаж (ризикова дія — лише через HITL)."""

    side: Literal["buy", "sell"] = Field(..., description="buy — купити, sell — продати.")
    quantity: int = Field(..., gt=0, le=1000, description="Кількість цілих акцій (1–1000).")

    @model_validator(mode="after")
    def check_limit(self) -> "OrderInput":
        price = MOCK_STOCK_PRICES.get(self.ticker)
        if price is None:
            raise ValueError(f"Тікер {self.ticker} недоступний для торгівлі (немає котирування).")
        if price * self.quantity > MAX_ORDER_USD:
            raise ValueError(
                f"Вартість ордера {price * self.quantity:.2f} USD перевищує ліміт {MAX_ORDER_USD} USD."
            )
        return self


# --- Розрахунки (з ДЗ №1) ---
def stock_price(ticker: str) -> dict:
    """Ціна акції або None, якщо тікера немає в довіднику."""
    price = MOCK_STOCK_PRICES.get(ticker)
    return {"ticker": ticker, "price": price, "currency": "USD" if price else None}


def company_fundamentals(ticker: str) -> dict:
    """Виручка, прибуток і P/E або None для невідомого тікера."""
    data = MOCK_FUNDAMENTALS.get(ticker) or {"revenue": None, "profit": None, "pe_ratio": None}
    return {"ticker": ticker, **data}


def portfolio_allocation(budget_usd: float, weights: Dict[str, float], prices: Dict[str, float]) -> dict:
    """Кількість цілих акцій під бюджет і ваги. Decimal — щоб 100 * 0.57 не дало 56.999…"""
    budget = Decimal(str(budget_usd))
    allocation, spent = {}, Decimal("0")
    for ticker, weight in weights.items():
        if ticker not in prices:
            allocation[ticker] = 0          # без ціни купити не можемо
            continue
        price = Decimal(str(prices[ticker]))
        shares = int((budget * Decimal(str(weight)) / price).to_integral_value(rounding=ROUND_DOWN))
        allocation[ticker] = shares
        spent += shares * price
    return {"allocation": allocation, "total_spent": float(round(spent, 2)),
            "remaining_budget": float(round(budget - spent, 2))}


# --- Захист від зациклення (з ДЗ №1) ---
class LoopDetector:
    """Той самий tool з тими самими аргументами max_repeats разів поспіль = зациклення."""

    def __init__(self, max_repeats: int = 3) -> None:
        self.max_repeats = max_repeats

    def check(self, history: List[Tuple[str, str]], tool_calls: List[dict]) -> Tuple[bool, List[Tuple[str, str]]]:
        """Додає виклики до історії; повертає (чи_зациклення, нова_історія)."""
        history = list(history)
        for call in tool_calls:
            signature = (call.get("name", ""), json.dumps(call.get("args", {}), sort_keys=True, ensure_ascii=False))
            history.append(signature)
            recent = history[-self.max_repeats:]
            if len(recent) == self.max_repeats and all(s == signature for s in recent):
                return True, history
        return False, history


PortfolioTool = Literal["get_stock_price", "get_company_fundamentals", "calculate_portfolio_allocation",
                        "get_client_portfolio", "place_order"]


class PlanStep(BaseModel):
    """Контракт одного кроку між planner і executor: інструмент і відомі на старті параметри."""

    description: str = Field(description="Короткий опис кроку (1 речення).")
    tool: PortfolioTool | None = Field(
        default=None,
        description="Назва інструмента для цього кроку або None, якщо виклик не потрібен.",
    )
    args: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Початкові параметри (ticker, budget, weights, client_id, side, quantity). "
            "Результати попередніх кроків (наприклад, котирування) сюди не підставляй."
        ),
    )


class Plan(BaseModel):
    """Послідовність кроків для виконання запиту інвестора."""

    goal: str = Field(description="Мета плану одним реченням.")
    steps: list[PlanStep] = Field(
        min_length=1,
        description="Упорядковані кроки: один крок — один інструмент. Фінальний підсумок не включай.",
    )

    @field_validator("steps")
    @classmethod
    def _drop_empty_steps(cls, value: list[PlanStep]) -> list[PlanStep]:
        non_empty = [step for step in value if step.description.strip()]
        if not non_empty:
            raise ValueError("Потрібен принаймні один змістовний крок.")
        return non_empty


class ReplanDecision(BaseModel):
    """Рішення після виконання кроку: продовжити, перепланувати чи завершити."""

    reasoning: str = Field(description="Коротке обґрунтування рішення (1–2 речення).")
    action: Literal["continue", "replan", "finish"] = Field(
        description="continue — пропустити невдалий крок і йти далі за планом; replan — оновити решту кроків; finish — продовжувати немає сенсу."
    )
    updated_steps: list[PlanStep] | None = Field(
        default=None,
        description="Нові кроки лише для action='replan'.",
    )

    @model_validator(mode="after")
    def _validate_replan_payload(self) -> "ReplanDecision":
        if self.action == "replan" and not self.updated_steps:
            raise ValueError("Для action='replan' необхідно передати непорожній updated_steps.")
        return self
