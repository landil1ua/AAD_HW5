"""Підтвердження ордера оператором (approve, reject, edit)."""
from datetime import datetime, timezone

from langgraph.types import interrupt
from pydantic import ValidationError

from tools_legacy import OrderInput

EDITABLE_FIELDS = frozenset({"quantity"})   # інший тікер чи клієнт — це вже новий ордер


def ask_operator(pending: dict, agent_name: str) -> tuple[dict | None, dict]:
    """Зупиняє граф і повертає аргументи ордера та запис рішення."""
    pending_args = dict(pending or {})
    answer = interrupt(
        {
            "message": f"Підтвердьте або відредагуйте заявку на ордер ({agent_name}).",
            "tool": "place_order",
            "args": pending_args,
            "agent_name": agent_name,
            "options": ["approve", "edit", "reject"],
            "editable_fields": sorted(EDITABLE_FIELDS),
        }
    )

    decision_payload = answer if isinstance(answer, dict) else {}
    action = decision_payload.get("action")
    approver = decision_payload.get("approver") or "operator"

    log_entry: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "approver": approver,
        "requested": action,
        "args": pending_args,
    }

    if action == "approve":
        return pending_args, {**log_entry, "decision": "approve"}

    if action == "edit":
        edits = decision_payload.get("args")
        if not isinstance(edits, dict) or not edits:
            reason = "Для edit потрібно передати непорожній словник args."
            return None, {**log_entry, "decision": "reject", "reason": reason}

        disallowed = sorted(set(edits) - EDITABLE_FIELDS)
        if disallowed:
            reason = f"Заборонено змінювати поля: {', '.join(disallowed)}."
            return None, {**log_entry, "decision": "reject", "reason": reason}

        merged_args = {**pending_args, **edits}
        try:
            validated = OrderInput(**merged_args)
        except ValidationError as exc:
            errors = "; ".join(
                str(err.get("msg", "")).removeprefix("Value error, ")
                for err in exc.errors()
            )
            reason = f"Невалідні аргументи після редагування: {errors or 'помилка валідації'}"
            return None, {**log_entry, "decision": "reject", "reason": reason}

        normalized_args = {**merged_args, **validated.model_dump()}
        return normalized_args, {**log_entry, "decision": "edit", "edits": edits}

    reason = (
        decision_payload.get("reason")
        if action == "reject" and decision_payload.get("reason")
        else (
            "Оператор відхилив ордер."
            if action == "reject"
            else f"Некоректна або незрозуміла відповідь оператора: {action!r}"
        )
    )
    return None, {**log_entry, "decision": "reject", "reason": reason}


if __name__ == "__main__":
    import asyncio
    import json
    import sys

    from mas_langgraph import ask, open_mas

    async def demo():
        query = "Купи для клієнта C-100 4 акції AAPL"
        scenarios = [
            ("approve", {"action": "approve", "approver": "op_01"}),
            ("reject", {"action": "reject", "approver": "op_01", "reason": "клієнт не підтвердив телефоном"}),
            ("edit", {"action": "edit", "approver": "op_01", "args": {"quantity": 2}}),
            ("edit-forbidden", {"action": "edit", "approver": "op_01", "args": {"ticker": "TSLA"}}),
        ]
        async with open_mas() as app:
            for name, decision in scenarios:
                thread = f"hitl-{name}-{datetime.now():%H%M%S}"
                first = await ask(app, query, thread)
                print(f"\n=== {name}: пауза = {first['status']}")
                print("Оператор бачить:", json.dumps(first.get("interrupt"), ensure_ascii=False))
                if first["status"] != "waiting_approval":
                    continue
                final = await ask(app, None, thread, resume=decision)
                print("Рішення:", decision)
                print("Відповідь:", final["answer"])

    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(demo())
