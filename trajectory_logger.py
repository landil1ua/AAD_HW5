"""Запис траєкторії агентів."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Counter


def log_step(agent: str, node: str, action: str, output: str, tools: list | None = None,
             duration_ms: float | None = None) -> dict:
    """Один запис траєкторії: agent_name, node, action, output, tools, duration_ms, timestamp."""
    step = {
        'agent_name': agent,
        'node': node,
        'action': str(action)[:500],  # обмежуємо довжину рядка, щоб не засмічувати лог
        'output': str(output)[:500],  # обмежуємо довжину рядка, щоб не засмічувати лог
        'tools': tools or [],
        'duration_ms': duration_ms,
        'timestamp': datetime.now(timezone.utc).isoformat()
    }
    return step


class TrajectoryLogger:
    """Збирає записи траєкторії й зберігає їх у trajectory.json."""

    def __init__(self):
        self.steps: list[dict] = []
        self._t0 = time.perf_counter()

    def extend(self, steps: list[dict]) -> None:
        self.steps.extend(steps)

    def agents_used(self) -> list[str]:
        """Повертає список унікальних agent_name, які були в траєкторії. Без урахування supervisor та службових вузлів."""
        service_agents = {"supervisor", "guardrails", "hitl"}
        return list(dict.fromkeys([step['agent_name'] for step in self.steps if step['agent_name'] not in service_agents]))

    def tools_called(self) -> list[str]:
        """Повертає список унікальних назв інструментів, які були викликані в траєкторії."""
        return list([tool for step in self.steps for tool in step.get('tools', [])])

    def summary(self) -> dict:
        """Повертає підсумкову інформацію про траєкторію."""
        return {
            "steps": len(self.steps),
            "agents": self.agents_used(),
            "tools": dict(Counter(self.tools_called())),
            "elapsed_time_s": round((time.perf_counter() - self._t0), 2)
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.steps, ensure_ascii=False, indent=2), encoding="utf-8")
