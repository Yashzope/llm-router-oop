from llm_router.exceptions import BudgetExceededError, InvalidConfigError
from llm_router.models import LLMResponse


class CostTracker:
    def __init__(self, budget_usd: float):
        if budget_usd < 0:
            raise InvalidConfigError("budget_usd cannot be negative")
        self.budget_usd = budget_usd
        self.total_spent = 0.0
        self.records: list[LLMResponse] = []
        self._session_start_spent = 0.0
        self._session_start_count = 0

    @property
    def remaining(self) -> float:
        return round(max(0.0, self.budget_usd - self.total_spent), 6)

    def check_budget(self, estimated_cost: float) -> None:
        if estimated_cost > self.remaining:
            raise BudgetExceededError(
                requested=estimated_cost,
                remaining=self.remaining,
            )

    def record(self, response: LLMResponse) -> None:
        self.total_spent = round(self.total_spent + response.cost_usd, 6)
        self.records.append(response)

    def __enter__(self):
        self._session_start_spent = self.total_spent
        self._session_start_count = len(self.records)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        session_spent = round(self.total_spent - self._session_start_spent, 6)
        session_calls = len(self.records) - self._session_start_count
        if exc_type is not None:
            print(
                f"[SESSION END - {exc_type.__name__}] calls={session_calls} "
                f"| spent=${session_spent:.6f} | remaining=${self.remaining:.6f}"
            )
        else:
            print(
                f"[SESSION END] calls={session_calls} "
                f"| spent=${session_spent:.6f} | remaining=${self.remaining:.6f}"
            )
        return False

    def __str__(self) -> str:
        return (
            f"CostTracker: spent ${self.total_spent:.6f} / ${self.budget_usd:.4f} "
            f"({len(self.records)} calls)"
        )

    def __repr__(self) -> str:
        return f"CostTracker(budget_usd={self.budget_usd})"