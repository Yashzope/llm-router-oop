from typing import Optional
from llm_router.exceptions import InvalidConfigError, RouterError
from llm_router.models import LLMRequest, LLMResponse
from llm_router.providers import BaseLLMProvider
from llm_router.tracker import CostTracker


class LLMRouter:
    def __init__(self, providers: list, tracker: Optional[CostTracker] = None):
        if not providers:
            raise InvalidConfigError("LLMRouter requires at least one provider")
        self.providers = list(providers)
        self.tracker = tracker if tracker is not None else CostTracker(budget_usd=1.0)

    def _estimate_cost(self, provider, req: LLMRequest) -> float:
        rate = getattr(provider, "cost_per_1k_tokens", 0.0)
        if rate == 0.0:
            return 0.0
        tokens = BaseLLMProvider.estimate_tokens(req.prompt) + req.max_tokens
        return round((tokens / 1000) * rate, 6)

    def generate(self, req: LLMRequest) -> LLMResponse:
        last_error = None
        for provider in self.providers:
            estimated = self._estimate_cost(provider, req)
            self.tracker.check_budget(estimated)
            try:
                response = provider.generate(req)
            except RouterError:
                raise
            except Exception as err:
                last_error = err
                print(
                    f"[FALLBACK] {provider.provider_name} failed ({err}); trying next..."
                )
                continue
            self.tracker.record(response)
            return response
        raise RouterError(
            f"All providers failed. Last error: {last_error}"
        ) from last_error

    def __call__(self, req: LLMRequest) -> LLMResponse:
        return self.generate(req)

    def __len__(self) -> int:
        return len(self.providers)

    def __str__(self) -> str:
        names = ", ".join(p.provider_name for p in self.providers)
        return f"LLMRouter(providers=[{names}], remaining=${self.tracker.remaining:.4f})"

    def __repr__(self) -> str:
        return (
            f"LLMRouter(num_providers={len(self.providers)}, "
            f"budget_usd={self.tracker.budget_usd})"
        )
    