from llm_router.exceptions import BudgetExceededError
from llm_router.models import LLMRequest
from llm_router.providers import LoggedOpenAIProvider, OllamaProvider
from llm_router.router import LLMRouter
from llm_router.tracker import CostTracker


class FailingProvider:
    provider_name = "flaky-api"
    model = "flaky-1"

    def generate(self, req: LLMRequest):
        raise RuntimeError("429 Rate limit")


flaky = FailingProvider()
openai_p = LoggedOpenAIProvider("gpt-4o-mini", "sk-proj-9876", 0.0005)
ollama_p = OllamaProvider("llama3.2")

tracker = CostTracker(budget_usd=0.001)
router = LLMRouter(providers=[flaky, openai_p, ollama_p], tracker=tracker)

print("Providers loaded:", len(router))
print("str  ->", router)
print("repr ->", repr(router))

req = LLMRequest(prompt="Explain composition over inheritance", max_tokens=40)

with tracker:
    resp = router(req)
    print("Served by:", resp.provider, "| cost:", resp.cost_usd)

expensive_req = LLMRequest(prompt="Write a long essay", max_tokens=5000)
try:
    with tracker:
        router(expensive_req)
except BudgetExceededError as err:
    print("Blocked before calling LLM:", err)