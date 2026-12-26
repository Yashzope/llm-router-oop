from llm_router.exceptions import BudgetExceededError
from llm_router.models import LLMRequest
from llm_router.providers import OpenAIProvider
from llm_router.tracker import CostTracker

provider = OpenAIProvider("gpt-4o-mini", "sk-proj-9876", 0.005)
req = LLMRequest(prompt="Explain context managers clearly", max_tokens=50)

with CostTracker(budget_usd=0.0005) as tracker:
    resp = provider.generate(req)
    tracker.check_budget(resp.cost_usd)
    tracker.record(resp)
    print("print(tracker) ->", tracker)
    print("repr(tracker)  ->", repr(tracker))

print("After with block, remaining:", tracker.remaining)

try:
    with tracker:
        tracker.check_budget(0.01)
except BudgetExceededError as err:
    print("Caught outside with:", err)
    