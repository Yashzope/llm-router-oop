from dataclasses import FrozenInstanceError
from llm_router.exceptions import BudgetExceededError, RouterError
from llm_router.models import LLMRequest, LLMResponse

req1 = LLMRequest(prompt="Explain OOP in one line")
req2 = LLMRequest(prompt="Explain OOP in one line")
print("repr:", req1)
print("req1 == req2:", req1 == req2)
print("req1 is req2:", req1 is req2)
print("hash:", hash(req1))

try:
    req1.prompt = "Modified"
except FrozenInstanceError as err:
    print("Blocked mutation:", type(err).__name__, "->", err)

resp = LLMResponse(
    "openai", "gpt-4o-mini", "Objects bundle data and behavior.", 6, 7, 0.0001
)
print("total_tokens:", resp.total_tokens)

try:
    LLMRequest(prompt="   ")
except RouterError as err:
    print("Caught base error:", type(err).__name__, "->", err)

try:
    raise BudgetExceededError(requested=0.50, remaining=0.10)
except BudgetExceededError as err:
    print("Over by:", round(err.requested - err.remaining, 2))