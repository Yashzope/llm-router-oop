from llm_router.models import LLMRequest
from llm_router.providers import (
    BaseLLMProvider,
    LoggedOpenAIProvider,
    MockProvider,
    OllamaProvider,
)

logged_openai = LoggedOpenAIProvider("gpt-4o-mini", "sk-proj-9876", 0.0005)
ollama_p = OllamaProvider("llama3.2")
mock_p = MockProvider(response_text="Deterministic test reply")

print("MRO:", [cls.__name__ for cls in LoggedOpenAIProvider.__mro__])
print("logged_openai is BaseLLMProvider:", isinstance(logged_openai, BaseLLMProvider))
print("mock_p is BaseLLMProvider:", isinstance(mock_p, BaseLLMProvider))

req = LLMRequest(prompt="Explain duck typing in one line", max_tokens=50)
for provider in [logged_openai, ollama_p, mock_p]:
    resp = provider.generate(req)
    print(resp.provider, "|", resp.text)