from llm_router.models import LLMRequest
from llm_router.providers import (
    AnthropicProvider,
    BaseLLMProvider,
    OllamaProvider,
    OpenAIProvider,
)

openai_p = OpenAIProvider.from_config(
    {"model": "gpt-4o-mini", "api_key": "sk-proj-9876", "cost_per_1k_tokens": 0.0005}
)
anthropic_p = AnthropicProvider.from_config(
    {"model": "claude-sonnet", "api_key": "sk-ant-4321", "cost_per_1k_tokens": 0.003}
)
ollama_p = OllamaProvider.from_config({"model": "llama3.2"})

print("Type created by from_config:", type(openai_p).__name__)
print("Tokens without instance:", BaseLLMProvider.estimate_tokens("hello world"))

req = LLMRequest(prompt="Explain polymorphism in one line", max_tokens=50)
for provider in [openai_p, anthropic_p, ollama_p]:
    provider.generate(req)

openai_p.generate(req)

print("OpenAI count:", openai_p.request_count)
print("Anthropic count:", anthropic_p.request_count)
print("Ollama count:", ollama_p.request_count)
print("Total across all providers:", BaseLLMProvider.total_requests)