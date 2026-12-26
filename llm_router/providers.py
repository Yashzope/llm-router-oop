from abc import ABC, abstractmethod
from llm_router.exceptions import InvalidConfigError
from llm_router.models import LLMRequest, LLMResponse


class BaseLLMProvider(ABC):
    total_requests: int = 0

    def __init__(self, model: str, api_key: str, cost_per_1k_tokens: float):
        self.model = model
        self.api_key = api_key
        self.cost_per_1k_tokens = cost_per_1k_tokens
        self.request_count = 0

    @property
    def api_key(self) -> str:
        if len(self._api_key) <= 4:
            return "****"
        return f"****{self._api_key[-4:]}"

    @api_key.setter
    def api_key(self, value: str) -> None:
        if not value or not value.strip():
            raise InvalidConfigError("api_key cannot be empty")
        self._api_key = value.strip()

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, len(text.split()) * 2)

    @classmethod
    def from_config(cls, config: dict):
        return cls(
            model=config["model"],
            api_key=config["api_key"],
            cost_per_1k_tokens=config["cost_per_1k_tokens"],
        )

    def _record_usage(self) -> None:
        self.request_count += 1
        BaseLLMProvider.total_requests += 1

    @abstractmethod
    def generate(self, req: LLMRequest) -> LLMResponse:
        pass


class OpenAIProvider(BaseLLMProvider):
    provider_name = "openai"

    def generate(self, req: LLMRequest) -> LLMResponse:
        self._record_usage()
        input_tokens = self.estimate_tokens(req.prompt)
        output_tokens = min(req.max_tokens, 24)
        cost = round(((input_tokens + output_tokens) / 1000) * self.cost_per_1k_tokens, 6)
        return LLMResponse(
            provider=self.provider_name,
            model=self.model,
            text=f"[OpenAI:{self.model}] {req.prompt[:30]}",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
        )


class AnthropicProvider(BaseLLMProvider):
    provider_name = "anthropic"

    def generate(self, req: LLMRequest) -> LLMResponse:
        self._record_usage()
        input_tokens = self.estimate_tokens(req.prompt)
        output_tokens = min(req.max_tokens, 30)
        cost = round(((input_tokens + output_tokens) / 1000) * self.cost_per_1k_tokens, 6)
        return LLMResponse(
            provider=self.provider_name,
            model=self.model,
            text=f"[Anthropic:{self.model}] {req.prompt[:30]}",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
        )


class OllamaProvider(BaseLLMProvider):
    provider_name = "ollama"

    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.host = host
        super().__init__(model=model, api_key="local-none", cost_per_1k_tokens=0.0)

    @classmethod
    def from_config(cls, config: dict):
        return cls(
            model=config["model"],
            host=config.get("host", "http://localhost:11434"),
        )

    def generate(self, req: LLMRequest) -> LLMResponse:
        self._record_usage()
        input_tokens = self.estimate_tokens(req.prompt)
        output_tokens = min(req.max_tokens, 20)
        return LLMResponse(
            provider=self.provider_name,
            model=self.model,
            text=f"[Ollama@{self.host}:{self.model}] {req.prompt[:30]}",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=0.0,
        )

class LoggingMixin:
    def generate(self, req: LLMRequest) -> LLMResponse:
        print(f"[LOG] Sending prompt ({len(req.prompt)} chars) to {self.model}")
        response = super().generate(req)
        print(f"[LOG] Done | tokens={response.total_tokens} | cost=${response.cost_usd}")
        return response


class LoggedOpenAIProvider(LoggingMixin, OpenAIProvider):
    pass


class MockProvider:
    provider_name = "mock"

    def __init__(self, model: str = "mock-fast", response_text: str = "Mocked answer"):
        self.model = model
        self.response_text = response_text

    def generate(self, req: LLMRequest) -> LLMResponse:
        return LLMResponse(
            provider=self.provider_name,
            model=self.model,
            text=self.response_text,
            input_tokens=1,
            output_tokens=2,
            cost_usd=0.0,
        )