from dataclasses import dataclass
from llm_router.exceptions import InvalidConfigError


@dataclass(frozen=True, slots=True)
class LLMRequest:
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7

    def __post_init__(self):
        if not self.prompt or not self.prompt.strip():
            raise InvalidConfigError("Prompt cannot be empty")
        if self.max_tokens <= 0:
            raise InvalidConfigError("max_tokens must be greater than 0")
        if not 0.0 <= self.temperature <= 2.0:
            raise InvalidConfigError("temperature must be between 0.0 and 2.0")


@dataclass(frozen=True, slots=True)
class LLMResponse:
    provider: str
    model: str
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens