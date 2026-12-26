from dataclasses import FrozenInstanceError
import unittest

from llm_router.exceptions import (
    BudgetExceededError,
    InvalidConfigError,
    RouterError,
)
from llm_router.models import LLMRequest, LLMResponse
from llm_router.providers import (
    BaseLLMProvider,
    LoggedOpenAIProvider,
    MockProvider,
    OllamaProvider,
    OpenAIProvider,
)
from llm_router.router import LLMRouter
from llm_router.tracker import CostTracker


class FailingProvider:
    provider_name = "failing"
    model = "fail-1"

    def generate(self, req: LLMRequest):
        raise RuntimeError("API down")


class TestLLMRouter(unittest.TestCase):
    def setUp(self):
        self.req = LLMRequest(prompt="Explain OOP", max_tokens=50)

    def test_request_validation_and_immutability(self):
        with self.assertRaises(InvalidConfigError):
            LLMRequest(prompt="   ")
        with self.assertRaises(InvalidConfigError):
            LLMRequest(prompt="ok", max_tokens=0)
        with self.assertRaises(InvalidConfigError):
            LLMRequest(prompt="ok", temperature=2.5)

        same_req = LLMRequest(prompt="Explain OOP", max_tokens=50)
        self.assertEqual(self.req, same_req)
        self.assertIsNot(self.req, same_req)

        with self.assertRaises(FrozenInstanceError):
            self.req.prompt = "changed"

    def test_response_total_tokens(self):
        resp = LLMResponse("openai", "gpt-4o-mini", "hi", 6, 7, 0.0001)
        self.assertEqual(resp.total_tokens, 13)

    def test_abstract_provider_blocked(self):
        with self.assertRaises(TypeError):
            BaseLLMProvider("m", "sk-1234", 0.001)

    def test_api_key_masking_and_validation(self):
        provider = OpenAIProvider.from_config(
            {
                "model": "gpt-4o-mini",
                "api_key": "sk-proj-9876",
                "cost_per_1k_tokens": 0.0005,
            }
        )
        self.assertIsInstance(provider, OpenAIProvider)
        self.assertEqual(provider.api_key, "****9876")
        with self.assertRaises(InvalidConfigError):
            provider.api_key = "   "

    def test_mro_and_shared_request_counter(self):
        provider = LoggedOpenAIProvider("gpt-4o-mini", "sk-1234", 0.0005)
        self.assertEqual(
            [c.__name__ for c in LoggedOpenAIProvider.__mro__[:3]],
            ["LoggedOpenAIProvider", "LoggingMixin", "OpenAIProvider"],
        )
        before = BaseLLMProvider.total_requests
        provider.generate(self.req)
        self.assertEqual(BaseLLMProvider.total_requests, before + 1)
        self.assertEqual(provider.request_count, 1)

    def test_ollama_from_config_defaults(self):
        ollama = OllamaProvider.from_config({"model": "llama3.2"})
        self.assertEqual(ollama.host, "http://localhost:11434")
        self.assertEqual(ollama.generate(self.req).cost_usd, 0.0)

    def test_duck_typing_and_defensive_copy(self):
        mock = MockProvider(response_text="ok")
        providers = [mock]
        router = LLMRouter(providers)
        providers.clear()

        self.assertFalse(isinstance(mock, BaseLLMProvider))
        self.assertEqual(len(router), 1)
        self.assertEqual(router(self.req).text, "ok")

    def test_empty_providers_rejected(self):
        with self.assertRaises(InvalidConfigError):
            LLMRouter([])

    def test_fallback_and_all_fail(self):
        router = LLMRouter([FailingProvider(), MockProvider(response_text="backup")])
        self.assertEqual(router(self.req).text, "backup")

        broken = LLMRouter([FailingProvider()])
        with self.assertRaises(RouterError):
            broken(self.req)

    def test_budget_blocks_before_calling_provider(self):
        provider = OpenAIProvider("gpt-4o-mini", "sk-1234", 0.005)
        tracker = CostTracker(budget_usd=0.0001)
        router = LLMRouter([provider], tracker=tracker)
        expensive = LLMRequest(prompt="hi", max_tokens=100)

        with self.assertRaises(BudgetExceededError) as ctx:
            with tracker:
                router(expensive)

        self.assertEqual(provider.request_count, 0)
        self.assertEqual(ctx.exception.remaining, 0.0001)
        self.assertGreater(ctx.exception.requested, ctx.exception.remaining)


if __name__ == "__main__":
    unittest.main()