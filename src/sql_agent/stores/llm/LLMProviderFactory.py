from pydantic import SecretStr
from .LLMEnum import LLMProviderName
from .LLMInterface import LLMInterface
from .providers import GoogleGeminiProvider, OpenAIGbtProvider, AnthropicProvider


class LLMProviderFactory:
    def __init__(
        self,
        default_temperature: float = 0.0,
        default_max_input_tokens: int = 5000,
        default_max_output_tokens: int = 2000,
        openai_api_key: str = "",
        google_api_key: str = "",
        anthropic_api_key: str = "",
    ):
        self.default_temperature = default_temperature
        self.default_max_input_tokens = default_max_input_tokens
        self.default_max_output_tokens = default_max_output_tokens
        self._keys = {
            LLMProviderName.OPEN_AI: openai_api_key,
            LLMProviderName.GOOGLE_GEMINI: google_api_key,
            LLMProviderName.ANTHROPIC: anthropic_api_key,
        }

    def create(self, provider_name: LLMProviderName) -> LLMInterface:
        api_key = SecretStr(self._keys.get(provider_name, ""))
        t = self.default_temperature
        mi = self.default_max_input_tokens
        mo = self.default_max_output_tokens
        if provider_name == LLMProviderName.GOOGLE_GEMINI:
            return GoogleGeminiProvider(api_key=api_key, default_temperature=t, default_max_input_tokens=mi, default_max_output_tokens=mo)
        elif provider_name == LLMProviderName.OPEN_AI:
            return OpenAIGbtProvider(api_key=api_key, default_temperature=t, default_max_input_tokens=mi, default_max_output_tokens=mo)
        elif provider_name == LLMProviderName.ANTHROPIC:
            return AnthropicProvider(api_key=api_key, default_temperature=t, default_max_input_tokens=mi, default_max_output_tokens=mo)
        raise ValueError(f"Unknown provider: {provider_name}")
