from pydantic_settings import BaseSettings
from pydantic import SecretStr


class Settings(BaseSettings):
    CORS_ORIGINS: str = ""

    OPENAI_API_KEY: SecretStr = SecretStr("")
    GOOGLE_API_KEY: SecretStr = SecretStr("")
    ANTHROPIC_API_KEY: SecretStr = SecretStr("")

    LLM_DEFAULT_TEMPERATURE: float = 0.0
    LLM_DEFAULT_MAX_INPUT_TOKENS: int = 5000
    LLM_DEFAULT_MAX_OUTPUT_TOKENS: int = 2000

    class Config:
        env_file = ".env"


def get_settings() -> Settings:
    return Settings()
