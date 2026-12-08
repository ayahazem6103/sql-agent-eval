from pydantic_settings import BaseSettings
from pydantic import SecretStr
from typing import List

class Settings(BaseSettings):
    CORS_ORIGINS: str = ""
    
    class Config:
        env_file = ".env"

    
def get_settings() -> Settings:
    return Settings()