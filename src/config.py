"""Application settings loaded from environment variables (.env)."""

import os

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

load_dotenv()

SECRET_FIELDS = {"LLM_API_KEY", "ORDERS_API_KEY"}


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    LLM_BASE_URL: str = ""
    LLM_API_KEY: str = ""
    LLM_MODEL: str = ""
    LLM_GENERATION_MODEL: str = ""  # reply generation only; empty = LLM_MODEL
    LLM_REQUEST_DELAY_SECONDS: float = 0
    ORDERS_API_URL: str = ""
    ORDERS_API_KEY: str = ""

    @property
    def llm_enabled(self) -> bool:
        # The API key is optional: local servers (e.g. Ollama) don't need one.
        return bool(self.LLM_BASE_URL and self.LLM_MODEL)

    @property
    def generation_model(self) -> str:
        return self.LLM_GENERATION_MODEL or self.LLM_MODEL

    @property
    def orders_api_enabled(self) -> bool:
        return bool(self.ORDERS_API_URL and self.ORDERS_API_KEY)

    def __repr__(self) -> str:
        parts = []
        for name, value in self.model_dump().items():
            if name in SECRET_FIELDS:
                value = "***" if value else ""
            parts.append(f"{name}={value!r}")
        return f"Settings({', '.join(parts)})"

    __str__ = __repr__


def _load() -> Settings:
    # Empty strings in .env mean "not set", so the field defaults apply.
    values = {
        name: os.environ[name].strip()
        for name in Settings.model_fields
        if os.environ.get(name, "").strip()
    }
    return Settings.model_validate(values)


settings = _load()
