from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
BASE_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    llm_provider: str = "openai_compat"
    openai_compat_base_url: str = "https://api.groq.com/openai/v1"
    openai_compat_api_key: str = ""
    fast_model: str = "openai/gpt-oss-120b"
    smart_model: str = "qwen/qwen3.8-27b"

    anthropic_api_key: str = ""
    kb_api_key: str = "local-dev-secret-key"
    task1_port: int = 8001

    sitemap_url: str = "https://support.brilliantdirectories.com/support/sitemap.xml"
    crawl_delay_seconds: float = 0.6
    max_concurrent_requests: int = 3
    max_retries: int = 3
    request_timeout_seconds: float = 20.0

    qa_model: str = "qwen/qwen3.8-27b"
    vision_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "all-MiniLM-L6-v2"

    db_path: str = str(BASE_DIR / "data" / "knowledge_brain.db")

    model_config = SettingsConfigDict(
        env_file=str(ROOT_ENV),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
