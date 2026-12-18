from dataclasses import dataclass
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    database_url: str
    redis_url: str
    jwt_secret: str
    bootstrap_token: str
    model_mode: str = "offline"
    gemini_key: str = ""
    generation_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    rate_limit: int = 60
    input_cost: float = 0
    output_cost: float = 0
    embedding_cost: float = 0
    # Internal evaluation override allows embeddings and generation to be ablated independently.
    embedding_mode: str | None = None

    @classmethod
    def from_env(cls):
        load_dotenv()
        settings = cls(
            database_url=os.environ["DATABASE_URL"],
            redis_url=os.environ["REDIS_URL"],
            jwt_secret=os.environ["JWT_SECRET"],
            bootstrap_token=os.environ["BOOTSTRAP_TOKEN"],
            model_mode=os.getenv("MODEL_MODE", "offline"),
            gemini_key=os.getenv("GEMINI_API_KEY", ""),
            generation_model=os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.5-flash-lite"),
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
            rate_limit=int(os.getenv("RATE_LIMIT", "60")),
            input_cost=float(os.getenv("INPUT_COST_PER_MILLION", "0")),
            output_cost=float(os.getenv("OUTPUT_COST_PER_MILLION", "0")),
            embedding_cost=float(os.getenv("EMBEDDING_COST_PER_MILLION", "0")),
        )
        if len(settings.jwt_secret) < 32 or len(settings.bootstrap_token) < 24:
            raise ValueError("JWT_SECRET and BOOTSTRAP_TOKEN must be strong random values")
        if settings.model_mode not in {"offline", "gemini"} or settings.model_mode == "gemini" and not settings.gemini_key:
            raise ValueError("A valid MODEL_MODE and Gemini key (if selected) are required")
        if settings.rate_limit < 1 or min(settings.input_cost, settings.output_cost, settings.embedding_cost) < 0:
            raise ValueError("Invalid rates")
        return settings

    @property
    def embedding_provider(self):
        return self.embedding_mode or self.model_mode

    @property
    def model_signature(self):
        if self.embedding_provider == "offline":
            return "offline-hash-v1"
        return f"gemini:{self.embedding_model}:768:v1"
