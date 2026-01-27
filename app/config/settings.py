import os
from dotenv import load_dotenv

load_dotenv()  # Load .env file

class Settings:
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL")
    OPENAI_EMBEDDING_MODEL: str = os.getenv(
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-large"
    )
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", 0.3))

    @classmethod
    def validate(cls):
        if not cls.OPENAI_API_KEY:
            raise ValueError("❌ OPENAI_API_KEY is missing in .env")

settings = Settings()
settings.validate()
