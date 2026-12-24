from slowapi import Limiter
from slowapi.util import get_ipaddr
from pathlib import Path
from pydantic_settings import SettingsConfigDict, BaseSettings
from pydantic import SecretStr,Field
limiter = Limiter(key_func=get_ipaddr)

UPLOAD_DIR = Path("uploaded_files")



class Settings(BaseSettings):

    GEMINI_API_KEY :str | None = None
    OPENAI_API_KEY :str | None = None
    DEBUG           : bool = False
    OLLAMA_BASE_URL : str  = "http://localhost:11434/v1"
    GEMINI_BASE_URL : str  = "https://generativelanguage.googleapis.com/v1beta/openai/"
    PAGE_RAG_API_KEY : SecretStr = Field(min_length=16) 

    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding="utf-8",
        extra="ignore"


    )

settings= Settings()#type: ignore