from pydantic_settings import BaseSettings
from typing import List, Optional
import os

class Settings(BaseSettings):
    APP_NAME: str = "AI Model Manager"
    DEBUG: bool = False
    API_PORT: int = 8000
    API_HOST: str = "0.0.0.0"
    
    # Hugging Face Settings
    HF_HOME: str = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    
    # Ollama Settings
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    
    # Tunnel Settings
    NGROK_AUTH_TOKEN: Optional[str] = os.getenv("NGROK_AUTH_TOKEN")
    
    # Initial Models
    INITIAL_MODELS: List[str] = []

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
