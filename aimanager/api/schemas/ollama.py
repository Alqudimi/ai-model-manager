from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class OllamaStatusResponse(BaseModel):
    installed: bool
    running: bool
    host: str

class OllamaInstallRequest(BaseModel):
    pass

class OllamaPullRequest(BaseModel):
    model_name: str

class OllamaRunRequest(BaseModel):
    model_name: str
    prompt: str

class OllamaRunResponse(BaseModel):
    model_name: str
    response: str
