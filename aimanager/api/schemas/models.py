from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class ModelDownloadRequest(BaseModel):
    model_id: str
    source: str = "huggingface" # 'huggingface' or 'ollama'

class ModelLoadRequest(BaseModel):
    model_id: str
    source: str = "huggingface"

class ModelUnloadRequest(BaseModel):
    model_id: str
    source: str = "huggingface"

class ModelInfoResponse(BaseModel):
    model_id: str
    source: str
    info: Dict[str, Any]

class ModelListResponse(BaseModel):
    models: List[Dict[str, Any]]
    source: str

class ModelRunRequest(BaseModel):
    model_id: str
    prompt: str
    source: str = "huggingface"

class ModelRunResponse(BaseModel):
    model_id: str
    response: str
    source: str
