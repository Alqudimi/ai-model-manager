from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class ModelManager(ABC):
    """
    Abstract base class for model managers.
    Defines the interface for managing AI models from different sources.
    """
    
    @abstractmethod
    async def download_model(self, model_id: str) -> bool:
        """Download a model from the source."""
        pass
    
    @abstractmethod
    async def delete_model(self, model_id: str) -> bool:
        """Delete a model from the local storage."""
        pass
    
    @abstractmethod
    async def list_downloaded_models(self) -> List[Dict[str, Any]]:
        """List all models currently downloaded."""
        pass
    
    @abstractmethod
    async def get_model_info(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about a specific model."""
        pass
    
    @abstractmethod
    async def load_model(self, model_id: str) -> bool:
        """Load a model into memory."""
        pass
    
    @abstractmethod
    async def unload_model(self, model_id: str) -> bool:
        """Unload a model from memory."""
        pass
