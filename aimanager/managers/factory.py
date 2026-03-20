from typing import Dict, Any, Optional
from aimanager.managers.base import ModelManager
from aimanager.managers.huggingface import HuggingFaceManager
from aimanager.managers.ollama import OllamaManager
from aimanager.core.logger import logger

class ManagerFactory:
    """
    Factory for creating model managers.
    Implements the Singleton pattern for manager instances.
    """
    
    _instances: Dict[str, ModelManager] = {}

    @classmethod
    def get_manager(cls, source: str, **kwargs) -> ModelManager:
        """
        Get a manager instance for the specified source.
        Supported sources: 'huggingface', 'ollama'.
        """
        source = source.lower()
        
        if source not in cls._instances:
            if source == "huggingface":
                logger.info("Creating HuggingFaceManager instance...")
                cls._instances[source] = HuggingFaceManager(cache_dir=kwargs.get("cache_dir"))
            elif source == "ollama":
                logger.info("Creating OllamaManager instance...")
                cls._instances[source] = OllamaManager(host=kwargs.get("host", "http://localhost:11434"))
            else:
                raise ValueError(f"Unsupported model source: {source}")
                
        return cls._instances[source]

    @classmethod
    def clear_instances(cls):
        """Clear all manager instances."""
        cls._instances = {}
