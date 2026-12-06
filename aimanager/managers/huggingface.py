import os
import shutil
from typing import List, Dict, Any, Optional
from huggingface_hub import snapshot_download, scan_cache_dir, HfApi
from transformers import AutoModel, AutoTokenizer
from aimanager.managers.base import ModelManager
from aimanager.core.logger import logger
from aimanager.core.exceptions import ModelDownloadError, ModelNotFoundException

class HuggingFaceManager(ModelManager):
    """
    Manager for Hugging Face models.
    Handles downloading, listing, and managing models from the Hugging Face Hub.
    """
    
    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir or os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        self.api = HfApi()
        self.loaded_models = {}
        self.loaded_tokenizers = {}

    async def download_model(self, model_id: str) -> bool:
        """Download a model from Hugging Face Hub."""
        try:
            logger.info(f"Downloading model {model_id} from Hugging Face Hub...")
            snapshot_download(repo_id=model_id, cache_dir=self.cache_dir)
            logger.info(f"Model {model_id} downloaded successfully.")
            return True
        except Exception as e:
            logger.error(f"Error downloading model {model_id}: {str(e)}")
            raise ModelDownloadError(f"Failed to download model {model_id}: {str(e)}")

    async def delete_model(self, model_id: str) -> bool:
        """Delete a model from the local cache."""
        try:
            logger.info(f"Deleting model {model_id} from local cache...")
            cache_info = scan_cache_dir(self.cache_dir)
            for repo in cache_info.repos:
                if repo.repo_id == model_id:
                    logger.info(f"Model {model_id} found in cache. Deleting directory: {repo.repo_path}")
                    shutil.rmtree(repo.repo_path)
                    return True
            logger.warning(f"Model {model_id} not found in cache.")
            return False
        except Exception as e:
            logger.error(f"Error deleting model {model_id}: {str(e)}")
            return False

    async def list_downloaded_models(self) -> List[Dict[str, Any]]:
        """List all models currently in the Hugging Face cache."""
        try:
            cache_info = scan_cache_dir(self.cache_dir)
            models = []
            for repo in cache_info.repos:
                models.append({
                    "model_id": repo.repo_id,
                    "repo_type": repo.repo_type,
                    "size_on_disk": repo.size_on_disk_str,
                    "last_modified": str(repo.last_modified)
                })
            return models
        except Exception as e:
            logger.error(f"Error listing models: {str(e)}")
            return []

    async def get_model_info(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get information about a model from the Hub."""
        try:
            info = self.api.model_info(repo_id=model_id)
            return {
                "model_id": info.modelId,
                "author": info.author,
                "last_modified": str(info.lastModified),
                "tags": info.tags,
                "downloads": info.downloads
            }
        except Exception as e:
            logger.error(f"Error getting info for model {model_id}: {str(e)}")
            return None

    async def load_model(self, model_id: str) -> bool:
        """Load a model and tokenizer into memory."""
        try:
            logger.info(f"Loading model {model_id} into memory...")
            # This is a generic load; in a real app, you'd specify the model type
            self.loaded_tokenizers[model_id] = AutoTokenizer.from_pretrained(model_id, cache_dir=self.cache_dir)
            self.loaded_models[model_id] = AutoModel.from_pretrained(model_id, cache_dir=self.cache_dir)
            logger.info(f"Model {model_id} loaded successfully.")
            return True
        except Exception as e:
            logger.error(f"Error loading model {model_id}: {str(e)}")
            return False

    async def unload_model(self, model_id: str) -> bool:
        """Unload a model from memory."""
        if model_id in self.loaded_models:
            del self.loaded_models[model_id]
            if model_id in self.loaded_tokenizers:
                del self.loaded_tokenizers[model_id]
            logger.info(f"Model {model_id} unloaded from memory.")
            return True
        logger.warning(f"Model {model_id} was not loaded.")
        return False

    async def run_model(self, model_id: str, prompt: str) -> str:
        """Run a prompt against a loaded Hugging Face model."""
        if model_id not in self.loaded_models:
            logger.info(f"Model {model_id} not loaded. Loading automatically...")
            await self.load_model(model_id)
        
        try:
            model = self.loaded_models[model_id]
            tokenizer = self.loaded_tokenizers[model_id]
            
            inputs = tokenizer(prompt, return_tensors="pt")
            # Simple generation for demonstration; in production, use pipeline or specific model heads
            outputs = model.generate(**inputs, max_new_tokens=50)
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            return response
        except Exception as e:
            logger.error(f"Error running model {model_id}: {str(e)}")
            return f"Error: {str(e)}"
