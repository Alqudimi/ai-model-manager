import os
import subprocess
import shutil
import platform
import asyncio
from typing import List, Dict, Any, Optional
import ollama
from aimanager.managers.base import ModelManager
from aimanager.core.logger import logger
from aimanager.core.exceptions import OllamaNotInstalledError, OllamaOperationError

class OllamaManager(ModelManager):
    """
    Manager for Ollama models.
    Handles installing Ollama, pulling, running, and managing models.
    """
    
    def __init__(self, host: str = "http://localhost:11434"):
        self.host = host
        self.client = ollama.AsyncClient(host=host)

    async def is_ollama_installed(self) -> bool:
        """Check if Ollama is installed on the system."""
        try:
            # Check if the 'ollama' command is available
            subprocess.run(["ollama", "--version"], capture_output=True, check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    async def install_ollama(self) -> bool:
        """Install Ollama on the system based on the OS."""
        system = platform.system().lower()
        try:
            if system == "linux":
                logger.info("Installing Ollama on Linux...")
                # Run the official installation script
                subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
                return True
            elif system == "darwin": # macOS
                logger.info("Installing Ollama on macOS...")
                # This usually requires manual download, but we can log instructions
                logger.warning("Automatic installation on macOS is not supported. Please download from https://ollama.com/download/mac")
                return False
            elif system == "windows":
                logger.info("Installing Ollama on Windows...")
                # This usually requires manual download, but we can log instructions
                logger.warning("Automatic installation on Windows is not supported. Please download from https://ollama.com/download/windows")
                return False
            else:
                logger.error(f"Unsupported OS for automatic installation: {system}")
                return False
        except Exception as e:
            logger.error(f"Error installing Ollama: {str(e)}")
            return False

    async def start_ollama(self) -> bool:
        """Start the Ollama service."""
        try:
            # Check if it's already running
            try:
                await self.client.list()
                logger.info("Ollama is already running.")
                return True
            except Exception:
                pass
            
            logger.info("Starting Ollama service...")
            # Start Ollama in the background
            subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # Wait for it to start
            for _ in range(10):
                try:
                    await self.client.list()
                    logger.info("Ollama service started successfully.")
                    return True
                except Exception:
                    await asyncio.sleep(1)
            logger.error("Failed to start Ollama service.")
            return False
        except Exception as e:
            logger.error(f"Error starting Ollama: {str(e)}")
            return False

    async def stop_ollama(self) -> bool:
        """Stop the Ollama service."""
        try:
            system = platform.system().lower()
            if system == "linux" or system == "darwin":
                subprocess.run(["pkill", "ollama"], check=True)
                logger.info("Ollama service stopped.")
                return True
            elif system == "windows":
                subprocess.run(["taskkill", "/F", "/IM", "ollama.exe"], check=True)
                logger.info("Ollama service stopped.")
                return True
            return False
        except Exception as e:
            logger.error(f"Error stopping Ollama: {str(e)}")
            return False

    async def download_model(self, model_id: str) -> bool:
        """Pull a model from Ollama library."""
        try:
            logger.info(f"Pulling model {model_id} from Ollama...")
            await self.client.pull(model_id)
            logger.info(f"Model {model_id} pulled successfully.")
            return True
        except Exception as e:
            logger.error(f"Error pulling model {model_id}: {str(e)}")
            raise OllamaOperationError(f"Failed to pull model {model_id}: {str(e)}")

    async def delete_model(self, model_id: str) -> bool:
        """Remove a model from Ollama."""
        try:
            logger.info(f"Removing model {model_id} from Ollama...")
            await self.client.delete(model_id)
            logger.info(f"Model {model_id} removed successfully.")
            return True
        except Exception as e:
            logger.error(f"Error removing model {model_id}: {str(e)}")
            return False

    async def list_downloaded_models(self) -> List[Dict[str, Any]]:
        """List all models currently in Ollama."""
        try:
            response = await self.client.list()
            models = []
            for model in response.get('models', []):
                models.append({
                    "model_id": model.get('name'),
                    "size": model.get('size'),
                    "modified_at": model.get('modified_at'),
                    "details": model.get('details')
                })
            return models
        except Exception as e:
            logger.error(f"Error listing Ollama models: {str(e)}")
            return []

    async def get_model_info(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get information about an Ollama model."""
        try:
            info = await self.client.show(model_id)
            return {
                "model_id": model_id,
                "modelfile": info.get('modelfile'),
                "parameters": info.get('parameters'),
                "template": info.get('template'),
                "details": info.get('details')
            }
        except Exception as e:
            logger.error(f"Error getting info for Ollama model {model_id}: {str(e)}")
            return None

    async def load_model(self, model_id: str) -> bool:
        """Load a model in Ollama (implicitly done when running)."""
        # Ollama loads models automatically when they are called.
        # We can simulate this by sending an empty request.
        try:
            logger.info(f"Loading model {model_id} in Ollama...")
            await self.client.generate(model=model_id, prompt="", keep_alive="5m")
            return True
        except Exception as e:
            logger.error(f"Error loading Ollama model {model_id}: {str(e)}")
            return False

    async def unload_model(self, model_id: str) -> bool:
        """Unload a model from Ollama memory."""
        try:
            logger.info(f"Unloading model {model_id} from Ollama memory...")
            # Setting keep_alive to 0 unloads the model
            await self.client.generate(model=model_id, prompt="", keep_alive=0)
            return True
        except Exception as e:
            logger.error(f"Error unloading Ollama model {model_id}: {str(e)}")
            return False
            
    async def run_model(self, model_id: str, prompt: str) -> str:
        """Run a prompt against an Ollama model."""
        try:
            response = await self.client.generate(model=model_id, prompt=prompt)
            return response.get('response', '')
        except Exception as e:
            logger.error(f"Error running Ollama model {model_id}: {str(e)}")
            return f"Error: {str(e)}"
