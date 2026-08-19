from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import List, Dict, Any, Optional
from aimanager.managers.factory import ManagerFactory
from aimanager.api.schemas.ollama import (
    OllamaStatusResponse, OllamaInstallRequest, OllamaPullRequest,
    OllamaRunRequest, OllamaRunResponse
)
from aimanager.core.logger import logger

router = APIRouter(prefix="/ollama", tags=["Ollama Management"])

@router.get("/status", response_model=OllamaStatusResponse)
async def get_ollama_status():
    """Check if Ollama is installed and running."""
    try:
        manager = ManagerFactory.get_manager("ollama")
        installed = await manager.is_ollama_installed()
        running = False
        if installed:
            try:
                await manager.client.list()
                running = True
            except Exception:
                pass
        return {"installed": installed, "running": running, "host": manager.host}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting Ollama status: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/install")
async def install_ollama(background_tasks: BackgroundTasks):
    """Install Ollama on the system."""
    try:
        manager = ManagerFactory.get_manager("ollama")
        background_tasks.add_task(manager.install_ollama)
        return {"message": "Ollama installation started in background."}
    except Exception as e:
        logger.error(f"Error starting Ollama installation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/start")
async def start_ollama():
    """Start the Ollama service."""
    try:
        manager = ManagerFactory.get_manager("ollama")
        success = await manager.start_ollama()
        if not success:
            raise HTTPException(status_code=500, detail="Failed to start Ollama service.")
        return {"message": "Ollama service started successfully."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error starting Ollama service: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/stop")
async def stop_ollama():
    """Stop the Ollama service."""
    try:
        manager = ManagerFactory.get_manager("ollama")
        success = await manager.stop_ollama()
        if not success:
            raise HTTPException(status_code=500, detail="Failed to stop Ollama service.")
        return {"message": "Ollama service stopped successfully."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error stopping Ollama service: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/models")
async def list_ollama_models():
    """List all models currently in Ollama."""
    try:
        manager = ManagerFactory.get_manager("ollama")
        models = await manager.list_downloaded_models()
        return {"models": models}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing Ollama models: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/models/pull")
async def pull_ollama_model(request: OllamaPullRequest, background_tasks: BackgroundTasks):
    """Pull a model from Ollama library."""
    try:
        manager = ManagerFactory.get_manager("ollama")
        background_tasks.add_task(manager.download_model, request.model_name)
        return {"message": f"Pulling of model {request.model_name} started in background."}
    except Exception as e:
        logger.error(f"Error starting pull for model {request.model_name}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/models/{model_name}")
async def remove_ollama_model(model_name: str):
    """Remove a model from Ollama."""
    try:
        manager = ManagerFactory.get_manager("ollama")
        success = await manager.delete_model(model_name)
        if not success:
            raise HTTPException(status_code=404, detail=f"Model {model_name} not found or could not be removed.")
        return {"message": f"Model {model_name} removed successfully from Ollama."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error removing model {model_name}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/run", response_model=OllamaRunResponse)
async def run_ollama_model(request: OllamaRunRequest):
    """Run a prompt against an Ollama model."""
    try:
        manager = ManagerFactory.get_manager("ollama")
        response = await manager.run_model(request.model_name, request.prompt)
        return {"model_name": request.model_name, "response": response}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error running model {request.model_name}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
