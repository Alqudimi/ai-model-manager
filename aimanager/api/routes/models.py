from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import List, Dict, Any, Optional
from aimanager.managers.factory import ManagerFactory
from aimanager.api.schemas.models import (
    ModelDownloadRequest, ModelLoadRequest, ModelUnloadRequest,
    ModelInfoResponse, ModelListResponse, ModelRunRequest, ModelRunResponse
)
from aimanager.core.logger import logger

router = APIRouter(prefix="/models", tags=["Model Management"])

@router.get("/", response_model=ModelListResponse)
async def list_models(source: str = "huggingface"):
    """List all downloaded models from the specified source."""
    try:
        manager = ManagerFactory.get_manager(source)
        models = await manager.list_downloaded_models()
        return {"models": models, "source": source}
    except Exception as e:
        logger.error(f"Error listing models for {source}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{model_id:path}", response_model=ModelInfoResponse)
async def get_model_info(model_id: str, source: str = "huggingface"):
    """Get detailed information about a specific model."""
    try:
        manager = ManagerFactory.get_manager(source)
        info = await manager.get_model_info(model_id)
        if not info:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found.")
        return {"model_id": model_id, "source": source, "info": info}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting info for model {model_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/download")
async def download_model(request: ModelDownloadRequest, background_tasks: BackgroundTasks):
    """Download a model from the specified source."""
    try:
        manager = ManagerFactory.get_manager(request.source)
        # Add to background tasks to avoid blocking the API
        background_tasks.add_task(manager.download_model, request.model_id)
        return {"message": f"Download of model {request.model_id} from {request.source} started in background."}
    except Exception as e:
        logger.error(f"Error starting download for model {request.model_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/{model_id:path}")
async def delete_model(model_id: str, source: str = "huggingface"):
    """Delete a model from the local storage."""
    try:
        manager = ManagerFactory.get_manager(source)
        success = await manager.delete_model(model_id)
        if not success:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found or could not be deleted.")
        return {"message": f"Model {model_id} deleted successfully from {source}."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting model {model_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/run", response_model=ModelRunResponse)
async def run_model(request: ModelRunRequest):
    """Run a prompt against a loaded model."""
    try:
        manager = ManagerFactory.get_manager(request.source)
        response = await manager.run_model(request.model_id, request.prompt)
        return {"model_id": request.model_id, "response": response, "source": request.source}
    except Exception as e:
        logger.error(f"Error running model {request.model_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/load")
async def load_model(request: ModelLoadRequest):
    """Load a model into memory."""
    try:
        manager = ManagerFactory.get_manager(request.source)
        success = await manager.load_model(request.model_id)
        if not success:
            raise HTTPException(status_code=500, detail=f"Failed to load model {request.model_id}.")
        return {"message": f"Model {request.model_id} loaded successfully from {request.source}."}
    except Exception as e:
        logger.error(f"Error loading model {request.model_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/unload")
async def unload_model(request: ModelUnloadRequest):
    """Unload a model from memory."""
    try:
        manager = ManagerFactory.get_manager(request.source)
        success = await manager.unload_model(request.model_id)
        if not success:
            raise HTTPException(status_code=500, detail=f"Failed to unload model {request.model_id}.")
        return {"message": f"Model {request.model_id} unloaded successfully from {request.source}."}
    except Exception as e:
        logger.error(f"Error unloading model {request.model_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
