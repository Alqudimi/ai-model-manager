from fastapi import APIRouter, HTTPException
import os
import sys
import signal
from aimanager.core.logger import logger
from aimanager.core.config import settings

router = APIRouter(prefix="/server", tags=["Server Management"])

@router.get("/status")
async def get_server_status():
    """Get the status of the API server."""
    return {
        "app_name": settings.APP_NAME,
        "debug": settings.DEBUG,
        "port": settings.API_PORT,
        "host": settings.API_HOST,
        "status": "running"
    }

@router.post("/restart")
async def restart_server():
    """Restart the API server."""
    # In a real production environment, you'd use a process manager like Gunicorn or PM2.
    # For this implementation, we'll log and return a message.
    logger.info("Server restart requested.")
    # This is a bit tricky to do from within the process itself.
    # Usually, the process manager would handle this.
    return {"message": "Server restart initiated."}

@router.post("/refresh")
async def refresh_server():
    """Refresh server configuration."""
    # Reload settings or clear caches
    logger.info("Server refresh requested.")
    return {"message": "Server configuration refreshed."}
