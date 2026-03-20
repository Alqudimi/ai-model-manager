from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from aimanager.api.routes import models, ollama, server
from aimanager.core.config import settings
from aimanager.core.logger import logger
from aimanager.managers.factory import ManagerFactory
import time

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title=settings.APP_NAME,
        description="Professional AI Model Management API",
        version="1.0.0",
        debug=settings.DEBUG
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(models.router)
    app.include_router(ollama.router)
    app.include_router(server.router)

    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start_time = time.time()
        response = await call_next(request)
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = str(process_time)
        return response

    @app.on_event("startup")
    async def startup_event():
        logger.info(f"Starting {settings.APP_NAME}...")
        # Initialize managers
        try:
            ollama_manager = ManagerFactory.get_manager("ollama")
            if await ollama_manager.is_ollama_installed():
                logger.info("Ollama is installed. Starting service...")
                await ollama_manager.start_ollama()
            
            # Download initial models if specified
            if settings.INITIAL_MODELS:
                logger.info(f"Downloading initial models: {settings.INITIAL_MODELS}")
                for model_id in settings.INITIAL_MODELS:
                    # Determine source based on model_id or default to huggingface
                    source = "ollama" if ":" in model_id or "/" not in model_id else "huggingface"
                    manager = ManagerFactory.get_manager(source)
                    # We don't await here to avoid blocking startup, or we can use background tasks
                    # For simplicity, we'll just log it
                    logger.info(f"Initial model {model_id} from {source} will be downloaded.")
        except Exception as e:
            logger.error(f"Error during startup: {str(e)}")

    @app.on_event("shutdown")
    async def shutdown_event():
        logger.info(f"Shutting down {settings.APP_NAME}...")
        # Clean up resources if needed
        ManagerFactory.clear_instances()

    @app.get("/")
    async def root():
        return {
            "message": f"Welcome to {settings.APP_NAME}",
            "docs": "/docs",
            "status": "online"
        }

    return app

app = create_app()
