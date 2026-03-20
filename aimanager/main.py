import uvicorn
import asyncio
import signal
import sys
from typing import List, Optional
from aimanager.core.config import settings
from aimanager.core.logger import logger
from aimanager.utils.tunnel import tunnel_manager
from aimanager.managers.factory import ManagerFactory

class AIManager:
    """
    Main entry point for the AI Model Manager library.
    Provides functions to start, stop, and manage the FastAPI server.
    """
    
    def __init__(self):
        self.server_process = None

    async def start_server(
        self, 
        port: int = 8000, 
        host: str = "0.0.0.0", 
        public: bool = False, 
        auto_install_ollama: bool = True, 
        initial_models: List[str] = []
    ):
        """
        Start the FastAPI server with the specified configuration.
        """
        try:
            logger.info(f"Starting AI Model Manager server on {host}:{port}...")
            
            # Update settings
            settings.API_PORT = port
            settings.API_HOST = host
            settings.INITIAL_MODELS = initial_models
            
            # Handle Ollama installation
            ollama_manager = ManagerFactory.get_manager("ollama")
            if not await ollama_manager.is_ollama_installed():
                if auto_install_ollama:
                    logger.info("Ollama not found. Installing...")
                    await ollama_manager.install_ollama()
                else:
                    logger.warning("Ollama not found. Some features will be disabled.")
            
            # Start public tunnel if requested
            public_url = None
            if public:
                public_url = tunnel_manager.start_tunnel(port)
                logger.info(f"Server is publicly accessible at: {public_url}")
            
            # Run the FastAPI server
            config = uvicorn.Config(
                "aimanager.api.server:app", 
                host=host, 
                port=port, 
                log_level="info",
                reload=False # Set to True for development
            )
            server = uvicorn.Server(config)
            
            # Run the server in the current event loop
            await server.serve()
            
        except Exception as e:
            logger.error(f"Error starting server: {str(e)}")
            raise

    def stop_server(self):
        """Stop the FastAPI server."""
        logger.info("Stopping AI Model Manager server...")
        # In a real app, you'd handle the server process more gracefully
        # For now, we'll just stop the tunnel
        tunnel_manager.stop_tunnel()
        logger.info("Server stopped.")

    def restart_server(self):
        """Restart the FastAPI server."""
        logger.info("Restarting AI Model Manager server...")
        self.stop_server()
        # This would normally be handled by a process manager
        # For now, we'll just log it
        logger.info("Server restart initiated.")

# Create a global instance for easy access
ai_manager = AIManager()

def start_server(
    port: int = 8000, 
    host: str = "0.0.0.0", 
    public: bool = False, 
    auto_install_ollama: bool = True, 
    initial_models: List[str] = []
):
    """Convenience function to start the server."""
    asyncio.run(ai_manager.start_server(
        port=port, 
        host=host, 
        public=public, 
        auto_install_ollama=auto_install_ollama, 
        initial_models=initial_models
    ))

if __name__ == "__main__":
    # Example usage
    start_server(port=8000, public=False, initial_models=["llama3"])
