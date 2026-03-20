from pyngrok import ngrok
from typing import Optional
from aimanager.core.logger import logger
from aimanager.core.config import settings
from aimanager.core.exceptions import TunnelError

class TunnelManager:
    """
    Manager for public tunnels using pyngrok.
    Allows exposing the local FastAPI server to the public internet.
    """
    
    _instance: Optional['TunnelManager'] = None
    _public_url: Optional[str] = None
    _tunnel = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(TunnelManager, cls).__new__(cls)
        return cls._instance

    def start_tunnel(self, port: int = 8000) -> str:
        """Start a public tunnel to the specified port."""
        try:
            if self._public_url:
                logger.info(f"Tunnel already running at: {self._public_url}")
                return self._public_url
            
            # Set auth token if provided
            if settings.NGROK_AUTH_TOKEN:
                ngrok.set_auth_token(settings.NGROK_AUTH_TOKEN)
            
            logger.info(f"Starting public tunnel to port {port}...")
            self._tunnel = ngrok.connect(port)
            self._public_url = self._tunnel.public_url
            logger.info(f"Public tunnel started successfully: {self._public_url}")
            return self._public_url
        except Exception as e:
            logger.error(f"Error starting public tunnel: {str(e)}")
            raise TunnelError(f"Failed to start public tunnel: {str(e)}")

    def stop_tunnel(self) -> bool:
        """Stop the public tunnel."""
        try:
            if self._tunnel:
                logger.info("Stopping public tunnel...")
                ngrok.disconnect(self._tunnel.public_url)
                self._tunnel = None
                self._public_url = None
                logger.info("Public tunnel stopped.")
                return True
            logger.warning("No public tunnel is running.")
            return False
        except Exception as e:
            logger.error(f"Error stopping public tunnel: {str(e)}")
            return False

    def get_public_url(self) -> Optional[str]:
        """Get the current public URL of the tunnel."""
        return self._public_url

tunnel_manager = TunnelManager()
