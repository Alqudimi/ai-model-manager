class AIManagerException(Exception):
    """Base exception for the AI Manager library."""
    pass

class ModelNotFoundException(AIManagerException):
    """Raised when a model is not found."""
    pass

class ModelDownloadError(AIManagerException):
    """Raised when there is an error downloading a model."""
    pass

class OllamaNotInstalledError(AIManagerException):
    """Raised when Ollama is not installed on the system."""
    pass

class OllamaOperationError(AIManagerException):
    """Raised when an operation with Ollama fails."""
    pass

class TunnelError(AIManagerException):
    """Raised when there is an error with the public tunnel."""
    pass
