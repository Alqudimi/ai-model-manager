import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from aimanager.managers.ollama import OllamaManager
from aimanager.core.exceptions import OllamaOperationError

@pytest.fixture
def mock_ollama_client():
    with patch("ollama.AsyncClient") as mock:
        client_instance = mock.return_value
        client_instance.list = AsyncMock()
        client_instance.pull = AsyncMock()
        client_instance.delete = AsyncMock()
        client_instance.show = AsyncMock()
        client_instance.generate = AsyncMock()
        yield client_instance

@pytest.mark.asyncio
async def test_ollama_installed_success():
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0)
        manager = OllamaManager()
        installed = await manager.is_ollama_installed()
        assert installed is True
        mock_run.assert_called_once_with(["ollama", "--version"], capture_output=True, check=True)

@pytest.mark.asyncio
async def test_ollama_installed_failure():
    with patch("subprocess.run", side_effect=FileNotFoundError):
        manager = OllamaManager()
        installed = await manager.is_ollama_installed()
        assert installed is False

@pytest.mark.asyncio
async def test_ollama_start_service(mock_ollama_client):
    # Case 1: Already running
    mock_ollama_client.list.return_value = {"models": []}
    manager = OllamaManager()
    started = await manager.start_ollama()
    assert started is True
    
    # Case 2: Not running, start it
    mock_ollama_client.list.side_effect = [Exception("Not running"), {"models": []}]
    with patch("subprocess.Popen") as mock_popen:
        manager = OllamaManager()
        started = await manager.start_ollama()
        assert started is True
        mock_popen.assert_called_once()

@pytest.mark.asyncio
async def test_ollama_pull_model(mock_ollama_client):
    mock_ollama_client.pull.return_value = {}
    manager = OllamaManager()
    result = await manager.download_model("llama3")
    assert result is True
    mock_ollama_client.pull.assert_called_once_with("llama3")

@pytest.mark.asyncio
async def test_ollama_pull_model_failure(mock_ollama_client):
    mock_ollama_client.pull.side_effect = Exception("Pull failed")
    manager = OllamaManager()
    with pytest.raises(OllamaOperationError):
        await manager.download_model("llama3")

@pytest.mark.asyncio
async def test_ollama_run_model(mock_ollama_client):
    mock_ollama_client.generate.return_value = {"response": "Hello world"}
    manager = OllamaManager()
    response = await manager.run_model("llama3", "Hi")
    assert response == "Hello world"
    mock_ollama_client.generate.assert_called_once_with(model="llama3", prompt="Hi")
