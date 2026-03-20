import pytest
from unittest.mock import patch, AsyncMock, MagicMock
from aimanager.managers.huggingface import HuggingFaceManager
from aimanager.managers.ollama import OllamaManager

@pytest.mark.asyncio
async def test_hf_delete_model_not_found():
    with patch("aimanager.managers.huggingface.scan_cache_dir") as mock_scan:
        mock_scan.return_value = MagicMock(repos=[])
        manager = HuggingFaceManager()
        result = await manager.delete_model("nonexistent/model")
        assert result is False

@pytest.mark.asyncio
async def test_ollama_delete_model_success():
    with patch("ollama.AsyncClient.delete", new_callable=AsyncMock) as mock_delete:
        manager = OllamaManager()
        result = await manager.delete_model("llama3")
        assert result is True
        mock_delete.assert_called_once_with("llama3")

@pytest.mark.asyncio
async def test_ollama_list_models_empty():
    with patch("ollama.AsyncClient.list", new_callable=AsyncMock) as mock_list:
        mock_list.return_value = {"models": []}
        manager = OllamaManager()
        models = await manager.list_downloaded_models()
        assert models == []

def test_api_models_delete_not_found(client):
    with patch("aimanager.managers.huggingface.HuggingFaceManager.delete_model", new_callable=AsyncMock) as mock_delete:
        mock_delete.return_value = False
        response = client.delete("/models/nonexistent?source=huggingface")
        assert response.status_code == 404

def test_api_server_refresh(client):
    response = client.post("/server/refresh")
    assert response.status_code == 200
    assert "refreshed" in response.json()["message"]

def test_api_ollama_pull_endpoint(client):
    with patch("aimanager.managers.ollama.OllamaManager.download_model", new_callable=AsyncMock):
        response = client.post("/ollama/models/pull", json={"model_name": "llama3"})
        assert response.status_code == 200
        assert "Pulling" in response.json()["message"]
