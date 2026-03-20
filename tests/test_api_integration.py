import pytest
from unittest.mock import MagicMock, patch, AsyncMock

def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Welcome" in response.json()["message"]

def test_server_status(client):
    response = client.get("/server/status")
    assert response.status_code == 200
    assert response.json()["status"] == "running"

@patch("aimanager.managers.huggingface.HuggingFaceManager.list_downloaded_models", new_callable=AsyncMock)
def test_list_models_hf(mock_list, client):
    mock_list.return_value = [{"model_id": "test/model"}]
    response = client.get("/models/?source=huggingface")
    assert response.status_code == 200
    assert len(response.json()["models"]) == 1
    assert response.json()["models"][0]["model_id"] == "test/model"

@patch("aimanager.managers.ollama.OllamaManager.is_ollama_installed", new_callable=AsyncMock)
@patch("ollama.AsyncClient.list", new_callable=AsyncMock)
def test_ollama_status(mock_list, mock_installed, client):
    mock_installed.return_value = True
    mock_list.return_value = {"models": []}
    response = client.get("/ollama/status")
    assert response.status_code == 200
    assert response.json()["installed"] is True
    assert response.json()["running"] is True

@patch("aimanager.managers.huggingface.HuggingFaceManager.download_model", new_callable=AsyncMock)
def test_download_model_endpoint(mock_download, client):
    response = client.post("/models/download", json={
        "model_id": "test/model",
        "source": "huggingface"
    })
    assert response.status_code == 200
    assert "started in background" in response.json()["message"]
    # Since it's a background task, we can't easily assert it was called 
    # unless we wait or use a specific mock strategy for background tasks

@patch("aimanager.managers.ollama.OllamaManager.run_model", new_callable=AsyncMock)
def test_run_ollama_endpoint(mock_run, client):
    mock_run.return_value = "AI response"
    response = client.post("/ollama/run", json={
        "model_name": "llama3",
        "prompt": "Hello"
    })
    assert response.status_code == 200
    assert response.json()["response"] == "AI response"
    mock_run.assert_called_once_with("llama3", "Hello")
