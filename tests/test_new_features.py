import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from fastapi.testclient import TestClient
from aimanager.api.server import app
from aimanager.managers.factory import ManagerFactory

client = TestClient(app)

@pytest.mark.asyncio
async def test_hf_run_model_success():
    """Test successful Hugging Face model inference."""
    mock_manager = AsyncMock()
    mock_manager.run_model.return_value = "This is a generated response"
    
    with patch.object(ManagerFactory, 'get_manager', return_value=mock_manager):
        response = client.post("/models/run", json={
            "model_id": "gpt2",
            "prompt": "Hello world",
            "source": "huggingface"
        })
        
        assert response.status_code == 200
        assert response.json()["response"] == "This is a generated response"
        assert response.json()["model_id"] == "gpt2"

@pytest.mark.asyncio
async def test_ollama_delete_not_found_returns_404():
    """Test that deleting a non-existent Ollama model returns 404, not 500."""
    mock_manager = AsyncMock()
    # In our implementation, delete_model returns False if not found
    mock_manager.delete_model.return_value = False
    
    with patch.object(ManagerFactory, 'get_manager', return_value=mock_manager):
        response = client.delete("/ollama/models/nonexistent-model")
        
        # This verifies our fix in routes/ollama.py where we added 'except HTTPException: raise'
        assert response.status_code == 404
        assert "not found" in response.json()["detail"]

@pytest.mark.asyncio
async def test_hf_delete_not_found_returns_404():
    """Test that deleting a non-existent HF model returns 404."""
    mock_manager = AsyncMock()
    mock_manager.delete_model.return_value = False
    
    with patch.object(ManagerFactory, 'get_manager', return_value=mock_manager):
        response = client.delete("/models/nonexistent-hf-model?source=huggingface")
        
        assert response.status_code == 404
        assert "not found" in response.json()["detail"]
