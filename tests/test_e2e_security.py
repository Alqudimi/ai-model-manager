import pytest
from unittest.mock import patch, AsyncMock, MagicMock

@pytest.mark.asyncio
async def test_e2e_hf_lifecycle(client):
    """E2E: Start -> Download -> Info -> List -> Delete"""
    model_id = "test/model"
    
    with patch("aimanager.managers.huggingface.snapshot_download", return_value=None), \
         patch("aimanager.managers.huggingface.scan_cache_dir") as mock_scan, \
         patch("huggingface_hub.HfApi.model_info") as mock_info:
        
        # 1. Download
        resp = client.post("/models/download", json={"model_id": model_id, "source": "huggingface"})
        assert resp.status_code == 200
        
        # 2. Info
        mock_info.return_value = MagicMock(modelId=model_id, author="test", lastModified="now", tags=[], downloads=0)
        resp = client.get(f"/models/{model_id}?source=huggingface")
        assert resp.status_code == 200
        assert resp.json()["model_id"] == model_id
        
        # 3. List
        mock_repo = MagicMock(repo_id=model_id, repo_type="model", size_on_disk_str="1GB", last_modified="now")
        mock_scan.return_value = MagicMock(repos=[mock_repo])
        resp = client.get("/models/?source=huggingface")
        assert resp.status_code == 200
        assert len(resp.json()["models"]) == 1
        
        # 4. Delete
        resp = client.delete(f"/models/{model_id}?source=huggingface")
        assert resp.status_code == 200

def test_security_cors_headers(client):
    """Security: Check CORS headers"""
    response = client.options("/", headers={
        "Origin": "http://example.com",
        "Access-Control-Request-Method": "GET"
    })
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://example.com"

def test_security_process_time_header(client):
    """Security/Reliability: Check process time header"""
    response = client.get("/")
    assert "X-Process-Time" in response.headers
    assert float(response.headers["X-Process-Time"]) >= 0

@patch("aimanager.managers.ollama.OllamaManager.is_ollama_installed", new_callable=AsyncMock)
def test_security_ollama_not_installed_handling(mock_installed, client):
    """Security: Check error handling when ollama is missing"""
    mock_installed.return_value = False
    response = client.get("/ollama/status")
    assert response.status_code == 200
    assert response.json()["installed"] is False
    assert response.json()["running"] is False
