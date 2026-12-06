"""
Tests for API route error handling and HTTP contracts.

The model/ollama API routes convert manager failures into well-defined
HTTP responses (404 for missing resources, 500 for internal failures),
but these error branches had no test coverage. This suite pins down the
contract between the API surface and the manager layer: every failure
path must return the expected status code and detail message.

The existing test style (test_api_integration.py) patches the manager
*class methods* directly, which avoids issues with startup-time factory
instantiation and session-scoped test client setup, so this suite follows
the same convention.
"""
import pytest
from unittest.mock import AsyncMock, patch

from aimanager.managers.huggingface import HuggingFaceManager
from aimanager.managers.ollama import OllamaManager


# ---------------------------------------------------------------------------
# GET /models — unknown source / manager failure
# ---------------------------------------------------------------------------

def test_list_models_unknown_source_returns_500(client):
    """An unsupported source must surface as a 500, not a traceback."""
    with patch(
        "aimanager.managers.factory.ManagerFactory.get_manager",
        side_effect=ValueError("Unsupported model source: unknown"),
    ):
        resp = client.get("/models", params={"source": "unknown"})
    assert resp.status_code == 500
    assert "unknown" in resp.json()["detail"]


def test_list_models_manager_failure_returns_500(client):
    with patch.object(
        HuggingFaceManager, "list_downloaded_models",
        new_callable=AsyncMock, side_effect=RuntimeError("boom"),
    ):
        resp = client.get("/models")
    assert resp.status_code == 500
    assert resp.json()["detail"] == "boom"


# ---------------------------------------------------------------------------
# GET /models/{model_id} — not found vs internal failure
# ---------------------------------------------------------------------------

def test_get_model_info_not_found_returns_404(client):
    with patch.object(
        HuggingFaceManager, "get_model_info",
        new_callable=AsyncMock, return_value=None,
    ):
        resp = client.get("/models/gpt2")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"]


def test_get_model_info_internal_error_returns_500(client):
    with patch.object(
        HuggingFaceManager, "get_model_info",
        new_callable=AsyncMock, side_effect=ConnectionError("hub down"),
    ):
        resp = client.get("/models/gpt2")
    assert resp.status_code == 500
    assert resp.json()["detail"] == "hub down"


# ---------------------------------------------------------------------------
# POST /models/download — factory failure vs invalid payload
# ---------------------------------------------------------------------------

def test_download_model_factory_failure_returns_500(client):
    with patch(
        "aimanager.managers.factory.ManagerFactory.get_manager",
        side_effect=ValueError("Unsupported model source: unknown"),
    ):
        resp = client.post(
            "/models/download", json={"model_id": "gpt2", "source": "unknown"}
        )
    assert resp.status_code == 500


def test_download_model_invalid_payload_returns_422(client):
    resp = client.post("/models/download", json={"wrong_field": "gpt2"})
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# DELETE /models/{model_id} — not found vs failure
# ---------------------------------------------------------------------------

def test_delete_model_not_found_returns_404(client):
    with patch.object(
        HuggingFaceManager, "delete_model",
        new_callable=AsyncMock, return_value=False,
    ):
        resp = client.delete("/models/gpt2")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"]


def test_delete_model_internal_error_returns_500(client):
    with patch.object(
        HuggingFaceManager, "delete_model",
        new_callable=AsyncMock, side_effect=OSError("disk full"),
    ):
        resp = client.delete("/models/gpt2")
    assert resp.status_code == 500
    assert resp.json()["detail"] == "disk full"


def test_delete_model_success(client):
    with patch.object(
        HuggingFaceManager, "delete_model",
        new_callable=AsyncMock, return_value=True,
    ):
        resp = client.delete("/models/gpt2")
    assert resp.status_code == 200
    assert "deleted successfully" in resp.json()["message"]


# ---------------------------------------------------------------------------
# POST /models/load & /unload — failure contracts
# ---------------------------------------------------------------------------

def test_load_model_failure_returns_500(client):
    with patch.object(
        HuggingFaceManager, "load_model",
        new_callable=AsyncMock, return_value=False,
    ):
        resp = client.post(
            "/models/load", json={"model_id": "gpt2", "source": "huggingface"}
        )
    assert resp.status_code == 500
    assert "Failed to load" in resp.json()["detail"]


def test_load_model_internal_error_returns_500(client):
    with patch.object(
        HuggingFaceManager, "load_model",
        new_callable=AsyncMock, side_effect=MemoryError("oom"),
    ):
        resp = client.post(
            "/models/load", json={"model_id": "gpt2", "source": "huggingface"}
        )
    assert resp.status_code == 500
    assert resp.json()["detail"] == "oom"


def test_unload_model_failure_returns_500(client):
    with patch.object(
        HuggingFaceManager, "unload_model",
        new_callable=AsyncMock, return_value=False,
    ):
        resp = client.post(
            "/models/unload", json={"model_id": "gpt2", "source": "huggingface"}
        )
    assert resp.status_code == 500
    assert "Failed to unload" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Ollama routes — status matrix and failure contracts
# ---------------------------------------------------------------------------

def test_ollama_status_installed_but_service_down(client):
    """Installed Ollama whose API refuses connections must report running=False."""
    with patch.object(
        OllamaManager, "is_ollama_installed",
        new_callable=AsyncMock, return_value=True,
    ), patch(
        "ollama.AsyncClient", autospec=True,
    ) as mock_client_cls:
        mock_client_cls.return_value.list = AsyncMock(
            side_effect=ConnectionError("refused")
        )
        resp = client.get("/ollama/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["installed"] is True
    assert body["running"] is False


def test_ollama_status_manager_error_returns_500(client):
    with patch(
        "aimanager.managers.factory.ManagerFactory.get_manager",
        side_effect=RuntimeError("factory down"),
    ):
        resp = client.get("/ollama/status")
    assert resp.status_code == 500


def test_ollama_start_failure_returns_500(client):
    with patch.object(
        OllamaManager, "start_ollama",
        new_callable=AsyncMock, return_value=False,
    ):
        resp = client.post("/ollama/start")
    assert resp.status_code == 500
    assert "Failed to start" in resp.json()["detail"]


def test_ollama_stop_failure_returns_500(client):
    with patch.object(
        OllamaManager, "stop_ollama",
        new_callable=AsyncMock, return_value=False,
    ):
        resp = client.post("/ollama/stop")
    assert resp.status_code == 500
    assert "Failed to stop" in resp.json()["detail"]


def test_ollama_remove_not_found_returns_404(client):
    with patch.object(
        OllamaManager, "delete_model",
        new_callable=AsyncMock, return_value=False,
    ):
        resp = client.delete("/ollama/models/llama3")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"]


def test_ollama_remove_internal_error_returns_500(client):
    with patch.object(
        OllamaManager, "delete_model",
        new_callable=AsyncMock, side_effect=PermissionError("denied"),
    ):
        resp = client.delete("/ollama/models/llama3")
    assert resp.status_code == 500
    assert resp.json()["detail"] == "denied"


def test_ollama_run_error_returns_500(client):
    with patch.object(
        OllamaManager, "run_model",
        new_callable=AsyncMock, side_effect=RuntimeError("cuda oom"),
    ):
        resp = client.post(
            "/ollama/run", json={"model_name": "llama3", "prompt": "hello"}
        )
    assert resp.status_code == 500
    assert resp.json()["detail"] == "cuda oom"


def test_ollama_list_models_error_returns_500(client):
    with patch.object(
        OllamaManager, "list_downloaded_models",
        new_callable=AsyncMock, side_effect=PermissionError("denied"),
    ):
        resp = client.get("/ollama/models")
    assert resp.status_code == 500
    assert resp.json()["detail"] == "denied"


def test_ollama_run_invalid_payload_returns_422(client):
    resp = client.post("/ollama/run", json={"model_name": "llama3"})  # missing prompt
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# HuggingFace manager — branches beyond the download happy path
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_huggingface_delete_model_found_branch():
    """delete_model returns True when the repo is present in the cache scan."""
    repo = __import__("unittest").mock.MagicMock(repo_id="test/model")
    cache_info = __import__("unittest").mock.MagicMock(repos=[repo])
    with patch("aimanager.managers.huggingface.scan_cache_dir", return_value=cache_info):
        manager = HuggingFaceManager(cache_dir="/tmp/none")
        assert await manager.delete_model("test/model") is True


@pytest.mark.asyncio
async def test_huggingface_unload_not_loaded_returns_false():
    manager = HuggingFaceManager(cache_dir="/tmp/none")
    assert await manager.unload_model("never-loaded") is False


@pytest.mark.asyncio
async def test_huggingface_load_model_error_returns_false():
    """A failure during from_pretrained must degrade gracefully.

    The transformers imports (AutoTokenizer/AutoModel) only resolve when
    torch is installed, so the import block itself is patched to make the
    failure path verifiable in minimal environments.
    """
    with patch("aimanager.managers.huggingface.AutoTokenizer") as mock_tk, \
         patch("aimanager.managers.huggingface.AutoModel") as mock_am:
        mock_tk.from_pretrained.side_effect = RuntimeError("broken tokenizer")
        manager = HuggingFaceManager(cache_dir="/tmp/none")
        assert await manager.load_model("test/model") is False


@pytest.mark.asyncio
async def test_huggingface_list_models_error_returns_empty():
    """A broken cache scan must degrade to an empty list, not a traceback."""
    with patch("aimanager.managers.huggingface.scan_cache_dir",
               side_effect=PermissionError("cache denied")):
        manager = HuggingFaceManager(cache_dir="/tmp/none")
        assert await manager.list_downloaded_models() == []


@pytest.mark.asyncio
async def test_huggingface_get_model_info_error_returns_none():
    with patch("aimanager.managers.huggingface.HfApi") as mock_api_cls:
        mock_api_cls.return_value.model_info.side_effect = ConnectionError("hub down")
        manager = HuggingFaceManager(cache_dir="/tmp/none")
        assert await manager.get_model_info("test/model") is None
