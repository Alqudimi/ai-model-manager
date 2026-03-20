import pytest
from unittest.mock import MagicMock, patch
from aimanager.managers.huggingface import HuggingFaceManager
from aimanager.core.exceptions import ModelDownloadError

@pytest.mark.asyncio
async def test_huggingface_download_model_success():
    with patch("aimanager.managers.huggingface.snapshot_download") as mock_download:
        manager = HuggingFaceManager()
        result = await manager.download_model("test/model")
        assert result is True
        mock_download.assert_called_once_with(repo_id="test/model", cache_dir=manager.cache_dir)

@pytest.mark.asyncio
async def test_huggingface_download_model_failure():
    with patch("aimanager.managers.huggingface.snapshot_download", side_effect=Exception("Download failed")):
        manager = HuggingFaceManager()
        with pytest.raises(ModelDownloadError):
            await manager.download_model("test/model")

@pytest.mark.asyncio
async def test_huggingface_list_models():
    mock_repo = MagicMock()
    mock_repo.repo_id = "test/model"
    mock_repo.repo_type = "model"
    mock_repo.size_on_disk_str = "1GB"
    mock_repo.last_modified = "2024-01-01"
    
    mock_cache = MagicMock()
    mock_cache.repos = [mock_repo]
    
    with patch("aimanager.managers.huggingface.scan_cache_dir", return_value=mock_cache):
        manager = HuggingFaceManager()
        models = await manager.list_downloaded_models()
        assert len(models) == 1
        assert models[0]["model_id"] == "test/model"

@pytest.mark.asyncio
async def test_huggingface_load_unload_model():
    with patch("aimanager.managers.huggingface.AutoTokenizer.from_pretrained"), \
         patch("aimanager.managers.huggingface.AutoModel.from_pretrained"):
        manager = HuggingFaceManager()
        
        # Test Load
        load_result = await manager.load_model("test/model")
        assert load_result is True
        assert "test/model" in manager.loaded_models
        
        # Test Unload
        unload_result = await manager.unload_model("test/model")
        assert unload_result is True
        assert "test/model" not in manager.loaded_models
        
        # Test Unload not loaded
        unload_result_fail = await manager.unload_model("other/model")
        assert unload_result_fail is False
