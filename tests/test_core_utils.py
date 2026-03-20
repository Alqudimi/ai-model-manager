import pytest
from unittest.mock import MagicMock, patch
from aimanager.managers.factory import ManagerFactory
from aimanager.managers.huggingface import HuggingFaceManager
from aimanager.managers.ollama import OllamaManager
from aimanager.utils.tunnel import TunnelManager
from aimanager.core.exceptions import TunnelError

def test_manager_factory_singleton():
    # Test HuggingFace
    hf_manager1 = ManagerFactory.get_manager("huggingface")
    hf_manager2 = ManagerFactory.get_manager("huggingface")
    assert isinstance(hf_manager1, HuggingFaceManager)
    assert hf_manager1 is hf_manager2
    
    # Test Ollama
    ollama_manager1 = ManagerFactory.get_manager("ollama")
    ollama_manager2 = ManagerFactory.get_manager("ollama")
    assert isinstance(ollama_manager1, OllamaManager)
    assert ollama_manager1 is ollama_manager2
    
    # Test clear instances
    ManagerFactory.clear_instances()
    hf_manager3 = ManagerFactory.get_manager("huggingface")
    assert hf_manager3 is not hf_manager1

def test_manager_factory_unsupported():
    with pytest.raises(ValueError):
        ManagerFactory.get_manager("unsupported")

def test_tunnel_manager_singleton():
    tm1 = TunnelManager()
    tm2 = TunnelManager()
    assert tm1 is tm2

def test_tunnel_manager_start_stop():
    with patch("pyngrok.ngrok.connect") as mock_connect, \
         patch("pyngrok.ngrok.disconnect") as mock_disconnect:
        
        mock_tunnel = MagicMock()
        mock_tunnel.public_url = "http://test.ngrok.io"
        mock_connect.return_value = mock_tunnel
        
        tm = TunnelManager()
        # Reset state for clean test
        tm._tunnel = None
        tm._public_url = None
        
        # Start tunnel
        url = tm.start_tunnel(8000)
        assert url == "http://test.ngrok.io"
        mock_connect.assert_called_once_with(8000)
        
        # Stop tunnel
        success = tm.stop_tunnel()
        assert success is True
        mock_disconnect.assert_called_once_with("http://test.ngrok.io")
        assert tm._public_url is None

def test_tunnel_manager_start_failure():
    with patch("pyngrok.ngrok.connect", side_effect=Exception("Connection failed")):
        tm = TunnelManager()
        tm._tunnel = None
        tm._public_url = None
        with pytest.raises(TunnelError):
            tm.start_tunnel(8000)
