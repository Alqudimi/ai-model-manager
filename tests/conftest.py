import pytest
import asyncio
from fastapi.testclient import TestClient
from aimanager.api.server import app
from aimanager.managers.factory import ManagerFactory

@pytest.fixture(scope="session")
def event_loop():
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()

@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c

@pytest.fixture(autouse=True)
def clear_manager_instances():
    ManagerFactory.clear_instances()
    yield
    ManagerFactory.clear_instances()
