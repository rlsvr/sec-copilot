import os

import pytest
from fastapi.testclient import TestClient

from app.api import app


@pytest.mark.integration
def test_real_rag_api():
    if os.getenv("RUN_INTEGRATION_TESTS") != "1":
        pytest.skip("Set RUN_INTEGRATION_TESTS=1 to call the configured services")
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ask",
            json={"question": "What supply-chain risks does NVIDIA describe?", "ticker": "NVDA"},
        )
    assert response.status_code == 200
    assert response.json()["sources"]
