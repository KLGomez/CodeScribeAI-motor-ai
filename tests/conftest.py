import os

import pytest

# Ensure tests can import app.main and run without external environment variables
os.environ.setdefault("ENVIRONMENT", "development")

from app.api.routes.analyze import get_analyzer  # noqa: E402
from app.config import get_settings  # noqa: E402


@pytest.fixture(autouse=True)
def clear_cached_dependencies():
    get_settings.cache_clear()
    get_analyzer.cache_clear()
    yield
    get_settings.cache_clear()
    get_analyzer.cache_clear()
