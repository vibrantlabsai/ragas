import pytest

from ragas.integrations.helicone import CacheConfig, HeliconeSingleton


@pytest.fixture
def helicone():
    # HeliconeSingleton() always returns the shared instance and resets its fields
    config = HeliconeSingleton()
    config.api_key = "test-key"
    yield config
    HeliconeSingleton()


def test_default_headers_without_cache_settings(helicone):
    headers = helicone.default_headers()

    assert headers["Helicone-Auth"] == "Bearer test-key"
    assert "Helicone-Cache-Enabled" not in headers


def test_cache_config_enables_cache(helicone):
    helicone.cache_config = CacheConfig()

    assert helicone.default_headers()["Helicone-Cache-Enabled"] == "true"


@pytest.mark.parametrize("enabled", [True, False])
def test_cache_enabled_is_sent_as_given(helicone, enabled):
    helicone.cache_enabled = enabled
    helicone.cache_config = CacheConfig()

    assert helicone.default_headers()["Helicone-Cache-Enabled"] == str(enabled).lower()
