import pytest

from harness.models import ChatModel


def test_nebius_needs_api_key(monkeypatch):
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NEBIUS_API_KEY"):
        ChatModel("nebius", "openai/gpt-oss-120b")


def test_nebius_uses_token_factory_url(monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "test-key")
    m = ChatModel("nebius", "openai/gpt-oss-120b")
    assert str(m._client.base_url).startswith("https://api.tokenfactory.nebius.com/v1")
