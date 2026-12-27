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


def test_bedrock_needs_api_key(monkeypatch):
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    with pytest.raises(RuntimeError, match="AWS_BEARER_TOKEN_BEDROCK"):
        ChatModel("bedrock", "qwen.qwen3-next-80b-a3b-instruct")


def test_bedrock_uses_mantle_url(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-key")
    m = ChatModel("bedrock", "qwen.qwen3-next-80b-a3b-instruct")
    assert str(m._client.base_url).startswith("https://bedrock-mantle.ap-south-1.api.aws/v1")
