import types

import pytest

import llm


@pytest.fixture
def client(monkeypatch):
    """Replace the model client and record how it was built."""
    state = types.SimpleNamespace(kwargs=None, reply="ok")

    def build(**kwargs):
        state.kwargs = kwargs
        return types.SimpleNamespace(invoke=lambda _: types.SimpleNamespace(content=state.reply))

    monkeypatch.setattr(llm, "ChatOpenAI", build)
    monkeypatch.setattr(llm, "LOCAL", False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    return state


def test_missing_key_gives_a_readable_error(client):
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        llm.ask("hi")


def test_provider_key_is_preferred(client, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "old")
    monkeypatch.setenv("LLM_API_KEY", "new")
    llm.ask("hi")
    assert client.kwargs["api_key"] == "new"


def test_local_server_never_gets_the_real_key(client, monkeypatch):
    monkeypatch.setattr(llm, "LOCAL", True)
    monkeypatch.setenv("LLM_API_KEY", "secret")
    llm.ask("hi")
    assert client.kwargs["api_key"] == "ollama"


@pytest.mark.parametrize("reply", ["", "   \n"])
def test_empty_reply_is_an_error(client, monkeypatch, reply):
    monkeypatch.setenv("LLM_API_KEY", "k")
    client.reply = reply
    with pytest.raises(RuntimeError, match="empty"):
        llm.ask("hi")
