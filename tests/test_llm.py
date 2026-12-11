import urllib.request

import pytest

from citerag_agents.llm import OpenAIChat, StubLLM


def test_stub_is_deterministic_and_free():
    llm = StubLLM()
    messages = [
        {"role": "system", "content": "rules"},
        {
            "role": "user",
            "content": "Mode: quote\nPassages:\n[Genesis 1:1] In the beginning God created the heaven and the earth.\n\nQuestion: What did God create?",
        },
    ]
    first = llm.complete(messages)
    second = llm.complete(messages)
    assert first.text == second.text
    assert "Genesis 1:1" in first.text
    assert first.cost_usd == 0.0
    assert first.provider == "stub"


def test_paid_adapter_does_not_open_a_socket_unless_enabled(monkeypatch):
    def explode(*_args, **_kwargs):
        raise AssertionError("urlopen was called")

    monkeypatch.setattr(urllib.request, "urlopen", explode)
    monkeypatch.delenv("CITERAG_AGENTS_ALLOW_PAID", raising=False)
    with pytest.raises(RuntimeError, match="Paid API calls are disabled"):
        OpenAIChat().complete([{"role": "user", "content": "hello"}])


def test_paid_adapter_parses_a_mocked_response(monkeypatch):
    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return (
                b'{"choices":[{"message":{"content":"quoted [John 3:16]."}}],'
                b'"usage":{"prompt_tokens":4,"completion_tokens":3}}'
            )

    monkeypatch.setenv("CITERAG_AGENTS_ALLOW_PAID", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("CITERAG_AGENTS_PRICE_IN", "2")
    monkeypatch.setenv("CITERAG_AGENTS_PRICE_OUT", "10")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_args, **_kwargs: _Response())
    completion = OpenAIChat().complete([{"role": "user", "content": "hello"}])
    assert completion.text == "quoted [John 3:16]."
    assert completion.prompt_tokens == 4
    assert completion.cost_usd == pytest.approx(4 / 1e6 * 2 + 3 / 1e6 * 10)
