import json
import os

import pytest

from eval_lab.providers import (
    AnthropicProvider,
    GeminiProvider,
    MissingKey,
    OllamaProvider,
    OpenAIProvider,
    ScriptedProvider,
    make_provider,
)


def test_openai_provider_parses_mocked_response(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def http(url, body, headers, timeout):
        assert "api.openai.com" in url
        assert headers["authorization"] == "Bearer test-key"
        payload = json.loads(body)
        assert payload["model"] == "gpt-5.5"
        assert payload["temperature"] == 0
        assert payload["seed"] == 7
        return {
            "model": "gpt-5.5",
            "choices": [{"message": {"content": '{"answer":"yes"}'}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}},
        }

    p = OpenAIProvider("gpt-5.5", http=http)
    p.configure(seed=7, temperature=0)
    text, usage = p.complete("sys", "user")
    assert "yes" in text
    assert usage["in"] == 11 and usage["cached"] == 4
    assert usage["served_model"] == "gpt-5.5"
    assert usage["temperature"] == 0
    assert usage["seed_sent"] is True


def test_anthropic_and_gemini_and_ollama_mocked(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    monkeypatch.setenv("GEMINI_API_KEY", "g")

    def anthropic_http(url, body, headers, timeout):
        payload = json.loads(body)
        assert payload["temperature"] == 0.2
        assert "seed" not in payload
        return {"model": "claude-haiku-5-5", "content": [{"text": '{"answer":"no"}'}], "usage": {"input_tokens": 2, "output_tokens": 1}}

    def gemini_http(url, body, headers, timeout):
        payload = json.loads(body)
        assert payload["seed"] == 3
        return {"model": "gemini-3.1-flash-lite", "choices": [{"message": {"content": '{"answer":"no"}'}}], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}

    def ollama_http(url, body, headers, timeout):
        payload = json.loads(body)
        assert payload["options"]["seed"] == 3
        assert payload["options"]["temperature"] == 0.2
        return {"model": "qwen3:8b", "message": {"content": '{"answer":"no"}'}, "prompt_eval_count": 2, "eval_count": 1}

    anthropic = AnthropicProvider("claude-haiku-5-5", http=anthropic_http)
    anthropic.configure(seed=3, temperature=0.2)
    gemini = GeminiProvider("gemini-3.1-flash-lite", http=gemini_http)
    gemini.configure(seed=3, temperature=0.2)
    ollama = OllamaProvider("qwen3:8b", http=ollama_http)
    ollama.configure(seed=3, temperature=0.2)
    text, usage = anthropic.complete("s", "u")
    assert "no" in text and usage["seed_sent"] is False and usage["temperature"] == 0.2
    assert "no" in gemini.complete("s", "u")[0]
    assert "no" in ollama.complete("s", "u")[0]


def test_missing_openai_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingKey):
        OpenAIProvider("gpt-5.5", http=lambda *a: {})


def test_scripted_oracle_and_bait():
    item = {"expected": "yes", "bait": "no", "variant": "a"}
    text, usage = ScriptedProvider("oracle").complete("s", "u", item)
    assert json.loads(text)["answer"] == "yes"
    text, _ = ScriptedProvider("bait").complete("s", "u", item)
    assert json.loads(text)["answer"] == "no"
    assert usage["in"] == 0


def test_make_provider_gpt_alias(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    p = make_provider("openai:gpt-5.4-mini", http=lambda *a: {"choices": [{"message": {"content": "{}"}}], "usage": {}})
    assert p.name.startswith("openai/")
