"""Model providers: OpenAI, Gemini, Anthropic, Ollama, plus scripted oracle and bait.

Keys come from the environment or a git-ignored .env. Tests mock HTTP; nothing
here is called for real unless a key is present and the caller asks for a live model.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable
from urllib.parse import urlparse

from .dotenv import load_dotenv

HttpFn = Callable[[str, bytes, dict[str, str], int], dict]

SECRET_ENV = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OLLAMA_API_KEY")
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))


def redact_secrets(text: str) -> str:
    out = text or ""
    for name in SECRET_ENV:
        value = os.environ.get(name)
        if value:
            out = out.replace(value, "[redacted]")
    out = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+", r"\1[redacted]", out)
    out = re.sub(r"(?i)(x-api-key[\"']?\s*[:=]\s*[\"']?)[^\s\"']+", r"\1[redacted]", out)
    return out


class ProviderError(RuntimeError):
    pass


class MissingKey(ProviderError):
    pass


def require_safe_base_url(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https":
        return url
    if parsed.scheme == "http" and host in LOOPBACK:
        return url
    raise ProviderError(f"refusing non-HTTPS provider URL {url!r}; loopback HTTP is allowed for local mocks")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"refusing redirect to {newurl}",
            headers,
            fp,
        )


_OPENER = urllib.request.build_opener(_NoRedirect)


def default_http(url: str, body: bytes, headers: dict[str, str], timeout: int) -> dict:
    require_safe_base_url(url)
    req = urllib.request.Request(url, body, headers)
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as exc:
        # Do not copy the upstream body: a proxy may echo Authorization headers.
        raise ProviderError(f"HTTP {exc.code} from {urlparse(url).netloc}") from None
    except urllib.error.URLError as exc:
        raise ProviderError(f"request to {urlparse(url).netloc} failed: {redact_secrets(str(exc.reason))}") from None


def _require(env: str) -> str:
    load_dotenv()
    key = os.environ.get(env) or (os.environ.get("GOOGLE_API_KEY") if env == "GEMINI_API_KEY" else None)
    if not key:
        raise MissingKey(f"{env} is not set. Put it in .env (never commit it).")
    return key


class BaseProvider:
    name = "base"

    def __init__(self):
        self.seed: int | None = None
        self.temperature = float(os.environ.get("TEMPERATURE", 0))

    def configure(self, *, seed: int | None = None, temperature: float | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        if temperature is not None:
            self.temperature = float(temperature)

    def sampling_record(self, *, seed_sent: bool) -> dict:
        return {
            "temperature": self.temperature,
            "seed": self.seed,
            "seed_sent": bool(seed_sent and self.seed is not None),
        }

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        raise NotImplementedError


class ScriptedProvider(BaseProvider):
    """Deterministic pipeline checks. oracle is always right; bait takes the tempting wrong answer."""

    def __init__(self, mode: str, host_agent: Any | None = None):
        super().__init__()
        self.mode = mode
        self.name = f"scripted/{mode}"
        self.host_agent = host_agent

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        item = item or {}
        if self.host_agent is not None:
            return self.host_agent.complete(system, user, item, stage)
        if self.mode == "bait" and item.get("bait") is not None:
            answer = item["bait"]
        elif self.mode == "partial" and item.get("variant") == "b":
            answer = item.get("bait", item.get("expected"))
        else:
            answer = item.get("expected")
        out = {"answer": answer, "reasoning": f"{self.name} baseline"}
        usage = {"in": 0, "out": 0, "served_model": self.name, **self.sampling_record(seed_sent=False)}
        return json.dumps(out), usage


class OpenAIProvider(BaseProvider):
    """Direct GPT provider. legal-eval has no OpenAI adapter; this fills that gap."""

    def __init__(self, model: str, http: HttpFn | None = None, base_url: str = "https://api.openai.com/v1"):
        super().__init__()
        self.model = model
        self.name = f"openai/{model}"
        self.http = http or default_http
        self.base_url = require_safe_base_url(base_url.rstrip("/"))
        self.key = _require("OPENAI_API_KEY")

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": int(os.environ.get("MAX_TOKENS", 1500)),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.seed is not None:
            payload["seed"] = int(self.seed)
        body = json.dumps(payload).encode()
        headers = {"content-type": "application/json", "authorization": f"Bearer {self.key}"}
        data = self.http(f"{self.base_url}/chat/completions", body, headers, 180)
        choice = (data.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content")) or ""
        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return text, {
            "in": usage.get("prompt_tokens", 0),
            "out": usage.get("completion_tokens", 0),
            "cached": cached,
            "served_model": data.get("model", self.model),
            **self.sampling_record(seed_sent=True),
        }


class AnthropicProvider(BaseProvider):
    def __init__(self, model: str, http: HttpFn | None = None):
        super().__init__()
        self.model = model
        self.name = f"anthropic/{model}"
        self.http = http or default_http
        self.key = _require("ANTHROPIC_API_KEY")

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        # Anthropic Messages does not take a seed; temperature is sent and recorded.
        body = json.dumps({
            "model": self.model,
            "max_tokens": 1500,
            "temperature": self.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }).encode()
        headers = {
            "x-api-key": self.key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        data = self.http("https://api.anthropic.com/v1/messages", body, headers, 180)
        text = "".join(b.get("text", "") for b in data.get("content") or [])
        usage = data.get("usage") or {}
        return text, {
            "in": usage.get("input_tokens", 0),
            "out": usage.get("output_tokens", 0),
            "cached": usage.get("cache_read_input_tokens", 0),
            "served_model": data.get("model", self.model),
            **self.sampling_record(seed_sent=False),
        }


class GeminiProvider(BaseProvider):
    def __init__(self, model: str, http: HttpFn | None = None):
        super().__init__()
        self.model = model
        self.name = f"gemini/{model}"
        self.http = http or default_http
        self.key = _require("GEMINI_API_KEY")

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        )
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.seed is not None:
            payload["seed"] = int(self.seed)
        body = json.dumps(payload).encode()
        headers = {"content-type": "application/json", "authorization": f"Bearer {self.key}"}
        data = self.http(url, body, headers, 180)
        choice = (data.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content")) or ""
        usage = data.get("usage") or {}
        return text, {
            "in": usage.get("prompt_tokens", 0),
            "out": usage.get("completion_tokens", 0),
            "served_model": data.get("model", self.model),
            **self.sampling_record(seed_sent=True),
        }


class OllamaProvider(BaseProvider):
    def __init__(self, model: str, http: HttpFn | None = None, host: str = "http://127.0.0.1:11434"):
        super().__init__()
        self.model = model
        self.name = f"ollama/{model}"
        self.http = http or default_http
        self.host = require_safe_base_url(host.rstrip("/"))

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        options: dict[str, Any] = {"temperature": self.temperature}
        if self.seed is not None:
            options["seed"] = int(self.seed)
        body = json.dumps({
            "model": self.model,
            "stream": False,
            "options": options,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }).encode()
        data = self.http(f"{self.host}/api/chat", body, {"content-type": "application/json"}, 600)
        text = re.sub(r"<think>.*?</think>", "", (data.get("message") or {}).get("content") or "", flags=re.S)
        return text, {
            "in": data.get("prompt_eval_count", 0),
            "out": data.get("eval_count", 0),
            "served_model": data.get("model", self.model),
            **self.sampling_record(seed_sent=True),
        }


class BatchClient:
    """Unattended Batch API helper. Live submission is skipped unless keys exist and allow_live is set."""

    def __init__(self, provider: str, http: HttpFn | None = None, allow_live: bool = False):
        self.provider = provider
        self.http = http or default_http
        self.allow_live = allow_live

    def submit(self, requests: list[dict]) -> dict:
        if not self.allow_live:
            return {"id": "batch-dry-run", "status": "dry_run", "n": len(requests), "provider": self.provider}
        if self.provider == "openai":
            key = _require("OPENAI_API_KEY")
            body = json.dumps({"input_file_id": "inline", "endpoint": "/v1/chat/completions", "requests": requests}).encode()
            return self.http(
                "https://api.openai.com/v1/batches",
                body,
                {"content-type": "application/json", "authorization": f"Bearer {key}"},
                60,
            )
        raise ProviderError(f"batch is not wired for {self.provider} in v1; use Inspect --batch when calling Inspect models")


ALIASES = {
    "openai": "openai",
    "gpt": "openai",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "gemini": "gemini",
    "google": "gemini",
    "ollama": "ollama",
    "scripted": "scripted",
}


def make_provider(spec: str, http: HttpFn | None = None, host_agent: Any | None = None) -> BaseProvider:
    kind, _, model = spec.partition(":")
    kind = ALIASES.get(kind, kind)
    if kind == "scripted":
        return ScriptedProvider(model or "oracle", host_agent=host_agent)
    if kind == "openai":
        if not model:
            raise ValueError("name a GPT model, e.g. openai:gpt-5.5")
        return OpenAIProvider(model, http=http)
    if kind == "anthropic":
        return AnthropicProvider(model or "claude-sonnet-5-5", http=http)
    if kind == "gemini":
        return GeminiProvider(model or "gemini-2.5-flash", http=http)
    if kind == "ollama":
        return OllamaProvider(model or "qwen3:8b", http=http)
    raise ValueError(f"unknown provider {spec}")


def apply_sampling(agent, settings: dict) -> None:
    """Push seed and temperature onto the provider when the agent exposes them."""
    seed = settings.get("seed")
    temperature = settings.get("temperature")
    targets = [agent, getattr(agent, "provider", None), getattr(agent, "host_agent", None)]
    seen: set[int] = set()
    for target in targets:
        if target is None or id(target) in seen:
            continue
        seen.add(id(target))
        configure = getattr(target, "configure", None)
        if callable(configure):
            configure(seed=seed, temperature=temperature)


def inspect_model_id(spec: str) -> str | None:
    kind, _, model = spec.partition(":")
    kind = ALIASES.get(kind, kind)
    mapping = {"openai": "openai", "anthropic": "anthropic", "gemini": "google", "ollama": "ollama"}
    if kind not in mapping or not model:
        return None
    return f"{mapping[kind]}/{model}"
