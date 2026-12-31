"""Model providers: OpenAI, Gemini, Anthropic, Ollama, plus scripted oracle and bait.

Keys come from the environment or a git-ignored .env. Tests mock HTTP; nothing
here is called for real unless a key is present and the caller asks for a live model.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable
from urllib.parse import urlparse

from .dotenv import load_dotenv

HttpFn = Callable[[str, bytes, dict[str, str], int], dict]

SECRET_ENV = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OLLAMA_API_KEY")
# Rate limits, timeouts and server trouble pass; anything else fails the same way again.
RETRY_STATUS = {408, 429, 500, 502, 503, 504, 529}
ATTEMPTS = 5
MAX_WAIT = 120  # seconds; a server asking for longer is usually a daily limit

# Newer Claude and GPT models think before they answer, and that counts towards the limit.
MAX_OUTPUT_TOKENS = 16000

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


def _retry_after(headers) -> float | None:
    try:
        return max(0.0, float(headers.get("retry-after")))
    except (AttributeError, TypeError, ValueError):
        return None


def _out_of_credit(exc: urllib.error.HTTPError) -> bool:
    """OpenAI answers 429 for an empty account too, and waiting does not help."""
    try:
        return exc.code == 429 and b"insufficient_quota" in exc.read(4000)
    except (OSError, http.client.HTTPException):
        return False


def default_http(url: str, body: bytes, headers: dict[str, str], timeout: int) -> dict:
    """POST and parse JSON. Temporary failures are tried again, waiting longer each time."""
    require_safe_base_url(url)
    host = urlparse(url).netloc
    for attempt in range(1, ATTEMPTS + 1):
        wait = None
        try:
            with _OPENER.open(urllib.request.Request(url, body, headers), timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as exc:
            # Do not copy the upstream body: a proxy may echo Authorization headers.
            problem = f"HTTP {exc.code} from {host}"
            if exc.code not in RETRY_STATUS:
                raise ProviderError(problem) from None
            if _out_of_credit(exc):
                raise ProviderError(f"{problem}: the account is out of credit") from None
            wait = _retry_after(exc.headers)
            if wait is not None and wait > MAX_WAIT:
                raise ProviderError(f"{problem}: asked to wait {wait:.0f} seconds") from None
        except (OSError, http.client.HTTPException, ValueError) as exc:
            # No connection, a timeout, a dropped connection, or a reply cut off midway.
            reason = getattr(exc, "reason", None) or str(exc) or type(exc).__name__
            problem = f"request to {host} failed: {redact_secrets(str(reason))}"
        if attempt < ATTEMPTS:
            # The random part keeps parallel runs from all retrying at once.
            time.sleep(wait if wait is not None else 2 ** attempt * random.uniform(0.75, 1.25))
    raise ProviderError(f"{problem} (tried {ATTEMPTS} times)")


def _require(env: str) -> str:
    load_dotenv()
    key = os.environ.get(env) or (os.environ.get("GOOGLE_API_KEY") if env == "GEMINI_API_KEY" else None)
    if not key:
        raise MissingKey(f"{env} is not set. Put it in .env (never commit it).")
    return key


class BaseProvider:
    name = "base"

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        raise NotImplementedError


class ScriptedProvider(BaseProvider):
    """Deterministic pipeline checks. oracle is always right; bait takes the tempting wrong answer."""

    def __init__(self, mode: str, host_agent: Any | None = None):
        self.mode = mode
        self.name = f"scripted/{mode}"
        self.host_agent = host_agent

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        item = item or {}
        if self.host_agent is not None:
            return self.host_agent.complete(system, user, item, stage)
        steps = item.get("expected_steps") or {}
        if stage in steps:  # one stage of a pipeline: reply with that stage's own output
            baited = self.mode == "bait" or (self.mode == "partial" and item.get("variant") == "b")
            out = (item.get("bait_steps") or {}).get(stage, steps[stage]) if baited else steps[stage]
            return json.dumps(out), {"in": 0, "out": 0}
        if self.mode == "bait" and item.get("bait") is not None:
            answer = item["bait"]
        elif self.mode == "partial" and item.get("variant") == "b":
            answer = item.get("bait", item.get("expected"))
        else:
            answer = item.get("expected")
        out = {"answer": answer, "reasoning": f"{self.name} baseline"}
        return json.dumps(out), {"in": 0, "out": 0}


class OpenAIProvider(BaseProvider):
    """Direct GPT provider. legal-eval has no OpenAI adapter; this fills that gap."""

    def __init__(self, model: str, http: HttpFn | None = None, base_url: str = "https://api.openai.com/v1"):
        self.model = model
        self.name = f"openai/{model}"
        self.http = http or default_http
        self.base_url = require_safe_base_url(base_url.rstrip("/"))
        self.key = _require("OPENAI_API_KEY")

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        body = json.dumps({
            "model": self.model,
            # GPT-5 and later reject temperature and max_tokens.
            "max_completion_tokens": int(os.environ.get("MAX_TOKENS", MAX_OUTPUT_TOKENS)),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }).encode()
        headers = {"content-type": "application/json", "authorization": f"Bearer {self.key}"}
        data = self.http(f"{self.base_url}/chat/completions", body, headers, 600)
        choice = (data.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content")) or ""
        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return text, {
            "in": usage.get("prompt_tokens", 0),
            "out": usage.get("completion_tokens", 0),
            "cached": cached,
            "served_model": data.get("model", self.model),
        }


class AnthropicProvider(BaseProvider):
    def __init__(self, model: str, http: HttpFn | None = None):
        self.model = model
        self.name = f"anthropic/{model}"
        self.http = http or default_http
        self.key = _require("ANTHROPIC_API_KEY")

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        body = json.dumps({
            "model": self.model,
            # Claude 5 models reject temperature.
            "max_tokens": int(os.environ.get("MAX_TOKENS", MAX_OUTPUT_TOKENS)),
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }).encode()
        headers = {
            "x-api-key": self.key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        data = self.http("https://api.anthropic.com/v1/messages", body, headers, 600)
        text = "".join(b.get("text", "") for b in data.get("content") or [])
        usage = data.get("usage") or {}
        return text, {
            "in": usage.get("input_tokens", 0),
            "out": usage.get("output_tokens", 0),
            "cached": usage.get("cache_read_input_tokens", 0),
        }


class GeminiProvider(BaseProvider):
    def __init__(self, model: str, http: HttpFn | None = None):
        self.model = model
        self.name = f"gemini/{model}"
        self.http = http or default_http
        self.key = _require("GEMINI_API_KEY")

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        )
        body = json.dumps({
            "model": self.model,
            "temperature": float(os.environ.get("TEMPERATURE", 0)),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }).encode()
        headers = {"content-type": "application/json", "authorization": f"Bearer {self.key}"}
        data = self.http(url, body, headers, 180)
        choice = (data.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content")) or ""
        usage = data.get("usage") or {}
        return text, {"in": usage.get("prompt_tokens", 0), "out": usage.get("completion_tokens", 0)}


class OllamaProvider(BaseProvider):
    def __init__(self, model: str, http: HttpFn | None = None, host: str = "http://127.0.0.1:11434"):
        self.model = model
        self.name = f"ollama/{model}"
        self.http = http or default_http
        self.host = require_safe_base_url(host.rstrip("/"))

    def complete(self, system: str, user: str, item: dict | None = None, stage: str = "answer") -> tuple[str, dict]:
        options: dict[str, Any] = {"temperature": float(os.environ.get("TEMPERATURE", 0))}
        # Ollama silently cuts a prompt longer than its context, and repeats need their own seed.
        for option, env in (("seed", "SEED"), ("num_ctx", "OLLAMA_NUM_CTX")):
            if os.environ.get(env):
                options[option] = int(os.environ[env])
        body = json.dumps({
            "model": self.model,
            "stream": False,
            "options": options,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }).encode()
        data = self.http(f"{self.host}/api/chat", body, {"content-type": "application/json"}, 600)
        text = re.sub(r"<think>.*?</think>", "", (data.get("message") or {}).get("content") or "", flags=re.S)
        return text, {"in": data.get("prompt_eval_count", 0), "out": data.get("eval_count", 0),
                      "truncated": data.get("done_reason") == "length"}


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


def inspect_model_id(spec: str) -> str | None:
    kind, _, model = spec.partition(":")
    kind = ALIASES.get(kind, kind)
    mapping = {"openai": "openai", "anthropic": "anthropic", "gemini": "google", "ollama": "ollama"}
    if kind not in mapping or not model:
        return None
    return f"{mapping[kind]}/{model}"
