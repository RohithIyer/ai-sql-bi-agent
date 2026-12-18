import hashlib
import json
import re
import threading
import time
from typing import Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger("ai.providers")

T = TypeVar("T", bound=BaseModel)

# Approximate per-1M token pricing (USD) for cost tracking
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}

REASONING_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")


class LLMError(RuntimeError):
    """Raised when an LLM call fails or is misconfigured."""


class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cached: bool = False


class LLMProvider(Protocol):
    """Protocol allowing OpenAI, Anthropic, Gemini, or mock providers."""

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        model: str,
        temperature: float = 0.0,
        cache_key: str | None = None,
    ) -> tuple[T, LLMUsage]: ...


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_rate, output_rate = MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
    return round((prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000, 6)


def strip_sql_fences(sql: str) -> str:
    cleaned = re.sub(r"```(?:sql)?\s*", "", sql or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"```\s*", "", cleaned)
    return cleaned.strip().rstrip(";")


class _TTLCache:
    """Thread-safe bounded TTL cache for schema-aware LLM responses."""

    def __init__(self, ttl_seconds: int = 600, max_entries: int = 256) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, str]] = {}

    def get(self, key: str) -> str | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                return None
            expires_at, payload = entry
            if now > expires_at:
                self._store.pop(key, None)
                return None
            return payload

    def set(self, key: str, payload: str) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._store) >= self.max_entries:
                oldest_key = min(self._store, key=lambda k: self._store[k][0])
                self._store.pop(oldest_key, None)
            self._store[key] = (now + self.ttl_seconds, payload)


class OpenAIProvider:
    """OpenAI SDK v1+ provider with model allowlist, structured JSON outputs, and TTL caching."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._cache = _TTLCache(ttl_seconds=self.settings.llm_cache_ttl_seconds)
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        if not self.settings.openai_api_key:
            raise LLMError(
                "OPENAI_API_KEY is not configured. Set it in your .env file or environment."
            )
        if self._client is None:
            self._client = OpenAI(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=2,
            )
        return self._client

    def validate_model(self, model: str) -> str:
        chosen = model or self.settings.default_llm_model
        if chosen not in self.settings.allowed_models_set:
            allowed = ", ".join(sorted(self.settings.allowed_models_set))
            raise ValueError(f"Model '{chosen}' is not allowed. Allowed models: {allowed}")
        return chosen

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        model: str,
        temperature: float = 0.0,
        cache_key: str | None = None,
    ) -> tuple[T, LLMUsage]:
        chosen_model = self.validate_model(model)
        full_cache_key = None
        if cache_key:
            digest = hashlib.sha256(
                f"{chosen_model}:{response_model.__name__}:{cache_key}".encode()
            ).hexdigest()
            full_cache_key = digest
            cached_json = self._cache.get(full_cache_key)
            if cached_json is not None:
                parsed = response_model.model_validate_json(cached_json)
                return parsed, LLMUsage(cached=True)

        client = self._get_client()
        schema_json = json.dumps(response_model.model_json_schema())
        enriched_system = (
            f"{system_prompt}\n\n"
            "Respond ONLY with a valid JSON object strictly matching this JSON schema:\n"
            f"{schema_json}"
        )

        request_kwargs: dict[str, object] = {
            "model": chosen_model,
            "messages": [
                {"role": "system", "content": enriched_system},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        if not chosen_model.startswith(REASONING_MODEL_PREFIXES):
            request_kwargs["temperature"] = temperature

        try:
            completion = client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            logger.error("openai_call_failed", model=chosen_model, error=str(exc))
            raise LLMError(f"LLM request failed: {exc}") from exc

        raw_content = completion.choices[0].message.content or "{}"
        try:
            parsed = response_model.model_validate_json(raw_content)
        except Exception as exc:
            raise LLMError(f"LLM returned invalid structured JSON: {exc}") from exc

        prompt_tokens = getattr(completion.usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(completion.usage, "completion_tokens", 0) or 0
        usage = LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimate_cost_usd(chosen_model, prompt_tokens, completion_tokens),
            cached=False,
        )

        if full_cache_key:
            self._cache.set(full_cache_key, parsed.model_dump_json())

        return parsed, usage
