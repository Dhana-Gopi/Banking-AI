"""
Minimal Ollama client for schema-constrained JSON generation.

Ported from the request logic in notebooks/04_llm_and_rag.ipynb:
POST /api/generate with stream=False, a Pydantic JSON schema in
`format`, temperature 0 and a token limit. Unlike the notebook, every
failure (connection error, timeout, HTTP error, truncated output,
invalid JSON / schema) is caught and reported in `meta["error"]`, so
callers can fall back safely instead of crashing.
"""

import time

import requests

from pydantic import ValidationError

from src import config


# How long a successful/failed availability check is reused (seconds).
AVAILABILITY_CACHE_SECONDS = 30


class OllamaClient:
    """Thin wrapper around a local Ollama server."""

    def __init__(
        self,
        model=None,
        base_url=None,
        temperature=None,
        max_tokens=None,
        timeout=None,
        availability_timeout=None,
    ):
        self.model = model or config.LLM_MODEL
        self.base_url = (base_url or config.OLLAMA_BASE_URL).rstrip("/")
        self.temperature = (
            config.LLM_TEMPERATURE if temperature is None else temperature
        )
        self.max_tokens = max_tokens or config.LLM_MAX_TOKENS
        self.timeout = timeout or config.LLM_TIMEOUT_SECONDS
        self.availability_timeout = (
            availability_timeout or config.LLM_AVAILABILITY_TIMEOUT_SECONDS
        )
        self._availability_cache = None  # (checked_at, bool, reason)
        self.last_availability_error = None

    # --------------------------------------------------------------
    # Availability
    # --------------------------------------------------------------

    def _model_is_installed(self, installed_models):
        """True if self.model (or model:latest) is among installed tags."""

        names = {model.get("name") for model in installed_models}
        names |= {model.get("model") for model in installed_models}

        candidates = {self.model}
        if ":" not in self.model:
            candidates.add(f"{self.model}:latest")

        return bool(candidates & names)

    def is_available(self, use_cache=True):
        """
        Check the server responds and the configured model is pulled.

        Uses a short timeout so an outage never blocks the UI.
        """

        now = time.monotonic()

        if use_cache and self._availability_cache is not None:
            checked_at, available, _ = self._availability_cache
            if now - checked_at < AVAILABILITY_CACHE_SECONDS:
                return available

        available, reason = False, None

        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=self.availability_timeout,
            )
            response.raise_for_status()
            installed = response.json().get("models", [])

            if self._model_is_installed(installed):
                available = True
            else:
                reason = f"Model '{self.model}' is not pulled in Ollama"

        except requests.RequestException as error:
            reason = f"Ollama unreachable: {error.__class__.__name__}"

        except (ValueError, AttributeError) as error:
            reason = f"Unexpected /api/tags response: {error}"

        self.last_availability_error = reason
        self._availability_cache = (now, available, reason)

        return available

    # --------------------------------------------------------------
    # Generation
    # --------------------------------------------------------------

    def _build_payload(self, prompt, schema_model, system, max_tokens):
        """Assemble the /api/generate request body."""

        payload = {
            "model": self.model,
            "prompt": prompt,
            "format": schema_model.model_json_schema(),
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": max_tokens or self.max_tokens,
            },
        }

        if system is not None:
            payload["system"] = system

        return payload

    def generate_json(self, prompt, schema_model, system=None, max_tokens=None):
        """
        Generate JSON constrained to `schema_model` and validate it.

        Returns
        -------
        tuple
            (validated pydantic object or None, meta dict). meta has
            model, latency_ms, prompt_tokens, output_tokens, done_reason,
            error (None on success) and raw_response.
        """

        meta = {
            "model": self.model,
            "latency_ms": None,
            "prompt_tokens": None,
            "output_tokens": None,
            "done_reason": None,
            "error": None,
            "raw_response": None,
        }

        payload = self._build_payload(prompt, schema_model, system, max_tokens)

        start_time = time.perf_counter()

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )

            if response.status_code != 200:
                meta["error"] = (
                    f"HTTP {response.status_code}: {response.text[:200]}"
                )
                return None, meta

            result = response.json()

        except requests.Timeout:
            meta["error"] = f"Timeout after {self.timeout}s"
            return None, meta

        except requests.RequestException as error:
            meta["error"] = f"Connection error: {error.__class__.__name__}"
            return None, meta

        except ValueError as error:
            meta["error"] = f"Non-JSON server response: {error}"
            return None, meta

        finally:
            meta["latency_ms"] = (time.perf_counter() - start_time) * 1000

        if not isinstance(result, dict):
            meta["error"] = "Unexpected server response format"
            return None, meta

        meta["raw_response"] = result.get("response")
        meta["done_reason"] = result.get("done_reason")
        meta["prompt_tokens"] = result.get("prompt_eval_count")
        meta["output_tokens"] = result.get("eval_count")

        if not result.get("done") or meta["done_reason"] == "length":
            meta["error"] = "Incomplete LLM response (truncated)"
            return None, meta

        try:
            parsed = schema_model.model_validate_json(meta["raw_response"] or "")

        except ValidationError as error:
            first = error.errors()[0] if error.errors() else {}
            meta["error"] = (
                f"Schema validation failed: {first.get('msg', str(error))}"
            )
            return None, meta

        return parsed, meta

