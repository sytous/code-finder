#!/usr/bin/env python3
"""Read a Digikala code image into a 6-character DK code.

Vision providers (xAI Grok, OpenAI, Gemini) receive the code image as a
base64 JPEG plus a short prompt. The reply must match ``CODE_RE`` exactly
after light cleanup (whitespace, one pair of quotes, a markdown fence).
An invalid reply is retried once and then recorded as uncertain.

API keys come from the environment (``XAI_API_KEY``, ``OPENAI_API_KEY``,
``GEMINI_API_KEY``). They are sent only as request headers and are never
written into URLs, result files, or ``repr``.
"""

from __future__ import annotations

import base64
import os
import re
import sys
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Callable, Mapping
from urllib.parse import quote

import requests
from PIL import Image

# Exactly 6 characters: "DK" plus 4 from A-Z, digits, and # % & + ?
# '+' and '?' are literal inside the character class.
CODE_RE = re.compile(r"^DK[A-Z0-9#%&+?]{4}$")

PROMPT = (
    "This image is a Digikala code card: a dark gray background with thin "
    "vertical stripes, small black bat shapes, and large red characters drawn "
    "with horizontal stripes. The code is two lines of 3 characters. Read the "
    "top line left to right, then the bottom line left to right, with no separator.\n"
    "The code is exactly 6 characters and always starts with DK. Each of the "
    "other four characters is one of: A-Z, 0-9, #, %, &, +, ?.\n"
    "Those symbols are characters, not decoration. Ignore the bats and the stripes.\n"
    "Reply with the 6 characters only. No spaces, quotes, or explanation."
)

RETRY_NOTE = (
    "Your previous reply was not a valid code. Reply again with exactly 6 "
    "characters and nothing else. It must match DK followed by 4 characters "
    "from A-Z, 0-9, and # % & + ?."
)

DEFAULT_MODELS = {
    "grok": "grok-4.7",
    "openai": "gpt-6.2-astra",
    "gemini": "gemini-3.8-flash",
}

MODEL_ENV = {
    "grok": "XAI_MODEL",
    "openai": "OPENAI_MODEL",
    "gemini": "GEMINI_MODEL",
}

KEY_ENV = {
    "grok": "XAI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

READER_NAMES = ("grok", "openai", "gemini", "tesseract")

SleepFn = Callable[[float], None]


class ProviderError(RuntimeError):
    """A vision provider failed in a way that retrying the prompt will not fix."""

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


class MissingApiKey(ProviderError):
    """The selected provider has no API key in the environment."""


@dataclass
class ReadOutcome:
    """Result of one code-image read.

    ``code`` is set only when the text matched ``CODE_RE``. ``uncertain`` is
    set when the provider answered but the text was still invalid after the
    one allowed retry. ``error`` is set when the request itself failed.
    """

    code: str | None
    raw: str | None
    uncertain: bool
    error: str | None
    provider: str
    model: str
    attempts: int


def outcome_record(outcome: ReadOutcome | None) -> dict[str, Any]:
    """Fields stored on a scan result. No secrets."""
    if outcome is None:
        return {
            "code": None,
            "ocr_raw": None,
            "uncertain": False,
            "reader": None,
            "model": None,
            "reader_error": None,
            "reader_attempts": None,
        }
    return {
        "code": outcome.code,
        "ocr_raw": outcome.raw,
        "uncertain": bool(outcome.uncertain),
        "reader": outcome.provider,
        "model": outcome.model,
        "reader_error": outcome.error,
        "reader_attempts": outcome.attempts,
    }


def normalize_model_text(text: str) -> str:
    """Strip a fence, one pair of wrapping quotes, and all whitespace."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[A-Za-z0-9]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"'`":
        cleaned = cleaned[1:-1].strip()
    cleaned = re.sub(r"\s+", "", cleaned)
    return cleaned.upper()


def extract_code(text: str | None) -> str | None:
    """Return the code when ``text`` is exactly one DK code, else None."""
    if text is None:
        return None
    candidate = normalize_model_text(text)
    if CODE_RE.fullmatch(candidate):
        return candidate
    return None


def score_read(truth: str | None, outcome: ReadOutcome) -> str:
    """Classify one benchmark row.

    A validated code is ``ok`` or ``wrong``. Invalid text is ``uncertain``.
    A failed request with no validated code is ``error``. Files without a
    ``CODE_dkp-`` name are ``unlabeled`` and stay out of the accuracy total.
    """
    if truth is None:
        return "unlabeled"
    if outcome.code is not None:
        return "ok" if outcome.code == truth else "wrong"
    if outcome.error and not outcome.uncertain:
        return "error"
    return "uncertain"


def jpeg_base64(image: Image.Image) -> str:
    """Encode the code image as a baseline JPEG (no data-URL prefix)."""
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=95)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def resolve_model(provider: str, model: str | None, env: Mapping[str, str]) -> str:
    if model and model.strip():
        return model.strip()
    env_name = MODEL_ENV.get(provider)
    if env_name:
        from_env = (env.get(env_name) or "").strip()
        if from_env:
            return from_env
    return DEFAULT_MODELS[provider]


def _retry_delay(response: Any, attempt: int) -> float:
    headers = getattr(response, "headers", None) or {}
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw:
        try:
            return min(max(float(raw), 0.0), 60.0)
        except (TypeError, ValueError):
            pass
    return float(min(2 ** attempt, 30))


class VisionReader:
    """Shared retry, rate-limit, and validation behavior for HTTP providers."""

    provider = "vision"
    max_output_tokens = 256

    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        session: Any = None,
        sleep: SleepFn = time.sleep,
        timeout: float = 90.0,
        max_http_retries: int = 4,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._session = session or requests.Session()
        self._sleep = sleep
        self._timeout = timeout
        self._max_http_retries = max(1, max_http_retries)

    def __repr__(self) -> str:
        return f"{self.provider}(model={self.model})"

    def _redact(self, text: str) -> str:
        if self._api_key and self._api_key in text:
            text = text.replace(self._api_key, "***")
        return text

    def read(self, image: Image.Image) -> ReadOutcome:
        try:
            encoded = jpeg_base64(image)
        except OSError as exc:
            return self._error(f"Could not encode the code image: {exc}", attempts=1)

        last_raw: str | None = None
        for attempt in range(2):
            prompt = PROMPT if attempt == 0 else f"{PROMPT}\n\n{RETRY_NOTE}"
            try:
                last_raw = self.complete(encoded, prompt)
            except ProviderError as exc:
                message = self._redact(str(exc))
                # A failed retry still leaves the invalid first answer on record.
                if attempt > 0:
                    return ReadOutcome(
                        code=None,
                        raw=last_raw,
                        uncertain=True,
                        error=message,
                        provider=self.provider,
                        model=self.model,
                        attempts=attempt + 1,
                    )
                return self._error(message, attempts=1)
            code = extract_code(last_raw)
            if code:
                return ReadOutcome(
                    code=code,
                    raw=last_raw,
                    uncertain=False,
                    error=None,
                    provider=self.provider,
                    model=self.model,
                    attempts=attempt + 1,
                )
            if attempt == 0:
                preview = (last_raw or "").replace("\n", " ")[:80]
                print(
                    f"{self.provider}: response did not match a DK code ({preview!r}); retrying once",
                    file=sys.stderr,
                )
        return ReadOutcome(
            code=None,
            raw=last_raw,
            uncertain=True,
            error=None,
            provider=self.provider,
            model=self.model,
            attempts=2,
        )

    def complete(self, image_b64: str, prompt: str) -> str:
        raise NotImplementedError

    def _error(self, message: str, *, attempts: int) -> ReadOutcome:
        return ReadOutcome(
            code=None,
            raw=None,
            uncertain=False,
            error=message,
            provider=self.provider,
            model=self.model,
            attempts=attempts,
        )

    def _post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON, retrying 408 / 429 / 5xx and network errors.

        401 and 403 stop immediately so a bad key is not retried in a loop.
        """
        last_error: ProviderError | None = None
        for attempt in range(1, self._max_http_retries + 1):
            try:
                response = self._session.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self._timeout,
                )
            except requests.RequestException as exc:
                last_error = ProviderError(f"{self.provider} request failed: {exc}")
                if attempt >= self._max_http_retries:
                    break
                delay = float(min(2 ** attempt, 30))
                print(
                    f"{self.provider}: network error, retrying in {delay:.0f}s "
                    f"({attempt}/{self._max_http_retries})",
                    file=sys.stderr,
                )
                self._sleep(delay)
                continue

            status = int(getattr(response, "status_code", 0) or 0)
            if status in {408, 429} or status >= 500:
                delay = _retry_delay(response, attempt)
                last_error = ProviderError(
                    f"{self.provider} HTTP {status}: {self._response_message(response)}",
                    status=status,
                )
                if attempt >= self._max_http_retries:
                    break
                print(
                    f"{self.provider}: HTTP {status}, sleeping {delay:.1f}s "
                    f"({attempt}/{self._max_http_retries})",
                    file=sys.stderr,
                )
                self._sleep(delay)
                continue

            if status in {401, 403}:
                raise ProviderError(
                    f"{self.provider} rejected the API key (HTTP {status}): "
                    f"{self._response_message(response)}",
                    status=status,
                )
            if status >= 400:
                raise ProviderError(
                    f"{self.provider} HTTP {status}: {self._response_message(response)}",
                    status=status,
                )
            try:
                data = response.json()
            except ValueError:
                last_error = ProviderError(f"{self.provider} returned a non-JSON response (HTTP {status})")
                if attempt >= self._max_http_retries:
                    break
                self._sleep(float(min(2 ** attempt, 30)))
                continue
            if not isinstance(data, dict):
                raise ProviderError(f"{self.provider} returned an unexpected JSON type")
            return data

        raise last_error or ProviderError(f"{self.provider} request failed")

    def _response_message(self, response: Any) -> str:
        text = ""
        try:
            data = response.json()
        except ValueError:
            data = None
        except Exception:  # noqa: BLE001 — a broken response body is still an error string
            data = None
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                text = str(err.get("message") or err.get("status") or err)
            elif err:
                text = str(err)
        if not text:
            text = str(getattr(response, "text", "") or "")
        return self._redact(text)[:300]


class OpenAICompatibleReader(VisionReader):
    """Chat Completions with an image URL, used by OpenAI and xAI Grok."""

    def __init__(
        self,
        *,
        provider: str,
        endpoint: str,
        model: str,
        api_key: str,
        reasoning_effort: str | None = None,
        session: Any = None,
        sleep: SleepFn = time.sleep,
        timeout: float = 90.0,
        max_http_retries: int = 4,
    ) -> None:
        super().__init__(
            model,
            api_key,
            session=session,
            sleep=sleep,
            timeout=timeout,
            max_http_retries=max_http_retries,
        )
        self.provider = provider
        self.endpoint = endpoint
        self._reasoning_effort = reasoning_effort

    def complete(self, image_b64: str, prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_output_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}",
                                "detail": "high",
                            },
                        },
                    ],
                }
            ],
        }
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }
        data = self._post_chat(headers, payload)
        return _parse_chat_content(self.provider, data, self._redact)

    def _post_chat(self, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        """POST the chat body, dropping optional fields a model rejects.

        ``temperature`` and ``reasoning_effort`` are preferences. A 400 that
        names one of them is retried once without that field. Other 400s
        (bad model id, bad key shape) are returned as reader errors.
        """
        try:
            return self._post_json(self.endpoint, headers, payload)
        except ProviderError as exc:
            if exc.status != 400:
                raise
            reduced = dict(payload)
            message = str(exc).lower()
            if "temperature" in message:
                reduced.pop("temperature", None)
            if "reasoning" in message:
                reduced.pop("reasoning_effort", None)
            if reduced == payload:
                raise
            print(
                f"{self.provider}: model rejected an optional parameter; retrying without it",
                file=sys.stderr,
            )
            return self._post_json(self.endpoint, headers, reduced)


class GeminiReader(VisionReader):
    """Gemini generateContent with the image inline as base64 JPEG."""

    provider = "gemini"

    def complete(self, image_b64: str, prompt: str) -> str:
        model = quote(self.model, safe="")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": image_b64,
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        data = self._post_json(
            url,
            {
                "x-goog-api-key": self._api_key,
                "Accept": "application/json",
            },
            payload,
        )
        return _parse_gemini_content(data, self._redact)


def _parse_chat_content(provider: str, data: dict[str, Any], redact: Callable[[str], str]) -> str:
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(
            f"Unexpected {provider} response: {redact(str(data)[:300])}"
        ) from exc
    if not isinstance(message, dict):
        raise ProviderError(f"Unexpected {provider} message")
    content = message.get("content")
    if content is None:
        refusal = message.get("refusal")
        return str(refusal or "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("text"):
                parts.append(str(part["text"]))
        return "".join(parts)
    raise ProviderError(f"Unexpected {provider} message content")


def _parse_gemini_content(data: dict[str, Any], redact: Callable[[str], str]) -> str:
    if data.get("error"):
        err = data["error"]
        message = err.get("message") if isinstance(err, dict) else str(err)
        raise ProviderError(f"Gemini error: {redact(str(message))[:300]}")
    candidates = data.get("candidates") or []
    if not candidates:
        feedback = data.get("promptFeedback") or data.get("prompt_feedback") or {}
        raise ProviderError(f"Gemini returned no candidates: {redact(str(feedback)[:300])}")
    candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    content = candidate.get("content") or {}
    parts = content.get("parts") or []
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict) or part.get("thought") is True:
            continue
        if part.get("text"):
            texts.append(str(part["text"]))
    text = "".join(texts)
    if text.strip():
        return text
    finish = candidate.get("finishReason") or candidate.get("finish_reason") or ""
    if finish and finish not in {"STOP", "MAX_TOKENS", "FINISH_REASON_UNSPECIFIED"}:
        raise ProviderError(f"Gemini returned no text (finishReason={finish})")
    return text


def tesseract_unavailable_reason() -> str | None:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return "pytesseract is not installed. pip install pytesseract"
    from shutil import which

    if which("tesseract") is None and which("tesseract.exe") is None:
        return "Tesseract binary not found. Install tesseract-ocr to use --reader tesseract."
    return None


class TesseractReader:
    """Local Tesseract path. One attempt: the engine is deterministic.

    An unreadable result is uncertain, same as a vision model that never
    produced a valid code. A missing binary is an error, not a guess.
    """

    provider = "tesseract"
    model = "tesseract"

    def __init__(self, ocr_func: Callable[[Image.Image], str | None] | None = None) -> None:
        self._ocr_func = ocr_func

    def __repr__(self) -> str:
        return "tesseract(model=tesseract)"

    def read(self, image: Image.Image) -> ReadOutcome:
        if self._ocr_func is not None:
            raw = self._ocr_func(image)
        else:
            reason = tesseract_unavailable_reason()
            if reason:
                return ReadOutcome(
                    code=None,
                    raw=None,
                    uncertain=False,
                    error=reason,
                    provider=self.provider,
                    model=self.model,
                    attempts=1,
                )
            # Imported lazily so this module does not depend on the finder at import time.
            from digikala_code_finder import try_ocr

            raw = try_ocr(image)
        code = extract_code(raw)
        if code:
            return ReadOutcome(
                code=code,
                raw=raw,
                uncertain=False,
                error=None,
                provider=self.provider,
                model=self.model,
                attempts=1,
            )
        return ReadOutcome(
            code=None,
            raw=raw,
            uncertain=True,
            error=None,
            provider=self.provider,
            model=self.model,
            attempts=1,
        )


def make_reader(
    name: str,
    *,
    model: str | None = None,
    env: Mapping[str, str] | None = None,
    session: Any = None,
    sleep: SleepFn = time.sleep,
    timeout: float = 90.0,
    max_http_retries: int = 4,
) -> VisionReader | TesseractReader:
    """Build the reader named by ``--reader``.

    ``env`` defaults to ``os.environ``. Pass a mapping in tests so a developer
    key already exported in the shell is not picked up.
    """
    provider = (name or "").strip().lower()
    if provider not in READER_NAMES:
        raise ValueError(
            f"Unknown reader {name!r}. Choose one of: {', '.join(READER_NAMES)}."
        )
    if provider == "tesseract":
        return TesseractReader()

    source = os.environ if env is None else env
    key_var = KEY_ENV[provider]
    api_key = (source.get(key_var) or "").strip()
    if not api_key:
        raise MissingApiKey(
            f"Set {key_var} to use --reader {provider}. "
            "The key is read from the environment and is not a CLI flag."
        )
    resolved = resolve_model(provider, model, source)
    common = dict(
        model=resolved,
        api_key=api_key,
        session=session,
        sleep=sleep,
        timeout=timeout,
        max_http_retries=max_http_retries,
    )
    if provider == "grok":
        return OpenAICompatibleReader(
            provider="grok",
            endpoint="https://api.x.ai/v1/chat/completions",
            reasoning_effort="low",
            **common,
        )
    if provider == "openai":
        return OpenAICompatibleReader(
            provider="openai",
            endpoint="https://api.openai.com/v1/chat/completions",
            **common,
        )
    return GeminiReader(**common)
