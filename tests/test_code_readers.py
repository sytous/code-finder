"""Vision readers, with provider HTTP mocked. No network and no API keys."""

from __future__ import annotations

import base64
import json
import sys
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from code_readers import (  # noqa: E402
    CODE_RE,
    DEFAULT_MODELS,
    KEY_ENV,
    PROMPT,
    RETRY_NOTE,
    GeminiReader,
    MissingApiKey,
    OpenAICompatibleReader,
    ReadOutcome,
    TesseractReader,
    extract_code,
    jpeg_base64,
    make_reader,
    normalize_model_text,
    outcome_record,
    score_read,
)
from digikala_code_finder import CHARSET, looks_like_code  # noqa: E402


def tiny_image() -> Image.Image:
    image = Image.new("RGB", (32, 32), (30, 30, 30))
    for x in range(8, 24):
        for y in range(8, 14):
            image.putpixel((x, y), (180, 20, 20))
    return image


class FakeResponse:
    def __init__(self, status: int, payload, headers=None):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}
        if isinstance(payload, str):
            self.text = payload
        else:
            self.text = json.dumps(payload)

    def json(self):
        if isinstance(self._payload, str):
            raise ValueError("not json")
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        if not self.responses:
            raise AssertionError("unexpected extra POST")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def chat_body(text: str) -> dict:
    return {"choices": [{"message": {"content": text}}]}


class ExtractCodeTests(unittest.TestCase):
    def test_regex_matches_real_examples(self):
        for code in ("DKF#+2", "DKE%M?", "DK%MT&", "DKN+NK", "DK37#%", "DK?F?K"):
            self.assertRegex(code, CODE_RE)
            self.assertEqual(extract_code(code), code)
            self.assertTrue(looks_like_code(code))

    def test_every_charset_character_is_accepted(self):
        for char in CHARSET:
            code = f"DK{char}A1B"
            self.assertEqual(len(code), 6, code)
            self.assertEqual(extract_code(code), code)

    def test_cleanup_still_requires_a_full_match(self):
        self.assertEqual(extract_code("  dkf#+2 \n"), "DKF#+2")
        self.assertEqual(extract_code("DKF\n#+2"), "DKF#+2")
        self.assertEqual(extract_code("```\nDKE%M?\n```"), "DKE%M?")
        self.assertEqual(extract_code("```text\nDK%MT&\n```"), "DK%MT&")
        self.assertEqual(extract_code('"DKN+NK"'), "DKN+NK")
        self.assertEqual(extract_code("`DK37#%`"), "DK37#%")
        self.assertEqual(normalize_model_text(" dkf#+2 "), "DKF#+2")

    def test_rejects_text_that_is_not_exactly_the_code(self):
        for text in (
            "",
            "   ",
            "DK",
            "DKABC",
            "DKF#+22",
            "DKF#+2.",
            "The code is DKF#+2",
            "DKF#+2 extra",
            "DK!A1B",
            "hello",
            None,
        ):
            self.assertIsNone(extract_code(text), text)
            self.assertFalse(looks_like_code(text))

    def test_prompt_states_the_rules(self):
        for symbol in ("#", "%", "&", "+", "?"):
            self.assertIn(symbol, PROMPT)
        self.assertIn("exactly 6", PROMPT)
        self.assertIn("DK", PROMPT)
        self.assertIn("DK", RETRY_NOTE)


class ScoreTests(unittest.TestCase):
    def outcome(self, **kwargs) -> ReadOutcome:
        base = dict(
            code=None,
            raw=None,
            uncertain=False,
            error=None,
            provider="openai",
            model="m",
            attempts=1,
        )
        base.update(kwargs)
        return ReadOutcome(**base)

    def test_categories(self):
        self.assertEqual(score_read("DKF#+2", self.outcome(code="DKF#+2", raw="DKF#+2")), "ok")
        self.assertEqual(score_read("DKF#+2", self.outcome(code="DKAAAA", raw="DKAAAA")), "wrong")
        self.assertEqual(
            score_read("DKF#+2", self.outcome(raw="nope", uncertain=True, attempts=2)),
            "uncertain",
        )
        self.assertEqual(score_read("DKF#+2", self.outcome(error="HTTP 401")), "error")
        self.assertEqual(score_read(None, self.outcome(code="DKF#+2")), "unlabeled")
        # A later HTTP failure still keeps the invalid first answer as uncertain.
        self.assertEqual(
            score_read(
                "DKF#+2",
                self.outcome(raw="nope", uncertain=True, error="HTTP 429", attempts=2),
            ),
            "uncertain",
        )

    def test_outcome_record_has_no_secret_fields(self):
        record = outcome_record(self.outcome(code="DKF#+2", raw="DKF#+2"))
        self.assertEqual(record["code"], "DKF#+2")
        self.assertNotIn("api_key", record)
        self.assertEqual(outcome_record(None)["code"], None)
        self.assertFalse(outcome_record(None)["uncertain"])


class ReaderHttpTests(unittest.TestCase):
    KEY = "unit-test-key-openai-9f3a"

    def reader(self, session, provider="openai", **kwargs):
        endpoint = (
            "https://api.x.ai/v1/chat/completions"
            if provider == "grok"
            else "https://api.openai.com/v1/chat/completions"
        )
        return OpenAICompatibleReader(
            provider=provider,
            endpoint=endpoint,
            model="test-model",
            api_key=self.KEY,
            reasoning_effort="low" if provider == "grok" else None,
            session=session,
            sleep=kwargs.pop("sleep", lambda _seconds: None),
            max_http_retries=kwargs.pop("max_http_retries", 4),
            **kwargs,
        )

    def test_openai_sends_base64_jpeg_and_keeps_the_key_in_the_header(self):
        session = FakeSession([FakeResponse(200, chat_body("DKF#+2"))])
        outcome = self.reader(session).read(tiny_image())
        self.assertEqual(outcome.code, "DKF#+2")
        self.assertFalse(outcome.uncertain)
        self.assertEqual(outcome.attempts, 1)
        self.assertEqual(len(session.calls), 1)
        call = session.calls[0]
        self.assertEqual(call["url"], "https://api.openai.com/v1/chat/completions")
        self.assertNotIn(self.KEY, call["url"])
        self.assertNotIn(self.KEY, json.dumps(call["json"]))
        self.assertEqual(call["headers"]["Authorization"], f"Bearer {self.KEY}")
        self.assertEqual(call["json"]["model"], "test-model")
        self.assertEqual(call["json"]["temperature"], 0)
        self.assertNotIn("reasoning_effort", call["json"])
        content = call["json"]["messages"][0]["content"]
        self.assertEqual(content[0]["text"], PROMPT)
        data_url = content[1]["image_url"]["url"]
        self.assertTrue(data_url.startswith("data:image/jpeg;base64,"))
        self.assertEqual(content[1]["image_url"]["detail"], "high")
        encoded = data_url.split(",", 1)[1]
        self.assertTrue(base64.b64decode(encoded).startswith(b"\xff\xd8"))
        self.assertNotIn(self.KEY, repr(self.reader(session)))

    def test_grok_uses_xai_and_low_reasoning(self):
        session = FakeSession([FakeResponse(200, chat_body("DKE%M?"))])
        outcome = self.reader(session, provider="grok").read(tiny_image())
        self.assertEqual(outcome.code, "DKE%M?")
        call = session.calls[0]
        self.assertEqual(call["url"], "https://api.x.ai/v1/chat/completions")
        self.assertEqual(call["json"]["reasoning_effort"], "low")
        self.assertNotIn(self.KEY, call["url"])
        self.assertNotIn(self.KEY, json.dumps(call["json"]))

    def test_joins_text_parts(self):
        body = {"choices": [{"message": {"content": [
            {"type": "text", "text": "DK"},
            {"type": "text", "text": "N+NK"},
        ]}}]}
        session = FakeSession([FakeResponse(200, body)])
        outcome = self.reader(session).read(tiny_image())
        self.assertEqual(outcome.code, "DKN+NK")

    def test_retries_once_when_the_text_is_invalid(self):
        session = FakeSession([
            FakeResponse(200, chat_body("nope")),
            FakeResponse(200, chat_body("DK%MT&")),
        ])
        outcome = self.reader(session).read(tiny_image())
        self.assertEqual(outcome.code, "DK%MT&")
        self.assertEqual(outcome.attempts, 2)
        self.assertFalse(outcome.uncertain)
        self.assertEqual(len(session.calls), 2)
        first = session.calls[0]["json"]["messages"][0]["content"][0]["text"]
        second = session.calls[1]["json"]["messages"][0]["content"][0]["text"]
        self.assertNotIn("previous reply", first)
        self.assertIn(RETRY_NOTE, second)

    def test_second_invalid_reply_is_uncertain_and_stops(self):
        session = FakeSession([
            FakeResponse(200, chat_body("nope")),
            FakeResponse(200, chat_body("still no")),
            FakeResponse(200, chat_body("DKF#+2")),
        ])
        outcome = self.reader(session).read(tiny_image())
        self.assertIsNone(outcome.code)
        self.assertTrue(outcome.uncertain)
        self.assertIsNone(outcome.error)
        self.assertEqual(outcome.raw, "still no")
        self.assertEqual(outcome.attempts, 2)
        self.assertEqual(len(session.calls), 2)

    def test_rate_limit_then_success(self):
        slept = []
        session = FakeSession([
            FakeResponse(429, {"error": {"message": "slow down"}}, {"Retry-After": "0"}),
            FakeResponse(200, chat_body("DKH5&5")),
        ])
        outcome = self.reader(session, sleep=slept.append).read(tiny_image())
        self.assertEqual(outcome.code, "DKH5&5")
        self.assertEqual(slept, [0.0])
        self.assertEqual(len(session.calls), 2)

    def test_rate_limit_is_exhausted_without_raising(self):
        session = FakeSession([
            FakeResponse(429, {"error": {"message": "slow down"}}, {"Retry-After": "0"}),
            FakeResponse(429, {"error": {"message": "slow down"}}, {"Retry-After": "0"}),
        ])
        outcome = self.reader(session, max_http_retries=2).read(tiny_image())
        self.assertIsNone(outcome.code)
        self.assertFalse(outcome.uncertain)
        self.assertIn("429", outcome.error or "")
        self.assertEqual(len(session.calls), 2)
        self.assertNotIn(self.KEY, outcome.error or "")

    def test_unsupported_temperature_is_retried_without_that_field(self):
        session = FakeSession([
            FakeResponse(400, {"error": {"message": "temperature is unsupported for this model"}}),
            FakeResponse(200, chat_body("DKF#+2")),
        ])
        outcome = self.reader(session).read(tiny_image())
        self.assertEqual(outcome.code, "DKF#+2")
        self.assertEqual(outcome.attempts, 1)
        self.assertEqual(session.calls[0]["json"]["temperature"], 0)
        self.assertNotIn("temperature", session.calls[1]["json"])
        self.assertEqual(len(session.calls), 2)

    def test_auth_error_is_not_retried_and_the_key_is_redacted(self):
        session = FakeSession([
            FakeResponse(401, {"error": {"message": f"bad key {self.KEY}"}}),
            FakeResponse(200, chat_body("DKF#+2")),
        ])
        outcome = self.reader(session).read(tiny_image())
        self.assertIsNone(outcome.code)
        self.assertIn("API key", outcome.error or "")
        self.assertNotIn(self.KEY, outcome.error or "")
        self.assertIn("***", outcome.error or "")
        self.assertEqual(len(session.calls), 1)

    def test_server_error_then_success(self):
        session = FakeSession([
            FakeResponse(503, {"error": {"message": "unavailable"}}, {"Retry-After": "0"}),
            FakeResponse(200, chat_body("DKX#A&")),
        ])
        outcome = self.reader(session, max_http_retries=3).read(tiny_image())
        self.assertEqual(outcome.code, "DKX#A&")

    def test_network_error_then_success(self):
        session = FakeSession([
            requests.ConnectionError("connection reset"),
            FakeResponse(200, chat_body("DKP%AU")),
        ])
        outcome = self.reader(session).read(tiny_image())
        self.assertEqual(outcome.code, "DKP%AU")
        self.assertEqual(len(session.calls), 2)

    def test_gemini_request_shape_and_thought_filtering(self):
        key = "unit-test-key-gemini-9f3a"
        body = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"text": "looking at the stripes", "thought": True},
                            {"text": "DK?F?K"},
                        ]
                    },
                }
            ]
        }
        session = FakeSession([FakeResponse(200, body)])
        reader = GeminiReader(
            model="gemini-test",
            api_key=key,
            session=session,
            sleep=lambda _seconds: None,
        )
        outcome = reader.read(tiny_image())
        self.assertEqual(outcome.code, "DK?F?K")
        call = session.calls[0]
        self.assertEqual(
            call["url"],
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent",
        )
        self.assertNotIn(key, call["url"])
        self.assertNotIn(key, json.dumps(call["json"]))
        self.assertEqual(call["headers"]["x-goog-api-key"], key)
        parts = call["json"]["contents"][0]["parts"]
        self.assertEqual(parts[0]["text"], PROMPT)
        self.assertEqual(parts[1]["inlineData"]["mimeType"], "image/jpeg")
        raw = base64.b64decode(parts[1]["inlineData"]["data"])
        self.assertTrue(raw.startswith(b"\xff\xd8"))
        self.assertEqual(call["json"]["generationConfig"]["temperature"], 0)

    def test_gemini_empty_candidates_is_an_error(self):
        session = FakeSession([FakeResponse(200, {"promptFeedback": {"blockReason": "SAFETY"}})])
        reader = GeminiReader(
            model="gemini-test",
            api_key="gemini-key",
            session=session,
            sleep=lambda _seconds: None,
        )
        outcome = reader.read(tiny_image())
        self.assertIsNone(outcome.code)
        self.assertIn("no candidates", outcome.error or "")
        self.assertNotIn("gemini-key", outcome.error or "")

    def test_jpeg_base64_is_decodable(self):
        encoded = jpeg_base64(tiny_image())
        opened = Image.open(BytesIO(base64.b64decode(encoded)))
        self.assertEqual(opened.size, (32, 32))


class FactoryTests(unittest.TestCase):
    def test_missing_key(self):
        for name, var in KEY_ENV.items():
            with self.assertRaises(MissingApiKey) as caught:
                make_reader(name, env={})
            self.assertIn(var, str(caught.exception))

    def test_model_flag_beats_env_and_env_beats_default(self):
        reader = make_reader(
            "openai",
            model="gpt-from-flag",
            env={"OPENAI_API_KEY": "k", "OPENAI_MODEL": "gpt-from-env"},
        )
        self.assertEqual(reader.model, "gpt-from-flag")
        self.assertNotIn("k", repr(reader))

        reader = make_reader("openai", env={"OPENAI_API_KEY": "k", "OPENAI_MODEL": "gpt-from-env"})
        self.assertEqual(reader.model, "gpt-from-env")

        reader = make_reader("grok", env={"XAI_API_KEY": "k"})
        self.assertEqual(reader.model, DEFAULT_MODELS["grok"])
        self.assertEqual(reader.endpoint, "https://api.x.ai/v1/chat/completions")

        reader = make_reader("gemini", env={"GEMINI_API_KEY": "k"})
        self.assertEqual(reader.model, DEFAULT_MODELS["gemini"])
        self.assertIsInstance(reader, GeminiReader)

    def test_blank_key_is_missing(self):
        with self.assertRaises(MissingApiKey):
            make_reader("openai", env={"OPENAI_API_KEY": "   "})

    def test_unknown_reader(self):
        with self.assertRaises(ValueError):
            make_reader("claude", env={})

    def test_tesseract_factory_needs_no_key(self):
        reader = make_reader("tesseract", env={})
        self.assertIsInstance(reader, TesseractReader)

    def test_tesseract_accepts_a_valid_read_and_marks_invalid_uncertain(self):
        image = tiny_image()
        valid = TesseractReader(ocr_func=lambda _image: "dkf#+2").read(image)
        self.assertEqual(valid.code, "DKF#+2")
        self.assertFalse(valid.uncertain)
        self.assertEqual(valid.attempts, 1)

        invalid = TesseractReader(ocr_func=lambda _image: "nope").read(image)
        self.assertIsNone(invalid.code)
        self.assertTrue(invalid.uncertain)
        self.assertEqual(invalid.raw, "nope")

    def test_tesseract_missing_binary_is_an_error(self):
        image = tiny_image()
        with patch("code_readers.tesseract_unavailable_reason", return_value="missing binary"):
            outcome = TesseractReader().read(image)
        self.assertEqual(outcome.error, "missing binary")
        self.assertIsNone(outcome.code)
        self.assertFalse(outcome.uncertain)


if __name__ == "__main__":
    unittest.main()
