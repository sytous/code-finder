"""Benchmark scoring, uncertain output files, and CLI selection."""

from __future__ import annotations

import io
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from code_readers import ReadOutcome  # noqa: E402
from digikala_code_finder import (  # noqa: E402
    _write_outputs,
    build_parser,
    main,
    run_benchmark,
)


def write_image(folder: Path, name: str) -> None:
    Image.new("RGB", (8, 8), (0, 0, 0)).save(folder / name)


class ScriptedReader:
    provider = "scripted"
    model = "scripted-model"

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def read(self, image):
        self.calls += 1
        return self.outcomes.pop(0)


def outcome(**kwargs) -> ReadOutcome:
    base = dict(
        code=None,
        raw=None,
        uncertain=False,
        error=None,
        provider="scripted",
        model="scripted-model",
        attempts=1,
    )
    base.update(kwargs)
    return ReadOutcome(**base)


class BenchmarkTests(unittest.TestCase):
    def test_accuracy_counts_wrong_uncertain_and_skips_unlabeled(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_image(folder, "DKAAAA_dkp-1.png")
            write_image(folder, "DKBBBB_dkp-2.png")
            write_image(folder, "DKCCCC_dkp-3.png")
            write_image(folder, "not-a-label.png")
            reader = ScriptedReader([
                outcome(code="DKAAAA", raw="DKAAAA"),
                outcome(code="DKZZZZ", raw="DKZZZZ"),
                outcome(raw="??", uncertain=True, attempts=2),
            ])
            buffer = io.StringIO()
            with patch("sys.stdout", buffer):
                code = run_benchmark(folder, reader)
            text = buffer.getvalue()
        self.assertEqual(code, 0)
        self.assertEqual(reader.calls, 3)
        self.assertIn("Accuracy: 1/3 (33.3%)", text)
        self.assertIn("Correct: 1", text)
        self.assertIn("Wrong: 1", text)
        self.assertIn("Uncertain: 1", text)
        self.assertIn("Errors: 0", text)
        self.assertIn("Unlabeled: 1", text)
        self.assertIn("reader=scripted model=scripted-model", text)
        self.assertIn("UNLABELED", text)

    def test_reader_exception_is_an_error_row(self):
        class Boom:
            provider = "boom"
            model = "m"

            def read(self, image):
                raise RuntimeError("provider exploded")

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_image(folder, "DKAAAA_dkp-1.png")
            buffer = io.StringIO()
            with patch("sys.stdout", buffer):
                code = run_benchmark(folder, Boom())
        self.assertEqual(code, 0)
        self.assertIn("Errors: 1", buffer.getvalue())
        self.assertIn("provider exploded", buffer.getvalue())
        self.assertIn("Accuracy: 0/1 (0.0%)", buffer.getvalue())

    def test_missing_folder(self):
        buffer = io.StringIO()
        with patch("sys.stderr", buffer):
            code = run_benchmark(Path("/tmp/does-not-exist-digikala-benchmark"), ScriptedReader([]))
        self.assertEqual(code, 2)
        self.assertIn("Not a directory", buffer.getvalue())


class OutputTests(unittest.TestCase):
    def test_uncertain_is_recorded_and_codes_txt_stays_confirmed(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            _write_outputs(
                folder,
                [
                    {
                        "product_id": 1,
                        "code": "DKF#+2",
                        "ocr_raw": "DKF#+2",
                        "uncertain": False,
                        "reader": "openai",
                        "model": "gpt-test",
                        "reader_error": None,
                        "url": "https://www.digikala.com/product/dkp-1/",
                        "image_url": "https://example.test/a.jpg",
                        "crop": "crops/DKF#+2_dkp-1.jpg",
                        "title": "ok",
                    },
                    {
                        "product_id": 2,
                        "code": None,
                        "ocr_raw": "NOPE",
                        "uncertain": True,
                        "reader": "gemini",
                        "model": "gemini-test",
                        "reader_error": None,
                        "url": "https://www.digikala.com/product/dkp-2/",
                        "image_url": "https://example.test/b.jpg",
                        "crop": "crops/UNREAD_dkp-2.jpg",
                        "title": "unsure",
                    },
                    {
                        "product_id": 3,
                        "code": None,
                        "ocr_raw": None,
                        "uncertain": False,
                        "reader": "grok",
                        "model": "grok-test",
                        "reader_error": "grok HTTP 429: slow down",
                        "url": "",
                        "image_url": "https://example.test/c.jpg",
                        "crop": "crops/UNREAD_dkp-3.jpg",
                        "title": "err",
                    },
                ],
            )
            codes = (folder / "codes.txt").read_text(encoding="utf-8")
            uncertain = (folder / "uncertain.txt").read_text(encoding="utf-8")
            tsv = (folder / "results.tsv").read_text(encoding="utf-8")
            results = (folder / "results.json").read_text(encoding="utf-8")
        self.assertEqual(codes.strip(), "DKF#+2")
        self.assertIn("2\tNOPE\tgemini\tgemini-test", uncertain)
        self.assertNotIn("DKF#+2", uncertain)
        self.assertIn("yes", tsv)
        self.assertIn("grok HTTP 429: slow down", tsv)
        self.assertIn("DKF#+2", results)
        self.assertNotIn("unit-test-key", results)


class CliTests(unittest.TestCase):
    def test_parser_accepts_reader_model_and_benchmark(self):
        args = build_parser().parse_args(
            ["--benchmark", "samples", "--reader", "grok", "--model", "grok-4.7"]
        )
        self.assertEqual(args.reader, "grok")
        self.assertEqual(args.model, "grok-4.7")
        self.assertEqual(args.benchmark, "samples")

    def test_parser_rejects_unknown_reader(self):
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["--reader", "claude"])

    def test_benchmark_requires_a_reader(self):
        err = io.StringIO()
        with patch("sys.stderr", err):
            code = main(["--benchmark", "samples"])
        self.assertEqual(code, 2)
        self.assertIn("--reader", err.getvalue())

    def test_benchmark_is_exclusive(self):
        err = io.StringIO()
        with patch("sys.stderr", err):
            code = main([
                "--benchmark",
                "samples",
                "--url",
                "https://www.digikala.com/product/dkp-1/",
                "--reader",
                "tesseract",
            ])
        self.assertEqual(code, 2)

    def test_missing_api_key_exits_before_any_request(self):
        err = io.StringIO()
        cleared = {name: "" for name in ("XAI_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")}
        with patch.dict(os.environ, cleared, clear=False), patch("sys.stderr", err):
            code = main(["--benchmark", "does-not-matter", "--reader", "openai"])
        self.assertEqual(code, 2)
        self.assertIn("OPENAI_API_KEY", err.getvalue())

    def test_main_benchmark_uses_the_selected_reader_and_model(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_image(folder, "DKAAAA_dkp-1.png")
            reader = ScriptedReader([outcome(code="DKAAAA", raw="DKAAAA")])
            out = io.StringIO()
            with patch("digikala_code_finder.make_reader", return_value=reader) as factory, patch(
                "sys.stdout", out
            ):
                code = main([
                    "--benchmark",
                    str(folder),
                    "--reader",
                    "gemini",
                    "--model",
                    "gemini-test",
                ])
        self.assertEqual(code, 0)
        self.assertEqual(factory.call_args.args[0], "gemini")
        self.assertEqual(factory.call_args.kwargs["model"], "gemini-test")
        self.assertIn("Accuracy: 1/1 (100.0%)", out.getvalue())

    def test_ocr_flag_selects_tesseract(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_image(folder, "DKAAAA_dkp-1.png")
            reader = ScriptedReader([outcome(code="DKAAAA", raw="DKAAAA")])
            with patch("digikala_code_finder.make_reader", return_value=reader) as factory, patch(
                "sys.stdout", io.StringIO()
            ):
                code = main(["--benchmark", str(folder), "--ocr"])
        self.assertEqual(code, 0)
        self.assertEqual(factory.call_args.args[0], "tesseract")


if __name__ == "__main__":
    unittest.main()
