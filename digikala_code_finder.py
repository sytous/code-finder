#!/usr/bin/env python3
"""Find Digikala product-gallery images that contain a hidden DK code.

Given a Digikala search or product URL, this tool:

1. Collects product IDs from Digikala's public JSON API (api.digikala.com)
2. Fetches each product's official gallery (not user-uploaded photos)
3. Detects the special 480x480 code image (dark striped background, red letters)
4. Saves the crop and, when a reader is selected, tries to read the code

Codes are always 6 characters on two lines and start with "DK". The alphabet
is A-Z, 0-9, and the symbols # % & + ?. Pass --reader grok, openai, or gemini
to read the crop with a vision model (API keys from the environment), or
--reader tesseract / --ocr for the local engine. --benchmark scores a folder
of labeled images. See code_readers.py for the request, the regex check, and
the single retry.

The public API often blocks datacenter IPs or clients without browser-like
headers (HTTP 403 HTML, or a JSON {"status": 404}). This script sends
realistic browser headers, retries on 429, and rate-limits itself, but it
cannot bypass an IP block.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, unquote

import numpy as np
import requests
from PIL import Image, ImageOps

from code_readers import (
    CODE_RE,
    MissingApiKey,
    ReadOutcome,
    make_reader,
    outcome_record,
    score_read,
)

API_ORIGIN = "https://api.digikala.com"
SITE_ORIGIN = "https://www.digikala.com"
STATIC_BASE = "https://dkstatics-public.digikala.com/digikala-products/"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "fa-IR,fa;q=0.9,en-US;q=0.8,en;q=0.7",
    "Origin": SITE_ORIGIN,
    "Referer": f"{SITE_ORIGIN}/",
}

CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#%&+?"

# Working thresholds from the manual scan (200x200 preview).
RED_FRAC_MIN = 0.08
DARK_FRAC_MIN = 0.20

# Official code images are 480x480 JPEGs. Ignore wide banners and large
# square promo shots. Allow a little size tolerance around 480.
CODE_SIZE_MIN = 400
CODE_SIZE_MAX = 700


class ApiError(RuntimeError):
    """Raised when the Digikala API cannot be used."""

    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    return session


def _is_block_page(response: requests.Response) -> bool:
    ctype = (response.headers.get("Content-Type") or "").lower()
    if "text/html" in ctype and response.status_code in {401, 403, 429, 503}:
        return True
    text = response.text[:200].lower()
    return "خطای ۴۰۳" in response.text[:2000] or "access denied" in text


def api_get(
    session: requests.Session,
    url: str,
    params: list[tuple[str, str]] | dict[str, Any] | None = None,
    *,
    retries: int = 5,
    delay: float = 0.6,
    expect_json: bool = True,
    timeout: float = 25.0,
) -> requests.Response:
    """GET with polite retries. Honors 429 / Retry-After and backs off on 5xx."""
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        if attempt > 1 or delay:
            # Always wait a little between API calls; wait longer on retries.
            time.sleep(delay if attempt == 1 else delay * (2 ** (attempt - 2)))
        try:
            response = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_exc = exc
            continue

        if response.status_code == 429:
            wait = _retry_after(response, default=delay * (2 ** attempt))
            print(f"HTTP 429 from {url} — sleeping {wait:.1f}s (attempt {attempt}/{retries})", file=sys.stderr)
            time.sleep(wait)
            continue

        if response.status_code in {500, 502, 503, 504} and attempt < retries:
            print(
                f"HTTP {response.status_code} from {url} — retrying "
                f"({attempt}/{retries})",
                file=sys.stderr,
            )
            continue

        if _is_block_page(response) or response.status_code == 403:
            raise ApiError(
                "Digikala API returned HTTP {0}. The API often blocks datacenter "
                "IPs and requests that do not look like a browser. This script "
                "already sends a browser User-Agent, Accept, Origin, and Referer. "
                "Try again from a residential / Iranian IP, or open the same URL "
                "in a browser to confirm the API is reachable.".format(response.status_code),
                status=response.status_code,
                body=response.text[:500],
            )

        if expect_json:
            ctype = (response.headers.get("Content-Type") or "").lower()
            if response.status_code == 404:
                # Digikala sometimes answers {"status":404} for real misses,
                # and also for requests it will not serve from this IP.
                raise ApiError(
                    "Digikala API returned HTTP 404 for {0}. If this endpoint "
                    "should exist, the request is likely blocked or filtered "
                    "for this network (some IPs get a JSON {{\"status\": 404}} "
                    "instead of a 403 page).".format(url),
                    status=404,
                    body=response.text[:500],
                )
            if "json" not in ctype and not response.text.lstrip().startswith("{"):
                raise ApiError(
                    f"Expected JSON from {url}, got HTTP {response.status_code} "
                    f"({ctype}).",
                    status=response.status_code,
                    body=response.text[:500],
                )
        return response

    raise ApiError(f"Giving up on {url} after {retries} attempts: {last_exc}")


def _retry_after(response: requests.Response, default: float) -> float:
    raw = response.headers.get("Retry-After")
    if not raw:
        return max(default, 2.0)
    try:
        return max(float(raw), 1.0)
    except ValueError:
        return max(default, 2.0)


def download_bytes(
    session: requests.Session,
    url: str,
    *,
    retries: int = 4,
    delay: float = 0.2,
    timeout: float = 25.0,
) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        if delay:
            time.sleep(delay if attempt == 1 else delay * (2 ** (attempt - 1)))
        try:
            response = session.get(url, timeout=timeout, headers={
                **session.headers,
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            })
        except requests.RequestException as exc:
            last_exc = exc
            continue
        if response.status_code == 429 and attempt < retries:
            time.sleep(_retry_after(response, delay * (2 ** attempt)))
            continue
        if response.status_code >= 500 and attempt < retries:
            continue
        response.raise_for_status()
        return response.content
    raise RuntimeError(f"Failed to download {url}: {last_exc}")


# ---------------------------------------------------------------------------
# URL parsing
# ---------------------------------------------------------------------------

def parse_input_url(url: str) -> tuple[str, Any]:
    """Turn a Digikala web or API URL into ('search', api_url, params) or ('product', id)."""
    url = unquote(url.strip())
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path = parsed.path
    params = parse_qsl(parsed.query, keep_blank_values=True)

    product_match = re.search(r"(?:/product/dkp-|/product/)(\d+)", path)
    if product_match and "search" not in path:
        return ("product", int(product_match.group(1)))

    # Already an API URL.
    if "api.digikala.com" in host:
        if re.search(r"/product/(\d+)", path):
            return ("product", int(re.search(r"/product/(\d+)", path).group(1)))
        base = f"{parsed.scheme}://{parsed.netloc}{path}"
        if not base.endswith("/"):
            base += "/"
        return ("search", base, params)

    category_match = re.search(r"/search/category-([^/?#]+)", path)
    if category_match:
        slug = category_match.group(1)
        return ("search", f"{API_ORIGIN}/v1/categories/{slug}/search/", params)

    category_alt = re.search(r"/categories/([^/?#]+)", path)
    if category_alt and "search" not in path:
        slug = category_alt.group(1)
        return ("search", f"{API_ORIGIN}/v1/categories/{slug}/search/", params)

    if "/search" in path or host.endswith("digikala.com"):
        # Generic search, including ?categories[0]=...&sort=7
        return ("search", f"{API_ORIGIN}/v1/search/", params)

    raise ValueError(f"Unrecognized Digikala URL: {url}")


def with_page(params: list[tuple[str, str]], page: int) -> list[tuple[str, str]]:
    out = [(k, v) for k, v in params if k != "page"]
    out.append(("page", str(page)))
    return out


# ---------------------------------------------------------------------------
# Product list + official gallery
# ---------------------------------------------------------------------------

def iter_search_products(
    session: requests.Session,
    api_url: str,
    params: list[tuple[str, str]],
    max_products: int,
    *,
    retries: int,
    delay: float,
) -> Iterator[dict[str, Any]]:
    """Yield compact product dicts from paginated search results."""
    yielded = 0
    page = 1
    total_pages = 1
    while yielded < max_products and page <= total_pages:
        response = api_get(
            session,
            api_url,
            with_page(params, page),
            retries=retries,
            delay=delay,
        )
        payload = response.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            raise ApiError(
                f"Unexpected search payload from {api_url}: {str(payload)[:300]}",
                status=response.status_code,
                body=str(payload)[:500],
            )
        products = data.get("products") or []
        pager = data.get("pager") or {}
        total_pages = int(pager.get("total_pages") or page)
        if page == 1:
            total_items = pager.get("total_items") or pager.get("total_rows") or "?"
            print(
                f"Search OK: page 1/{total_pages}, ~{total_items} products listed",
                file=sys.stderr,
            )
        if not products:
            break
        for product in products:
            yield product
            yielded += 1
            if yielded >= max_products:
                return
        page += 1


def fetch_product(session: requests.Session, product_id: int, *, retries: int, delay: float) -> dict[str, Any]:
    """Full product payload, including the official image gallery."""
    url = f"{API_ORIGIN}/v2/product/{product_id}/"
    response = api_get(session, url, retries=retries, delay=delay)
    payload = response.json()
    product = (payload.get("data") or {}).get("product")
    if not product:
        raise ApiError(
            f"Product {product_id} payload had no data.product",
            status=response.status_code,
            body=str(payload)[:500],
        )
    return product


def official_gallery_urls(product: dict[str, Any]) -> list[str]:
    """Return official product-gallery image URLs only (never user photos).

    Uses product['images']['main'] and product['images']['list']. User review
    photos live under comments / user files and are ignored on purpose.
    """
    images = product.get("images") or {}
    entries: list[Any] = []
    if images.get("main"):
        entries.append(images["main"])
    entries.extend(images.get("list") or [])

    urls: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        for candidate in _entry_urls(entry):
            cleaned = _prefer_static_url(candidate)
            key = cleaned.split("?")[0]
            if key not in seen:
                seen.add(key)
                urls.append(cleaned)
    return urls


def _entry_urls(entry: Any) -> list[str]:
    if entry is None:
        return []
    if isinstance(entry, str):
        return [entry]
    if isinstance(entry, list):
        out: list[str] = []
        for item in entry:
            out.extend(_entry_urls(item))
        return out
    if isinstance(entry, dict):
        for key in ("url", "urls", "image", "src"):
            if key in entry:
                return _entry_urls(entry[key])
    return []


def _prefer_static_url(url: str) -> str:
    """Drop aggressive resizes so we get a near-original (typically 480x480) file."""
    if not url.startswith("http"):
        url = urljoin(STATIC_BASE, url)
    # Keep a modest lfit if we want a cap, but the original is small. Strip
    # x-oss-process so the CDN returns the stored image.
    if "x-oss-process=" in url:
        url = url.split("x-oss-process=")[0].rstrip("?&")
    return url


# ---------------------------------------------------------------------------
# Detection + OCR
# ---------------------------------------------------------------------------

def load_image(data: bytes) -> Image.Image:
    from io import BytesIO
    return Image.open(BytesIO(data)).convert("RGB")


def is_ignored_size(width: int, height: int) -> bool:
    """Skip generic banners (e.g. 1200x171) and large promo squares (1024x1024)."""
    if width <= 0 or height <= 0:
        return True
    # Explicit promo / banner sizes mentioned during the manual scan.
    if (width, height) == (1024, 1024):
        return True
    aspect = width / height
    if aspect >= 2.5 or aspect <= 0.4:
        return True  # wide banners / tall strips
    # Official code images are ~480 square. Allow a window around that.
    if not (CODE_SIZE_MIN <= width <= CODE_SIZE_MAX and CODE_SIZE_MIN <= height <= CODE_SIZE_MAX):
        return True
    if abs(width - height) > 40:
        return True
    return False


def red_dark_scores(image: Image.Image) -> tuple[float, float]:
    """Red-letter fraction and dark-background fraction on a 200x200 preview."""
    arr = np.asarray(image.resize((200, 200), Image.Resampling.BILINEAR), dtype=np.int16)
    red, green, blue = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    red_frac = float(((red > 100) & (red > 2 * green) & (red > 2 * blue)).mean())
    dark_frac = float((arr.sum(axis=2) < 150).mean())
    return red_frac, dark_frac


def is_code_image(image: Image.Image) -> tuple[bool, float, float]:
    if is_ignored_size(*image.size):
        return False, 0.0, 0.0
    red_frac, dark_frac = red_dark_scores(image)
    hit = red_frac > RED_FRAC_MIN and dark_frac > DARK_FRAC_MIN
    return hit, red_frac, dark_frac


def red_mask(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, green, blue = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    return (red > 100) & (red > 2 * green) & (red > 2 * blue)


def _morph_close_vertical(mask: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Close the horizontal stripe gaps inside the red letters."""
    height, width = mask.shape
    pad = kernel // 2
    padded = np.pad(mask, ((pad, pad), (0, 0)), constant_values=False)
    dilated = np.zeros_like(mask, dtype=bool)
    for offset in range(kernel):
        dilated |= padded[offset : offset + height]
    padded = np.pad(dilated, ((pad, pad), (0, 0)), constant_values=False)
    eroded = np.ones_like(mask, dtype=bool)
    for offset in range(kernel):
        eroded &= padded[offset : offset + height]
    return eroded


def _line_bands(mask: np.ndarray) -> list[tuple[int, int]]:
    projection = mask.mean(axis=1)
    active = projection > 0.02
    bands: list[tuple[int, int]] = []
    index = 0
    n = len(active)
    while index < n:
        if active[index]:
            end = index
            while end < n and active[end]:
                end += 1
            if end - index > 20:
                bands.append((index, end))
            index = end
        else:
            index += 1
    if len(bands) >= 2:
        bands = sorted(bands, key=lambda band: band[1] - band[0], reverse=True)[:2]
        return sorted(bands)
    mid = mask.shape[0] // 2
    return [(0, mid), (mid, mask.shape[0])]


def try_ocr(image: Image.Image) -> str | None:
    """Best-effort Tesseract read. Returns a cleaned string or None if unavailable.

    These letters are drawn with horizontal stripes on a striped background and
    include symbols (# % & + ?). Tesseract is often unreliable here — treat the
    result as a hint and always keep the saved crop for a human read.
    """
    try:
        import pytesseract
    except ImportError:
        print("pytesseract is not installed; skip --ocr or pip install pytesseract", file=sys.stderr)
        return None

    mask = _morph_close_vertical(red_mask(image), kernel=5)
    parts: list[str] = []
    for y0, y1 in _line_bands(mask):
        top = max(0, y0 - 4)
        bottom = min(mask.shape[0], y1 + 4)
        row = mask[top:bottom]
        cols = np.where(row.any(axis=0))[0]
        if len(cols) == 0:
            continue
        left = max(0, int(cols[0]) - 4)
        right = min(mask.shape[1], int(cols[-1]) + 5)
        crop = row[:, left:right]
        # Black text on white, upscaled — Tesseract prefers this.
        pixels = (~crop).astype(np.uint8) * 255
        line = Image.fromarray(pixels, mode="L")
        line = ImageOps.expand(line, border=12, fill=255)
        line = line.resize((line.width * 3, line.height * 3), Image.Resampling.NEAREST)
        config = f"-c tessedit_char_whitelist={CHARSET} --oem 3 --psm 7"
        try:
            raw = pytesseract.image_to_string(line, config=config, lang="eng")
        except pytesseract.TesseractNotFoundError:
            print("Tesseract binary not found. Install tesseract-ocr to use --ocr.", file=sys.stderr)
            return None
        parts.append(re.sub(rf"[^{re.escape(CHARSET)}]", "", raw.upper()))
    text = "".join(parts)
    return text or None


def looks_like_code(text: str | None) -> bool:
    return bool(text and CODE_RE.match(text))


# ---------------------------------------------------------------------------
# Sample evaluation
# ---------------------------------------------------------------------------

def ground_truth_from_name(path: Path) -> str | None:
    name = path.name
    if "_dkp-" in name:
        return name.split("_dkp-")[0]
    return None


def iter_sample_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    return sorted(
        p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )


def run_test_samples(folder: Path, reader: Any | None = None) -> int:
    try:
        paths = iter_sample_images(folder)
    except NotADirectoryError:
        print(f"Not a directory: {folder}", file=sys.stderr)
        return 2
    if not paths:
        print(f"No images in {folder}", file=sys.stderr)
        return 1

    detected = 0
    labeled = 0
    exact = 0
    misses: list[str] = []
    mismatches: list[str] = []

    for path in paths:
        image = Image.open(path).convert("RGB")
        hit, red_frac, dark_frac = is_code_image(image)
        truth = ground_truth_from_name(path)
        if hit:
            detected += 1
        else:
            misses.append(f"{path.name} size={image.size} red={red_frac:.3f} dark={dark_frac:.3f}")
        if reader is not None and truth is not None:
            try:
                outcome = reader.read(image)
            except Exception as exc:  # noqa: BLE001 — one image should not abort the sample run
                outcome = ReadOutcome(
                    code=None,
                    raw=None,
                    uncertain=False,
                    error=str(exc),
                    provider=getattr(reader, "provider", ""),
                    model=getattr(reader, "model", ""),
                    attempts=1,
                )
            labeled += 1
            if score_read(truth, outcome) == "ok":
                exact += 1
            elif len(mismatches) < 8:
                mismatches.append(
                    f"  {truth!r} -> {outcome.code!r} raw={outcome.raw!r} "
                    f"uncertain={outcome.uncertain} ({path.name})"
                )

    print(f"Samples: {len(paths)}")
    print(f"Detector hits: {detected}/{len(paths)}")
    if misses:
        print("Detector misses:")
        for line in misses[:10]:
            print(" ", line)
    if reader is not None:
        kind = "OCR" if reader.provider == "tesseract" else f"Reader {reader.provider}/{reader.model}"
        print(f"{kind} exact matches on labeled filenames: {exact}/{labeled}")
        if labeled:
            print(f"{kind} accuracy: {exact / labeled:.1%}")
        if mismatches:
            print("Example mismatches (first few):")
            print("\n".join(mismatches))
        if reader.provider == "tesseract":
            print(
                "Note: these code letters are striped and include # % & + ?. "
                "Tesseract is a hint only; use the saved crops or a vision reader."
            )
    return 0


def run_benchmark(folder: Path, reader: Any) -> int:
    """Score ``reader`` on images named ``CODE_dkp-ID.ext``.

    Accuracy is exact matches divided by labeled images. Uncertain reads and
    request errors count as not correct. Unlabeled filenames are listed and
    left out of the denominator. This does not change detection.
    """
    try:
        paths = iter_sample_images(folder)
    except NotADirectoryError:
        print(f"Not a directory: {folder}", file=sys.stderr)
        return 2
    if not paths:
        print(f"No images in {folder}", file=sys.stderr)
        return 2

    print(f"Benchmark: {len(paths)} images, reader={reader.provider} model={reader.model}")
    counts = {"ok": 0, "wrong": 0, "uncertain": 0, "error": 0, "unlabeled": 0}
    detected = 0
    for path in paths:
        truth = ground_truth_from_name(path)
        try:
            image = Image.open(path).convert("RGB")
        except OSError as exc:
            counts["error" if truth is not None else "unlabeled"] += 1
            print(f"ERROR     truth={truth or '-'} pred=- error=could not open image ({exc})  {path.name}")
            continue
        hit, _, _ = is_code_image(image)
        detected += int(hit)
        # Unlabeled files are not sent to the reader (no ground truth, and a
        # vision call would spend quota on a row that cannot affect accuracy).
        if truth is None:
            counts["unlabeled"] += 1
            print(f"UNLABELED truth=- pred=-  {path.name}")
            continue
        try:
            outcome = reader.read(image)
        except Exception as exc:  # noqa: BLE001 — one bad image should not abort the run
            outcome = ReadOutcome(
                code=None,
                raw=None,
                uncertain=False,
                error=str(exc),
                provider=getattr(reader, "provider", ""),
                model=getattr(reader, "model", ""),
                attempts=1,
            )
        status = score_read(truth, outcome)
        counts[status] += 1
        print(_format_benchmark_row(path.name, truth, outcome, status))

    labeled = counts["ok"] + counts["wrong"] + counts["uncertain"] + counts["error"]
    print(f"Detector hits: {detected}/{len(paths)} (not part of reader accuracy)")
    print(f"Labeled: {labeled}")
    print(f"Correct: {counts['ok']}")
    print(f"Wrong: {counts['wrong']}")
    print(f"Uncertain: {counts['uncertain']}")
    print(f"Errors: {counts['error']}")
    print(f"Unlabeled: {counts['unlabeled']}")
    if labeled:
        print(f"Accuracy: {counts['ok']}/{labeled} ({counts['ok'] / labeled:.1%})")
    else:
        print("Accuracy: n/a (no labeled images)")
    return 0


def _format_benchmark_row(name: str, truth: str | None, outcome: ReadOutcome, status: str) -> str:
    truth_s = truth or "-"
    pred = outcome.code or "-"
    extra = ""
    if status == "uncertain":
        extra = f" raw={outcome.raw!r}"
        if outcome.error:
            extra += f" error={outcome.error}"
    elif status == "error":
        extra = f" error={outcome.error}"
    elif status == "wrong":
        extra = f" raw={outcome.raw!r}"
    return f"{status.upper():<9} truth={truth_s} pred={pred}{extra}  {name}"


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------

def product_title(product: dict[str, Any]) -> str:
    return (
        product.get("title_fa")
        or product.get("title_en")
        or product.get("title")
        or ""
    )


def product_page_url(product_id: int) -> str:
    return f"{SITE_ORIGIN}/product/dkp-{product_id}/"


def safe_filename(code: str, product_id: int) -> str:
    # Spaces and slashes should not appear; keep # % & + ? in the name.
    slug = re.sub(r"[^\w#%&+?-]+", "_", code or "UNREAD", flags=re.UNICODE)
    return f"{slug}_dkp-{product_id}.jpg"


def scan(
    url: str,
    max_products: int,
    out_dir: Path,
    *,
    reader: Any | None = None,
    retries: int,
    delay: float,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(exist_ok=True)

    if reader is not None:
        print(f"Reader: {reader.provider} model={reader.model}", file=sys.stderr)
    session = make_session()
    kind_spec = parse_input_url(url)

    # Warm up the API origin (sets tracker cookies). Ignore the body.
    try:
        session.get(f"{API_ORIGIN}/", timeout=15)
    except requests.RequestException:
        pass

    products_meta: list[tuple[int, str]] = []
    if kind_spec[0] == "product":
        products_meta.append((kind_spec[1], ""))
    else:
        _, api_url, params = kind_spec
        print(f"Listing products from {api_url}", file=sys.stderr)
        for item in iter_search_products(
            session, api_url, params, max_products, retries=retries, delay=delay
        ):
            pid = int(item["id"])
            products_meta.append((pid, product_title(item)))
        print(f"Collected {len(products_meta)} product IDs", file=sys.stderr)

    results: list[dict[str, Any]] = []
    found = 0
    for index, (product_id, title) in enumerate(products_meta, start=1):
        print(f"[{index}/{len(products_meta)}] dkp-{product_id} {title}".rstrip(), file=sys.stderr)
        try:
            product = fetch_product(session, product_id, retries=retries, delay=delay)
        except ApiError as exc:
            print(f"  ! product API error: {exc}", file=sys.stderr)
            results.append({
                "product_id": product_id,
                "title": title,
                "url": product_page_url(product_id),
                "error": str(exc),
                "code": None,
            })
            # A block on the first product is fatal; later 404s on a single
            # product are skipped.
            if exc.status in {403} or (exc.status == 404 and index == 1 and kind_spec[0] != "product"):
                raise
            if exc.status == 403:
                raise
            continue
        except requests.RequestException as exc:
            print(f"  ! request failed: {exc}", file=sys.stderr)
            continue

        title = title or product_title(product)
        gallery = official_gallery_urls(product)
        if not gallery:
            print("  no official gallery images", file=sys.stderr)
            continue

        hit_record: dict[str, Any] | None = None
        for image_url in gallery:
            try:
                raw = download_bytes(session, image_url, delay=max(delay * 0.3, 0.15))
                image = load_image(raw)
            except Exception as exc:  # noqa: BLE001 — skip a bad image, keep going
                print(f"  skip image {image_url}: {exc}", file=sys.stderr)
                continue
            hit, red_frac, dark_frac = is_code_image(image)
            if not hit:
                continue
            try:
                outcome = reader.read(image) if reader is not None else None
            except Exception as exc:  # noqa: BLE001 — keep the crop; one read must not abort the scan
                outcome = ReadOutcome(
                    code=None,
                    raw=None,
                    uncertain=False,
                    error=str(exc),
                    provider=getattr(reader, "provider", ""),
                    model=getattr(reader, "model", ""),
                    attempts=1,
                )
            fields = outcome_record(outcome)
            code = fields["code"]
            crop_name = safe_filename(code or "UNREAD", product_id)
            crop_path = crops_dir / crop_name
            # Save a JPEG copy of the detected gallery image.
            try:
                image.convert("RGB").save(crop_path, format="JPEG", quality=95)
            except OSError as exc:
                print(f"  could not save crop: {exc}", file=sys.stderr)
                crop_path = None
            hit_record = {
                "product_id": product_id,
                "title": title,
                "url": product_page_url(product_id),
                "image_url": image_url,
                "image_size": [image.size[0], image.size[1]],
                "red_frac": round(red_frac, 4),
                "dark_frac": round(dark_frac, 4),
                "crop": str(crop_path) if crop_path else None,
                **fields,
            }
            found += 1
            shown = _format_found(code, outcome, reader is not None)
            print(f"FOUND  {shown}  dkp-{product_id}  {image_url}")
            if crop_path:
                print(f"       crop: {crop_path}")
            break  # one code image per product is enough
        if hit_record:
            results.append(hit_record)
        else:
            results.append({
                "product_id": product_id,
                "title": title,
                "url": product_page_url(product_id),
                "code": None,
                "image_url": None,
            })

    _write_outputs(out_dir, results)
    codes = [r["code"] for r in results if r.get("code")]
    uncertain_n = sum(1 for r in results if r.get("uncertain"))
    error_n = sum(1 for r in results if r.get("reader_error"))
    unread = sum(1 for r in results if r.get("image_url") and not r.get("code"))
    print(
        f"Done. Products scanned: {len(products_meta)}. "
        f"Code images found: {found}. "
        f"Codes read: {len(codes)}. "
        f"Uncertain: {uncertain_n}. "
        f"Reader errors: {error_n}. "
        f"Unread crops: {unread}.",
        file=sys.stderr,
    )
    if codes:
        print("Codes:", " ".join(codes))
    return results


def _write_outputs(out_dir: Path, results: list[dict[str, Any]]) -> None:
    json_path = out_dir / "results.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    codes_path = out_dir / "codes.txt"
    codes = [r["code"] for r in results if r.get("code")]
    codes_path.write_text(" ".join(codes) + ("\n" if codes else ""), encoding="utf-8")
    # Confirmed codes only go to codes.txt. Invalid model text is kept here.
    uncertain_path = out_dir / "uncertain.txt"
    uncertain_lines = ["product_id\traw\treader\tmodel"]
    for row in results:
        if not row.get("uncertain"):
            continue
        uncertain_lines.append(
            "\t".join(
                [
                    str(row.get("product_id") or ""),
                    (row.get("ocr_raw") or "").replace("\t", " ").replace("\n", " "),
                    row.get("reader") or "",
                    row.get("model") or "",
                ]
            )
        )
    uncertain_path.write_text("\n".join(uncertain_lines) + "\n", encoding="utf-8")
    # Also a TSV that is useful when the reader is empty but a crop / URL exists.
    tsv_path = out_dir / "results.tsv"
    lines = ["product_id\tcode\tocr_raw\turl\timage_url\tcrop\ttitle\tuncertain\treader\tmodel\treader_error"]
    for row in results:
        lines.append(
            "\t".join(
                [
                    str(row.get("product_id") or ""),
                    row.get("code") or "",
                    (row.get("ocr_raw") or "").replace("\t", " ").replace("\n", " "),
                    row.get("url") or "",
                    row.get("image_url") or "",
                    row.get("crop") or "",
                    (row.get("title") or "").replace("\t", " "),
                    "yes" if row.get("uncertain") else "",
                    row.get("reader") or "",
                    row.get("model") or "",
                    (row.get("reader_error") or "").replace("\t", " ").replace("\n", " "),
                ]
            )
        )
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {json_path}, {tsv_path}, {codes_path}, {uncertain_path}", file=sys.stderr)


def _format_found(code: str | None, outcome: ReadOutcome | None, used_reader: bool) -> str:
    if code:
        return code
    if outcome is not None and outcome.uncertain:
        return f"(uncertain, raw={outcome.raw!r})"
    if outcome is not None and outcome.error:
        return f"(reader error: {outcome.error})"
    if used_reader:
        return "(unread)"
    return "(unread — see crop / image URL)"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find DK code images in official Digikala product galleries.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python digikala_code_finder.py \\
    --url 'https://www.digikala.com/search/?categories[0]=9463&sort=7' \\
    --max-products 15 --out ./output

  python digikala_code_finder.py --url 'https://www.digikala.com/product/dkp-22073990/' --reader openai

  python digikala_code_finder.py --benchmark ./tests/fixtures --reader gemini

  python digikala_code_finder.py --test-samples ./tests/fixtures
""",
    )
    parser.add_argument(
        "--url",
        help="Digikala search, category, or product URL (web or api.digikala.com).",
    )
    parser.add_argument(
        "--max-products",
        type=int,
        default=20,
        help="Maximum products to scan from a search URL (default: 20).",
    )
    parser.add_argument(
        "--out",
        default="./output",
        help="Output directory for crops, results.json, results.tsv, codes.txt, and uncertain.txt.",
    )
    parser.add_argument(
        "--reader",
        choices=["grok", "openai", "gemini", "tesseract"],
        help="How to read a detected code image. grok / openai / gemini call a "
        "vision model (keys: XAI_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY). "
        "tesseract is the local engine.",
    )
    parser.add_argument(
        "--model",
        help="Override the vision model. Defaults: grok-4.7, gpt-6.2-astra, "
        "gemini-3.8-flash. Or set XAI_MODEL, OPENAI_MODEL, GEMINI_MODEL.",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Shortcut for --reader tesseract. Ignored when --reader is another provider.",
    )
    parser.add_argument(
        "--benchmark",
        metavar="DIR",
        help="Score --reader on a folder of labeled images named CODE_dkp-ID.jpg "
        "and print accuracy, then exit.",
    )
    parser.add_argument(
        "--test-samples",
        metavar="DIR",
        help="Run detection (and the selected reader, if any) on a folder of "
        "labeled images named CODE_dkp-ID.jpg, then exit.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.6,
        help="Base delay in seconds between API calls (default: 0.6). "
        "Increase this if you see HTTP 429.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=5,
        help="Retries for 429 / 5xx / network errors (default: 5).",
    )
    return parser


def selected_reader_name(args: argparse.Namespace) -> str | None:
    if args.reader:
        if args.ocr and args.reader != "tesseract":
            print("warning: --ocr is ignored because --reader is set", file=sys.stderr)
        return args.reader
    if args.ocr:
        return "tesseract"
    return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_products < 1:
        print("--max-products must be >= 1", file=sys.stderr)
        return 2
    if args.benchmark and (args.url or args.test_samples):
        print("error: --benchmark cannot be combined with --url or --test-samples", file=sys.stderr)
        return 2
    if args.test_samples and args.url:
        print("error: --test-samples cannot be combined with --url", file=sys.stderr)
        return 2
    reader_name = selected_reader_name(args)
    if reader_name == "tesseract" and args.model:
        print("warning: --model does not apply to the tesseract reader", file=sys.stderr)
    if args.benchmark and not reader_name:
        print(
            "error: --benchmark requires --reader grok|openai|gemini|tesseract",
            file=sys.stderr,
        )
        return 2
    reader = None
    if reader_name:
        try:
            reader = make_reader(reader_name, model=args.model)
        except MissingApiKey as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.benchmark:
        return run_benchmark(Path(args.benchmark), reader)
    if args.test_samples:
        return run_test_samples(Path(args.test_samples), reader)
    if not args.url:
        build_parser().print_help()
        print(
            "\nerror: --url is required unless you pass --benchmark or --test-samples",
            file=sys.stderr,
        )
        return 2
    try:
        scan(
            args.url,
            args.max_products,
            Path(args.out),
            reader=reader,
            retries=args.retries,
            delay=args.delay,
        )
    except ApiError as exc:
        print(f"API error: {exc}", file=sys.stderr)
        if exc.body:
            print(f"Response preview: {exc.body[:400]}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
