# Digikala code finder / پیداکننده کدهای دیجی‌کالا

A small standalone tool that scans official Digikala product galleries for the special **480×480** JPEG that hides a 6-character code starting with `DK` (for example `DKF#+2` or `DKE%M?`).

ابزار کوچکی که گالری **خود محصول** در دیجی‌کالا را می‌گردد و عکس مربعی کد (حدود ۴۸۰×۴۸۰، پس‌زمینه راه‌راه تیره، حروف قرمز راه‌راه، معمولاً دو خط) را پیدا می‌کند. کدها همیشه با `DK` شروع می‌شوند و از حروف A–Z، ارقام و نمادهای `# % & + ?` ساخته شده‌اند.

This project talks only to Digikala’s **public JSON API** (`api.digikala.com`). No login and no secrets are required.

این پروژه فقط از API عمومی JSON دیجی‌کالا استفاده می‌کند؛ نیازی به ورود یا کلید نیست.

## What it does / کارش چیست

1. Parses a search, category, or product URL (the `www.digikala.com` form or the API form).
2. Paginates through search results and collects product IDs, up to `--max-products`.
3. For each product, fetches **official gallery images only** (`images.main` and `images.list`). User review photos are ignored.
4. Skips generic banners (very wide, e.g. 1200×171) and large promo squares (1024×1024).
5. Detects a code image with a red-pixel / dark-background heuristic that was verified on 176 known samples (all 176 detected).
6. Saves the crop and writes `results.json`, `results.tsv`, and `codes.txt`.
7. Optionally runs Tesseract OCR (`--ocr`). OCR on this font is **unreliable** — always keep the crop or image URL for a human read.

## Install / نصب

Python 3.10+ is enough for detection and downloading. OCR also needs the Tesseract binary.

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For `--ocr` on Debian/Ubuntu:

```bash
sudo apt-get install tesseract-ocr
```

On macOS: `brew install tesseract`.

## Usage / استفاده

Scan a search URL (polite, sequential, limited count):

```bash
python digikala_code_finder.py \
  --url 'https://www.digikala.com/search/?categories[0]=9463&categories[1]=10942&sort=7' \
  --max-products 15 \
  --out ./output
```

Single product:

```bash
python digikala_code_finder.py \
  --url 'https://www.digikala.com/product/dkp-22073990/' \
  --out ./output \
  --ocr
```

Check the detector / OCR against labeled crops named `CODE_dkp-ID.jpg`:

```bash
python digikala_code_finder.py --test-samples ./samples --ocr
```

Useful flags:

| Flag | Meaning |
|------|---------|
| `--url` | Search, category, or product URL |
| `--max-products` | Cap on products from a search (default 20) |
| `--out` | Output folder (default `./output`) |
| `--ocr` | Try Tesseract (optional, often wrong) |
| `--delay` | Seconds between API calls (default 0.6). Raise this if you get HTTP 429 |
| `--retries` | Retries for 429 / 5xx / network errors (default 5) |
| `--test-samples DIR` | Offline evaluation on labeled images |

When a code image is found, the script prints it immediately. If OCR is off or unsure, it still prints the image URL and the saved crop path so you can read the code yourself.

## Output / خروجی

Inside `--out`:

- `crops/` — detected gallery images, named `{code}_dkp-{id}.jpg` (or `UNREAD_dkp-{id}.jpg`)
- `results.json` — one record per scanned product
- `results.tsv` — same data, easy to open in a spreadsheet
- `codes.txt` — OCR-confirmed codes in one line, space-separated

## Limitations / محدودیت‌ها

**API access.** Digikala’s public API frequently blocks datacenter IPs and clients without browser-like headers. Typical responses are an HTML **403** page (`خطای ۴۰۳`) or a short JSON `{"status":404}` even for endpoints that exist. This script already sends a normal desktop Chrome `User-Agent`, `Accept`, `Origin`, and `Referer: https://www.digikala.com/`. It cannot bypass an IP block. If you see that error, try a residential or Iranian network, or confirm the same URL in a browser.

**Rate limits.** Too many parallel or rapid requests can return **HTTP 429**. The default is one request at a time with a delay and exponential backoff. If you get 429s, increase `--delay` and wait; do not hammer the API.

**Official gallery only.** User-uploaded review photos are not scanned, even if they happen to contain a similar picture.

**OCR is a hint, not a source of truth.** The letters are large, red, and drawn with horizontal stripes on a striped background, and the alphabet includes `# % & + ?`. Tesseract (with red-pixel isolation, stripe closing, and two-line splits) was tested on 176 labeled samples and scored **0 / 176 exact matches (0%)**. Always use the saved crop or the printed image URL.

**Image shapes.** Detection targets roughly 480×480 squares. Wide banners and 1024×1024 promo images are ignored on purpose.

**No login.** Anything behind an account is out of scope.

## License / مجوز

Use and modify freely for personal projects. Be respectful of Digikala’s servers and terms of use. This is not an official Digikala tool.
