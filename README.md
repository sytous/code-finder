# Digikala code finder / پیداکننده کدهای دیجی‌کالا

A small standalone tool that scans official Digikala product galleries for the special **480×480** code image and reads the 6-character code on it (for example `DKF#+2` or `DKE%M?`).

ابزار کوچکی که گالری **خود محصول** در دیجی‌کالا را می‌گردد، عکس مربعی کد (حدود ۴۸۰×۴۸۰، پس‌زمینه راه‌راه تیره، حروف قرمز راه‌راه، خفاش‌های کوچک سیاه، دو خط سه‌حرفی) را پیدا می‌کند و کد ۶ نویسه‌ای را می‌خواند. کدها همیشه با `DK` شروع می‌شوند و از حروف A–Z، ارقام و نمادهای `# % & + ?` ساخته شده‌اند.

Gallery listing still uses only Digikala’s **public JSON API** (`api.digikala.com`). No Digikala login is required. Reading the striped letters with a vision model needs that provider’s API key in the environment.

فهرست گالری فقط از API عمومی JSON دیجی‌کالا گرفته می‌شود و ورود به حساب دیجی‌کالا لازم نیست. برای خواندن حروف راه‌راه با مدل بینایی، کلید همان سرویس باید در محیط باشد.

## What it does / کارش چیست

1. Parses a search, category, or product URL (the `www.digikala.com` form or the API form).
2. Paginates through search results and collects product IDs, up to `--max-products`.
3. For each product, fetches **official gallery images only** (`images.main` and `images.list`). User review photos are ignored.
4. Skips generic banners (very wide, e.g. 1200×171) and large promo squares (1024×1024).
5. Detects a code image with the same red-pixel / dark-background heuristic as before. The original check reported every one of 176 labeled samples detected. That detector is unchanged.
6. Saves the crop and writes `results.json`, `results.tsv`, `codes.txt`, and `uncertain.txt`.
7. Optionally reads the code with `--reader grok`, `openai`, `gemini`, or `tesseract`.

The vision path sends the detected image as a base64 JPEG with a short prompt that asks for exactly the 6 characters. The reply is kept only when it matches `^DK[A-Z0-9#%&+?]{4}$` (after removing whitespace, a markdown fence, or one pair of wrapping quotes). Anything else is retried once. If the second reply is still invalid, the row is **uncertain**: the crop is saved, the raw text is stored, and the code is not written to `codes.txt`.

مسیر بینایی، عکس پیدا‌شده را به‌صورت JPEG و base64 همراه با یک پرامپت کوتاه می‌فرستد و فقط پاسخی را می‌پذیرد که دقیقاً با `^DK[A-Z0-9#%&+?]{4}$` جور باشد. اگر پاسخ نامعتبر باشد یک بار دیگر پرسیده می‌شود. بار دوم هم نامعتبر باشد، نتیجه **نامطمئن** ثبت می‌شود: عکس ذخیره می‌شود، متن خام می‌ماند، و کد وارد `codes.txt` نمی‌شود.

## Install / نصب

Python 3.10+ is enough. Vision readers use `requests` and do not need provider SDKs. Tesseract is only for `--reader tesseract` / `--ocr`.

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For the local Tesseract reader on Debian/Ubuntu:

```bash
sudo apt-get install tesseract-ocr
```

On macOS: `brew install tesseract`.

## API keys and models / کلید و مدل

Keys are environment variables. There is no `--api-key` flag, and keys must not be committed.

| Reader | Key variable | Model variable | Default model |
|--------|----------------|----------------|---------------|
| `grok` | `XAI_API_KEY` | `XAI_MODEL` | `grok-4.7` |
| `openai` | `OPENAI_API_KEY` | `OPENAI_MODEL` | `gpt-6.2-astra` |
| `gemini` | `GEMINI_API_KEY` | `GEMINI_MODEL` | `gemini-3.8-flash` |
| `tesseract` | — | — | local `tesseract` binary |

`--model` overrides the model variable for that run. The defaults are current vision-capable models and can be replaced when a provider renames them. Grok is called on the OpenAI-compatible chat completions endpoint (`https://api.x.ai/v1/chat/completions`) with `reasoning_effort` set to `low`. OpenAI uses `https://api.openai.com/v1/chat/completions`. Gemini uses `generateContent` with the key in the `x-goog-api-key` header, not in the URL.

HTTP 429, 408, and 5xx responses, and network errors, are retried with `Retry-After` or a short backoff. 401 and 403 stop immediately. A failed read is stored on that product and the scan continues.

```bash
export OPENAI_API_KEY="..."          # do not commit this
python digikala_code_finder.py \
  --url 'https://www.digikala.com/product/dkp-22073990/' \
  --reader openai \
  --out ./output
```

## Usage / استفاده

Scan a search URL without reading the code (detection and crops only):

```bash
python digikala_code_finder.py \
  --url 'https://www.digikala.com/search/?categories[0]=9463&categories[1]=10942&sort=7' \
  --max-products 15 \
  --out ./output
```

Read with Gemini, and pin the model:

```bash
export GEMINI_API_KEY="..."
python digikala_code_finder.py \
  --url 'https://www.digikala.com/product/dkp-22073990/' \
  --reader gemini \
  --model gemini-3.8-flash \
  --out ./output
```

`--ocr` is a shortcut for `--reader tesseract`. If both are set and `--reader` is not `tesseract`, `--reader` wins.

### Benchmark / سنجش دقت

`--benchmark DIR` runs the selected reader on a folder of labeled images named `CODE_dkp-ID.jpg` (the prefix before `_dkp-` is the ground truth) and prints accuracy. Accuracy is exact matches divided by labeled images. Wrong codes, uncertain reads, and request errors all count as not correct. Files that are not named that way are skipped and listed as unlabeled, and they are not sent to the provider.

```bash
python digikala_code_finder.py --benchmark ./tests/fixtures --reader grok
```

`tests/fixtures/` is a 10-image subset of a 176-image labeled set, covering letters, digits, and `# % & + ?`. The bytes are the original downloads (WebP data in a `.jpg` name). Pillow opens them. This repository does not include the other 166 images.

`--test-samples DIR` still checks the detector, and also scores the reader when one is selected.

No vision-model accuracy is stated here. Those calls were not run in this environment because no provider keys were available. The local Tesseract path, measured earlier on the 176 labeled samples with the striped font, scored **0 / 176 exact matches**. Treat Tesseract as a hint. Use `--benchmark` locally if you want a number for a vision model.

دقت مدل‌های بینایی در این مخزن نوشته نشده، چون این محیط کلید API نداشت و سنجیده نشدند. مسیر Tesseract قبلاً روی همان ۱۷۶ نمونه **۰ از ۱۷۶** بوده است. برای عدد واقعی، `--benchmark` را خودتان با کلید اجرا کنید.

Useful flags:

| Flag | Meaning |
|------|---------|
| `--url` | Search, category, or product URL |
| `--max-products` | Cap on products from a search (default 20) |
| `--out` | Output folder (default `./output`) |
| `--reader` | `grok`, `openai`, `gemini`, or `tesseract` |
| `--model` | Override the vision model for this run |
| `--ocr` | Shortcut for `--reader tesseract` |
| `--benchmark DIR` | Print reader accuracy on labeled images |
| `--test-samples DIR` | Detector check, plus the reader when one is selected |
| `--delay` | Seconds between Digikala API calls (default 0.6). Raise this on HTTP 429 |
| `--retries` | Retries for Digikala 429 / 5xx / network errors (default 5) |

When a code image is found, the script prints it immediately. A confirmed code is the 6 characters. An uncertain read prints the raw text. A provider error prints the message (with the API key redacted). The crop path is always printed.

## Output / خروجی

Inside `--out`:

- `crops/` — detected gallery images, named `{code}_dkp-{id}.jpg` when the reader confirmed a code, otherwise `UNREAD_dkp-{id}.jpg`
- `results.json` — one record per scanned product, including `code`, `ocr_raw`, `uncertain`, `reader`, `model`, and `reader_error`
- `results.tsv` — the same data, including those reader columns
- `codes.txt` — confirmed codes only, space-separated
- `uncertain.txt` — rows whose model text failed the regex after the retry (`product_id`, raw text, reader, model)

Request failures (rate limit exhausted, bad key, network) are `reader_error` on the JSON and TSV rows. They are not confirmed codes.

## Tests / آزمون

Unit tests mock the provider HTTP responses. They do not call Grok, OpenAI, or Gemini and do not need keys.

```bash
python -m unittest discover -s tests -v
```

The detection test opens `tests/fixtures/` and expects every fixture to match the existing heuristic.

## Limitations / محدودیت‌ها

**API access.** Digikala’s public API frequently blocks datacenter IPs and clients without browser-like headers. Typical responses are an HTML **403** page (`خطای ۴۰۳`) or a short JSON `{"status":404}` even for endpoints that exist. This script already sends a normal desktop Chrome `User-Agent`, `Accept`, `Origin`, and `Referer: https://www.digikala.com/`. It cannot bypass an IP block. If you see that error, try a residential or Iranian network, or confirm the same URL in a browser.

**Rate limits.** Too many parallel or rapid requests can return **HTTP 429**, from Digikala or from the vision provider. Digikala calls are sequential, with `--delay` and backoff. Vision calls retry 429 / 5xx a few times, then record the error and move on. If you get 429s, increase `--delay` and wait; do not hammer the API.

**Official gallery only.** User-uploaded review photos are not scanned, even if they happen to contain a similar picture.

**The striped font.** The letters are large, red, and drawn with horizontal stripes on a vertically striped background, and the alphabet includes `# % & + ?`. Tesseract (red-pixel isolation, stripe closing, two-line splits) scored **0 / 176** on the labeled set. A vision model is a better bet and can still be wrong; uncertain rows exist so a bad string is not treated as a code. This README does not claim a measured accuracy for Grok, OpenAI, or Gemini.

**Image shapes.** Detection targets roughly 480×480 squares. Wide banners and 1024×1024 promo images are ignored on purpose.

**No Digikala login.** Anything behind an account is out of scope. Vision providers still bill the account that owns the API key.

## License / مجوز

Use and modify freely for personal projects. Be respectful of Digikala’s servers and of the vision providers’ terms. This is not an official Digikala tool.
