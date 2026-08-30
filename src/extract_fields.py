"""
extract_fields.py
------------------
Rule/heuristic-based key-information-extraction (KIE) from OCR line
output. No paid LLM/API calls are used, so the pipeline runs fully
offline; the same interfaces can be swapped for a fine-tuned NER
model later (see docs/documentation.md, "Improvements").

Each extractor returns (value, evidence_conf) where evidence_conf is
a 0-1 heuristic/pattern confidence that confidence.py later blends
with OCR confidence to produce the final field confidence.
"""

import re
from datetime import datetime

CURRENCY_RE = re.compile(r"(?:rs\.?|inr|₹|\$|usd)?\s?(\d{1,3}(?:[,.]\d{3})*(?:\.\d{1,2})?)", re.I)
PRICE_LINE_RE = re.compile(r"(\d{1,4}(?:[.,]\d{2}))\s*$")

TOTAL_KEYWORDS = ["total", "grand total", "net amount", "amount due", "balance due",
                   "net payable", "amount payable", "total amount"]
SUBTOTAL_KEYWORDS = ["subtotal", "sub total", "sub-total"]
DATE_KEYWORDS = ["date", "dt", "invoice date", "bill date", "transaction date"]

DATE_PATTERNS = [
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
    r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
    r"\b(\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{2,4})\b",
]

ITEM_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z][A-Za-z0-9 &.'/-]{1,40}?)\s+"
    r"(?:x?\d+\s*[xX@]?\s*)?"
    r"(?P<price>\d{1,4}(?:[.,]\d{2}))\s*$"
)

NOISE_LINE_RE = re.compile(r"^[\W_]+$")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_date(lines: list[dict]) -> tuple[str | None, float]:
    """Look for an explicit date pattern; boost confidence if a date keyword is nearby."""
    best = (None, 0.0)
    for line in lines:
        text = line["text"]
        for pattern in DATE_PATTERNS:
            m = re.search(pattern, text, re.I)
            if m:
                candidate = m.group(1)
                has_keyword = any(k in text.lower() for k in DATE_KEYWORDS)
                pattern_conf = 0.85 if has_keyword else 0.65
                if pattern_conf > best[1]:
                    best = (candidate, pattern_conf)
    return best


def extract_store_name(lines: list[dict]) -> tuple[str | None, float]:
    """
    Heuristic: the store name is almost always one of the first 1-3
    non-empty, alphabetic-heavy lines at the top of the receipt (the
    header/logo text), and is rarely purely numeric or a known
    address/phone pattern.
    """
    candidates = []
    for line in lines[:5]:
        text = _clean(line["text"])
        if not text or NOISE_LINE_RE.match(text):
            continue
        letters = sum(c.isalpha() for c in text)
        if letters < 3:
            continue
        if re.search(r"\b\d{6,}\b", text):  # phone/pin numbers -> unlikely name
            continue
        candidates.append((text, line.get("confidence", 0.5)))

    if not candidates:
        return None, 0.0

    # Prefer the first strong alphabetic line (typical logo/header position)
    name, ocr_conf = candidates[0]
    pattern_conf = 0.75 if len(name.split()) <= 6 else 0.55
    return name, round(min(0.95, (ocr_conf + pattern_conf) / 2 + 0.15), 3)


def extract_total(lines: list[dict]) -> tuple[str | None, float]:
    best = (None, 0.0)
    for line in lines:
        text_low = line["text"].lower()
        if any(k in text_low for k in TOTAL_KEYWORDS) and "sub" not in text_low:
            amounts = CURRENCY_RE.findall(line["text"])
            if amounts:
                value = amounts[-1]
                conf = 0.9
                if conf > best[1]:
                    best = (value, conf)
    if best[0] is None:
        # fallback: largest currency-looking number on the receipt
        amounts = []
        for line in lines:
            for m in CURRENCY_RE.finditer(line["text"]):
                try:
                    amounts.append(float(m.group(1).replace(",", "")))
                except ValueError:
                    continue
        if amounts:
            best = (f"{max(amounts):.2f}", 0.5)
    return best


def extract_items(lines: list[dict]) -> list[dict]:
    """
    Item lines typically look like: "<name> <qty?> <price>"
    We skip lines already identified as total/subtotal/date/header noise.
    """
    items = []
    skip_keywords = TOTAL_KEYWORDS + SUBTOTAL_KEYWORDS + DATE_KEYWORDS + \
        ["tax", "cash", "change", "card", "thank you", "gst", "vat", "cashier", "qty", "description"]

    for line in lines:
        text = _clean(line["text"])
        if not text or len(text) < 3:
            continue
        if any(k in text.lower() for k in skip_keywords):
            continue
        m = ITEM_LINE_RE.match(text)
        if m:
            name = _clean(m.group("name"))
            price = m.group("price").replace(",", "")
            ocr_conf = line.get("confidence", 0.5)
            pattern_conf = 0.8
            field_conf = round((ocr_conf + pattern_conf) / 2, 3)
            items.append({"name": name, "price": price, "confidence": field_conf})

    return items


def extract_fields(ocr_result: dict) -> dict:
    """Run all field extractors over one receipt's OCR line output."""
    lines = ocr_result["lines"]
    store_name, store_conf = extract_store_name(lines)
    date, date_conf = extract_date(lines)
    total, total_conf = extract_total(lines)
    items = extract_items(lines)

    return {
        "store_name": {"value": store_name, "pattern_confidence": store_conf},
        "date": {"value": date, "pattern_confidence": date_conf},
        "total_amount": {"value": total, "pattern_confidence": total_conf},
        "items": items,
    }
