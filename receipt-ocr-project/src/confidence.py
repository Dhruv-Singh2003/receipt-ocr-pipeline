"""
confidence.py
-------------
Combines three confidence signals per field into one final score:

  1. OCR confidence      - Tesseract's own per-word/line confidence
  2. Pattern confidence  - how well the value matches an expected
                            format (date regex, currency regex, etc.)
  3. Heuristic confidence - contextual cues (keyword proximity like
                            "Total"/"Amount", position on the page,
                            image quality score)

Final score = weighted average, clamped to [0, 1]. Fields below
LOW_CONFIDENCE_THRESHOLD are flagged for manual review.
"""

LOW_CONFIDENCE_THRESHOLD = 0.7

WEIGHTS = {
    "ocr": 0.4,
    "pattern": 0.4,
    "heuristic": 0.2,
}


def blend_confidence(ocr_conf: float, pattern_conf: float, heuristic_conf: float) -> float:
    score = (
        WEIGHTS["ocr"] * ocr_conf +
        WEIGHTS["pattern"] * pattern_conf +
        WEIGHTS["heuristic"] * heuristic_conf
    )
    return round(min(max(score, 0.0), 1.0), 3)


def score_fields(extracted: dict, ocr_mean_conf: float, image_quality: float) -> dict:
    """
    Attach a final blended confidence + low_confidence flag to every
    scalar field, and to each item in the items list.
    """
    heuristic_conf = round((image_quality + ocr_mean_conf) / 2, 3)

    def score_scalar(field: dict) -> dict:
        value = field["value"]
        pattern_conf = field["pattern_confidence"]
        # a missing value cannot be trusted regardless of other signals
        ocr_component = ocr_mean_conf if value is not None else 0.0
        pattern_component = pattern_conf if value is not None else 0.0
        final = blend_confidence(ocr_component, pattern_component, heuristic_conf)
        return {
            "value": value,
            "confidence": final,
            "low_confidence": final < LOW_CONFIDENCE_THRESHOLD or value is None,
        }

    scored_items = []
    for item in extracted["items"]:
        final = blend_confidence(ocr_mean_conf, item["confidence"], heuristic_conf)
        scored_items.append({
            "name": item["name"],
            "price": item["price"],
            "confidence": final,
            "low_confidence": final < LOW_CONFIDENCE_THRESHOLD,
        })

    return {
        "store_name": score_scalar(extracted["store_name"]),
        "date": score_scalar(extracted["date"]),
        "total_amount": score_scalar(extracted["total_amount"]),
        "items": scored_items,
    }


def detect_conflicts(scored: dict) -> list[str]:
    """Flag simple internal inconsistencies for reliability handling."""
    warnings = []

    total_val = scored["total_amount"]["value"]
    if total_val:
        try:
            total_num = float(str(total_val).replace(",", ""))
            items_sum = sum(
                float(i["price"]) for i in scored["items"] if i["price"]
            )
            if items_sum > 0 and abs(items_sum - total_num) > max(1.0, 0.05 * total_num):
                warnings.append(
                    f"Sum of item prices ({items_sum:.2f}) does not match "
                    f"extracted total ({total_num:.2f})."
                )
        except (ValueError, TypeError):
            warnings.append("Total amount could not be parsed as a number.")

    if not scored["items"]:
        warnings.append("No line items could be extracted from this receipt.")

    if scored["store_name"]["value"] is None:
        warnings.append("Store/vendor name could not be identified.")

    if scored["date"]["value"] is None:
        warnings.append("Transaction date could not be identified.")

    return warnings
