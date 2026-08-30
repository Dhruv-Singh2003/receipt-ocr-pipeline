"""
pipeline.py
-----------
End-to-end orchestration:
  image -> preprocess -> OCR -> field extraction -> confidence scoring
  -> per-receipt JSON -> expense summary JSON

Run directly:
    python src/pipeline.py --input data/receipts --output output/json

Edge cases handled (see docs/documentation.md, section 8):
  - unreadable / corrupt / non-image files -> logged and skipped, a
    placeholder record with status "failed" is still emitted so no
    receipt silently disappears from the batch
  - images with (partially) missing/blank content -> low OCR mean
    confidence naturally pulls every field below the review threshold
  - unusual layouts (no items table, handwritten totals, etc.) -> the
    extractor never raises; missing fields become None with
    confidence 0 rather than crashing the batch
"""

import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(__file__))

from preprocess import preprocess_image
from ocr_engine import run_tesseract
from extract_fields import extract_fields
from confidence import score_fields, detect_conflicts
from summary import generate_summary

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def process_receipt(image_path: str) -> dict:
    filename = os.path.basename(image_path)
    try:
        pre = preprocess_image(image_path)
        ocr_result = run_tesseract(pre["processed"])

        # If the primary binarized image yields very little text (common
        # with heavy noise/lighting issues), retry OCR on the softer
        # grayscale (pre-binarization) version before giving up.
        if len(ocr_result["full_text"].strip()) < 5:
            ocr_result = run_tesseract(pre["gray"])

        extracted = extract_fields(ocr_result)
        scored = score_fields(extracted, ocr_result["mean_confidence"], pre["quality_score"])
        warnings = detect_conflicts(scored)

        return {
            "file": filename,
            "status": "ok" if ocr_result["full_text"].strip() else "empty_text",
            "store_name": scored["store_name"],
            "date": scored["date"],
            "items": scored["items"],
            "total_amount": scored["total_amount"],
            "ocr_mean_confidence": ocr_result["mean_confidence"],
            "image_quality_score": pre["quality_score"],
            "skew_angle_corrected": pre["skew_angle"],
            "warnings": warnings,
        }

    except Exception as e:  # noqa: BLE001 - a single bad file must not kill the batch
        return {
            "file": filename,
            "status": "failed",
            "error": str(e),
            "traceback": traceback.format_exc(limit=2),
            "store_name": {"value": None, "confidence": 0.0, "low_confidence": True},
            "date": {"value": None, "confidence": 0.0, "low_confidence": True},
            "items": [],
            "total_amount": {"value": None, "confidence": 0.0, "low_confidence": True},
            "warnings": ["Receipt could not be processed; see 'error'."],
        }


def run_batch(input_dir: str, output_dir: str) -> list[dict]:
    os.makedirs(output_dir, exist_ok=True)
    results = []

    if not os.path.isdir(input_dir):
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    files = sorted(
        f for f in os.listdir(input_dir)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        print(f"No supported image files found in {input_dir}")
        return results

    for fname in files:
        path = os.path.join(input_dir, fname)
        print(f"Processing {fname} ...")
        record = process_receipt(path)
        results.append(record)

        out_path = os.path.join(output_dir, os.path.splitext(fname)[0] + ".json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)

    return results


def main():
    parser = argparse.ArgumentParser(description="Receipt OCR + KIE pipeline")
    parser.add_argument("--input", default="data/receipts", help="Folder of receipt images")
    parser.add_argument("--output", default="output/json", help="Folder for per-receipt JSON")
    parser.add_argument("--summary", default="output/summary.json", help="Path for expense summary JSON")
    args = parser.parse_args()

    results = run_batch(args.input, args.output)
    summary = generate_summary(results)

    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nProcessed {len(results)} receipt(s).")
    print(f"Per-receipt JSON  -> {args.output}/")
    print(f"Expense summary   -> {args.summary}")


if __name__ == "__main__":
    main()
