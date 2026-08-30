# Receipt OCR & Confidence-Aware Information Extraction

An end-to-end pipeline that turns photos/scans of receipts into structured,
confidence-scored JSON, plus an aggregate expense summary.

```
Image -> Preprocessing -> OCR (Tesseract) -> Field Extraction -> Confidence Scoring -> JSON + Summary
```

## 1. Project Structure

```
receipt-ocr-project/
├── README.md
├── requirements.txt
├── data/
│   └── receipts/            # put your receipt images here (.png/.jpg/.jpeg/.tif/.bmp)
├── src/
│   ├── preprocess.py         # denoise, deskew, contrast/lighting normalization
│   ├── ocr_engine.py         # Tesseract wrapper (+ optional EasyOCR backend)
│   ├── extract_fields.py     # store name / date / items / total extraction
│   ├── confidence.py         # blended OCR + pattern + heuristic confidence scoring
│   ├── summary.py            # expense summary aggregation
│   └── pipeline.py           # orchestrates the full pipeline, CLI entry point
├── scripts/
│   └── generate_sample_receipts.py   # generates synthetic demo receipts
├── output/
│   ├── json/                 # one JSON file per receipt (generated)
│   └── summary.json          # expense summary (generated)
└── docs/
    └── documentation.md      # approach, tools, challenges, improvements
```

## 2. Setup

```bash
# System dependency (Tesseract OCR binary)
sudo apt-get install tesseract-ocr

# Python dependencies
pip install -r requirements.txt
```

## 3. Usage

Put your receipt dataset images into `data/receipts/`, then run:

```bash
python src/pipeline.py --input data/receipts --output output/json --summary output/summary.json
```

No dataset on hand? Generate a few synthetic sample receipts to try the
pipeline immediately:

```bash
python scripts/generate_sample_receipts.py
python src/pipeline.py
```

This produces:
- `output/json/<receipt_name>.json` — one structured, confidence-scored record per receipt
- `output/summary.json` — aggregate expense summary across all receipts

## 4. Output Format

```json
{
  "file": "receipt_01.png",
  "status": "ok",
  "store_name": { "value": "GREEN LEAF GROCERY", "confidence": 0.92, "low_confidence": false },
  "date": { "value": "12/03/2026", "confidence": 0.88, "low_confidence": false },
  "items": [
    { "name": "Whole Wheat Bread", "price": "3.49", "confidence": 0.89, "low_confidence": false }
  ],
  "total_amount": { "value": "12.63", "confidence": 0.90, "low_confidence": false },
  "ocr_mean_confidence": 0.88,
  "image_quality_score": 1.0,
  "skew_angle_corrected": 1.3,
  "warnings": []
}
```

Fields with `confidence < 0.7` are flagged `low_confidence: true` for manual
review. `warnings` surfaces conflicts such as item-price sums that don't
match the extracted total, or fields that could not be found at all.

## 5. How Confidence Is Computed

`final_confidence = 0.4 * ocr_confidence + 0.4 * pattern_confidence + 0.2 * heuristic_confidence`

- **OCR confidence** — Tesseract's native per-word/line confidence (0–100, normalized to 0–1)
- **Pattern confidence** — how well a value matches its expected format (date regex, currency regex) and, for totals, whether a keyword like "Total"/"Amount Due" was found nearby
- **Heuristic confidence** — blends image sharpness (Laplacian variance) with the receipt's overall OCR confidence, since both indicate how trustworthy *any* field from that image is likely to be

See `src/confidence.py` and `docs/documentation.md` for details.

## 6. Design Notes

- OCR engine: **Tesseract** (via `pytesseract`) — offline, no GPU dependency, exposes native confidence scores needed for field-level scoring. `src/ocr_engine.py` also includes an optional **EasyOCR** backend (`run_easyocr`) that can be swapped in.
- Extraction is rule/heuristic-based (regex + keyword proximity), not a trained NER model — see `docs/documentation.md` → "Improvements" for how this could be upgraded to a fine-tuned layout-aware model (e.g., LayoutLMv3, Donut).
- The pipeline never crashes on a bad file: unreadable images or receipts with no items table still produce a JSON record (`status: "failed"` or fields set to `null`) rather than being silently dropped from the batch.

## 7. Evaluating on Your Own Dataset

1. Download the dataset and place all receipt images inside `data/receipts/`.
2. Run `python src/pipeline.py`.
3. Inspect `output/json/*.json` and `output/summary.json`.
4. For accuracy evaluation against ground truth, add a `data/ground_truth.json`
   (same schema, values only) and compare against `output/json/` field-by-field —
   see the "Model Development / Evaluation" section in `docs/documentation.md`.
