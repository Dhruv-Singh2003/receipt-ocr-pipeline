"""
ocr_engine.py
-------------
Thin wrapper around Tesseract OCR (via pytesseract) that returns both
the recognized text and per-word/per-line confidence scores.

Tesseract is used as the default engine because it runs fully offline,
has no GPU dependency, and exposes native confidence scores (0-100)
per detected word, which we need for field-level confidence scoring.

An EasyOCR backend is included as an optional alternative (see
`run_easyocr`) — swap `ENGINE = "easyocr"` at the top of pipeline.py
to use it if GPU/torch is available in your environment.
"""

import pytesseract
from pytesseract import Output


def run_tesseract(image, lang: str = "eng") -> dict:
    """
    Run Tesseract on a preprocessed image (numpy array or PIL image).

    Returns:
        {
          "full_text": str,
          "lines": [ { "text": str, "confidence": float, "bbox": (x,y,w,h) } ],
          "mean_confidence": float  (0-1)
        }
    """
    config = "--oem 3 --psm 6"  # assume a uniform block of text (typical receipt)
    data = pytesseract.image_to_data(image, lang=lang, config=config, output_type=Output.DICT)

    n = len(data["text"])
    lines_by_key = {}
    confidences = []

    for i in range(n):
        word = data["text"][i].strip()
        conf = float(data["conf"][i])
        if not word or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines_by_key.setdefault(key, {"words": [], "confs": [], "bbox": None})
        lines_by_key[key]["words"].append(word)
        lines_by_key[key]["confs"].append(conf)
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        bbox = lines_by_key[key]["bbox"]
        if bbox is None:
            lines_by_key[key]["bbox"] = [x, y, x + w, y + h]
        else:
            bbox[0], bbox[1] = min(bbox[0], x), min(bbox[1], y)
            bbox[2], bbox[3] = max(bbox[2], x + w), max(bbox[3], y + h)
        confidences.append(conf)

    lines = []
    for key in sorted(lines_by_key.keys()):
        entry = lines_by_key[key]
        line_text = " ".join(entry["words"])
        line_conf = sum(entry["confs"]) / len(entry["confs"]) / 100.0
        lines.append({
            "text": line_text,
            "confidence": round(line_conf, 3),
            "bbox": entry["bbox"],
        })

    mean_conf = (sum(confidences) / len(confidences) / 100.0) if confidences else 0.0
    full_text = "\n".join(l["text"] for l in lines)

    return {
        "full_text": full_text,
        "lines": lines,
        "mean_confidence": round(mean_conf, 3),
    }


def run_easyocr(image_path: str, lang_list=None) -> dict:
    """
    Optional EasyOCR backend. Requires `pip install easyocr` (pulls in
    torch). Kept separate so the default pipeline has no heavy GPU deps.
    """
    import easyocr  # local import: optional dependency

    lang_list = lang_list or ["en"]
    reader = easyocr.Reader(lang_list, gpu=False)
    results = reader.readtext(image_path)  # [(bbox, text, conf), ...]

    lines = [{
        "text": text,
        "confidence": round(float(conf), 3),
        "bbox": bbox,
    } for bbox, text, conf in results]

    mean_conf = sum(l["confidence"] for l in lines) / len(lines) if lines else 0.0
    full_text = "\n".join(l["text"] for l in lines)

    return {
        "full_text": full_text,
        "lines": lines,
        "mean_confidence": round(mean_conf, 3),
    }
