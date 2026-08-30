"""
preprocess.py
-------------
Image preprocessing utilities to prepare receipt images for OCR.

Handles:
  - Denoising / blur reduction
  - Skew / rotation correction
  - Lighting and contrast normalization (adaptive thresholding, CLAHE)

Each function returns a numpy array (OpenCV image) so steps can be
chained together. `preprocess_image()` runs the full pipeline and
also returns a simple image-quality score used later for confidence
scoring.
"""

import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def denoise(gray: np.ndarray) -> np.ndarray:
    """Remove sensor / compression noise while keeping text edges sharp."""
    return cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)


def deblur(gray: np.ndarray) -> np.ndarray:
    """Mild unsharp mask to counter slight motion/focus blur."""
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=3)
    sharpened = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
    return sharpened


def correct_skew(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Estimate document rotation angle from text-line orientation using
    minAreaRect over thresholded foreground pixels, then rotate to
    correct it. Returns (rotated_image, angle_corrected_degrees).
    """
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if coords.shape[0] < 20:
        return gray, 0.0

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Ignore near-zero noise angles; only correct meaningful skew
    if abs(angle) < 0.3 or abs(angle) > 45:
        return gray, 0.0

    (h, w) = gray.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle


def normalize_lighting(gray: np.ndarray) -> np.ndarray:
    """CLAHE contrast normalization followed by adaptive thresholding."""
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    contrast_boosted = clahe.apply(gray)

    binarized = cv2.adaptiveThreshold(
        contrast_boosted, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31, C=15,
    )
    return binarized


def estimate_quality_score(gray: np.ndarray) -> float:
    """
    Cheap proxy for image quality (sharpness) using the variance of the
    Laplacian. Normalized to roughly 0-1 so it can feed OCR confidence.
    Values above ~100 (pre-normalization) indicate a sharp image.
    """
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    score = min(lap_var / 300.0, 1.0)
    return round(float(score), 3)


def preprocess_image(path: str, save_debug_path: str | None = None) -> dict:
    """
    Full preprocessing pipeline. Returns a dict with:
      - 'processed': final binarized image ready for OCR
      - 'gray': grayscale (pre-binarization) image, sometimes better for OCR
      - 'skew_angle': degrees corrected
      - 'quality_score': 0-1 sharpness proxy used in confidence scoring
    """
    raw = load_image(path)
    gray = to_grayscale(raw)
    quality_score = estimate_quality_score(gray)

    denoised = denoise(gray)
    sharpened = deblur(denoised)
    deskewed, angle = correct_skew(sharpened)
    processed = normalize_lighting(deskewed)

    if save_debug_path:
        cv2.imwrite(save_debug_path, processed)

    return {
        "processed": processed,
        "gray": deskewed,
        "skew_angle": angle,
        "quality_score": quality_score,
    }
