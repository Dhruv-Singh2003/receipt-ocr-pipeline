"""
generate_sample_receipts.py
----------------------------
Creates a handful of synthetic receipt images (with slight noise/skew)
purely so the pipeline can be demonstrated end-to-end without the
original dataset on hand. Replace data/receipts/ with your real
dataset images for actual use -- this script is a convenience for
reviewers who want to run the code immediately.

Usage:
    python scripts/generate_sample_receipts.py
"""

import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "receipts")

RECEIPTS = [
    {
        "store": "GREEN LEAF GROCERY",
        "date": "12/03/2026",
        "items": [("Whole Wheat Bread", 3.49), ("Organic Milk 1L", 2.99),
                   ("Bananas 1kg", 1.20), ("Eggs 12pk", 4.10)],
        "tax": 0.85,
    },
    {
        "store": "URBAN COFFEE CO.",
        "date": "15-03-2026",
        "items": [("Cappuccino", 4.50), ("Blueberry Muffin", 3.25), ("Espresso Shot", 2.00)],
        "tax": 0.62,
    },
    {
        "store": "CITY HARDWARE STORE",
        "date": "2026/03/18",
        "items": [("Hammer", 12.99), ("Nails Box", 5.49), ("Duct Tape", 4.25),
                   ("Paint Brush Set", 8.75)],
        "tax": 2.10,
    },
    {
        "store": "QUICKMART EXPRESS",
        "date": "22 Mar 2026",
        "items": [("Chips Large", 2.75), ("Soda 500ml", 1.50), ("Chocolate Bar", 1.99)],
        "tax": 0.44,
    },
]


def render_receipt(data: dict) -> Image.Image:
    width, height = 420, 600
    img = Image.new("L", (width, height), color=250)
    draw = ImageDraw.Draw(img)

    try:
        font_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 20)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 16)
    except OSError:
        font_bold = ImageFont.load_default()
        font = ImageFont.load_default()

    y = 20
    draw.text((width / 2 - len(data["store"]) * 5, y), data["store"], font=font_bold, fill=0)
    y += 40
    draw.text((20, y), f"Date: {data['date']}", font=font, fill=0)
    y += 30
    draw.line((20, y, width - 20, y), fill=0, width=1)
    y += 15

    subtotal = 0.0
    for name, price in data["items"]:
        line = f"{name:<26}{price:>6.2f}"
        draw.text((20, y), line, font=font, fill=0)
        subtotal += price
        y += 26

    y += 10
    draw.line((20, y, width - 20, y), fill=0, width=1)
    y += 15
    draw.text((20, y), f"{'Subtotal':<26}{subtotal:>6.2f}", font=font, fill=0)
    y += 26
    draw.text((20, y), f"{'Tax':<26}{data['tax']:>6.2f}", font=font, fill=0)
    y += 30
    total = subtotal + data["tax"]
    draw.text((20, y), f"{'TOTAL':<26}{total:>6.2f}", font=font_bold, fill=0)
    y += 40
    draw.text((width / 2 - 60, y), "THANK YOU!", font=font, fill=0)

    return img


def add_realworld_noise(img: Image.Image, skew_deg: float, noise_level: float) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, noise_level, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

    (h, w) = arr.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), skew_deg, 1.0)
    rotated = cv2.warpAffine(arr, M, (w, h), borderValue=250)

    # mild lighting gradient to simulate uneven lighting
    gradient = np.tile(np.linspace(-15, 15, w), (h, 1))
    rotated = np.clip(rotated.astype(np.float32) + gradient, 0, 255).astype(np.uint8)

    return Image.fromarray(rotated)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(7)
    np.random.seed(7)

    for i, data in enumerate(RECEIPTS, start=1):
        img = render_receipt(data)
        skew = random.uniform(-4, 4)
        noise = random.uniform(4, 14)
        noisy_img = add_realworld_noise(img, skew_deg=skew, noise_level=noise)
        out_path = os.path.join(OUT_DIR, f"receipt_{i:02d}.png")
        noisy_img.save(out_path)
        print(f"Wrote {out_path} (skew={skew:.1f} deg, noise_std={noise:.1f})")

    print(f"\n{len(RECEIPTS)} sample receipts written to {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
