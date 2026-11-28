"""Procedural screenshots of calibrated passive coupon labels and independent meter receipts."""
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene

WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "couponbench-passive-c9-v1"
TRAINING_LABEL = "C-9 · Resistor receipts and load measurements"


def coupon_photo(index):
    y, x = np.indices((HEIGHT, WIDTH))
    chart = np.full((HEIGHT, WIDTH, 3), [54, 64, 60], dtype=float)
    sheet = (x >= 42) & (x <= 427) & (y >= 39) & (y <= 248)
    grain = 2.1 * np.sin(x / 12) + 3.3 * np.cos((x + y) / 17) + 2 * np.cos(y / 15)
    chart[sheet] = [209, 208, 192]
    chart[sheet] += grain[sheet, None]
    if index == 0:
        codes = [(col, 108, 20) for col in (107, 173, 239, 305)]
    elif index in (1, 2):
        columns = (107, 152, 197, 242, 287)
        values = (1, 100, 27, 123, 122) if index == 1 else (2, 100, 20, 130, 117)
        codes = [(col, 190, value) for col, value in zip(columns, values)]
    else:
        codes = []
    for col, row, value in codes:
        chart[(abs(x - col) < 7) & (abs(y - row) < 7)] = [73, 79, 75]
        chart[(x == col) & (y == row)] = [value, 54, 67]
    dark = (x - 79) ** 2 + (y - 188) ** 2 < 70
    chart[dark] = [64, 65, 58]
    if index == 3:
        # A clean light square finish patch with every corner and side midpoint
        # supported, so the orientation dot ledger can read all eight fixed sites.
        patch = (x >= 96) & (x <= 246) & (y >= 92) & (y <= 242)
        chart[patch] = [214, 212, 198]
        chart[patch] += (1.4 * np.sin(x / 9) + 1.1 * np.cos(y / 11))[patch, None]
    for col, color in ((76, [53, 101, 152]), (387, [163, 91, 61]), (409, [101, 140, 114])):
        chart[(abs(x - col) < 8) & (y >= 52) & (y <= 61)] = color
    result = Image.fromarray(np.rint(chart.clip(0, 255)).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    draw.text((85, 49), "C-9 / PASSIVE COUPON TEST RECEIPT", fill=(69, 73, 60))
    draw.text((105, 220), "REGISTERED METER CODES    /    NATIVE RECORD", fill=(69, 73, 60))
    return np.asarray(result)


def survey_frames():
    when = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    labels = ("C-9 · Original resistor receipts", "C-9 · Seat A load receipt", "C-9 · Seat B load receipt",
              "C-9 · Surface finish reference")
    frames = []
    for index, name in enumerate(labels):
        native = np.ones((HEIGHT, WIDTH), dtype=bool)
        if index in (1, 2):
            native[226:230, 61 + index * 13:73 + index * 13] = False
        scene = Scene.read({
            "name": name, "captured_at": (when + timedelta(minutes=index * 5)).isoformat(),
            "orientation": "upright", "light_mode": "reflected", "instrument": "C-9 passive low-voltage coupon worksheet",
            "specimen_kind": "resistor-labels" if index == 0 else "meter-receipt" if index < 3 else "coupon-surface",
            "specimen_part": "coupon-field", "mm_per_pixel": .1,
            "notes": "Procedural digital instrument codes. Pixel intensity is not an electrical measurement.",
        }, synthetic=True)
        frames.append(Frame(coupon_photo(index), native, scene))
    return frames
