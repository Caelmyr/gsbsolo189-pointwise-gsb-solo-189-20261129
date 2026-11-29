"""Procedural screenshots of calibrated passive coupon labels and independent meter receipts."""
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw

from .colour import rgb_lab
from .frame import Frame, Scene
from .values import now_iso

WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "couponbench-passive-c9-v1"
TRAINING_LABEL = "C-9 · Resistor receipts and load measurements"
PANEL_SOURCE = "couponbench-topcoat-panel-v1"


def topcoat_panel():
    """Deterministic neutral coated-board panel with one mask gap.

    The native board has a single uniform material grey, so every observed cell
    shares the same original L* median (the native finish baseline the order
    records). The light-booth row/column biases appear only in the repeat photo.
    """
    rows, cols, step = 6, 8, 24
    width, height = cols * step, rows * step
    grey = np.full((height, width), 170, dtype=np.uint8)
    rgb = np.repeat(grey[..., None], 3, axis=2)
    valid = np.ones((height, width), dtype=bool)
    valid[4 * step: 5 * step, 6 * step: 7 * step] = False
    rgb[~valid] = 0
    return rgb, valid


def topcoat_repeat(panel_rgb, panel_valid, coated, lift_grey=2):
    """Independent same-grid repeat photo: integer row/column grey shifts plus the coated lift.

    The clear topcoat adds one common integer grey step to every coated cell;
    booth row/column biases are integer grey shifts shared by every cell in the
    same row or column. All values stay exact 8-bit integers.
    """
    rows, cols, step = 6, 8, 24
    height, width = panel_rgb.shape[:2]
    y, x = np.indices((height, width))
    cell_row = y // step
    cell_col = x // step
    row_shift = np.array([1, -1, 1, -1, 0, -1], dtype=np.int16)[cell_row]
    col_shift = np.array([-1, 1, 1, 0, 1, -1, 0, -1], dtype=np.int16)[cell_col]
    gain = np.zeros((height, width), dtype=np.int16)
    for key in coated:
        row_text, col_text = key.split(",")
        r, c = int(row_text), int(col_text)
        gain[(cell_row == r) & (cell_col == c)] = lift_grey
    delta = row_shift + col_shift + gain
    rgb = panel_rgb.astype(np.int16) + delta[..., None]
    rgb = np.repeat(np.clip(rgb[..., 0], 0, 255)[..., None], 3, axis=2).astype(np.uint8)
    rgb[~panel_valid] = 0
    return rgb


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


def topcoat_frames():
    panel, valid = topcoat_panel()
    when = datetime(2026, 11, 29, 8, 30, tzinfo=timezone.utc)
    base = Scene.read({
        "name": "G-7 · Native coated-board finish",
        "captured_at": when.isoformat(), "orientation": "upright", "light_mode": "reflected",
        "instrument": "Light-booth repeat fixture set", "specimen_kind": "coupon-surface",
        "specimen_part": "finish-patch", "mm_per_pixel": .12,
        "notes": "Procedural topcoat exercise panel. Cell medians are L* values, not production measurements.",
    }, synthetic=True)
    original = Frame(panel, valid, base)

    coated = ["2,1", "2,2", "3,3", "3,4"]
    repeat_rgb = topcoat_repeat(panel, valid, coated)
    repeat_scene = Scene.read({
        "name": "G-7 · Post-coating repeat photo",
        "captured_at": (when + timedelta(hours=26)).isoformat(), "orientation": "upright",
        "light_mode": "reflected", "instrument": "Light-booth repeat fixture set",
        "specimen_kind": "coupon-surface", "specimen_part": "finish-patch", "mm_per_pixel": .12,
        "notes": "Independent same-grid repeat after clear topcoat; one masked cell stays unavailable.",
    }, synthetic=True)
    repeat = Frame(repeat_rgb, valid, repeat_scene)
    return original, repeat


def topcoat_workspace(store):
    existing = store.workspaces()
    if any(item.get("source") == PANEL_SOURCE for item in existing):
        return next(item for item in existing if item.get("source") == PANEL_SOURCE)
    original, repeat = topcoat_frames()
    stamp = now_iso_stamp()
    key = uuid_hex()
    with store.transaction() as conn:
        store._create_workspace(conn, key,
                                "G-7 · Clear topcoat lift and pull-off reservation",
                                "Light booth · board finish cell trial", stamp, PANEL_SOURCE)
        conn.executemany("INSERT INTO capture VALUES (?,?,?,?,?,?,?,?,?)",
                         [store._capture_fields(key, original), store._capture_fields(key, repeat)])
    return store.find_workspace(key)


def now_iso_stamp():
    return now_iso()


def uuid_hex():
    return uuid4().hex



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
