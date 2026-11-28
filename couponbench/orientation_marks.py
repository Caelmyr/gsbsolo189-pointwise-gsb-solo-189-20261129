"""Quarter-turn orientation marks read at a square coating patch's eight fixed sites.

The coupon rotates only by whole quarter turns in its jig; it is never flipped and
the camera and original square frame do not move.  Eight reading positions are fixed
in detector coordinates: the four corners and the midpoint of each side.  On the
unmarked finish every site reads light.  At most two identical dark dots are applied,
and a dot permanently hides the original coating at that site.

The adopted plan puts one dot on a corner and the second on the midpoint of a
non-adjacent side.  No rotation leaves the pair in place, so the intact pair names
one of four orientations, and either dot alone also names a unique orientation: one
worn dot can never merge two directions.
"""

from .values import InputError

# Fixed reading positions in detector coordinates, ordered so a clockwise quarter
# turn of the coupon advances each site by two indices.
SITE_NAMES = (
    "top-left corner", "top side midpoint", "top-right corner", "right side midpoint",
    "bottom-right corner", "bottom side midpoint", "bottom-left corner", "left side midpoint",
)
CORNER_SITES = (0, 2, 4, 6)
EDGE_SITES = (1, 3, 5, 7)
ROTATION_NAMES = ("upright", "turn-right", "turn-down", "turn-left")
ROTATION_LABELS = {
    "upright": "upright (no quarter turn)",
    "turn-right": "one quarter turn clockwise",
    "turn-down": "two quarter turns (half turn)",
    "turn-left": "three quarter turns clockwise",
}

# The adopted two-dot arrangement, expressed at the upright (reference) orientation:
# the top-left corner dot and the right-side midpoint dot.  These sites are not on
# the same side, which removes every 90/180 degree rotational symmetry.
REFERENCE_DOT_SITES = (0, 3)
MARK_SCHEMA = "coupon-finish-orientation-v1"


def rotate_site(index, quarter_turns):
    """Where a coupon site lands in the fixed frame after clockwise quarter turns."""
    return (index + 2 * quarter_turns) % 8


def expected_dark_sites(quarter_turns):
    return frozenset(rotate_site(site, quarter_turns) for site in REFERENCE_DOT_SITES)


# Dark-site pattern expected at each orientation, keyed by the recorded frame label.
ORIENTATION_PATTERNS = {
    name: expected_dark_sites(turn) for turn, name in enumerate(ROTATION_NAMES)
}


def eight_site_positions(bounds):
    """Pixel centres of the eight fixed reading sites inside the marked square."""
    left, top, right, bottom = bounds
    mid_x, mid_y = (left + right) / 2.0, (top + bottom) / 2.0
    return [
        (left, top), (mid_x, top), (right, top), (right, mid_y),
        (right, bottom), (mid_x, bottom), (left, bottom), (left, mid_y),
    ]


def site_pixels(positions, shape):
    """Round each reading site to an in-frame pixel centre."""
    height, width = shape
    pixels = []
    for x, y in positions:
        col, row = int(round(x)), int(round(y))
        if not 0 <= col < width or not 0 <= row < height:
            raise InputError("Each orientation reading site must stay inside the detector frame.")
        pixels.append((col, row))
    if len(set(pixels)) != 8:
        raise InputError("The coating patch is too small to separate the eight reading sites.")
    return pixels


def read_site(frame, light, index, col, row, dark_floor):
    """Classify one fixed site, keeping an unphotographed site explicitly unknown."""
    observed = bool(frame.valid[row, col])
    value = float(light[row, col]) if observed else None
    return {
        "site": index, "position": SITE_NAMES[index], "x": col, "y": row,
        "observed": observed, "linear_light": value,
        "reading": ("dark" if observed and value <= dark_floor else "light" if observed else "unobserved"),
    }


def decode_orientation(rows):
    """Match the actual eight-site reading against the four rotated dot patterns.

    Unobserved sites are never treated as light.  A dark dot at a site that every
    rotated arrangement leaves light cannot arise from this plan (dark dots never
    appear on unmarked sites), so that receipt is reported as a mismatch rather than
    guessed at.
    """
    dark = frozenset(row["site"] for row in rows if row["reading"] == "dark")
    candidates = []
    if dark:
        for turn, name in enumerate(ROTATION_NAMES):
            pattern = ORIENTATION_PATTERNS[name]
            if dark <= pattern:  # every observed dark dot is allowed by this orientation
                def reading_of(site):
                    return next(row for row in rows if row["site"] == site)["reading"]

                missing = sorted(pattern - dark)
                candidates.append({
                    "orientation": name, "orientation_detail": ROTATION_LABELS[name],
                    "quarter_turns_clockwise": turn, "expected_dark_sites": sorted(pattern),
                    "observed_dark_sites": sorted(dark),
                    "worn_dot_sites": [site for site in missing if reading_of(site) == "light"],
                    "unobserved_sites": [site for site in missing if reading_of(site) == "unobserved"],
                })
    if not dark:
        reason = "No dark dot was observed, so no orientation can be identified."
    elif not candidates:
        reason = "A dark dot sits at a site the saved arrangement leaves light; the receipt does not match the plan."
    elif len(candidates) == 1:
        reason = "One orientation matches every observed dark dot."
    else:
        reason = "The observed dots keep more than one orientation possible; retake a clearer receipt."
    confirmed = len(candidates) == 1
    return {
        "schema": MARK_SCHEMA,
        "reference_dot_sites": list(REFERENCE_DOT_SITES),
        "site_layout": [
            {"site": index, "position": SITE_NAMES[index], "kind": "corner" if index in CORNER_SITES else "edge midpoint"}
            for index in range(8)
        ],
        "orientation_patterns": [
            {"orientation": name, "quarter_turns_clockwise": turn, "dark_sites": sorted(ORIENTATION_PATTERNS[name])}
            for turn, name in enumerate(ROTATION_NAMES)
        ],
        "site_readings": rows,
        "possible_orientations": candidates,
        "confirmed_orientation": candidates[0]["orientation"] if confirmed else None,
        "mismatch": bool(dark) and not candidates,
        "decision": {"usable": confirmed, "reason": reason},
    }
