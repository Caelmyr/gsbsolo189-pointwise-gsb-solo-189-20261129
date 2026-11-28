"""Native code readings for passive resistor coupons and independent load trials."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, rectangle
from .values import InputError, integer, rounded, sequence, value_range


def box_for(frame, options):
    height, width = frame.shape
    bounds = options.get("points") or [[width * .17, height * .18], [width * .83, height * .82]]
    ys, xs = rectangle(bounds, frame.shape)
    return [int(xs.start), int(ys.start), int(xs.stop) - 1, int(ys.stop) - 1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom + 1, left:right + 1] = True
    return mask, [[left, top], [right, top], [right, bottom], [left, bottom]]


def checked_box(frame, raw):
    left, top, right, bottom = sequence(raw, "Saved detector bounds", 4, 4)
    height, width = frame.shape
    left = integer(left, "Original left", 0, width - 1)
    top = integer(top, "Original top", 0, height - 1)
    right = integer(right, "Original right", left, width - 1)
    bottom = integer(bottom, "Original bottom", top, height - 1)
    return [left, top, right, bottom]


def same_grid(current, reference):
    if current.shape != reference.shape or current.metadata.orientation != reference.metadata.orientation:
        raise InputError("Use the same coupon detector raster and orientation.")
    if abs(current.metadata.mm_per_pixel / reference.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the same calibrated coupon spacing in both captures.")


def scope_planes(frame, bounds):
    scope, outline = box_members(frame.shape, bounds)
    light, valid = luminance_from_frame(frame)
    return scope, outline, light, scope & valid


def coverage(scope, observed):
    return {"window_pixels": int(scope.sum()), "observed_pixels": int(observed.sum()),
            "original_coverage": share(observed.sum(), scope.sum())}


def native_code(frame, light, x, y):
    valid = bool(frame.valid[y, x])
    return {"x": x, "y": y, "original": valid,
            "rgb": frame.rgb[y, x].astype(int).tolist() if valid else None,
            "linear_light": float(light[y, x]) if valid else None}


def default_centers(bounds, fractions, y_fraction):
    left, top, right, bottom = bounds
    return [[round(left + (right - left) * x), round(top + (bottom - top) * y_fraction)] for x in fractions]


def fixed_codes(frame, bounds, raw, label, count):
    left, top, right, bottom = bounds
    pts = np.rint(image_points(raw, frame.shape, label, count, count)).astype(int).tolist()
    if len({tuple(xy) for xy in pts}) != len(pts):
        raise InputError("Assign each instrument field its own original code location.")
    if any(not left <= x <= right or not top <= y <= bottom for x, y in pts):
        raise InputError("Keep the original code sites in the measured area.")
    return pts


def read_sites(frame, light, xy, labels):
    return [{"field": label, **native_code(frame, light, x, y)} for label, (x, y) in zip(labels, xy)]


def mark_sites(shape, rows):
    sites = np.zeros(shape, dtype=bool)
    for row in rows:
        sites[row["y"], row["x"]] = row["original"]
    return sites


def full_window_summary(light, observed):
    real = light[observed]
    return {"mean_light": rounded(np.mean(real), 8) if real.size else None,
            "min_light": rounded(np.min(real), 8) if real.size else None,
            "max_light": rounded(np.max(real), 8) if real.size else None}


def resistor_ledger(frame, options):
    bounds = box_for(frame, options)
    scope, outline, light, measured = scope_planes(frame, bounds)
    unit = value_range(options.get("resistance_step_ohm", .1), "Code step in ohms", .001, 1000.)
    seat = integer(options.get("selected_seat", 1), "Recorded switch seat", 1, 2)
    sites = fixed_codes(frame, bounds, options.get("resistor_sites") or default_centers(
        bounds, (.18,.38,.58,.78), .22), "Resistor label codes", 4)
    meter = fixed_codes(frame, bounds, options.get("meter_sites") or default_centers(
        bounds, (.12,.29,.46,.63,.80), .70), "Later meter code fields", 5)
    rows = read_sites(frame, light, sites, ("R0", "R1", "R2", "R3"))
    for row in rows:
        row["ohm"] = row["rgb"][0] * unit if row["original"] else None
    resistances = [record["ohm"] for record in rows if record["ohm"] is not None]
    return {
        "title": "Resistor coupon ledger", "annotation": outline, "resistor_codes": rows,
        "statistics": {**coverage(scope, measured), "measured_resistors": len(resistances),
                       "sum_resistor_labels_ohm": rounded(sum(resistances), 8)},
        "guidance": {"bounds_xyxy": bounds, "grid": list(frame.shape), "orientation": frame.metadata.orientation,
                     "source_scale_mm": frame.metadata.mm_per_pixel, "resistor_sites": sites,
                     "resistance_step_ohm": unit, "selected_seat": seat, "meter_sites": meter},
        "legend": "Reports the red measurement code in each labeled instrument field using the entered code step.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": mark_sites(frame.shape, rows),
        "uncertain": scope & ~measured}


def read_meter(record, options):
    guide = options.get("coupon_finding")
    if guide:
        if guide.get("grid") != list(record.shape) or guide.get("orientation") != record.metadata.orientation:
            raise InputError("Choose the saved worksheet on this detector grid.")
        if abs(float(guide.get("source_scale_mm", 0)) / record.metadata.mm_per_pixel - 1) > .005:
            raise InputError("Use the detector spacing of the selected worksheet.")
    bounds = checked_box(record, guide["bounds_xyxy"]) if guide else box_for(record, options)
    scope, outline, light, measured = scope_planes(record, bounds)
    roles = ("actual_seat", "load_current", "coupon_drop", "probe_unplugged", "probe_plugged")
    fields = (guide or options).get("meter_sites") or default_centers(bounds, (.12,.29,.46,.63,.80), .70)
    sites = fixed_codes(record, bounds, fields, "Actual meter result codes", 5)
    rows = read_sites(record, light, sites, roles)
    voltage_step = value_range(options.get("volts_per_code", .01), "Meter volts per code", .00001, .1)
    current_step = value_range(options.get("milliamps_per_code", 1), "Meter milliamps per code", .001, 10)
    units = ("seat index", "mA", "V", "V", "V")
    for row, unit in zip(rows, units):
        row["units"] = unit
        if not row["original"]:
            row["value"] = None
            continue
        raw = row["rgb"][0]
        if row["field"] == "actual_seat":
            row["value"] = raw if raw in (1,2) else None
        elif row["field"] == "load_current":
            row["value"] = raw * current_step
        else:
            row["value"] = raw * voltage_step
    return {
        "title": "Meter under load", "annotation": outline, "meter_records": rows,
        "statistics": {**coverage(scope, measured), **full_window_summary(light, measured),
                       "code_sites": len(rows), "measured_meter_sites": sum(x["original"] for x in rows)},
        "legend": "Lists the test sheet meter codes. The plugged and unplugged readings are independent recorded snapshots.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": mark_sites(record.shape, rows),
        "uncertain": scope & ~measured}


def native_code_row(frame, options):
    bounds = box_for(frame, options)
    left, top, right, bottom = bounds
    y = integer(options.get("row", (top + bottom) // 2), "Original instrument code row", top, bottom)
    scope, outline, light, measured = scope_planes(frame, [left, y, right, y])
    return {
        "title": "Native meter code row", "annotation": outline, "statistics": coverage(scope, measured),
        "profile": [native_code(frame, light, x, y) for x in range(left, right + 1)],
        "legend": "Shows the measured detector code at each position and preserves unavailable values.",
    }, {"main": np.where(measured, light, np.nan), "support": measured, "selection": measured,
        "uncertain": scope & ~measured}
