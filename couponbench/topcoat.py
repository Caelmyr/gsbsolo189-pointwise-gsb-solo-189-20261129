"""Clear topcoat brush planning and repeat-photo net lightness verification.

The planning stage chooses which native finish cells to coat while protecting
adjacent uncoated pull-off pairs and bounding the worst-case precision of every
repeat-photo fixture. The verification stage reads an independent same-grid
repeat photograph and fits the additive light-booth model

    new_L* - original_L* = row_bias + column_bias + tau * coated + reading_error

where the reading error of every cell is bounded by its signed tolerance.
Linear programming gives the strict feasible range of the net topcoat lift tau
without assuming the row/column lighting biases are small or independently
zero. All ranges are worst-case intervals over the stated reading tolerances.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from .colour import rgb_lab
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


# Exhaustive combination search stays interactive up to this many coatable cells.
EXHAUSTIVE_LIMIT = 20
MIN_CELL_SITES = 4
LIGHTNESS_DIGITS = 4


def cell_grid(frame, options):
    """Extract the same fixed finish cells used by the native colour-cell tool."""
    outline, scope = read_polygon(options.get("points"), frame.shape)
    actual = scope & frame.valid
    lab = rgb_lab(frame.rgb)
    step = integer(options.get("cell_px", 14), "Width of each original coupon finish cell", 3, 120)
    minimum = integer(options.get("minimum_sites", MIN_CELL_SITES), "Minimum measured sites per cell", 1, step * step)
    raw_cells = []
    for y in range(0, frame.shape[0], step):
        for x in range(0, frame.shape[1], step):
            patch = np.s_[y:y + step, x:x + step]
            keep = actual[patch]
            measured = lab[patch][keep]
            if len(measured) < minimum:
                continue
            colour = np.median(measured, axis=0)
            raw_cells.append({
                "grid_x": x, "grid_y": y, "step": step,
                "x0": x, "y0": y, "x1": min(frame.shape[1], x + step) - 1,
                "y1": min(frame.shape[0], y + step) - 1,
                "observed_sites": int(len(measured)),
                "median_l": float(colour[0]),
                "median_lab": [rounded(value, 7) for value in colour],
            })
    if not raw_cells:
        raise InputError("Draw an area containing at least one fully supported finish cell.")
    x_positions = sorted({item["grid_x"] for item in raw_cells})
    y_positions = sorted({item["grid_y"] for item in raw_cells})
    col_index = {x: pos for pos, x in enumerate(x_positions)}
    row_index = {y: pos for pos, y in enumerate(y_positions)}
    cells = []
    for index, item in enumerate(raw_cells):
        row, col = row_index[item["grid_y"]], col_index[item["grid_x"]]
        cells.append({**item, "row": row, "col": col, "key": f"{row},{col}", "cell_id": index})
    return outline, cells


def _cell_key(value, label):
    if not isinstance(value, str) or "," not in value:
        raise InputError(f"{label} must use the row,column cell reference from the native cell grid.")
    row_text, col_text = value.split(",", 1)
    try:
        row, col = int(row_text), int(col_text)
    except ValueError as exc:
        raise InputError(f"{label} must use integer row,column cell references.") from exc
    return f"{row},{col}"


def _parse_pairs(payload, cells_by_key):
    raw = payload.get("pull_pairs")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 8:
        raise InputError("List one to eight adjacent pull-off pairs to reserve.")
    pairs = []
    seen = set()
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise InputError("Each pull-off pair must list two adjacent cell references.")
        keys = [_cell_key(entry[0], "Pull-off cell"), _cell_key(entry[1], "Pull-off cell")]
        if keys[0] == keys[1]:
            raise InputError("A pull-off pair needs two different cells.")
        for key in keys:
            if key not in cells_by_key:
                raise InputError(f"Pull-off cell {key} is not an observed finish cell.")
        a, b = (cells_by_key[keys[0]], cells_by_key[keys[1]])
        adjacent = (a["row"] == b["row"] and abs(a["col"] - b["col"]) == 1) or (
            a["col"] == b["col"] and abs(a["row"] - b["row"]) == 1)
        if not adjacent:
            raise InputError(f"Pull-off pair {keys[0]} / {keys[1]} must be edge-adjacent cells.")
        signature = tuple(sorted(keys))
        if signature in seen:
            raise InputError("Each pull-off pair must be unique.")
        seen.add(signature)
        pairs.append({"pair_id": len(pairs), "cells": list(signature)})
    return pairs


def _parse_fixtures(payload, cells_by_key):
    raw = payload.get("fixtures")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 12:
        raise InputError("List at least one repeat-photo fixture with the cells it can see.")
    fixtures = []
    covered = set()
    for position, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise InputError("Each fixture must be an object with a name and its visible cells.")
        name = str(entry.get("name") or f"Fixture {position + 1}")[:60]
        cell_refs = entry.get("cells")
        if not isinstance(cell_refs, list) or not 2 <= len(cell_refs) <= 40:
            raise InputError(f"Fixture {name} must list between two and forty visible cells.")
        keys = []
        for ref in cell_refs:
            key = _cell_key(ref, f"Fixture {name} cell")
            if key not in cells_by_key:
                raise InputError(f"Fixture {name} references unknown cell {key}.")
            if key in keys:
                raise InputError(f"Fixture {name} lists cell {key} more than once.")
            keys.append(key)
            covered.add(key)
        default_error = value_range(entry.get("reading_error", payload.get("reading_error", 0.5)),
                                    f"Fixture {name} reading error", 0.0, 100.0)
        overrides = entry.get("cell_errors")
        errors = {}
        if overrides is not None:
            if not isinstance(overrides, dict):
                raise InputError(f"Fixture {name} cell reading errors must be an object keyed by cell reference.")
            for ref, bound in overrides.items():
                key = _cell_key(ref, f"Fixture {name} error cell")
                if key not in keys:
                    raise InputError(f"Fixture {name} error override for {key} is not one of its cells.")
                errors[key] = value_range(bound, f"Fixture {name} cell {key} reading error", 0.0, 100.0)
        fixtures.append({
            "name": name, "cells": keys,
            "reading_error": default_error,
            "cell_errors": errors,
        })
    return fixtures, covered


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, node):
        self.parent.setdefault(node, node)
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, a, b):
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self.parent[root_b] = root_a


def _components(observations):
    """Connected components of the row/column bipartite graph for observed cells."""
    finder = _UnionFind()
    for item in observations:
        finder.union(("r", item["row"]), ("c", item["col"]))
    grouped = {}
    for item in observations:
        grouped.setdefault(finder.find(("r", item["row"])), []).append(item)
    return list(grouped.values())


def _design_block(component):
    rows = sorted({item["row"] for item in component})
    cols = sorted({item["col"] for item in component})
    row_index = {row: pos for pos, row in enumerate(rows)}
    col_index = {col: pos for pos, col in enumerate(cols)}
    matrix = []
    for item in component:
        line = np.zeros(len(rows) + len(cols) + 1)
        line[row_index[item["row"]]] = 1.0
        line[len(rows) + col_index[item["col"]]] = 1.0
        line[-1] = 1.0 if item["coated"] else 0.0
        matrix.append(line)
    return np.asarray(matrix), rows, cols


def _tau_lp(component):
    """Worst-case feasible tau range for one connected component via linear programming."""
    design, _, _ = _design_block(component)
    observed = np.asarray([item["delta"] for item in component], dtype=float)
    errors = np.asarray([item["error"] for item in component], dtype=float)
    k = design.shape[1]
    # A u - e <= d and -A u - e <= -d, with |e| <= err.
    constraint = np.vstack([design, -design])
    limit = np.concatenate([observed + errors, errors - observed])
    objective = np.zeros(k)
    objective[-1] = 1.0

    def solve(sign):
        result = linprog(sign * objective, A_ub=constraint, b_ub=limit,
                         bounds=[(None, None)] * k, method="highs")
        # HiGHS status: 0 optimal, 2 infeasible, 3 unbounded, 4 numerical/other failure.
        return result.status, float(result.x[-1]) if result.status == 0 else None

    lower_status, lower = solve(1.0)
    upper_status, upper = solve(-1.0)
    statuses = {lower_status, upper_status}
    if 2 in statuses:  # infeasible: no shared row/column lighting biases explain the readings
        return {"feasible": False, "bounded": False, "lower": None, "upper": None}
    if statuses - {0} or lower is None or upper is None:  # unbounded or unsolved
        return {"feasible": True, "bounded": False, "lower": None, "upper": None}
    return {"feasible": True, "bounded": True,
            "lower": rounded(lower, LIGHTNESS_DIGITS), "upper": rounded(upper, LIGHTNESS_DIGITS)}


def _component_estimate(component):
    design, _, _ = _design_block(component)
    observed = np.asarray([item["delta"] for item in component], dtype=float)
    errors = np.asarray([item["error"] for item in component], dtype=float)
    result, *_ = np.linalg.lstsq(design, observed, rcond=None)
    fitted = design @ result
    residual = observed - fitted
    return {
        "tau_point": rounded(float(result[-1]), LIGHTNESS_DIGITS),
        "residual_max": rounded(float(np.max(np.abs(residual))), LIGHTNESS_DIGITS),
        "out_of_tolerance": [
            item["key"] for item, value in zip(component, residual, strict=True)
            if abs(float(value)) > item["error"] + 1e-9
        ],
    }


def _estimable_components(observations):
    estimable = []
    for component in _components(observations):
        states = {item["coated"] for item in component}
        if True in states and False in states:
            estimable.append(component)
    return estimable


def fixture_precision(fixture, cells_by_key, coated_keys):
    """Worst-case precision guarantee available when the order is opened."""
    observations = []
    for key in fixture["cells"]:
        cell = cells_by_key[key]
        observations.append({
            "key": key, "row": cell["row"], "col": cell["col"],
            "coated": key in coated_keys,
            "delta": 0.0,
            "error": fixture["cell_errors"].get(key, fixture["reading_error"]),
        })
    estimable = _estimable_components(observations)
    if not estimable:
        return {"estimable": False, "worst_half_width": None, "qualified": False,
                "reason": "No connected group contains both a coated and an original cell."}
    bounds = [_tau_lp(component) for component in estimable]
    if not all(item["bounded"] for item in bounds):
        return {"estimable": False, "worst_half_width": None, "qualified": False,
                "reason": "The net lift is not bounded by the visible cells."}
    width = max(item["upper"] - item["lower"] for item in bounds)
    half_width = width / 2.0
    return {"estimable": True, "worst_half_width": rounded(half_width, LIGHTNESS_DIGITS),
            "qualified": None, "reason": "Bounded by a connected coated/original contrast."}


def _eligible_masks(fixture, cells_by_key):
    """Every coated-cell pattern that makes this fixture meet the width guarantee.

    Patterns are frozensets of local positions inside the fixture's own cell
    list, so the guarantee is independent of global cell identifiers.
    """
    width_limit = fixture["_width_limit"]
    eligible = set()
    refs = fixture["cells"]
    size = len(refs)
    for count in range(1, size):
        for chosen in combinations(range(size), count):
            coated_keys = {refs[pos] for pos in chosen}
            precision = fixture_precision(fixture, cells_by_key, coated_keys)
            if precision["estimable"] and precision["worst_half_width"] * 2.0 <= width_limit + 1e-12:
                eligible.add(frozenset(chosen))
    return eligible


def _evaluate(chosen_positions, coatable, fixtures, cells_by_key, pairs):
    coated = {coatable[pos] for pos in chosen_positions}
    qualified = 0
    for fixture in fixtures:
        local = frozenset(pos for pos, key in enumerate(fixture["cells"]) if key in coated)
        if local in fixture["_eligible"]:
            qualified += 1
    intact = sum(1 for pair in pairs if not any(key in coated for key in pair["cells"]))
    return qualified, intact

def _search(coatable, fixtures, cells_by_key, pairs, coat_count, forbidden):
    allowed = [pos for pos, key in enumerate(coatable) if key not in forbidden]
    if len(allowed) < coat_count:
        return None
    exact = len(coatable) <= EXHAUSTIVE_LIMIT
    if exact:
        best = None
        for combo in combinations(range(len(coatable)), coat_count):
            if forbidden and any(coatable[pos] in forbidden for pos in combo):
                continue
            score = _evaluate(combo, coatable, fixtures, cells_by_key, pairs)
            if best is None or score > best[0] or (score == best[0] and combo < best[1]):
                best = (score, combo)
        if best is None:
            return None
        return {"combo": best[1], "score": best[0], "mode": "exact"}

    def score_of(chosen):
        return _evaluate(tuple(chosen), coatable, fixtures, cells_by_key, pairs)

    def greedy(available):
        chosen = []
        remaining = list(available)
        while len(chosen) < coat_count:
            candidate = None
            for pos in remaining:
                score = score_of(chosen + [pos])
                if candidate is None or score > candidate[0] or (score == candidate[0] and pos < candidate[1]):
                    candidate = (score, pos)
            chosen.append(candidate[1])
            remaining.remove(candidate[1])
        return chosen

    def refine(chosen):
        chosen = sorted(chosen)
        best_score = score_of(chosen)
        improved = True
        while improved:
            improved = False
            for out_pos in list(chosen):
                for in_pos in allowed:
                    if in_pos in chosen:
                        continue
                    trial = sorted(pos for pos in chosen if pos != out_pos) + [in_pos]
                    score = score_of(trial)
                    if score > best_score or (score == best_score and tuple(trial) < tuple(chosen)):
                        chosen, best_score, improved = trial, score, True
                        break
                if improved:
                    break
        return chosen, best_score

    rng = np.random.default_rng(189)
    best = None
    seeds = [greedy(allowed)]
    for _ in range(24):
        seeds.append(list(rng.choice(allowed, size=coat_count, replace=False)))
    for seed in seeds:
        chosen, score = refine(seed)
        if best is None or score > best[0] or (score == best[0] and tuple(chosen) < best[1]):
            best = (score, tuple(chosen))
    return {"combo": best[1], "score": best[0], "mode": "local-search"}


def topcoat_plan(frame, options):
    outline, cells = cell_grid(frame, options)
    cells_by_key = {item["key"]: item for item in cells}
    pairs = _parse_pairs(options, cells_by_key)
    fixtures, covered = _parse_fixtures(options, cells_by_key)
    coat_count = integer(options.get("coat_cells"), "Number of cells the mixed topcoat covers", 1, len(cells))
    width_limit = value_range(options.get("interval_width"), "Required net-lightness interval width", 0.0001, 200.0)
    delivery_floor = value_range(options.get("delivery_floor", 0.0), "Net-lightness delivery floor", -100.0, 200.0)
    coatable_keys = sorted(covered, key=lambda key: (-cells_by_key[key]["row"], -cells_by_key[key]["col"]))
    if coat_count > len(coatable_keys):
        raise InputError(
            f"The mixed topcoat covers {coat_count} cells but only {len(coatable_keys)} cells are visible to a fixture.")
    for fixture in fixtures:
        fixture["_width_limit"] = width_limit
        fixture["_eligible"] = _eligible_masks(fixture, cells_by_key)

    scenarios = []
    for label, forbidden in (
        ("best_precision", set()),
        ("protect_pair_0", set(pairs[0]["cells"])),
        ("protect_pair_1", set(pairs[1]["cells"]) if len(pairs) > 1 else set()),
    ):
        if label == "protect_pair_1" and len(pairs) < 2:
            continue
        search = _search(coatable_keys, fixtures, cells_by_key, pairs, coat_count, forbidden)
        if search is None:
            scenarios.append({"label": label, "available": False, "qualified_fixtures": 0,
                              "intact_pull_pairs": 0, "coated_cells": [], "search_mode": "exact"})
            continue
        coated = sorted((coatable_keys[pos] for pos in search["combo"]))
        qualified, intact = search["score"]
        scenarios.append({"label": label, "available": True, "qualified_fixtures": qualified,
                          "intact_pull_pairs": intact, "coated_cells": coated,
                          "search_mode": search["mode"]})

    feasible = [item for item in scenarios if item["available"]]
    chosen = max(feasible, key=lambda item: (item["qualified_fixtures"], item["intact_pull_pairs"],
                                             0 if item["label"] == "best_precision" else 1,
                                             -len(item["coated_cells"])))
    coated_keys = set(chosen["coated_cells"])
    reserved = [pair for pair in pairs if not any(key in coated_keys for key in pair["cells"])]
    fixture_rows = []
    for fixture in fixtures:
        precision = fixture_precision(fixture, cells_by_key, coated_keys)
        qualified = precision["estimable"] and precision["worst_half_width"] * 2.0 <= width_limit + 1e-12
        fixture_rows.append({
            "fixture": fixture["name"], "visible_cells": len(fixture["cells"]),
            "estimable": precision["estimable"],
            "worst_half_width": precision["worst_half_width"],
            "precision_guarantee_width": (rounded(precision["worst_half_width"] * 2.0, LIGHTNESS_DIGITS)
                                          if precision["estimable"] else None),
            "qualified_within_interval_width": qualified,
            "eligibility": precision["reason"],
        })

    cell_rows = []
    for cell in cells:
        key = cell["key"]
        cell_rows.append({
            "cell": key, "row": cell["row"], "column": cell["col"],
            "original_x": cell["grid_x"], "original_y": cell["grid_y"],
            "observed_sites": cell["observed_sites"],
            "original_median_l": rounded(cell["median_l"], LIGHTNESS_DIGITS),
            "coated": key in coated_keys,
            "seen_by_fixtures": [fixture["name"] for fixture in fixtures if key in fixture["cells"]],
        })

    pair_rows = []
    for pair in pairs:
        intact = not any(key in coated_keys for key in pair["cells"])
        pair_rows.append({"pair_id": pair["pair_id"], "cells": pair["cells"],
                          "reserved_original": intact,
                          "status": "reserved for pull-off" if intact else "sacrificed (a cell is coated)"})

    statistics = {
        "finish_cells": len(cells), "coatable_cells": len(coatable_keys),
        "coated_cells": len(coated_keys), "untouched_original_cells": len(cells) - len(coated_keys),
        "fixtures": len(fixtures),
        "qualified_fixtures": sum(1 for row in fixture_rows if row["qualified_within_interval_width"]),
        "reserved_pull_pairs": len(reserved),
        "interval_width": width_limit, "delivery_floor": delivery_floor,
    }
    guidance = {
        "schema": "couponbench-topcoat-plan-v1",
        "grid": list(frame.shape), "orientation": frame.metadata.orientation,
        "source_scale_mm": frame.metadata.mm_per_pixel, "cell_px": cells[0]["step"],
        "minimum_sites": integer(options.get("minimum_sites", MIN_CELL_SITES),
                                 "Minimum measured sites per cell", 1, cells[0]["step"] ** 2),
        "coat_cells": coat_count, "interval_width": width_limit, "delivery_floor": delivery_floor,
        "coated_cells": sorted(coated_keys),
        "cells": [{"cell": row["cell"], "row": row["row"], "column": row["column"],
                   "original_x": row["original_x"], "original_y": row["original_y"],
                   "original_median_l": row["original_median_l"], "coated": row["coated"]}
                  for row in cell_rows],
        "fixtures": [{"name": item["name"], "cells": item["cells"],
                      "reading_error": item["reading_error"], "cell_errors": item["cell_errors"]}
                     for item in fixtures],
        "pull_pairs": pairs,
    }
    report = {
        "title": "Clear topcoat brush order",
        "annotation": outline.tolist(),
        "cells": cell_rows, "fixture_precision": fixture_rows, "pull_pair_reservation": pair_rows,
        "scenario_tradeoffs": [
            {"scenario": item["label"], "available": item["available"],
             "qualified_fixtures": item["qualified_fixtures"], "intact_pull_pairs": item["intact_pull_pairs"],
             "coated_cells": item["coated_cells"], "search_mode": item["search_mode"]}
            for item in scenarios
        ],
        "selected_scenario": chosen["label"],
        "reserved_pair": reserved[0]["cells"] if reserved else None,
        "decision": {
            "usable": bool(reserved),
            "reason": ("One complete adjacent original pair is reserved for next week's pull-off test."
                       if reserved else "No intact pull-off pair remains; the order cannot be signed for adhesion work."),
        },
        "statistics": statistics, "guidance": guidance,
        "legend": "Worst-case net-lift precision is bounded through the shared row and column lighting biases; "
                  "coated cells share one common clear-topcoat lift.",
    }

    plane = np.full(frame.shape, np.nan)
    support = np.zeros(frame.shape, dtype=bool)
    selection = np.zeros(frame.shape, dtype=bool)
    for cell in cells:
        region = np.s_[cell["grid_y"]:cell["y1"] + 1, cell["grid_x"]:cell["x1"] + 1]
        support[region] = True
        plane[region] = cell["median_l"]
        if cell["key"] in coated_keys:
            selection[region] = True
    arrays = {"main": plane, "support": support, "selection": selection}
    return report, arrays


def _repeat_observations(plan, repeat):
    _, current = cell_grid(repeat, {
        "cell_px": plan["cell_px"], "minimum_sites": plan["minimum_sites"],
        "points": None,
    })
    present = {item["key"]: item for item in current}
    observations = []
    missing = []
    for cell in plan["cells"]:
        key = cell["cell"]
        error_source = None
        for fixture in plan["fixtures"]:
            if key in fixture["cells"]:
                error_source = fixture
                break
        if error_source is None:
            continue
        error = error_source["cell_errors"].get(key, error_source["reading_error"])
        if key not in present:
            missing.append(key)
            observations.append({"cell": key, "row": cell["row"], "col": cell["column"],
                                 "coated": cell["coated"], "original_l": cell["original_median_l"],
                                 "new_l": None, "delta": None, "error": error, "observed": False})
            continue
        new_l = present[key]["median_l"]
        observations.append({"cell": key, "row": cell["row"], "col": cell["column"],
                             "coated": cell["coated"], "original_l": cell["original_median_l"],
                             "new_l": rounded(new_l, LIGHTNESS_DIGITS),
                             "delta": rounded(new_l - cell["original_median_l"], LIGHTNESS_DIGITS),
                             "error": error, "observed": True, "key": key})
    return observations, missing, present


def _pooled_range(observations):
    active = [dict(item, key=item["cell"]) for item in observations if item["observed"]]
    estimable = _estimable_components(active)
    if not estimable:
        return None, []
    component_reports = []
    for component in estimable:
        fit = _component_estimate(component)
        bound = _tau_lp(component)
        component_reports.append({
            "cells": sorted(item["cell"] for item in component),
            "coated_cells": sorted(item["cell"] for item in component if item["coated"]),
            "original_cells": sorted(item["cell"] for item in component if not item["coated"]),
            **fit, **bound,
        })
    pooled = [dict(item, key=item["cell"]) for group in estimable for item in group]
    overall = _tau_lp(pooled)
    overall_fit = _component_estimate(pooled)
    return {"bounds": overall, "fit": overall_fit}, component_reports


def topcoat_check(original, repeat, options):
    guide = options.get("topcoat_plan")
    if not isinstance(guide, dict) or guide.get("schema") != "couponbench-topcoat-plan-v1":
        raise InputError("Open a saved clear topcoat brush order before reading the repeat photograph.")
    if guide.get("grid") != list(repeat.shape) or guide.get("orientation") != repeat.metadata.orientation:
        raise InputError("The repeat photograph must share the original coupon grid and orientation.")
    if abs(float(guide.get("source_scale_mm", 0)) / repeat.metadata.mm_per_pixel - 1) > .005:
        raise InputError("The repeat photograph must use the same calibrated pixel spacing.")
    observations, missing, present = _repeat_observations(guide, repeat)
    if not any(item["observed"] for item in observations):
        raise InputError("None of the ordered cells are visible in the repeat photograph.")

    overall, component_reports = _pooled_range(observations)
    floor = guide["delivery_floor"]
    if overall is None:
        bounds = {"feasible": False, "bounded": False, "lower": None, "upper": None}
        decision = "pending_unbounded"
        decision_reason = "No connected coated/original contrast remains, so the net lift has no bound."
    else:
        bounds = overall["bounds"]
        if not bounds["feasible"]:
            decision = "lighting_mismatch"
            decision_reason = "No common set of row and column lighting biases explains the repeat readings."
        elif not bounds["bounded"]:
            decision = "pending_unbounded"
            decision_reason = "The net lift remains unbounded; retake with cells that close the row/column contrast."
        elif bounds["lower"] >= floor:
            decision = "verify"
            decision_reason = "Every feasible net-lift value reaches the delivery lower limit."
        elif bounds["upper"] < floor:
            decision = "reject"
            decision_reason = "Every feasible net-lift value stays below the delivery lower limit."
        else:
            decision = "pending_crosses_floor"
            decision_reason = "The feasible net-lift range crosses the delivery lower limit and needs more readings."

    fixture_reports = []
    for fixture in guide["fixtures"]:
        visible = [item for item in observations if item["cell"] in fixture["cells"]]
        absent = [item["cell"] for item in visible if not item["observed"]]
        active = [dict(item, key=item["cell"]) for item in visible if item["observed"]]
        estimable = _estimable_components(active)
        if absent:
            reason = "Not signable: " + ", ".join(absent) + " missing or clipped in this repeat."
        elif not estimable:
            reason = "Not signable: the visible cells do not bound the net lift."
        else:
            reason = "Signable: every ordered cell was read on the same grid."
        range_row = None
        if estimable:
            local = _tau_lp([dict(item, key=item["cell"]) for group in estimable for item in group])
            if local["bounded"]:
                range_row = [local["lower"], local["upper"]]
        fixture_reports.append({
            "fixture": fixture["name"], "ordered_cells": len(fixture["cells"]),
            "observed_cells": len(active), "missing_cells": absent,
            "estimable": bool(estimable), "tau_range": range_row,
            "shot_signable": not absent and bool(estimable), "sign_off": reason,
        })

    cell_rows = [{
        "cell": item["cell"], "row": item["row"], "column": item["col"],
        "coated": item["coated"], "original_median_l": item["original_l"],
        "repeat_median_l": item["new_l"], "delta_l": item["delta"],
        "reading_error": item["error"], "observed": item["observed"],
        "status": "read" if item["observed"] else "missing-or-clipped (excluded)",
    } for item in observations]

    statistics = {
        "ordered_cells": len(observations), "observed_cells": sum(1 for item in observations if item["observed"]),
        "missing_cells": len(missing), "coated_observed": sum(1 for item in observations if item["observed"] and item["coated"]),
        "original_observed": sum(1 for item in observations if item["observed"] and not item["coated"]),
        "estimable_components": len(component_reports),
        "tau_lower": bounds.get("lower"), "tau_upper": bounds.get("upper"),
        "tau_range_width": (rounded(bounds["upper"] - bounds["lower"], LIGHTNESS_DIGITS)
                            if bounds.get("bounded") else None),
        "delivery_floor": floor, "decision": decision,
        "signable_fixtures": sum(1 for item in fixture_reports if item["shot_signable"]),
    }
    report = {
        "title": "Clear topcoat repeat verification",
        "cells": cell_rows, "component_estimates": component_reports,
        "fixture_sign_off": fixture_reports,
        "net_lift_range": {"lower": bounds.get("lower"), "upper": bounds.get("upper"),
                           "bounded": bounds.get("bounded"), "feasible": bounds.get("feasible")},
        "point_estimate": overall["fit"]["tau_point"] if overall else None,
        "residual_max": overall["fit"]["residual_max"] if overall else None,
        "decision": {"usable": decision == "verify", "status": decision, "reason": decision_reason},
        "statistics": statistics,
        "legend": "Tau is the common clear-topcoat net L* lift after shared row and column light-booth biases and "
                  "bounded reading errors; missing or clipped cells are excluded rather than substituted.",
    }

    plane = np.full(repeat.shape, np.nan)
    support = np.zeros(repeat.shape, dtype=bool)
    selection = np.zeros(repeat.shape, dtype=bool)
    unusual = np.zeros(repeat.shape, dtype=bool)
    out_of_tolerance = set()
    for component in component_reports:
        out_of_tolerance.update(component["out_of_tolerance"])
    for cell in guide["cells"]:
        key = cell["cell"]
        if key not in present:
            continue
        seen = present[key]
        region = np.s_[seen["grid_y"]:seen["y1"] + 1, seen["grid_x"]:seen["x1"] + 1]
        support[region] = True
        plane[region] = seen["median_l"] - cell["original_median_l"]
        if cell["coated"]:
            selection[region] = True
        if key in out_of_tolerance:
            unusual[region] = True
    arrays = {"main": plane, "support": support, "selection": selection, "unusual": unusual}
    return report, arrays
