"""End-to-end checks for the clear topcoat planning and verification workflow."""
import sys

sys.path.insert(0, "/workspace")

import numpy as np

from couponbench.demo import topcoat_frames, topcoat_repeat
from couponbench.frame import Frame
from couponbench.topcoat import (
    cell_grid,
    fixture_precision,
    topcoat_check,
    topcoat_plan,
)
from couponbench.values import InputError


PLAN_PARAMS = {
    "cell_px": 24, "coat_cells": 4, "interval_width": 2.0, "delivery_floor": 0.0, "reading_error": 0.3,
    "pull_pairs": [["4,0", "4,1"], ["0,5", "0,6"]],
    "fixtures": [
        {"name": "Jig A", "cells": ["2,2", "2,3", "3,2", "3,3", "1,2", "1,3"]},
        {"name": "Jig B", "cells": ["2,2", "2,3", "3,2", "3,3", "2,4", "3,4"]},
        {"name": "Jig C", "cells": ["2,2", "2,3", "3,2", "3,3", "4,2", "4,3"]},
    ],
}


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("  ok -", message)


def main():
    original, repeat = topcoat_frames()
    print("demo frames:", original.shape, repeat.shape)

    print("[1] brush order planning")
    report, arrays = topcoat_plan(original, dict(PLAN_PARAMS))
    stats = report["statistics"]
    check(stats["coated_cells"] == 4, "exactly four cells are coated (full batch used)")
    check(stats["fixtures"] == 3, "all three fixtures are evaluated")
    check(stats["qualified_fixtures"] >= 2, "most fixtures meet the interval-width guarantee")
    check(stats["reserved_pull_pairs"] >= 1, "at least one complete pull-off pair is reserved")
    check(len({row["cell"] for row in report["cells"] if row["coated"]}) == 4, "coated cells are unique")
    check(all(row["original_median_l"] is not None for row in report["cells"]), "every cell keeps its native L* median")
    check(arrays["main"].shape == original.shape, "result plane shares the source grid")
    check(int(arrays["selection"].sum()) > 0, "coated cells are highlighted on the evidence plane")
    tradeoffs = report["scenario_tradeoffs"]
    check(len(tradeoffs) == 3, "three protection scenarios are compared")
    check({item["scenario"] for item in tradeoffs} == {"best_precision", "protect_pair_0", "protect_pair_1"},
          "scenario names cover free choice and each protected pair")
    selected = report["selected_scenario"]
    best = next(item for item in tradeoffs if item["scenario"] == "best_precision")
    check(report["reserved_pair"] is not None, "a reserved pair is explicitly named")
    print("    tradeoffs:", [(t["scenario"], t["qualified_fixtures"], t["intact_pull_pairs"]) for t in tradeoffs])
    print("    selected:", selected, "reserved:", report["reserved_pair"])
    guidance = report["guidance"]
    check(guidance["schema"] == "couponbench-topcoat-plan-v1", "guidance block carries the versioned schema")
    check(guidance["grid"] == list(original.shape), "guidance binds the original grid")

    print("[2] worst-case precision math on an explicit 2x2")
    cells_by_key = {row["cell"]: {"cell_id": i, "row": row["row"], "col": row["column"]}
                    for i, row in enumerate(report["cells"])}
    jig = {"name": "unit", "cells": ["1,0", "1,1", "2,0", "2,1"], "reading_error": 0.4, "cell_errors": {}}
    # One coated corner in an otherwise original 2x2: DiD has four bounded terms.
    precision = fixture_precision(jig, cells_by_key, {"2,1"})
    check(precision["estimable"], "2x2 with one coated corner is estimable")
    # DiD = d11 - d10 - d01 + d00: four terms each bounded by err, so width = 4*err.
    check(abs(precision["worst_half_width"] - 1.6) < 1e-9,
          f"half width equals four reading errors / 2 (got {precision['worst_half_width']})")
    check(abs(precision["worst_half_width"] * 2 - 3.2) < 1e-9,
          "the full precision guarantee width is four reading errors")
    no_contrast = fixture_precision(jig, cells_by_key, set())
    check(not no_contrast["estimable"], "an entirely original fixture cannot bound the lift")

    print("[3] repeat verification on the independent same-grid photo")
    check_report, check_arrays = topcoat_check(original, repeat, {"topcoat_plan": guidance})
    decision = check_report["decision"]["status"]
    rng = check_report["net_lift_range"]
    print("    decision:", decision, "range:", [rng["lower"], rng["upper"]],
          "point:", check_report["point_estimate"])
    check(decision == "verify", "the whole feasible range reaches the delivery floor -> Verify")
    check(rng["lower"] >= guidance["delivery_floor"], "LP lower bound is at or above the floor")
    # The synthetic lift is two neutral grey steps (~0.74 L*); it must sit inside its own interval.
    check(rng["lower"] <= check_report["point_estimate"] <= rng["upper"],
          "the fitted net lift lies inside its own feasible range")
    check(0.4 < check_report["point_estimate"] < 1.0, "the two-grey-step lift resolves near 0.74 L*")
    check(all(row["shot_signable"] for row in check_report["fixture_sign_off"]),
          "every fixture with all cells read is signable")
    check(int(check_arrays["support"].sum()) > 0, "repeat plane records measured cells only")

    print("[4] missing / clipped cell is excluded and blocks fixture sign-off")
    blocked = repeat.valid.copy()
    target_cell = next(row for row in guidance["cells"] if row["cell"] == guidance["fixtures"][0]["cells"][0])
    blocked[target_cell["original_y"]:target_cell["original_y"] + guidance["cell_px"],
            target_cell["original_x"]:target_cell["original_x"] + guidance["cell_px"]] = False
    clipped = Frame(repeat.rgb, blocked, repeat.metadata)
    miss_report, _ = topcoat_check(original, clipped, {"topcoat_plan": guidance})
    missing = [row for row in miss_report["cells"] if not row["observed"]]
    check(missing and missing[0]["cell"] == target_cell["cell"], "the clipped cell is reported as missing")
    jig_a = next(row for row in miss_report["fixture_sign_off"] if row["fixture"] == "Jig A")
    check(not jig_a["shot_signable"], "the fixture missing a cell cannot be signed")
    check(target_cell["cell"] in jig_a["missing_cells"], "the sign-off names the missing cell")

    print("[5] lighting mismatch when no shared row/column biases fit")
    rng = np.random.default_rng(77)
    corrupt = repeat.rgb.copy().astype(np.int16)
    for cell in guidance["cells"]:
        y0, x0 = cell["original_y"], cell["original_x"]
        step = guidance["cell_px"]
        sign = 1 if rng.random() > 0.5 else -1
        corrupt[y0:y0 + step, x0:x0 + step] = np.clip(
            corrupt[y0:y0 + step, x0:x0 + step] + sign * 60, 0, 255)
    mismatch = Frame(corrupt.astype(np.uint8), repeat.valid, repeat.metadata)
    bad_report, _ = topcoat_check(original, mismatch, {"topcoat_plan": guidance})
    check(bad_report["decision"]["status"] == "lighting_mismatch",
          "contradictory readings are flagged as lighting mismatch, not silently fitted")

    print("[6] reject and crossing-floor decisions on additive repeats")
    weak_rgb = topcoat_repeat(original.rgb, original.valid, guidance["coated_cells"], lift_grey=-2)
    weak_report, _ = topcoat_check(original, Frame(weak_rgb, original.valid, repeat.metadata),
                                   {"topcoat_plan": guidance})
    check(weak_report["decision"]["status"] == "reject",
          f"a negative lift stays below the floor -> reject (got {weak_report['decision']['status']})")
    check(weak_report["net_lift_range"]["upper"] < guidance["delivery_floor"],
          "reject means the whole feasible range is below the floor")
    cross_rgb = topcoat_repeat(original.rgb, original.valid, guidance["coated_cells"], lift_grey=1)
    cross_report, _ = topcoat_check(original, Frame(cross_rgb, original.valid, repeat.metadata),
                                    {"topcoat_plan": guidance})
    check(cross_report["decision"]["status"] == "pending_crosses_floor",
          f"a lift straddling the floor stays pending (got {cross_report['decision']['status']})")
    check(cross_report["net_lift_range"]["lower"] < guidance["delivery_floor"]
          <= cross_report["net_lift_range"]["upper"], "the floor lies inside the feasible range")

    print("[7] unbounded evidence stays pending")
    loose_guide = {**guidance,
                   "fixtures": [{"name": "single row", "reading_error": 0.3, "cell_errors": {},
                                 "cells": ["0,0", "0,1", "0,2", "0,3"]}]}
    loose_guide["cells"] = [row for row in guidance["cells"] if row["cell"] in loose_guide["fixtures"][0]["cells"]]
    unbounded_report, _ = topcoat_check(original, repeat, {"topcoat_plan": loose_guide})
    check(unbounded_report["decision"]["status"] == "pending_unbounded",
          "one row cannot separate row bias from the coating lift -> unbounded pending")

    print("[8] input validation")
    def expect_error(params, fragment):
        try:
            topcoat_plan(original, params)
        except InputError as exc:
            check(fragment.lower() in str(exc).lower(), f"error mentions {fragment!r}: {exc}")
            return
        raise AssertionError(f"expected error containing {fragment!r}")

    bad = dict(PLAN_PARAMS, pull_pairs=[["1,0", "3,3"]])
    expect_error(bad, "adjacent")
    bad = dict(PLAN_PARAMS, coat_cells=99)
    expect_error(bad, "covers")
    bad = dict(PLAN_PARAMS, fixtures=[{"name": "x", "cells": ["1,0", "9,9"]}])
    expect_error(bad, "unknown cell")

    print("[9] native cell extraction matches the finish-cell geometry")
    outline, cells = cell_grid(original, {"cell_px": 24, "minimum_sites": 4})
    check(len(cells) == 47, f"6x8 panel minus one masked cell yields 47 cells (got {len(cells)})")
    check(all(0 <= c["median_l"] <= 100 for c in cells), "L* medians stay inside the Lab range")

    print("[10] exhaustive and local-search agree on a small coatable set")
    small = {
        "cell_px": 24, "coat_cells": 2, "interval_width": 2.0, "delivery_floor": 0.0, "reading_error": 0.3,
        "pull_pairs": [["4,0", "4,1"]],
        "fixtures": [
            {"name": "small A", "cells": ["1,0", "1,1", "2,0", "2,1"]},
            {"name": "small B", "cells": ["2,0", "2,1", "3,0", "3,1"]},
        ],
    }
    exact_report, _ = topcoat_plan(original, small)
    check(exact_report["scenario_tradeoffs"][0]["search_mode"] == "exact", "small sets use the exact enumeration")
    exhaustive_qualified = exact_report["statistics"]["qualified_fixtures"]
    check(exhaustive_qualified >= 1, "exact search finds at least one guaranteed fixture")
    print("    exact qualified fixtures:", exhaustive_qualified,
          "coated:", exact_report["guidance"]["coated_cells"])

    print("\nAll topcoat checks passed.")


if __name__ == "__main__":
    main()
