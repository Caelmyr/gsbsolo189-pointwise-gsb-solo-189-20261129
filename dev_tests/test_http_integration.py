"""HTTP-level integration: persistence, reproduction, review and the demo workspace."""
import sys
from io import BytesIO

sys.path.insert(0, "/workspace")

from couponbench.demo import topcoat_workspace
from couponbench.web import create_app


def main():
    app = create_app(data_root="/tmp/couponbench_http_data")
    client = app.test_client()

    print("[1] topcoat demo workspace endpoint")
    response = client.post("/api/workspaces/topcoat-demo")
    assert response.status_code == 201, response.data
    workspace = response.get_json()
    ws_id = workspace["id"]
    overview = client.get(f"/api/workspaces/{ws_id}").get_json()
    captures = overview["captures"]
    assert len(captures) == 2, "panel + repeat photo"
    original_id, repeat_id = captures[0]["id"], captures[1]["id"]
    print("  ok - workspace with", len(captures), "captures")

    print("[2] tools advertise the new operations")
    tools = client.get("/api/tools").get_json()["tools"]
    assert "topcoat-plan" in tools and "topcoat-check" in tools
    print("  ok -", tools["topcoat-plan"]["title"], "/", tools["topcoat-check"]["title"])

    print("[3] save a brush order through the measure API")
    plan_params = {
        "cell_px": 24, "coat_cells": 4, "interval_width": 2.0, "delivery_floor": 0.0, "reading_error": 0.3,
        "pull_pairs": [["4,0", "4,1"], ["0,5", "0,6"]],
        "fixtures": [
            {"name": "Jig A", "cells": ["2,2", "2,3", "3,2", "3,3", "1,2", "1,3"]},
            {"name": "Jig B", "cells": ["2,2", "2,3", "3,2", "3,3", "2,4", "3,4"]},
            {"name": "Jig C", "cells": ["2,2", "2,3", "3,2", "3,3", "4,2", "4,3"]},
        ],
    }
    response = client.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "topcoat-plan", "captures": [original_id], "params": plan_params, "save": True})
    assert response.status_code == 201, response.data
    saved_plan = response.get_json()
    plan_id = saved_plan["id"]
    assert saved_plan["report"]["statistics"]["qualified_fixtures"] == 3
    assert saved_plan["report"]["statistics"]["reserved_pull_pairs"] >= 1
    print("  ok - saved plan", plan_id[:8], "coated", saved_plan["report"]["guidance"]["coated_cells"])

    print("[4] reproduce the saved plan deterministically")
    response = client.post(f"/api/results/{plan_id}/reproduce")
    assert response.status_code == 200, response.data
    replay = response.get_json()
    assert replay["match"] and replay["report_match"], replay
    assert all(plane["match"] for plane in replay["compared_planes"])
    print("  ok - report and all planes reproduce exactly")

    print("[5] read the result detail, table and evidence image")
    detail = client.get(f"/api/results/{plan_id}").get_json()
    assert "cells" in detail["report"] and "fixture_precision" in detail["report"]
    assert detail["review"]["eligibility"]["eligible"]
    image = client.get(f"/api/results/{plan_id}/view.png")
    assert image.status_code == 200 and image.mimetype == "image/png"
    table = client.get(f"/api/results/{plan_id}/table.csv?name=cells")
    assert table.status_code == 200 and b"original_median_l" in table.data
    print("  ok - detail, PNG plane and CSV table are available")

    print("[6] run the repeat verification against the second capture")
    response = client.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "topcoat-check",
        "captures": [original_id, repeat_id],
        "params": {"topcoat_plan": saved_plan["report"]["guidance"]},
        "save": True})
    assert response.status_code == 201, response.data
    saved_check = response.get_json()
    check_report = saved_check["report"]
    assert check_report["decision"]["status"] == "verify", check_report["decision"]
    assert all(row["shot_signable"] for row in check_report["fixture_sign_off"])
    print("  ok - verification decision:", check_report["decision"]["status"])

    print("[7] review workflow accepts and records a verified decision")
    check_id = saved_check["id"]
    response = client.post(f"/api/results/{check_id}/review", json={
        "status": "verified", "revision": 0, "reviewer": "Q.C.", "note": "Range clears the floor."})
    assert response.status_code == 201, response.data
    history = client.get(f"/api/results/{check_id}").get_json()["review"]["history"]
    assert history[-1]["status"] == "verified"
    print("  ok - review recorded by", history[-1]["reviewer"])

    print("[8] exchange bundle includes and re-verifies both findings")
    response = client.post(f"/api/workspaces/{ws_id}/exchange", json={
        "results": [plan_id, check_id], "include_captures": True})
    assert response.status_code == 200, response.data
    bundle = response.data
    verify = client.post("/api/exchange/verify", data={"bundle": (BytesIO(bundle), "bundle.zip")},
                         content_type="multipart/form-data")
    assert verify.status_code == 200, verify.data
    assert verify.get_json()["verified"]
    print("  ok - exchange bundle of", len(bundle), "bytes verifies")

    print("\nAll HTTP integration checks passed.")


if __name__ == "__main__":
    main()
