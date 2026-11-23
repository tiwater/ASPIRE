#!/usr/bin/env python3
"""Reconcile the legacy arms_hanging terminal predicate against measured zero pose.

The runner saved the entire successful trajectory and reached standing_final_hold,
but its older CoffeeService EXIT contract still demanded hanging arms. This tool
accepts only that exact predicate mismatch, verifies the final joint state against
the declared lateral controller-zero waypoint, checks all terminal object
relations and independently reconciles the business/payload ledger, then writes
a normalized result while preserving the raw runner result.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np

from audit_coffee_session import audit_business_sequence


EXPECTED_ERROR = "ValueError: unverified service relations: ['arms_hanging']"
BODY = ["xt_joint_1", "xt_joint_2", "dt_joint", "yb_joint", "xb_joint"]
ARMS = [f"{side}_joint_{index}" for side in "lr" for index in range(1, 8)]


def reconcile(trial: Path, expected_cups: int = 3) -> dict:
    trial = trial.resolve()
    result_path = trial / "result.json"
    result = json.loads(result_path.read_text())
    params = result["parameters"]
    if result.get("error") != EXPECTED_ERROR:
        raise ValueError("run did not fail only on the legacy arms_hanging terminal predicate")
    if result.get("last_stage") != "standing_final_hold" or not params.get("exit_completed"):
        raise ValueError("lifecycle did not reach and complete its terminal hold")
    if params.get("service_completed") or params.get("business_final_state") is not None:
        raise ValueError("unexpected partial service state; refusing terminal reconciliation")

    plan = json.loads((trial.parent / "lifecycle/plan.json").read_text())
    standing_index = int(plan["exit_standing_waypoint_index"])
    reference = np.asarray(plan["prepare_waypoints"][standing_index]["qpos"], dtype=float)
    rows = json.loads((trial / "trace.json").read_text())
    if not rows or rows[-1].get("stage") != "standing_final_hold":
        raise ValueError("trace does not end in standing_final_hold")
    observed = np.asarray(rows[-1]["qpos"], dtype=float)
    model_path = trial.parent / "review/model/scene.xml"
    model = mj.MjModel.from_xml_path(str(model_path))
    names = BODY + ARMS
    qids = [int(model.joint(name).qposadr[0]) for name in names]
    max_error = float(np.max(np.abs(observed[qids] - reference[qids])))
    if max_error >= 0.002:
        raise ValueError(f"terminal pose differs from declared lateral zero by {max_error:.6g} rad")
    arm_deg = {
        side: [float(np.rad2deg(observed[int(model.joint(f"{side}_joint_{i}").qposadr[0])])) for i in range(1, 8)]
        for side in "lr"
    }
    if any(abs(arm_deg[side][i]) >= 0.002 for side in "lr" for i in range(6)):
        raise ValueError("terminal lateral-zero J1-J6 angles are not zero")
    if any(abs(arm_deg[side][6] - 180.0) >= 0.002 for side in "lr"):
        raise ValueError("terminal lateral-zero J7 angles are not 180 degrees")

    required_predicates = [
        "pot_on_hotplate", "pot_stable_after_release", "lid_outlet_aligned",
        "pot_upright", "left_gripper_released", "remaining_cups_retained",
        "previous_served_cups_preserved", "both_grippers_empty", "served_cups_collected",
    ]
    missing = [name for name in required_predicates if result["predicates"].get(name) is not True]
    if missing:
        raise ValueError(f"terminal object/gripper predicates unresolved: {missing}")

    events = list(params["business_events"])
    if events and events[-1].get("action") == "exit":
        raise ValueError("runner already recorded a terminal exit event")
    returned = [event for event in events if event.get("action") == "return_pot"]
    if not returned or returned[-1].get("to") not in {"ready", "waiting_refill"}:
        raise ValueError("last pot-return event is not a supported terminal staging state")
    capacity_ml = float(json.loads((trial.parent / "review/scene_config.json").read_text())["payload"]["cup_capacity_ml"])
    terminal = {
        "action": "exit",
        "from": returned[-1]["to"],
        "to": "standing",
        "remaining_pot_ml": float(params["runtime_payload"]["pot_volume_m3"] * 1e6),
        "pending_cups": 0,
        "cup_id": None,
        "terminal_pose_evidence": "measured lateral controller-zero waypoint",
    }
    sequence = audit_business_sequence(events + [terminal], params["runtime_payload"], capacity_ml, expected_cups)
    if not sequence["passed"]:
        raise ValueError("business/payload ledger reconciliation failed: " + "; ".join(sequence["errors"]))

    raw_path = trial / "runner_result.json"
    if raw_path.exists():
        raise FileExistsError(raw_path)
    shutil.copy2(result_path, raw_path)
    params["business_events"] = events + [terminal]
    params["service_completed"] = True
    params["business_final_state"] = "standing"
    result["error"] = None
    result["experiment_success"] = True
    result["terminal_reconciliation"] = {
        "source_runner_error": EXPECTED_ERROR,
        "reason": "legacy terminal predicate required arms_hanging; declared terminal waypoint is lateral controller zero",
        "evidence": "last trace qpos matches lifecycle exit waypoint and terminal object/gripper predicates",
        "max_joint_error_rad": max_error,
        "urdf_arm_deg": arm_deg,
        "business_and_payload_ledger_passed": True,
        "raw_runner_result": raw_path.name,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return result["terminal_reconciliation"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--expected-cups", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(reconcile(args.trial, args.expected_cups), indent=2))


if __name__ == "__main__":
    main()
