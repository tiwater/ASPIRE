"""Assemble a frozen train/validation manifest from reviewed shared-board poses.

This is an offline file operation. It never connects to the robot, refits a
camera, changes acceptance limits, or moves samples between partitions.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = Path("configs/realman/calibration/left_wrist_20261027.json")
DEFAULT_ACCEPTANCE = Path("configs/realman/calibration/head_20261027.json")
DEFAULT_CHEST_ACCEPTANCE = Path("configs/realman/calibration/chest_20261027.json")
CORNER_PROTOCOL = Path("src/cap_harness/realman/calibration.py")
CORNER_METHOD = "bounded_single_image_PnP_rejection_v1"
QUALITY_FILE = "quality_robust.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_names(root, training, validation):
    if len(training) < 6 or len(validation) < 3:
        raise ValueError("provide at least 6 training poses and 3 independent validation poses")
    if len(set(training + validation)) != len(training) + len(validation):
        raise ValueError("a pose cannot occur more than once or in both partitions")
    checked = []
    for role, names in (("train", training), ("validation", validation)):
        for name in names:
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts or not rel.parts:
                raise ValueError(f"pose path must stay inside the dataset root: {name}")
            pose = (root / rel).resolve()
            if not pose.is_relative_to(root.resolve()) or not pose.is_dir():
                raise ValueError(f"pose directory missing or outside dataset root: {name}")
            quality_path = pose / QUALITY_FILE
            if not quality_path.is_file():
                raise ValueError(f"reviewed quality file missing: {quality_path}")
            quality = json.loads(quality_path.read_text())
            if quality.get("acquisition_passed") is not True:
                raise ValueError(f"single-pose acquisition did not pass: {quality_path}")
            if quality.get("corner_processing") != CORNER_METHOD:
                raise ValueError(f"corner protocol mismatch: {quality_path}")
            if quality.get("qualified_extrinsics") is not False:
                raise ValueError(f"unexpected single-pose qualification flag: {quality_path}")
            for camera in ("head", "chest"):
                if camera not in quality.get("cameras", {}):
                    raise ValueError(f"{camera} camera record missing: {quality_path}")
            checked.append((role, rel.as_posix(), quality_path))
    return checked


def build(root, training, validation, reference_path, acceptance_path, chest_acceptance_path):
    root = root.resolve()
    reference = json.loads(reference_path.read_text())
    arm = reference.get("arm")
    if reference.get("status") != "validated_local_geometry" or arm not in ("left", "right"):
        raise ValueError("selected wrist reference is not locally validated")
    acceptance = json.loads(acceptance_path.read_text())
    plan = acceptance.get("acceptance_plan")
    if not isinstance(plan, dict) or plan.get("fit_training_only") is not True:
        raise ValueError("acceptance config must freeze a training-only fit plan")
    if plan.get("no_threshold_changes_from_holdout_results") is not True:
        raise ValueError("acceptance config must keep holdout results independent")
    if plan.get("minimum_board_position_span_m") != 0.03:
        raise ValueError("unexpected board-position threshold")
    if plan.get("minimum_board_orientation_span_deg") != 10:
        raise ValueError("unexpected board-orientation threshold")
    chest_acceptance = json.loads(chest_acceptance_path.read_text())
    if chest_acceptance.get("acceptance_plan") != plan:
        raise ValueError("head and chest acceptance plans differ")
    checked = checked_names(root, training, validation)
    parent_frame = f"{arm}_controller_base"
    for _, _, quality_path in checked:
        quality = json.loads(quality_path.read_text())
        if quality.get("reference_arm") != arm or quality.get("parent_frame") != parent_frame:
            raise ValueError(f"pose uses a different wrist reference or base frame: {quality_path}")
    return {
        "schema_version": 1,
        "status": "partition_frozen_pending_fit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "accepted": [
            {
                "path": name,
                "quality_file": QUALITY_FILE,
                "role": role,
                "quality_sha256": sha256(quality_path),
            }
            for role, name, quality_path in checked
        ],
        "minimum_train_poses": 6,
        "minimum_validation_poses": 3,
        "acceptance_plan": plan,
        "reference": str(reference_path),
        "reference_arm": arm,
        "parent_frame": parent_frame,
        "reference_sha256": sha256(reference_path),
        "corner_processing_protocol": str(CORNER_PROTOCOL),
        "corner_processing_protocol_sha256": sha256(CORNER_PROTOCOL),
        "acceptance_source": str(acceptance_path),
        "acceptance_source_sha256": sha256(acceptance_path),
        "chest_acceptance_source": str(chest_acceptance_path),
        "chest_acceptance_source_sha256": sha256(chest_acceptance_path),
        "partition_rule": "explicit CLI lists; validation poses are never used for fitting or threshold changes",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="dataset directory containing pose subdirectories")
    parser.add_argument("--train", nargs="+", required=True, help="explicit training pose directory names")
    parser.add_argument("--validation", nargs="+", required=True, help="explicit independent validation pose names")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--acceptance", type=Path, default=DEFAULT_ACCEPTANCE)
    parser.add_argument("--chest-acceptance", type=Path, default=DEFAULT_CHEST_ACCEPTANCE)
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "session.json"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite frozen session manifest: {output}")
    session = build(
        root, args.train, args.validation, args.reference,
        args.acceptance, args.chest_acceptance,
    )
    output.write_text(json.dumps(session, indent=2) + "\n")
    print(json.dumps({"status": session["status"], "training": len(args.train),
                      "validation": len(args.validation), "session": str(output)}, indent=2))


if __name__ == "__main__":
    main()
