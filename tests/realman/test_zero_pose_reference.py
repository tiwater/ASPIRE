"""Regression: controller zero must not put both wrist cameras underneath."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

mj=pytest.importorskip('mujoco')
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('review_zero_pose',ROOT/'scripts/realman/review_zero_pose.py')
review=importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_zero_reference_matches_observed_camera_side_without_changing_vendor(tmp_path):
    ref=json.loads(review.DEFAULT_REFERENCE.read_text())
    source=ROOT/ref['urdf']
    original=hashlib.sha256(source.read_bytes()).hexdigest()
    report=review.build_review(review.DEFAULT_REFERENCE,tmp_path,render=False)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==original
    for arm in ('left','right'):
        assert report['variants']['vendor_zero']['cameras'][arm]['height_above_wrist_m'] < -.08
        assert report['variants']['controller_zero']['cameras'][arm]['height_above_wrist_m'] > .08
    model=mj.MjModel.from_xml_path(report['model'])
    data=mj.MjData(model)
    mj.mj_resetDataKeyframe(model,data,model.key('controller_zero').id)
    for side in ('l','r'):
        assert data.qpos[model.joint(side+'_joint_7').qposadr][0]==pytest.approx(np.pi)
        for i in range(1,7):
            assert data.qpos[model.joint(f'{side}_joint_{i}').qposadr][0]==0
    assert report['physical_motion_allowed'] is False
    assert report['metric_camera_calibration'] is False
