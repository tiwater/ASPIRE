#!/usr/bin/env python3
"""Run v58 from hanging arms with the effective controller-zero J7 convention.

Offline variant: retain the historical task and map measured dt driver limits
into URDF coordinates. Other body axes and hardware execution remain unqualified.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

import run_coffee_v58_reproduction as baseline
from cap_harness.realman.workspace import robot_contacts


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    case_name = 'v58_hanging_zero_' + args.name
    root = baseline.ARTIFACTS / case_name
    if root.exists():
        raise FileExistsError(root)
    subprocess.run([sys.executable, str(Path(baseline.__file__)), '--name', args.name, '--prepare-only'], check=True)
    original = baseline.ARTIFACTS / baseline.CASE
    root.mkdir()
    shutil.copytree(original / 'review', root / 'review')
    (root / 'lifecycle').mkdir()
    scene = root / 'review/model/scene.xml'
    calibration = json.loads((baseline.REPO / 'configs/realman/calibration/dt_joint_20261111.json').read_text())
    tree = ET.parse(scene)
    bounds = ' '.join(map(str, np.deg2rad(calibration['mapped_urdf_limits_deg'])))
    tree.getroot().find(".//joint[@name='dt_joint']").set('range', bounds)
    tree.getroot().find(".//position[@name='dt_joint_servo']").set('ctrlrange', bounds)
    tree.write(scene, encoding='unicode')
    scene_hash = baseline.sha(scene)
    review_path = root / 'review/result.json'
    review = json.loads(review_path.read_text())
    review['model_sha256'] = scene_hash
    review['dt_joint_calibration'] = calibration
    write_json(review_path, review)
    model = mj.MjModel.from_xml_path(str(scene))
    data = mj.MjData(model)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    mj.mj_setState(model, data, np.load(original / 'initial_standing.npz')['state'], spec)
    posture_path = baseline.REPO / 'configs/realman/calibration/hanging_start_20261111.json'
    posture = json.loads(posture_path.read_text())
    mapping = json.loads((baseline.REPO / posture['mapping']).read_text())
    for side, arm in [('l', 'left'), ('r', 'right')]:
        calibrated = (np.asarray(mapping['arms'][arm]['sign']) * posture['controller_arm_deg'][arm]
                      + mapping['arms'][arm]['offset_deg'])
        if not np.allclose(calibrated, posture['urdf_arm_deg'][arm]):
            raise ValueError('initial posture disagrees with controller mapping')
        for index, angle in enumerate(np.deg2rad(calibrated), 1):
            name = f'{side}_joint_{index}'
            data.qpos[model.joint(name).qposadr] = angle
            data.ctrl[model.actuator(name + '_servo').id] = angle
    for name, angle in posture['body_urdf_deg'].items():
        data.qpos[model.joint(name).qposadr] = np.deg2rad(angle)
        data.ctrl[model.actuator(name + '_servo').id] = np.deg2rad(angle)
    data.qvel[:] = 0
    data.qacc_warmstart[:] = 0
    mj.mj_forward(model, data)
    if robot_contacts(model, data):
        raise ValueError('new initial pose has robot penetration')
    initial = data.qpos.copy()
    state = np.empty(mj.mj_stateSize(model, spec))
    mj.mj_getState(model, data, state, spec)
    np.savez(root / 'initial_standing.npz', state=state)
    meta = json.loads((original / 'initial_standing.json').read_text())
    meta.update(model_sha256=scene_hash, npz_sha256=baseline.sha(root / 'initial_standing.npz'),
                effective_j7_zero_deg=180, controller_shoulder_deg={'left': -90, 'right': 90},
                urdf_arm_deg=[0, -90, 0, 0, 0, 0, 180],
                camera_interpretation='CAD housings on lateral exterior of wrists; optical extrinsics not calibrated',
                hardware_limits_qualified=False)
    meta['cameras'] = {}
    for side, outward in [('l', 1), ('r', -1)]:
        camera = data.body(side + '_camera_link').xpos.copy()
        wrist = data.body(side + '_link_7').xpos.copy()
        offset = float(outward * (camera[1] - wrist[1]))
        assert offset > 0.08
        meta['cameras'][side] = {'origin_world_m': camera.tolist(), 'outward_offset_from_wrist_m': offset}
    write_json(root / 'initial_standing.json', meta)
    plan = json.loads((original / 'lifecycle/plan.json').read_text())
    plan['model_sha256'] = scene_hash
    # The supplied robot-zero photos show a lateral T-pose with controller
    # joints at zero. Under the measured J7 convention that maps to URDF J7=180°.
    # Keep the startup hang posture, but preserve that same J7 zero convention
    # through wrist alignment and the lateral standing waypoint.
    for waypoint in plan['prepare_waypoints'][:2]:
        qpos = np.asarray(waypoint['qpos'])
        for side in ('l', 'r'):
            qpos[int(model.joint(f'{side}_joint_7').qposadr[0])] = np.pi
        waypoint['qpos'] = qpos.tolist()
    plan['prepare_waypoints'][0]['stage'] = 'prepare_wrist_route_alignment'
    plan['prepare_waypoints'][1]['stage'] = 'prepare_raise_laterally'
    # A real servo transition joins the new startup to the preserved route.
    # Exit reverses the full preparation route back to the configured hanging start.
    plan['prepare_waypoints'].insert(0, {'stage': 'standing_hanging_effective_zero', 'qpos': initial.tolist()})
    reports = []
    for start, end in zip(plan['prepare_waypoints'], plan['prepare_waypoints'][1:]):
        a, b = np.asarray(start['qpos']), np.asarray(end['qpos'])
        count = max(1, int(np.ceil(np.max(np.abs(b-a)) / 0.01)))
        for fraction in np.linspace(0, 1, count+1):
            data.qpos[:] = a + fraction * (b-a)
            mj.mj_forward(model, data)
            contacts = robot_contacts(model, data)
            if contacts:
                raise ValueError(f"{end['stage']} sample {fraction}: {contacts[:3]}")
        reports.append({'stage': end['stage'], 'samples': count+1, 'passed': True})
    plan.update(reports=reports, sampled_prepare_passed=True, dynamics_checked=False,
                exit_standing_waypoint_index=0,
                standing_arm_definition=json.loads((baseline.REPO / 'configs/realman/calibration/controller_zero_pose_20261116.json').read_text())['urdf_arm_deg'],
                standing_controller_zero_deg={'left': [0]*7, 'right': [0]*7}, hardware_limits_qualified=False)
    write_json(root / 'lifecycle/plan.json', plan)
    data.qpos[:] = initial
    mj.mj_forward(model, data)
    os.environ.setdefault('MUJOCO_GL', 'egl')
    from PIL import Image
    model.vis.global_.offwidth = 1200
    model.vis.global_.offheight = 1000
    with mj.Renderer(model, height=1000, width=1200) as renderer:
        for azimuth, label in [(180, 'front'), (110, 'left'), (-110, 'right')]:
            camera = mj.MjvCamera()
            camera.lookat[:] = [0, 0, 1]
            camera.distance = 3.3
            camera.azimuth = azimuth
            camera.elevation = -8
            renderer.update_scene(data, camera=camera)
            Image.fromarray(renderer.render()).save(root / f'initial_{label}.png')
    command = json.loads((baseline.ARTIFACTS / f'{args.name}_command.json').read_text())
    command[command.index('--case')+1] = case_name
    write_json(root / 'command.json', command)
    snapshot = baseline.ARTIFACTS / 'runtime_sources' / args.name
    write_json(root / 'variant.json', {'simulation_only': True, 'source_case': baseline.CASE,
        'source_snapshot': str(snapshot), 'model_sha256': baseline.sha(root/'review/model/scene.xml'),
        'posture_config_sha256': baseline.sha(posture_path),
        'controller_zero_config_sha256': baseline.sha(baseline.REPO/'configs/realman/calibration/controller_zero_pose_20261116.json'),
        'mapping_sha256': baseline.sha(baseline.REPO/posture['mapping']),
        'initial_state_sha256': baseline.sha(root/'initial_standing.npz'),
        'plan_sha256': baseline.sha(root/'lifecycle/plan.json'),
        'hardware_limits_qualified': False,
        'measured_mapped_dt_joint_range_rad': model.joint('dt_joint').range.tolist(),
        'vendor_dt_joint_range_rad': [-1.4, 0.17], 'command': command})
    print(str(root), flush=True)
    if args.prepare_only:
        return 0
    env = os.environ.copy()
    env.update(PYTHONPATH=str(snapshot), MUJOCO_GL='egl', OPENBLAS_NUM_THREADS='1')
    with (root/'run.log').open('wb') as log:
        result = subprocess.run(command, cwd=baseline.REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    trial = root / args.name
    if (trial/'experiment.py').exists():
        baseline.runtime_snapshot(snapshot, trial, baseline.ARTIFACTS/baseline.RUNNER_NAME)
    if result.returncode:
        return result.returncode
    checks = []
    for script, extra in [('audit_coffee_delivery_session.py', ['--expected-cups','3']),
                           ('audit_coffee_speed_policy.py', ['--output', str(trial/'speed_policy_audit.json')])]:
        checks.append(subprocess.run([sys.executable,str(baseline.REPO/'tools/realman'/script),str(trial),*extra],env=env).returncode)
    return int(any(checks))


if __name__ == '__main__':
    raise SystemExit(main())
