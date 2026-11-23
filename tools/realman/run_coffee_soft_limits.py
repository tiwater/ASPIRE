"""Build and optionally execute an isolated v58 variant under real arm soft limits.

Simulation only. Candidate endpoint, model and live-limit evidence are pinned by
hash. The recorded hardware limits do not qualify body mapping or physical IO.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import mujoco as mj
import numpy as np

from cap_harness.realman.joint_planning import plan_joint_path
from cap_harness.realman.sim import CoffeeSimAdapter
from cap_harness.realman.sim2real import recorded_service_success, sha256
from cap_harness.realman.workspace import robot_contacts

REPO=Path(__file__).resolve().parents[2]
ART=REPO/'artifacts/realman/coffee_service_20261102'


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def add_ik_command_margin(source, margin_deg=0.1):
    """Bound Cartesian IK targets before they reach the arm position servos."""
    command_anchor = '''    command_rows.append({
        "time_s": float(d.time), "stage": e.stage, "arm": arm,
        "grasp_target": G.tolist(), "mount_target": T.tolist(), "ik": r,
'''
    command_margin = f'''    requested_target_joints = target_joints.copy()
    target_margin_rad = np.deg2rad({margin_deg!r})
    arm_limits = m.jnt_range[a.joint_ids[arm]]
    target_joints = np.clip(
        target_joints, arm_limits[:, 0] + target_margin_rad,
        arm_limits[:, 1] - target_margin_rad,
    )
    e.parameters["arm_command_joint_target_margin_deg"] = {margin_deg!r}
'''
    command_record = '''        "grasp_target": G.tolist(), "mount_target": T.tolist(), "ik": r,
        "requested_target_ctrl": requested_target_joints.tolist(),
        "previous_ctrl": previous_control.tolist(), "target_ctrl": target_joints.tolist(),
'''
    old_record = '''        "grasp_target": G.tolist(), "mount_target": T.tolist(), "ik": r,
        "previous_ctrl": previous_control.tolist(), "target_ctrl": target_joints.tolist(),
'''
    if source.count(command_anchor) != 1 or source.count(old_record) != 1:
        raise ValueError("source runner does not contain one recognized IK command record")
    return source.replace(command_anchor, command_margin + command_anchor).replace(
        old_record, command_record
    )


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-case',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--run',action='store_true')
    a=p.parse_args()
    if Path(a.name).name!=a.name: raise ValueError('name must be a single path component')
    case=ART/('v58_soft_limits_'+a.name)
    if case.exists(): raise FileExistsError(case)
    cand=json.loads(a.candidate.read_text())
    source_plan=a.source_case/'lifecycle/plan.json'
    if not cand['endpoint_candidate_found'] or cand['model_sha256']!=sha256(a.model) or cand['source_plan_sha256']!=sha256(source_plan):
        raise ValueError('candidate input identity mismatch')
    adapter=CoffeeSimAdapter(a.model); m,d=adapter.model,adapter.data
    plan=json.loads(source_plan.read_text())
    # Preserve only the known hanging/T-zero/body-lowering prefix. Arm-entry
    # routes must be recomputed rather than clipping old out-of-range targets.
    points=copy.deepcopy(plan['prepare_waypoints'][:4])
    qgoal=np.asarray(cand['candidate_qpos'])
    d.qpos[:]=points[-1]['qpos']; mj.mj_forward(m,d)
    routes=[]
    for side in adapter.arms:
        route=plan_joint_path(adapter,side,qgoal[adapter.qadr[side]],seed=52,iterations=3000,resolution_rad=.005)
        routes.append(route)
        print(side,route['found'],route['reason'],route['collision_checks'],flush=True)
        if not route['found']:
            failed=ART/('soft_limit_route_failure_'+a.name+'.json')
            with failed.open('x') as f: json.dump({'routes':routes,'source_candidate_sha256':sha256(a.candidate)},f,indent=2)
            return 2
        for q in route['waypoints_urdf_rad'][1:]:
            d.qpos[adapter.qadr[side]]=q
            points.append({'stage':'prepare_approach_'+side,'qpos':d.qpos.tolist()})
        mj.mj_forward(m,d)
    # Recheck every complete-body segment, including reverse-compatible prefix.
    jids=np.array([m.joint(n).id for n in ['xt_joint_1','xt_joint_2','dt_joint','yb_joint','xb_joint']+[f'{s}_joint_{i}' for s in 'lr' for i in range(1,8)]])
    qids=m.jnt_qposadr[jids]; bounds=m.jnt_range[jids]
    checks=[]
    for first,last in zip(points,points[1:]):
        q0,q1=np.array(first['qpos']),np.array(last['qpos'])
        n=max(1,int(np.ceil(np.max(np.abs(q1[qids]-q0[qids]))/.005)))
        for f in np.linspace(0,1,n+1):
            d.qpos[:]=q0+(q1-q0)*f
            if np.any(d.qpos[qids]<bounds[:,0]) or np.any(d.qpos[qids]>bounds[:,1]): raise ValueError('route exceeds model limits')
            mj.mj_forward(m,d)
            contacts=robot_contacts(m,d)
            if contacts: raise ValueError(f"route collision at {last['stage']}: {contacts[:2]}")
        checks.append({'stage':last['stage'],'samples':n+1,'passed':True})
    case.mkdir();shutil.copytree(a.source_case/'review',case/'review');(case/'lifecycle').mkdir()
    shutil.copyfile(a.model,case/'review/model/scene.xml')
    model_hash=sha256(case/'review/model/scene.xml')
    review=json.loads((case/'review/result.json').read_text());review['model_sha256']=model_hash;review['soft_limit_replanning_required']=False
    write(case/'review/result.json',review)
    plan.update(model_sha256=model_hash,prepare_waypoints=points,reports=checks,sampled_prepare_passed=True,dynamics_checked=False,exit_standing_waypoint_index=0)
    write(case/'lifecycle/plan.json',plan)
    # A changed model gets a newly serialized time-zero state; never resume old
    # simulation state as evidence for this variant's full service.
    m=mj.MjModel.from_xml_path(str(case/'review/model/scene.xml'));d=mj.MjData(m)
    with np.load(a.source_case/'initial_standing.npz') as f:mj.mj_setState(m,d,f['state'],mj.mjtState.mjSTATE_INTEGRATION)
    if abs(d.time)>1e-12: raise ValueError('fresh lifecycle needs a time-zero input')
    mj.mj_forward(m,d)
    state=np.empty(mj.mj_stateSize(m,mj.mjtState.mjSTATE_INTEGRATION));mj.mj_getState(m,d,state,mj.mjtState.mjSTATE_INTEGRATION)
    np.savez(case/'initial_standing.npz',state=state)
    meta=json.loads((a.source_case/'initial_standing.json').read_text());meta.update(model_sha256=model_hash,npz_sha256=sha256(case/'initial_standing.npz'))
    write(case/'initial_standing.json',meta)
    snapshot=case/'runtime_sources';shutil.copytree(REPO/'src/cap_harness',snapshot/'cap_harness',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    source_command=json.loads((a.source_case/'command.json').read_text())
    runner=ART/('runner_soft_limits_'+a.name+'.py')
    runner_source=add_ik_command_margin(Path(source_command[1]).read_text())
    with runner.open('x') as f:f.write(runner_source)
    command=source_command.copy();command[0]=sys.executable;command[1]=str(runner);command[command.index('--case')+1]=case.name;command[command.index('--name')+1]=a.name
    write(case/'command.json',command)
    write(case/'variant.json',{'simulation_only':True,'physical_motion_allowed':False,'source_case':str(a.source_case.resolve()),'model_sha256':model_hash,'candidate_sha256':sha256(a.candidate),'plan_sha256':sha256(case/'lifecycle/plan.json'),'routes':routes,'source_snapshot_sha256':{str(f.relative_to(snapshot)):sha256(f) for f in sorted(snapshot.rglob('*.py'))},'dynamics_validated':False})
    print('prepared',case,flush=True)
    if not a.run:return 0
    env={**os.environ,'PYTHONPATH':str(snapshot),'MUJOCO_GL':'egl','OPENBLAS_NUM_THREADS':'1'}
    with (case/'run.log').open('xb') as log:
        result=subprocess.run(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
    trial=case/a.name
    status=recorded_service_success(trial,expected_model_sha256=model_hash,runner_exit_code=result.returncode)
    write(case/'terminal_status.json',status)
    if not status['passed']:
        print(json.dumps(status,indent=2),flush=True)
        return 1
    from run_coffee_v58_reproduction import runtime_snapshot
    runtime_snapshot(snapshot,trial,runner)
    codes=[]
    with (case/'audit.log').open('xb') as log:
        for script,extra in [('audit_coffee_delivery_session.py',['--expected-cups','3']),
                             ('audit_coffee_speed_policy.py',['--output',str(trial/'speed_policy_audit.json')])]:
            codes.append(subprocess.run([sys.executable,str(REPO/'tools/realman'/script),str(trial),*extra],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT).returncode)
    print('independent_audit_returncodes',codes,flush=True)
    return int(any(codes))

if __name__=='__main__':raise SystemExit(main())
