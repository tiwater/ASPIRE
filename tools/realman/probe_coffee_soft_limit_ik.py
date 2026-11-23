"""Offline pregrasp IK using a controller-soft-limited scene; never sends commands."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cap_harness.realman.ik import solve_mount_ik
from cap_harness.realman.sim import CoffeeSimAdapter
from cap_harness.realman.workspace import robot_contacts
from cap_harness.realman.sim2real import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--joint-limit-margin-deg',type=float,default=1.0)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    if not np.isfinite(a.joint_limit_margin_deg) or a.joint_limit_margin_deg < 0: raise ValueError('finite nonnegative margin required')
    plan=json.loads((a.case/'lifecycle/plan.json').read_text())
    adapter=CoffeeSimAdapter(a.model)
    m,d=adapter.model,adapter.data
    d.qpos[:]=np.asarray(plan['prepare_waypoints'][-1]['qpos'])
    mujoco.mj_forward(m,d)
    targets={s:(d.site(s+'_tool_mount').xpos.copy(),d.site(s+'_tool_mount').xmat.reshape(3,3).copy()) for s in adapter.arms}
    reports={}
    original_ranges=m.jnt_range.copy()
    margin=np.deg2rad(a.joint_limit_margin_deg)
    for side in adapter.arms:
        ids=adapter.joint_ids[side]
        if np.any(m.jnt_range[ids,1]-m.jnt_range[ids,0] <= 2*margin): raise ValueError('margin consumes joint range')
        m.jnt_range[ids,0]+=margin; m.jnt_range[ids,1]-=margin
    for s in adapter.arms:
        pos,rot=targets[s];xyzw=Rotation.from_matrix(rot).as_quat()
        result=solve_mount_ik(adapter,s,pos,xyzw[[3,0,1,2]],seed=17,restarts=16)
        reports[s]=result
        if not result['pose_solved']: break
        d.qpos[adapter.qadr[s]]=result['joint_positions_urdf_rad']
        mujoco.mj_forward(m,d)
    m.jnt_range[:]=original_ranges
    contacts=robot_contacts(m,d)
    report={'mode':'offline_endpoint_probe','physical_motion_allowed':False,'model_sha256':sha256(a.model),
        'ik_joint_limit_margin_deg':a.joint_limit_margin_deg,'source_plan_sha256':sha256(a.case/'lifecycle/plan.json'),'arms':reports,'combined_contacts':contacts,
        'endpoint_candidate_found':len(reports)==2 and all(v['pose_solved'] for v in reports.values()) and not contacts,
        'path_validated':False,'dynamics_validated':False,'body_polarities_qualified':False,
        'candidate_qpos':d.qpos.tolist()}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='candidate_qpos'},indent=2))

if __name__=='__main__':main()
