"""Offline worst-violation pose probes, preserving recorded object/body positions.

Endpoint evidence only. Baseline contacts are reported, not certified as allowed.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from cap_harness.realman.sim import CoffeeSimAdapter
from cap_harness.realman.sim2real import sha256
from cap_harness.realman.workspace import robot_contacts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    repo=Path(__file__).resolve().parents[2]
    path=repo/'assets/realman/coffee/v58_reproduction/ik/local_ik_constrained.py'
    spec=importlib.util.spec_from_file_location('soft_limit_local_ik',path)
    solver=importlib.util.module_from_spec(spec);spec.loader.exec_module(solver)
    adapter=CoffeeSimAdapter(a.model);m,d=adapter.model,adapter.data
    ids=adapter.qadr['left'];joint=int(m.joint('l_joint_2').qposadr[0])
    # Use a full degree of target margin, matching the initial endpoint probe.
    bounds=m.jnt_range[adapter.joint_ids['left']].copy()
    m.jnt_range[adapter.joint_ids['left'],0]+=np.deg2rad(1)
    m.jnt_range[adapter.joint_ids['left'],1]-=np.deg2rad(1)
    worst={}
    for row in json.loads((a.trial/'trace.json').read_text()):
        if row['qpos'][joint] < bounds[1,0]-1e-6:
            previous=worst.get(row['stage'])
            if previous is None or row['qpos'][joint]<previous['qpos'][joint]:worst[row['stage']]=row
    records=[]
    for stage,row in worst.items():
        d.qpos[:]=row['qpos'];mujoco.mj_forward(m,d)
        baseline=robot_contacts(m,d)
        target=np.eye(4);target[:3,3]=d.site('left_tool_mount').xpos;target[:3,:3]=d.site('left_tool_mount').xmat.reshape(3,3)
        fit=solver.solve_local_mount(adapter,'left',target,max_delta_rad=.5)
        d.qpos[ids]=fit['joint_positions'];mujoco.mj_forward(m,d)
        contacts=robot_contacts(m,d)
        baseline_pairs={tuple(sorted((c['geom1'],c['geom2']))) for c in baseline}
        added=[c for c in contacts if tuple(sorted((c['geom1'],c['geom2']))) not in baseline_pairs]
        report={'stage':stage,'time_s':row['time_s'],'original_left_j2_deg':float(np.rad2deg(row['qpos'][joint])),
                'candidate_left_j2_deg':float(np.rad2deg(d.qpos[joint])), 'ik':fit,
                'baseline_contacts':baseline,'candidate_contacts':contacts,'new_contact_pairs':added,
                'endpoint_pose_feasible_without_new_contacts':bool(fit['pose_solved'] and not added),
                'path_checked':False,'dynamic_grasp_preservation_checked':False}
        records.append(report)
        print(stage,report['endpoint_pose_feasible_without_new_contacts'],report['candidate_left_j2_deg'],flush=True)
    result={'mode':'offline_recorded_stage_endpoint_probes','physical_motion_allowed':False,
            'model_sha256':sha256(a.model),'trace_sha256':sha256(a.trial/'trace.json'),'ik_source_sha256':sha256(path),
            'joint_target_margin_deg':1,'records':records,'stage_count':len(records),
            'feasible_count':sum(r['endpoint_pose_feasible_without_new_contacts'] for r in records),
            'all_contact_and_path_dynamics_qualified':False}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')

if __name__=='__main__':main()
