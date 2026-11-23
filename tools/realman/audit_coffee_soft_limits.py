"""Audit recorded arm commands, prepare points and sampled qpos against native limits.

This is independent of MuJoCo joint-limit enforcement. Reports do not qualify
body mapping, unrecorded intermediate states, TCP, contact or physical execution.
"""
import argparse
import json
import inspect
from pathlib import Path

from cap_harness.realman.sim2real import audit_identity, mcp_data, sha256
from cap_harness.realman.soft_limit_audit import audit_records


def audit(trial, snapshot, mapping_path, *, session_audit=None):
    import mujoco
    trial,snapshot=Path(trial),Path(snapshot)
    mapping=json.loads(Path(mapping_path).read_text())
    limits={s:mcp_data(snapshot/f'{s}_limits.json')['effective_limits_deg'] for s in ('left','right')}
    model_path=trial.parent/'review/model/scene.xml'
    model=mujoco.MjModel.from_xml_path(str(model_path))
    indices={s:[int(model.joint(f'{s[0]}_joint_{i}').qposadr[0]) for i in range(1,8)] for s in ('left','right')}
    plan_path=trial.parent/'lifecycle/plan.json'
    plan=json.loads(plan_path.read_text())
    prepare=audit_records(({'waypoint_index':i,'stage':p['stage'],'arm':s,'q_urdf_rad':[p['qpos'][j] for j in indices[s]]}
                           for i,p in enumerate(plan['prepare_waypoints']) for s in ('left','right')),mapping,limits,sequence_axis='waypoint_index')
    command_path=trial/'command_trace.json'
    commands=json.loads(command_path.read_text())
    command_report=audit_records(({'time_s':r['time_s'],'stage':r['stage'],'arm':r['arm'],'q_urdf_rad':r['target_ctrl']} for r in commands),mapping,limits)
    del commands
    trace_path=trial/'trace.json'
    rows=json.loads(trace_path.read_text())
    measured_report=audit_records(({'time_s':r['time_s'],'stage':r['stage'],'arm':s,'q_urdf_rad':[r['qpos'][i] for i in indices[s]]}
                                   for r in rows for s in ('left','right')),mapping,limits)
    del rows
    checks={'prepare_waypoint_targets':prepare['passed'],'recorded_arm_commands':command_report['passed'],
            'both_arms_have_commands':all(command_report['records_by_arm'].values()),
            'sampled_arm_positions':measured_report['passed'],
            'both_arms_have_position_samples':all(measured_report['records_by_arm'].values())}
    identity=audit_identity(trial,session_audit) if session_audit else None
    if identity is not None:checks['complete_session_audit_identity']=identity['valid']
    return {'passed':all(checks.values()),'checks':checks,'scope':'recorded arm commands, lifecycle waypoints and sampled joint positions only',
            'complete_service_qualified':bool(identity and identity['valid'] and all(checks.values())),
            'physical_motion_allowed':False,'mapping_qualified_for_general_joint_motion':mapping.get('qualified_for_general_joint_motion') is True,
            'implementation_sha256':{'auditor':sha256(Path(__file__)), 'record_checker':sha256(inspect.getfile(audit_records)), 'coordinate_conversion':sha256(inspect.getfile(audit_identity))},
            'input_sha256':{'mapping':sha256(mapping_path),'model':sha256(model_path),'plan':sha256(plan_path),
                'commands':sha256(command_path),'trace':sha256(trace_path),**{s+'_limits':sha256(snapshot/f'{s}_limits.json') for s in ('left','right')}},
            'preparation':prepare,'commands':command_report,'sampled_positions':measured_report,'session_identity':identity}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trial',type=Path);p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--mapping',type=Path,default=Path('configs/realman/controller_urdf_candidate.json'))
    p.add_argument('--session-audit',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    report=audit(a.trial,a.snapshot,a.mapping,session_audit=a.session_audit)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'passed':report['passed'],'checks':report['checks'],'maximum_position_excess_deg':report['sampled_positions']['maximum_excess_deg'],'maximum_command_excess_deg':report['commands']['maximum_excess_deg']},indent=2))
    return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
