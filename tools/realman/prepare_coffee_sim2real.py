"""Create an offline v58 migration review; never creates executable robot commands."""
import argparse
import json
import math
from pathlib import Path

from cap_harness.realman.sim2real import BODY_NAMES, constrain_scene, audit_identity, mcp_data, outside_limits, sha256, urdf_to_controller_deg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--planning-model', type=Path, help='new XML beside source; intersect arm soft limits for offline replanning')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('preserve existing migration review')
    import mujoco
    repo = Path(__file__).resolve().parents[2]
    mapping_path = repo/'configs/realman/controller_urdf_candidate.json'
    mapping = json.loads(mapping_path.read_text())
    model_path = a.trial.parent/'review/model/scene.xml'
    model = mujoco.MjModel.from_xml_path(str(model_path))
    plan_path = a.trial.parent/'lifecycle/plan.json'
    plan = json.loads(plan_path.read_text())
    caps = mcp_data(a.snapshot/'cap_get_capabilities.json')
    state = mcp_data(a.snapshot/'cap_get_robot_state.json')
    limits = {s: mcp_data(a.snapshot/f'{s}_limits.json')['effective_limits_deg'] for s in ('left','right')}
    tools = {t['name'] for t in json.loads((a.snapshot/'tools.json').read_text())['tools']}
    points, violations = [], []
    for point in plan['prepare_waypoints']:
        arms = {}
        for side in ('left','right'):
            ids = [int(model.joint(f'{side[0]}_joint_{i}').qposadr[0]) for i in range(1,8)]
            q = urdf_to_controller_deg([point['qpos'][i] for i in ids], mapping['arms'][side])
            arms[side] = q
            violations.extend({'stage': point['stage'], 'arm': side, **v} for v in outside_limits(q, limits[side]))
        # dt has coarse local evidence; no identity assumption for the other axes.
        body = {n: (-math.degrees(point['qpos'][int(model.joint(n).qposadr[0])]) if n == 'dt_joint' else None) for n in BODY_NAMES}
        points.append({'stage': point['stage'], 'candidate_controller_arm_deg': arms,
                       'candidate_body_controller_deg': body})
    identity = audit_identity(a.trial, a.audit)
    trace_violations = {}
    ranges = {side:[[float('inf'),float('-inf')] for _ in range(7)] for side in ('left','right')}
    qids = {side:[int(model.joint(f'{side[0]}_joint_{i}').qposadr[0]) for i in range(1,8)] for side in ('left','right')}
    rows = json.loads((a.trial/'trace.json').read_text())
    for row in rows:
        for side in ('left','right'):
            q = urdf_to_controller_deg([row['qpos'][i] for i in qids[side]], mapping['arms'][side])
            for i,value in enumerate(q):
                ranges[side][i][0] = min(ranges[side][i][0],value)
                ranges[side][i][1] = max(ranges[side][i][1],value)
            for v in outside_limits(q,limits[side]):
                key=(side,v['joint_index'],row['stage'])
                entry=trace_violations.setdefault(key, {'arm':side,'joint_index':v['joint_index'],'stage':row['stage'],
                    'first_time_s':row['time_s'],'last_time_s':row['time_s'],'samples':0,'limits_deg':v['limits_deg'],
                    'observed_range_deg':[v['controller_deg'],v['controller_deg']]})
                entry['samples']+=1; entry['last_time_s']=row['time_s']
                entry['observed_range_deg'][0]=min(entry['observed_range_deg'][0],v['controller_deg'])
                entry['observed_range_deg'][1]=max(entry['observed_range_deg'][1],v['controller_deg'])
    del rows

    gaps = [
        'all-arm mapping and TCP require metric validation across task postures',
        'four body-axis polarities remain unverified',
        'collision scene must be registered from current real observations',
        'controller trajectory execution and local watchdog need path-level qualification',
        'gripper command-to-aperture/contact calibration and supervised interface missing',
        'grasp/support/fill predicates must use real observations rather than oracle geometry',
        'complete revised hanging-end lifecycle has only segmented verification',
    ]
    if not identity['valid']: gaps.append('simulation audit hash identity failed')
    if violations or trace_violations: gaps.append('candidate preparation joint targets exceed freshly read controller limits')
    blockers = {**caps['motion_blockers'], 'body':caps['body_motion_blockers']}
    if any(blockers.values()): gaps.append('robot-local policy has active motion blockers')
    start_errors = {s: max(abs(x-y) for x,y in zip(state['controller'][s]['joint_deg'],points[0]['candidate_controller_arm_deg'][s])) for s in ('left','right')}
    if max(start_errors.values()) > .05: gaps.append('current robot differs from simulated start; grounded transition required')
    report = {'schema_version':1, 'mode':'offline_review_only', 'physical_motion_allowed':False,
        'ready_for_full_coffee_execution':False, 'simulation_evidence':identity,
        'input_sha256':{'mapping':sha256(mapping_path),'model':sha256(model_path),'lifecycle':sha256(plan_path),
                        **{f'snapshot/{f.name}':sha256(f) for f in sorted(a.snapshot.glob('*.json'))}},
        'mapping_qualified_for_general_joint_motion':mapping['qualified_for_general_joint_motion'],
        'initial_arm_max_error_deg':start_errors, 'backend_motion_blockers':blockers,
        'live_tool_names':sorted(tools), 'collision_planner_available':caps['collision_planner_available'],
        'handeye_qualified':caps['handeye_qualified'], 'preparation_limit_violations':violations,
        'recorded_arm_ranges_controller_deg':ranges, 'trace_soft_limit_violations':list(trace_violations.values()),
        'candidate_prepare_waypoints':points, 'blockers':gaps,
        'pour_rate_limit_deg_s':8.0,
        'speed_rule':'simulation 4x/2x and controller speed percent are not interchangeable',
        'body_mapping_rule':'dt local sign only; unknown axes are null, not executable targets',
        'gripper_rule':'simulation fraction does not establish hand_follow_pos units, direction or force',
    }
    if a.planning_model:
        report['planning_model'] = {'path':str(a.planning_model.resolve()),
            'joint_limits':constrain_scene(model_path,a.planning_model,mapping,limits),
            'simulation_validated':False, 'physical_motion_allowed':False}
        report['planning_model']['sha256'] = sha256(a.planning_model)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps({k:report[k] for k in ['ready_for_full_coffee_execution','initial_arm_max_error_deg','preparation_limit_violations','simulation_evidence','blockers']},indent=2))

if __name__ == '__main__': main()
