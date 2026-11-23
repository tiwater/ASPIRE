"""Offline coordinate and evidence checks. This module never dispatches motion."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

BODY_NAMES = ('xt_joint_1', 'xt_joint_2', 'dt_joint', 'yb_joint', 'xb_joint')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(stream)


def _digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def mcp_data(path):
    """Unwrap an archived CallToolResult; reject tool failures."""
    result = json.loads(Path(path).read_text())
    if result.get('isError'):
        raise ValueError(f'MCP tool error: {path}')
    if result.get('structuredContent') is not None:
        return result['structuredContent']
    return json.loads(next(c['text'] for c in result['content'] if c['type'] == 'text'))


def urdf_to_controller_deg(q_rad, mapping):
    """Preserve joint winding: never wrap J7 or select a 360-degree alternative."""
    q = list(q_rad)
    signs, offsets = mapping['sign'], mapping['offset_deg']
    if len(q) != 7 or len(signs) != 7 or len(offsets) != 7:
        raise ValueError('seven joint angles, signs and offsets required')
    if any(type(s) not in (int, float) or s not in (-1, 1) for s in signs):
        raise ValueError('joint signs must be +1 or -1')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in [*q, *offsets]):
        raise ValueError('finite numeric joint angles and offsets required')
    return [(math.degrees(v) - off) / sign for v, sign, off in zip(q, signs, offsets)]


def outside_limits(q_deg, bounds):
    if len(q_deg) != 7 or len(bounds) != 7:
        raise ValueError('seven joint targets and bounds required')
    violations = []
    for i, (q, interval) in enumerate(zip(q_deg, bounds)):
        if len(interval) != 2:
            raise ValueError('limit interval needs two values')
        lo, hi = interval
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in (q, lo, hi)) or lo >= hi:
            raise ValueError('finite ordered limits required')
        if not lo <= q <= hi:
            violations.append({'joint_index': i, 'controller_deg': q, 'limits_deg': [lo, hi]})
    return violations


def audit_identity(trial, audit_path):
    """A historical passing flag cannot qualify changed evidence bytes."""
    trial = Path(trial)
    report = json.loads(Path(audit_path).read_text())
    checks = {'reported_passed': report.get('passed') is True}
    for name, key in [('trace.json', 'trace_sha256'), ('result.json', 'result_sha256')]:
        checks[name] = report.get(key) == sha256(trial / name)
    checks['model'] = report.get('model_sha256') == sha256(trial.parent / 'review/model/scene.xml')
    return {'valid': all(checks.values()), 'checks': checks, 'audit_sha256': sha256(audit_path)}


def mapped_soft_limits(mapping, controller_bounds):
    """Convert controller limits into URDF degrees without widening any interval."""
    # Validate signs/offsets even if a malformed value could otherwise sort cleanly.
    urdf_to_controller_deg([0.] * 7, mapping)
    outside_limits([0.] * 7, controller_bounds)
    return [sorted([sign * lo + offset, sign * hi + offset])
            for sign, offset, (lo, hi) in zip(mapping['sign'], mapping['offset_deg'], controller_bounds)]


def constrain_scene(xml_path, output, mapping, limits):
    """Derive a planning model bounded by both XML and controller soft limits.

    No initial state, prior route, contact dynamics or qualification is inherited.
    """
    import xml.etree.ElementTree as ET
    root = ET.parse(xml_path).getroot()
    compiler = root.find('compiler')
    if compiler is None or compiler.get('angle') != 'radian':
        raise ValueError('explicit radian MJCF required')
    changes = []
    for side in ('left','right'):
        bounds = mapped_soft_limits(mapping['arms'][side], limits[side])
        for i, interval in enumerate(bounds, 1):
            name = f'{side[0]}_joint_{i}'
            joint = root.find(f'.//joint[@name="{name}"]')
            servo = root.find(f'./actuator/position[@name="{name}_servo"]')
            if joint is None or servo is None:
                raise ValueError('missing joint or servo: '+name)
            original = list(map(float,joint.attrib['range'].split()))
            control = list(map(float,servo.attrib['ctrlrange'].split()))
            lo,hi = map(math.radians,interval)
            lo,hi = max(lo,original[0],control[0]), min(hi,original[1],control[1])
            if lo >= hi:
                raise ValueError('empty controller/model intersection: '+name)
            joint.set('range',f'{lo:.17g} {hi:.17g}')
            servo.set('ctrlrange',f'{lo:.17g} {hi:.17g}')
            changes.append({'joint':name,'original_urdf_range_rad':original,'planning_range_rad':[lo,hi]})
    output = Path(output)
    if output.parent.resolve() != Path(xml_path).parent.resolve():
        raise ValueError('derived scene must stay beside source so relative meshes resolve')
    with output.open('x') as stream:
        stream.write(ET.tostring(root,encoding='unicode'))
    return changes


def fixed_camera_context(calibration, sample):
    """Compare both bracket endpoints to a fixed-camera calibration's scope.

    Passing these metadata checks does not validate hand-eye, depth scale or TCP.
    Never extrapolate a pose-bound transform to another body configuration.
    """
    threshold = calibration.get('fixed_context_max_joint_change_deg')
    if type(threshold) not in (int,float) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError('finite fixed-context tolerance required')
    reference = calibration['fixed_context_millidegrees']
    checks, deltas = {}, {}
    for group, count in [('body',5),('head',2)]:
        ref = reference[group]
        if len(ref) != count or any(type(v) not in (int,float) or not math.isfinite(v) for v in ref):
            raise ValueError('invalid calibration context')
        values = []
        for endpoint in ('state_before','state_after'):
            current = sample[endpoint]['state'][group]['position']
            if len(current) != count or any(type(v) not in (int,float) or not math.isfinite(v) for v in current):
                raise ValueError('invalid observation context')
            values.extend(abs(a-b)/1000 for a,b in zip(current,ref))
        deltas[group] = max(values)
        checks[group+'_context'] = max(values) <= threshold
    current = sample['color']['camera_info']
    expected = calibration['camera_info']
    checks['camera'] = sample['camera'] == calibration['camera']
    for field in ('width','height','k','d','distortion_model'):
        # Old bundles omit distortion_model; missing evidence is not equality.
        checks['intrinsics_'+field] = field in expected and field in current and current[field] == expected[field]
    return {'context_checks_passed':all(checks.values()),'checks':checks,
            'max_joint_change_from_calibration_deg':deltas,'tolerance_deg':threshold,
            'physical_motion_allowed':False,'handeye_revalidated':False}


def recorded_service_success(trial, *, expected_model_sha256, runner_exit_code):
    """Runner catches exceptions; process exit 0 alone is not success evidence."""
    path = Path(trial)/'result.json'
    if not path.is_file():
        return {'passed':False,'checks':{'terminal_result_present':False}}
    result = json.loads(path.read_text())
    params = result.get('parameters',{})
    events = params.get('business_events',[])
    checks = {
        'runner_exit_code_zero':runner_exit_code == 0,
        'experiment_success':result.get('experiment_success') is True,
        'no_recorded_error':result.get('error') is None,
        'expected_model':result.get('model_sha256') == expected_model_sha256,
        'final_hold':result.get('last_stage') == 'standing_final_hold',
        'service_completed':params.get('service_completed') is True,
        'exit_completed':params.get('exit_completed') is True,
        'business_standing':params.get('business_final_state') == 'standing',
        'terminal_exit_event':bool(events) and events[-1].get('action') == 'exit' and events[-1].get('pending_cups') == 0,
    }
    return {'passed':all(checks.values()),'checks':checks,'error':result.get('error')}
