"""Controller-coordinate calibration steps, sharing the single session owner.

No FK or encoder-zero changes. Body feedback comes from ROS, not an invented
arm-controller getter. Policy envelopes must be reviewed externally.
"""
from __future__ import annotations

import json
import math
import time
import uuid

from .control import ROS_CONTEXT_DEADLINE_S, max_delta, state_joints, vector
from .ros_transport import CAMERAS, frame_png, stamp_dict

BODY_NAMES = ('xt_joint_1', 'xt_joint_2', 'dt_joint', 'yb_joint', 'xb_joint')


def body_joints(snapshot):
    age = time.monotonic() - snapshot['received_monotonic_s']
    if not 0 <= age <= ROS_CONTEXT_DEADLINE_S:
        raise ValueError('stale body feedback')
    body = snapshot['state']['body']
    if body.get('sys_err') != 0 or vector(body['joint_err'], 5, integers=True) != [0] * 5:
        raise ValueError('body fault')
    if vector(body['joint_en'], 5, integers=True) != [1] * 5:
        raise ValueError('body not enabled; never enable automatically')
    return [q / 1000 for q in vector(body['position'], 5, integers=True)]


class JointCalibration:
    def __init__(self, control):
        self.control = control

    @property
    def transport(self):
        return self.control.transport

    def blockers(self):
        c = self.control
        reasons = [k for k in ('motion_enabled', 'allow_stop', 'exclusive_control_verified')
                   if c.policy.get(k) is not True]
        cfg = c.policy.get('body', {})
        for k in ('controller_limits_deg', 'reviewed_envelope_deg', 'workspace_review',
                  'limits_evidence', 'stop_verified', 'allowed_joint_indices'):
            if not cfg.get(k):
                reasons.append('body.' + k)
        if c.fault:
            reasons.append('fault_latched:' + c.fault)
        return reasons

    @staticmethod
    def target(group, joint_index, delta_deg, expected_start_deg):
        if group not in ('left', 'right', 'body'):
            raise ValueError('unknown calibration group')
        n = 5 if group == 'body' else 7
        q = vector(expected_start_deg, n)
        if type(joint_index) is not int or joint_index not in range(n):
            raise ValueError('joint_index is zero based')
        if type(delta_deg) not in (int, float) or not math.isfinite(delta_deg) or not .05 <= abs(delta_deg) <= .5:
            raise ValueError('single calibration step must be 0.05..0.5 degrees')
        target = q.copy()
        target[joint_index] = round((target[joint_index] + delta_deg) * 1000) / 1000
        return target

    def bounds(self, q):
        cfg = self.control.policy.get('body', {})
        for field in ('controller_limits_deg', 'reviewed_envelope_deg'):
            bounds = cfg.get(field)
            if bounds is None:
                continue
            if not isinstance(bounds, list) or len(bounds) != 5:
                raise ValueError('five body intervals required')
            for value, interval in zip(q, bounds):
                lo, hi = vector(interval, 2)
                if not lo < hi or not lo <= value <= hi:
                    raise ValueError('outside body ' + field)

    @staticmethod
    def context(before, after):
        for key, n in [('arm_left', 7), ('arm_right', 7), ('head', 2)]:
            a, b = before['state'][key], after['state'][key]
            if b.get('sys_err') != 0 or vector(b['joint_err'], n, integers=True) != [0] * n:
                raise ValueError('fixed group fault: ' + key)
            if max_delta(vector(a['position'], n, integers=True), vector(b['position'], n, integers=True)) > 100:
                raise ValueError('fixed group moved: ' + key)
        chassis = after['state']['chassis']
        v = vector([chassis['linear']['x'], chassis['angular']['z']], 2)
        if max(abs(x) for x in v) > .001:
            raise ValueError('chassis moved')

    def preview(self, group, joint_index, delta_deg, expected_start_deg):
        if group == 'body' and abs(delta_deg) > .2:
            raise ValueError('body calibration step exceeds 0.2 degrees')
        target = self.target(group, joint_index, delta_deg, expected_start_deg)
        if group != 'body':
            return self.control.preview(group, target, expected_start_deg)
        first = self.transport.next_state(time.monotonic(), timeout=1)
        q0 = body_joints(first)
        last = self.transport.next_state(first['received_monotonic_s'], timeout=ROS_CONTEXT_DEADLINE_S)
        q = body_joints(last)
        if max_delta(q, q0) > .02 or max_delta(q, expected_start_deg) > .05:
            raise ValueError('body start changed or not stationary')
        self.context(first, last)
        cfg = self.control.policy.get('body', {})
        allowed = cfg.get('allowed_joint_indices', [])
        if not isinstance(allowed, list) or any(type(i) is not int or i not in range(5) for i in allowed):
            raise ValueError('invalid body joint allowlist')
        self.bounds(q)
        self.bounds(target)
        blockers = self.blockers()
        if joint_index not in allowed:
            blockers.append('body.joint_not_reviewed')
        if cfg.get('reviewed_context') is not None:
            self.context({'state': cfg['reviewed_context']}, last)
        return {'group': group, 'joint_index': joint_index, 'current_deg': q,
                'target_deg': target, 'motion_blockers': blockers,
                'collision_checked': False, 'feedback_source': '/robot_slave/states',
                'payload': {'command': 'movej', 'device': 2,
                            'joint': [round(x * 1000) for x in target], 'v': 1, 'r': 0, 'trajectory_connect': 0}}

    def stop(self, group):
        if group != 'body':
            return self.control.stop(group)
        c = self.control
        if c.policy.get('allow_stop') is not True:
            raise ValueError('stop disabled')
        c.cancel.set()
        c.fault = 'body stop requested; revalidation required'
        with c.dispatch_lock:
            reply = self.transport.query('body', {'command': 'set_stop_teach', 'device': 2, 'v': 5, 'r': 0})
        # Firmware response semantics are not assumed: retain raw ACK and require
        # explicit accepted flag plus two new measured stationary samples.
        ack = (reply.get('stop_teach') is True or reply.get('state') is True or
               reply.get('receive_state') is True)
        if reply.get('success') is False or not ack:
            raise RuntimeError('body stop ACK unknown: ' + str(reply))
        a = self.transport.next_state(time.monotonic(), timeout=1)
        b = self.transport.next_state(a['received_monotonic_s'], timeout=1)
        result = {'group': 'body', 'raw_ack': reply, 'stop_acknowledged': True,
                  'stationary_between_samples': max_delta(body_joints(a), body_joints(b)) <= .02,
                  'sample_span_s': b['received_monotonic_s'] - a['received_monotonic_s'],
                  'hardware_estop_verified': False}
        self.transport.audit({'event': 'body_stop', **result})
        return result

    def step(self, group, joint_index, delta_deg, expected_start_deg, *, request_cancel=None):
        if group == 'body' and abs(delta_deg) > .2:
            raise ValueError('body calibration step exceeds 0.2 degrees')
        target = self.target(group, joint_index, delta_deg, expected_start_deg)
        if group != 'body':
            return self.control.move(group, target, expected_start_deg, request_cancel=request_cancel)
        c = self.control
        if not c.lock.acquire(blocking=False):
            raise RuntimeError('motion/capture owns session')
        sent = False
        try:
            if self.blockers():
                raise ValueError('body motion unavailable: ' + ', '.join(self.blockers()))
            if request_cancel is not None and request_cancel.is_set():
                raise RuntimeError("request cancelled before preflight")
            c.cancel.clear()
            plan = self.preview(group, joint_index, delta_deg, expected_start_deg)
            if plan['motion_blockers']:
                raise ValueError('body motion unavailable: ' + ', '.join(plan['motion_blockers']))
            before = self.transport.snapshot()
            start = body_joints(before)
            if max_delta(start, expected_start_deg) > .05:
                raise ValueError('body changed before dispatch')
            self.context(before, before)
            self.transport.audit({'event': 'body_motion_intent', **plan})
            with c.dispatch_lock:
                if c.cancel.is_set() or c.fault or (request_cancel is not None and request_cancel.is_set()):
                    raise RuntimeError('cancelled before dispatch')
                c.active_arm = 'body'
                sent = True
                reply = self.transport.query('body', plan['payload'])
            if reply.get('success') is False or not (reply.get('receive_state') is True or reply.get('state') is True):
                raise RuntimeError('body motion receipt unknown; do not replay')
            last, stable = before, 0
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if c.cancel.is_set() or (request_cancel is not None and request_cancel.is_set()):
                    raise RuntimeError('cancelled')
                now = self.transport.next_state(last['received_monotonic_s'], timeout=ROS_CONTEXT_DEADLINE_S)
                q = body_joints(now)
                self.context(before, now)
                self.bounds(q)
                if any(not min(a, b) - .1 <= x <= max(a, b) + .1 for a, b, x in zip(start, target, q)):
                    raise RuntimeError('body excursion beyond step corridor')
                dt = now['received_monotonic_s'] - last['received_monotonic_s']
                if not 0 < dt <= ROS_CONTEXT_DEADLINE_S or max_delta(q, body_joints(last)) / dt > 1.0 + 1e-6:
                    raise RuntimeError('body feedback gap or speed over 1 deg/s')
                stable = stable + 1 if max_delta(q, target) <= .03 else 0
                self.transport.audit({'event': 'body_motion_feedback', 'joint_deg': q,
                                      'received_monotonic_s': now['received_monotonic_s']})
                if stable >= 3:
                    if c.cancel.is_set() or (request_cancel is not None and request_cancel.is_set()):
                        raise RuntimeError('cancelled at endpoint')
                    result = {'status': 'measured_endpoint_reached', 'group': 'body',
                              'target_deg': target, 'joint_deg': q, 'fresh_target_samples': stable,
                              'mapping_verified': False, 'feedback_source': '/robot_slave/states'}
                    self.transport.audit({'event': 'body_motion_complete', **result})
                    return result
                last = now
            raise TimeoutError('body endpoint timeout')
        except Exception as exc:
            if sent:
                c.fault = str(exc)
                try:
                    stopped = self.stop('body')
                except Exception as stop_exc:
                    stopped = {'stop_acknowledged': False, 'error': str(stop_exc)}
                self.transport.audit({'event': 'body_motion_failed', 'error': str(exc), 'stop': stopped})
            raise
        finally:
            c.active_arm = None
            c.lock.release()

    def capture(self):
        """Stationary whole-body/image bracket, not hardware synchronization."""
        c = self.control
        if not c.lock.acquire(blocking=False):
            raise RuntimeError('motion/capture owns session')
        try:
            folder = self.transport.artifact_root / ('joint_calibration_' + uuid.uuid4().hex)
            folder.mkdir()
            before = self.transport.next_state(time.monotonic(), timeout=1)
            initial_body = body_joints(before)
            initial_arms = {a: state_joints(before, a) for a in ('left', 'right')}
            controllers = {a: c.read_arm(a) for a in ('left', 'right')}
            images = {}
            for cam in CAMERAS:
                frame = self.transport.frame(cam, after=time.monotonic())
                (folder / (cam + '.png')).write_bytes(frame_png(frame))
                images[cam] = {'file': cam + '.png', 'source_age_s': frame['source_age_s'],
                               'camera_info': frame['camera_info'],
                               'header': stamp_dict(frame['message'].header)}
            after = self.transport.next_state(time.monotonic(), timeout=1)
            drift = {'body': max_delta(initial_body, body_joints(after))}
            for arm in ('left', 'right'):
                # Before is deliberately older than freshness budget after capture.
                a = initial_arms[arm]
                drift[arm] = max_delta(a, state_joints(after, arm))
            report = {'path': str(folder), 'before': before, 'after': after,
                      'controller': controllers, 'images': images, 'drift_deg': drift,
                      'stationary_endpoints': max(drift.values()) <= .03,
                      'hardware_synchronized': False, 'mapping_verified': False}
            (folder / 'sample.json').write_text(json.dumps(report, indent=2))
            return report
        finally:
            c.lock.release()
