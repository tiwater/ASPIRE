"""Offline fault injection; never connects to hardware."""
import copy
import time

import pytest

from cap_harness.realman.control import ArmControl
from cap_harness.realman.joint_calibration import JointCalibration
from test_live_control import Plant, policy


class BodyPlant(Plant):
    def query(self, group, payload, **kwargs):
        if group != 'body':
            return super().query(group, payload, **kwargs)
        self.commands.append((group, copy.deepcopy(payload)))
        if payload['command'] == 'set_stop_teach':
            return {'command': 'set_stop_teach', 'stop_teach': True}
        self.sent = True
        if self.behavior == 'ack_lost':
            raise TimeoutError('lost ACK')
        self.raw['body']['position'] = payload['joint'].copy()
        if self.behavior == 'excursion':
            self.raw['body']['position'][0] += 500
        return {'receive_state': True}

    def next_state(self, after, timeout):
        if self.sent and self.behavior == 'fixed_arm':
            self.raw['arm_right']['position'][0] = 200
        if self.sent and self.behavior == 'cancel':
            self.owner.cancel.set()
        if self.sent and self.behavior == 'repeat_stamp':
            return self.snapshot()
        return super().next_state(after, timeout)


def setup(monkeypatch):
    plant = BodyPlant(monkeypatch)
    cfg = policy()
    cfg['body'] = dict(controller_limits_deg=[[-90, 90]] * 5,
                       reviewed_envelope_deg=[[-1, 1]] * 5,
                       workspace_review='fake scene', limits_evidence='fake bounds',
                       stop_verified=True, allowed_joint_indices=[2])
    owner = ArmControl(plant, cfg)
    plant.owner = owner
    return plant, owner, JointCalibration(owner)


def test_body_protocol_and_fresh_completion(monkeypatch):
    plant, owner, calibration = setup(monkeypatch)
    r = calibration.step('body', 2, .1, [0] * 5)
    assert r['fresh_target_samples'] == 3
    assert r['joint_deg'] == [0, 0, .1, 0, 0]
    assert plant.commands == [('body', {'command': 'movej', 'device': 2,
                              'joint': [0, 0, 100, 0, 0], 'v': 1, 'r': 0, 'trajectory_connect': 0})]
    assert owner.active_arm is None and not owner.lock.locked()


@pytest.mark.parametrize('mode', ['ack_lost', 'state_timeout', 'fixed_arm', 'excursion', 'cancel', 'repeat_stamp'])
def test_failure_stops_and_latches_without_replay(monkeypatch, mode):
    plant, owner, calibration = setup(monkeypatch)
    plant.behavior = mode
    with pytest.raises((ValueError, RuntimeError, TimeoutError)):
        calibration.step('body', 2, .1, [0] * 5)
    assert len([x for _, x in plant.commands if x['command'] == 'movej']) == 1
    assert any(x['command'] == 'set_stop_teach' for _, x in plant.commands)
    assert owner.fault and not owner.lock.locked()
    with pytest.raises(ValueError, match='unavailable'):
        calibration.step('body', 2, .1, [0] * 5)


@pytest.mark.parametrize('index,delta', [(0, .1), (5, .1), (True, .1), (2, 1), (2, float('nan')), (2, .01)])
def test_invalid_or_unreviewed_step_never_sent(monkeypatch, index, delta):
    plant, _, calibration = setup(monkeypatch)
    with pytest.raises(ValueError):
        calibration.step('body', index, delta, [0] * 5)
    assert not plant.commands


def test_body_gate_independent_of_arm_stop_gate(monkeypatch):
    plant, owner, calibration = setup(monkeypatch)
    owner.policy['body']['stop_verified'] = False
    with pytest.raises(ValueError, match='body.stop_verified'):
        calibration.step('body', 2, .1, [0] * 5)
    assert not plant.commands


def test_stop_during_preflight_prevents_dispatch(monkeypatch):
    plant, owner, calibration = setup(monkeypatch)
    audit = plant.audit
    def interrupt(event):
        audit(event)
        if event['event'] == 'body_motion_intent':
            owner.cancel.set()
    plant.audit = interrupt
    with pytest.raises(RuntimeError, match='cancelled'):
        calibration.step('body', 2, .1, [0] * 5)
    assert not plant.commands


@pytest.mark.parametrize('group', ['left', 'body'])
def test_request_cancelled_during_preflight_cannot_dispatch(monkeypatch, group):
    import threading
    plant, owner, calibration = setup(monkeypatch)
    cancel = threading.Event()
    audit = plant.audit
    def interrupt(event):
        audit(event)
        if event['event'] in ('body_motion_intent', 'motion_intent'):
            cancel.set()
    plant.audit = interrupt
    with pytest.raises(RuntimeError, match='cancelled|stopped'):
        calibration.step(group, 2, .1, [0] * (5 if group == 'body' else 7), request_cancel=cancel)
    assert not any(p['command'] == 'movej' for _, p in plant.commands)
