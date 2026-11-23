from copy import deepcopy
from types import SimpleNamespace
import threading
import time

import pytest

from cap_harness.realman.gripper_preview import gripper_state, preview_gripper_step


def sample(position=500):
    return {'received_monotonic_s':time.monotonic(),'received_unix_s':1000,
            'state':{'hand_left':{'dof':1,'sys_state':0,'position':[position],'pos_low':[0],'pos_up':[1000]}}}


@pytest.mark.parametrize('mutate',[
    lambda s:s['state']['hand_left'].update(dof=0),
    lambda s:s['state']['hand_left'].update(dof=6),
    lambda s:s['state']['hand_left'].update(sys_state=1),
    lambda s:s['state']['hand_left'].update(position=[True]),
    lambda s:s['state']['hand_left'].update(position=[1001]),
    lambda s:s['state']['hand_left'].update(pos_up=[0]),
    lambda s:s.update(received_monotonic_s=time.monotonic()-2),
])
def test_invalid_gripper_telemetry_rejected(mutate):
    s=sample();mutate(s)
    with pytest.raises(ValueError):gripper_state(s,'left')


class ReadOnlyTransport:
    def __init__(self,positions):self.positions=iter(positions)
    def next_state(self,*args,**kwargs):return sample(next(self.positions))
    def query(self,*args,**kwargs):raise AssertionError('preview must never dispatch commands')


def test_preview_has_no_motion_and_preserves_unknown_direction():
    c=SimpleNamespace(lock=threading.Lock(),transport=ReadOnlyTransport([500,500]))
    r=preview_gripper_step(c,'left',5,500)
    assert r['target_native']==505 and r['preview_only'] and not r['command_dispatched']
    assert r['aperture_m'] is None and r['object_grasped'] is None and r['motion_allowed'] is False
    assert c.lock.acquire(blocking=False)


@pytest.mark.parametrize('positions,delta,start',[
    ([500,501],1,500),([500,500],1,501),([1000,1000],1,1000),
    ([500,500],True,500),([500,500],6,500),([500,500],0,500),([500,500],1,True),
])
def test_stale_or_invalid_preview_never_dispatches(positions,delta,start):
    c=SimpleNamespace(lock=threading.Lock(),transport=ReadOnlyTransport(positions))
    with pytest.raises(ValueError):preview_gripper_step(c,'left',delta,start)
    assert not c.lock.locked()


def test_other_owner_excludes_preview():
    c=SimpleNamespace(lock=threading.Lock(),transport=ReadOnlyTransport([500,500]));c.lock.acquire()
    with pytest.raises(RuntimeError):preview_gripper_step(c,'left',1,500)
