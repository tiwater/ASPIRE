import threading
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest

from cap_harness.realman.wrist_wrench import WristWrenchObservation,decode_wrench
from cap_harness.realman.control import READ_COMMANDS


def test_protocol_scaling_and_frames_remain_explicit():
    r=decode_wrench({'command':'get_force_data','tool_zero_force_data':[500,1000,-1500,200,250,-300]})
    assert r['frames']['tool_zero_force_data']=={'force_n':[.5,1,-1.5],'torque_nm':[.2,.25,-.3]}
    assert not r['compensation_validated'] and not r['contact_or_grasp_verified']
    assert 'get_force_data' in READ_COMMANDS
    assert not {'clear_force_data','set_force_sensor','auto_set_Fz'} & READ_COMMANDS


@pytest.mark.parametrize('raw',[
    {'command':'wrong','tool_zero_force_data':[0]*6},
    {'command':'get_force_data'},
    {'command':'get_force_data','tool_zero_force_data':[0]*5},
    {'command':'get_force_data','tool_zero_force_data':[True]*6},
    {'command':'get_force_data','tool_zero_force_data':[float('nan')]*6},
    {'command':'get_force_data','tool_zero_force_data':[0]*6,'force_data':[float('inf')]*6},
])
def test_invalid_or_missing_force_data_rejected(raw):
    with pytest.raises(ValueError):decode_wrench(raw)


class Transport:
    def __init__(self,mode='ok'):
        self.mode=mode;self.commands=[];self.states=0;self.frames=0
    def next_state(self,*args,**kwargs):
        self.states+=1
        hand=[1] if self.mode=='gripper_changed' and self.states==2 else [0]
        return {'received_monotonic_s':time.monotonic(),'state':{'hand_left':{'position':hand},'hand_right':{'position':[0]}}}
    def query(self,arm,payload,**kwargs):
        self.commands.append(payload['command'])
        assert payload['command'] in ('get_force_data','get_current_tool_frame')
        if payload['command']=='get_current_tool_frame':
            self.frames+=1
            return {'tool_name':'changed' if self.mode=='frame_changed' and self.frames==2 else 'Arm_Tip','pose':[0]*6}
        if self.mode=='timeout':raise TimeoutError('no reply')
        return {'command':'get_force_data','tool_zero_force_data':[0]*6}


def control(mode='ok'):
    t=Transport(mode);qcount=[0]
    def read(arm):
        qcount[0]+=1
        return {'joint_deg':[.1 if mode=='arm_changed' and qcount[0]==2 else 0.]*7}
    return SimpleNamespace(lock=threading.Lock(),transport=t,read_arm=read,check_context=lambda *args:None)


def test_capture_only_reads_and_never_zeros_sensor_or_moves():
    c=control();r=WristWrenchObservation(c).capture('left')
    assert r['stationary_endpoints'] and not r['motion_commanded'] and not r['sensor_configuration_changed']
    assert c.transport.commands==['get_current_tool_frame','get_force_data','get_current_tool_frame']
    assert not c.lock.locked()


@pytest.mark.parametrize('mode,exception',[('timeout',TimeoutError),('arm_changed',ValueError),('frame_changed',ValueError),('gripper_changed',ValueError)])
def test_failure_releases_owner_without_motion_recovery(mode,exception):
    c=control(mode)
    with pytest.raises(exception):WristWrenchObservation(c).capture('left')
    assert not c.lock.locked()
    assert all(cmd in ('get_force_data','get_current_tool_frame') for cmd in c.transport.commands)


def test_existing_owner_excludes_query():
    c=control();c.lock.acquire()
    with pytest.raises(RuntimeError):WristWrenchObservation(c).capture('left')
    assert not c.transport.commands


def test_fast_repeated_force_query_is_rejected_without_issuing_second_query():
    c=control();reader=WristWrenchObservation(c)
    reader.capture('left')
    with pytest.raises(ValueError,match='50 ms'):reader.capture('left')
    assert c.transport.commands.count('get_force_data')==1
    assert not c.lock.locked()
