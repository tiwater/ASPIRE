"""Read-only wrist force/torque observation via the existing controller owner.

No zeroing, sensor calibration, force mode, compensation writes or motion.
Protocol values are milli-newton / milli-newton-metre. Compensation validity
and grasp/contact identity require separate physical evidence.
"""
from __future__ import annotations
import time

from .control import arm_name, max_delta, vector, CONTROLLER_DEADLINE_S

FORCE_FIELDS=('force_data','zero_force_data','work_zero_force_data','tool_zero_force_data')


def decode_wrench(response):
    if response.get('command') != 'get_force_data':
        raise ValueError('unexpected force response')
    if 'tool_zero_force_data' not in response:
        raise ValueError('current-tool six-axis force data unavailable')
    frames={}
    for field in FORCE_FIELDS:
        if field in response:
            raw=vector(response[field],6)
            frames[field]={'force_n':[v/1000 for v in raw[:3]],'torque_nm':[v/1000 for v in raw[3:]]}
    return {'frames':frames,'raw':response,'protocol_scale':.001,
            'sensor_acquisition_timestamp_available':False,
            'compensation_validated':False,'contact_or_grasp_verified':False,
            'physical_motion_allowed':False}


class WristWrenchObservation:
    def __init__(self,control):
        self.control=control
        self.last_query={}

    def capture(self,arm):
        arm_name(arm);control=self.control
        if not control.lock.acquire(blocking=False):
            raise RuntimeError('motion/capture owns the session')
        try:
            before=control.transport.next_state(time.monotonic(),timeout=2)
            pose_before=control.read_arm(arm)
            frame_before=control.transport.query(arm,{'command':'get_current_tool_frame'})
            started=time.monotonic()
            if arm in self.last_query and started-self.last_query[arm]<.05:
                raise ValueError('force query interval must be at least 50 ms')
            self.last_query[arm]=started
            raw=control.transport.query(arm,{'command':'get_force_data'},timeout_s=CONTROLLER_DEADLINE_S)
            ended=time.monotonic()
            if not 0<=ended-started<=CONTROLLER_DEADLINE_S:
                raise ValueError('force query exceeded observation deadline')
            result=decode_wrench(raw)
            frame_after=control.transport.query(arm,{'command':'get_current_tool_frame'})
            pose_after=control.read_arm(arm)
            after=control.transport.next_state(ended,timeout=2)
            if frame_before!=frame_after:
                raise ValueError('tool frame changed during wrench bracket')
            if max_delta(pose_before['joint_deg'],pose_after['joint_deg'])>.02:
                raise ValueError('arm endpoint motion during wrench observation')
            control.check_context(before,after,arm)
            for side in ('left','right'):
                if before['state']['hand_'+side]['position']!=after['state']['hand_'+side]['position']:
                    raise ValueError('gripper endpoints changed during wrench observation')
            result.update(arm=arm,tool_frame=frame_before,
                request_started_monotonic_s=started,request_received_monotonic_s=ended,
                query_duration_s=ended-started,controller_joint_deg_before=pose_before['joint_deg'],
                controller_joint_deg_after=pose_after['joint_deg'],
                stationary_endpoints=True,whole_interval_stationarity_verified=False,
                state_before=before,state_after=after,
                sensor_configuration_changed=False,motion_commanded=False)
            return result
        finally:
            control.lock.release()
