"""Read-only native gripper state and bounded calibration preview.

No dispatch method is provided. Native position is not a calibrated aperture,
force, contact indicator or the simulator's 0..1 gripper fraction.
"""
from __future__ import annotations
import time

from .control import arm_name, vector, ROS_CONTEXT_DEADLINE_S


def gripper_state(snapshot, arm, *, now=None):
    arm_name(arm)
    age=(time.monotonic() if now is None else now)-snapshot['received_monotonic_s']
    if not 0 <= age <= ROS_CONTEXT_DEADLINE_S:
        raise ValueError('stale gripper feedback')
    state=snapshot['state']['hand_'+arm]
    if state.get('sys_state') != 0:
        raise ValueError('gripper status not fault-free')
    dof=state.get('dof')
    if type(dof) is not int or dof != 1:
        raise ValueError('only an explicitly reported single-DOF gripper is supported')
    low=vector(state['pos_low'],1,integers=True)[0]
    high=vector(state['pos_up'],1,integers=True)[0]
    position=vector(state['position'],1,integers=True)[0]
    if not low < high or not low <= position <= high:
        raise ValueError('invalid reported gripper bounds or position')
    return {'arm':arm,'dof':dof,'position_native':position,'limits_native':[low,high],
            'units':'vendor_native_position','source':'/robot_slave/states.hand_'+arm+'.position',
            'state_received_unix_s':snapshot.get('received_unix_s'),'age_s':age,
            'aperture_m':None,'force_n':None,'object_grasped':None,
            'opening_direction_calibrated':False,'motion_allowed':False}


def preview_gripper_step(control, arm, delta_native, expected_start_native):
    arm_name(arm)
    if type(delta_native) is not int or not 1 <= abs(delta_native) <= 5:
        raise ValueError('preview requires a signed native increment of 1..5')
    if type(expected_start_native) is not int:
        raise ValueError('expected start must be a native integer')
    if not control.lock.acquire(blocking=False):
        raise RuntimeError('motion/capture owns the session')
    try:
        first=control.transport.next_state(time.monotonic(),timeout=2)
        initial=gripper_state(first,arm)
        second=control.transport.next_state(first['received_monotonic_s'],timeout=ROS_CONTEXT_DEADLINE_S)
        current=gripper_state(second,arm)
        if initial['position_native'] != current['position_native'] or current['position_native'] != expected_start_native:
            raise ValueError('gripper changed or expected start is stale')
        if initial['limits_native'] != current['limits_native']:
            raise ValueError('gripper range changed')
        target=expected_start_native+delta_native
        lo,hi=current['limits_native']
        if not lo <= target <= hi:
            raise ValueError('gripper target outside live bounds')
        # This is an observed native increment, not a hardware move proposal.
        # Stop behaviour, opening polarity and reviewed local envelope are still
        # prerequisites for adding a future motion-enabled contract.
        return {**current,'target_native':target,'delta_native':delta_native,
                'preview_only':True,'command_dispatched':False,
                'motion_blockers':['gripper_stop_behaviour_unqualified',
                                   'native_position_to_aperture_unqualified',
                                   'reviewed_calibration_interval_missing'],
                'opening_or_closing':'unknown_until_physical_calibration'}
    finally:
        control.lock.release()
