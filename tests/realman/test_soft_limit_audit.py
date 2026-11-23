import math
from copy import deepcopy
import pytest
from cap_harness.realman.soft_limit_audit import audit_records


def fixtures():
    mapping={'arms':{s:{'sign':[1]*6+[-1],'offset_deg':[0]*6+[180]} for s in ('left','right')}}
    limits={s:[[-90,90]]*6+[[-360,360]] for s in ('left','right')}
    row={'time_s':0,'stage':'start','arm':'left','q_urdf_rad':[0]*6+[math.pi]}
    return mapping,limits,row


def test_empty_or_unreported_motion_cannot_pass():
    mapping,limits,row=fixtures()
    assert not audit_records([],mapping,limits)['passed']
    result=audit_records([row],mapping,limits)
    assert result['passed'] and result['records_by_arm']['right']==0


def test_command_violation_is_detected_even_when_another_record_is_valid():
    mapping,limits,row=fixtures();bad=deepcopy(row)
    bad.update(time_s=1,stage='pot_align');bad['q_urdf_rad'][1]=math.radians(-92.24)
    result=audit_records([row,bad],mapping,limits)
    assert not result['passed']
    assert result['maximum_excess_deg']==pytest.approx(2.24)
    assert result['violations'][0]['stage']=='pot_align'


def test_joint_seven_winding_cannot_be_wrapped_to_hide_violations():
    mapping,limits,row=fixtures();row['q_urdf_rad'][6]=6*math.pi
    result=audit_records([row],mapping,limits)
    assert not result['passed'] and result['maximum_excess_deg']==pytest.approx(540)


@pytest.mark.parametrize('stamp',[float('nan'),float('inf'),True,-1])
def test_invalid_timestamps_fail_closed(stamp):
    mapping,limits,row=fixtures();row['time_s']=stamp
    with pytest.raises(ValueError):audit_records([row],mapping,limits)


def test_decreasing_timestamps_rejected():
    mapping,limits,row=fixtures();row['time_s']=2;second=deepcopy(row);second['time_s']=1
    with pytest.raises(ValueError):audit_records([row,second],mapping,limits)


def test_waypoint_indices_are_not_reported_as_simulation_times():
    mapping,limits,row=fixtures();row['waypoint_index']=3
    row['q_urdf_rad'][1]=math.radians(-92)
    report=audit_records([row],mapping,limits,sequence_axis='waypoint_index')
    assert report['sequence_axis']=='waypoint_index'
    assert report['violations'][0]['first_waypoint_index']==3
    assert 'first_time_s' not in report['violations'][0]
