import json
import math
from pathlib import Path

import pytest

from cap_harness.realman.sim2real import mapped_soft_limits, outside_limits, urdf_to_controller_deg, audit_identity, sha256, constrain_scene


def test_zero_hang_and_winding_match_commissioned_convention():
    cfg=json.loads(Path('configs/realman/controller_urdf_candidate.json').read_text())
    for side,shoulder in [('left',-90),('right',90)]:
        zero=urdf_to_controller_deg([0]*6+[math.pi],cfg['arms'][side])
        assert zero==[0]*7
        hang=urdf_to_controller_deg([0,-math.pi/2,0,0,0,0,math.pi],cfg['arms'][side])
        assert hang[1]==shoulder
        assert urdf_to_controller_deg([0]*6+[3*math.pi],cfg['arms'][side])[6]==-360


def test_true_controller_soft_limit_rejects_v58_shoulder():
    bounds=[[-179,179],[-90,90],[-179,179],[-136,136],[-179,179],[-129,129],[-360,360]]
    assert outside_limits([0,-92.242,0,0,0,0,0],bounds)[0]['joint_index']==1
    assert not outside_limits([0,-90,0,0,0,0,0],bounds)
    mapping={'sign':[1,-1,1,-1,1,-1,-1],'offset_deg':[0]*6+[180]}
    assert mapped_soft_limits(mapping,bounds)[6]==[-180,540]


@pytest.mark.parametrize('q',[[0]*6,[float('nan')]*7,[True]*7])
def test_invalid_mapping_input_rejected(q):
    with pytest.raises(ValueError):
        urdf_to_controller_deg(q,{'sign':[1]*7,'offset_deg':[0]*7})


def test_passing_audit_cannot_be_reused_after_result_changes(tmp_path):
    trial=tmp_path/'trial';trial.mkdir();model=tmp_path/'review/model/scene.xml';model.parent.mkdir(parents=True)
    model.write_text('model')
    for n in ['trace.json','result.json']: (trial/n).write_text('{}')
    audit=tmp_path/'audit.json'
    audit.write_text(json.dumps({'passed':True,'trace_sha256':sha256(trial/'trace.json'),'result_sha256':sha256(trial/'result.json'),'model_sha256':sha256(model)}))
    assert audit_identity(trial,audit)['valid']
    (trial/'result.json').write_text('{"changed":true}')
    assert not audit_identity(trial,audit)['valid']


def test_planning_scene_tightens_both_joint_and_servo_without_touching_source(tmp_path):
    import xml.etree.ElementTree as ET
    root=ET.Element('mujoco');ET.SubElement(root,'compiler',angle='radian')
    body=ET.SubElement(ET.SubElement(root,'worldbody'),'body'); actuators=ET.SubElement(root,'actuator')
    for side in 'lr':
        for i in range(1,8):
            name=f'{side}_joint_{i}'
            ET.SubElement(body,'joint',name=name,range='-2 2')
            ET.SubElement(actuators,'position',name=name+'_servo',ctrlrange='-2 2')
    source=tmp_path/'scene.xml';ET.ElementTree(root).write(source)
    original=source.read_bytes(); dest=tmp_path/'bounded.xml'
    mappings={'arms':{s:{'sign':[1]*7,'offset_deg':[0]*7} for s in ['left','right']}}
    changes=constrain_scene(source,dest,mappings,{s:[[-90,90]]*7 for s in ['left','right']})
    assert len(changes)==14 and source.read_bytes()==original
    derived=ET.parse(dest).getroot()
    for joint in derived.findall('.//joint'):
        assert list(map(float,joint.get('range').split()))==pytest.approx([-math.pi/2,math.pi/2])
        servo=derived.find(f"./actuator/position[@name='{joint.get('name')}_servo']")
        assert servo.get('ctrlrange')==joint.get('range')
    with pytest.raises(FileExistsError):
        constrain_scene(source,dest,mappings,{s:[[-90,90]]*7 for s in ['left','right']})


def test_fixed_camera_pose_scope_checks_both_endpoints_and_intrinsics():
    from cap_harness.realman.sim2real import fixed_camera_context
    from copy import deepcopy
    ci={'width':1280,'height':720,'k':[1,0,0,0,1,0,0,0,1],'d':[0]*5,'distortion_model':'plumb_bob'}
    cal={'camera':'chest','camera_info':ci,'fixed_context_max_joint_change_deg':.05,
         'fixed_context_millidegrees':{'body':[0]*5,'head':[0]*2}}
    state={'state':{'body':{'position':[0]*5},'head':{'position':[0]*2}}}
    sample={'camera':'chest','color':{'camera_info':deepcopy(ci)},'state_before':deepcopy(state),'state_after':deepcopy(state)}
    assert fixed_camera_context(cal,sample)['context_checks_passed']
    sample['state_after']['state']['body']['position'][2]=100
    result=fixed_camera_context(cal,sample)
    assert not result['context_checks_passed'] and result['max_joint_change_from_calibration_deg']['body']==.1
    sample['state_after']=deepcopy(state);sample['color']['camera_info']['k'][0]=2
    assert not fixed_camera_context(cal,sample)['context_checks_passed']


def test_caught_runner_failure_cannot_pass_with_process_exit_zero(tmp_path):
    from cap_harness.realman.sim2real import recorded_service_success
    trial=tmp_path/'trial';trial.mkdir()
    result={'experiment_success':False,'error':'ValueError: failed','model_sha256':'abc',
            'last_stage':'standing_final_hold','parameters':{}}
    (trial/'result.json').write_text(json.dumps(result))
    assert not recorded_service_success(trial,expected_model_sha256='abc',runner_exit_code=0)['passed']
    result.update(experiment_success=True,error=None,parameters={'service_completed':True,'exit_completed':True,
        'business_final_state':'standing','business_events':[{'action':'exit','pending_cups':0}]})
    (trial/'result.json').write_text(json.dumps(result))
    assert recorded_service_success(trial,expected_model_sha256='abc',runner_exit_code=0)['passed']
    assert not recorded_service_success(trial,expected_model_sha256='other-model',runner_exit_code=0)['passed']
    assert not recorded_service_success(trial,expected_model_sha256='abc',runner_exit_code=1)['passed']
