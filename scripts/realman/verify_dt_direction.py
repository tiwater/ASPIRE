"""Offline dt direction comparison using observed board rotation and nominal chest mounting.
No hardware IO. Positive/negative mapping hypotheses share the same camera frame.
"""
import json, math, hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
p=ROOT/'tmp/calibrate/11_11/live_steps/body_j3_cycle_dt01'
u=ROOT/'ref/realman_robot/LSRX_V0.0.13.SLDASM/urdf/LSRX_V0.0.13.SLDASM.urdf'
r=ET.parse(u).getroot()
cam=r.find("joint[@name='xb_camera_joint_1']")
# CAD mounting +Z looks forward; CAD +Y points up. Optical image axes
# are right/down/forward, so flip CAD X/Y, preserving Z and handedness.
R=Rotation.from_euler('xyz',np.fromstring(cam.find('origin').get('rpy'),sep=' ')).as_matrix()@np.diag([-1,-1,1])
axis=np.fromstring(r.find("joint[@name='dt_joint']/axis").get('xyz'),sep=' ')
w=np.array(json.loads((p/'board_rotation.json').read_text())['chest_depth_cam']['camera_rotation_in_initial_camera_deg'])
dq=json.loads((p/'summary.json').read_text())['actual_delta_deg']
pred=R.T@axis*dq
scores={str(s):float(np.linalg.norm(w-s*pred)) for s in [-1,1]}
report={'joint':'dt_joint','controller_to_urdf_sign':-1,'offset_deg':0,'scope':'coarse local polarity near zero; nominal chest optical mounting, not a new metric extrinsic calibration','camera_frame_assumption':'xb_camera_link_1 CAD Z forward, Y up; optical X/Y reversed. Robot forward +X; optical right -Y. Historical controller-base camera extrinsics not used outside their qualified frame.','measured_controller_delta_deg':dq,'measured_camera_rotation_deg':w.tolist(),'positive_urdf_prediction_camera_deg':pred.tolist(),'mapping_rotation_residual_deg':scores,'controller_drive_limits_deg':[-85,10],'mapped_urdf_limits_deg':[-10,85],'vendor_urdf_limits_deg':list(np.rad2deg([-1.4,.17])),'vendor_urdf_sha256':hashlib.sha256(u.read_bytes()).hexdigest(),'reference_controller_deg':-58.376,'reference_mapped_urdf_deg':58.376,'reference_within_mapped_driver_limits':True,'other_body_joints_verified':False,'physical_motion_allowed':False}
assert scores['-1'] < scores['1']/3
out=ROOT/'configs/realman/calibration/dt_joint_20261111.json';out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
