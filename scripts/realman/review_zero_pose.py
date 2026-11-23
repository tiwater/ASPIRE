"""Build an offline controller-zero reference from the unmodified vendor URDF.

No ROS, SSH or robot commands. This is a kinematic review fixture, not a validated
physics/contact model or permission to move a real robot to zero.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = ROOT / 'configs/realman/calibration/zero_pose_20261111.json'


def arm_targets(mapping, controller):
    result = {}
    for arm, prefix in [('left', 'l'), ('right', 'r')]:
        q = controller[arm]
        cfg = mapping['arms'][arm]
        if len(q) != 7 or len(cfg['sign']) != 7 or len(cfg['offset_deg']) != 7:
            raise ValueError('seven joint values required')
        for i, (value, sign, offset) in enumerate(zip(q, cfg['sign'], cfg['offset_deg']), 1):
            if (type(sign) is not int or sign not in (-1, 1) or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in (value, offset))):
                raise ValueError('invalid controller mapping')
            result[f'{prefix}_joint_{i}'] = math.radians(sign * value + offset)
    return result


def build_review(reference, output, *, render=True):
    import mujoco as mj
    import numpy as np

    reference, output = Path(reference).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    ref = json.loads(reference.read_text())
    urdf = ROOT / ref['urdf']
    mapping_path = ROOT / ref['mapping']
    mapping = json.loads(mapping_path.read_text())
    tree = ET.parse(urdf)
    root = tree.getroot()
    for link in root.findall('link'):
        for tag in ('visual', 'collision'):
            for i, item in enumerate(link.findall(tag)):
                item.set('name', f'{link.get("name")}_{tag}_{i}')
    for mesh in root.findall('.//mesh'):
        mesh.set('filename', str(urdf.parent.parent / 'meshes' / Path(mesh.get('filename')).name))
    opts = ET.SubElement(root, 'mujoco')
    ET.SubElement(opts, 'compiler', discardvisual='false', fusestatic='false',
                  balanceinertia='true', strippath='false')
    prepared = output / 'resolved_vendor.urdf'
    tree.write(prepared, encoding='utf-8', xml_declaration=True)
    imported = mj.MjModel.from_xml_path(str(prepared))
    converted = output / 'vendor_import.xml'
    mj.mj_saveLastXML(str(converted), imported)
    tree = ET.parse(converted)
    root = tree.getroot()
    root.set('model', 'controller_zero_kinematic_review')
    world = root.find('worldbody')
    ET.SubElement(world, 'light', pos='-2 -3 4', dir='1 1 -1', diffuse='0.8 0.8 0.8')
    ET.SubElement(world, 'light', pos='-1 3 3', dir='1 -1 -1', diffuse='0.6 0.6 0.6')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='1200', offheight='1000')
    ET.SubElement(visual, 'rgba', haze='0.15 0.15 0.18 1')
    q = imported.qpos0.copy()
    targets = arm_targets(mapping, ref['simulation_reference']['arm_controller_deg'])
    targets.update({name:math.radians(value) for name,value in ref['simulation_reference']['body_urdf_deg'].items()})
    targets.update(ref['simulation_reference']['manual_camera_bracket_rad'])
    for name, value in targets.items():
        joint = imported.joint(name)
        if joint.limited[0] and not joint.range[0] <= value <= joint.range[1]:
            raise ValueError('zero reference violates source joint limit: ' + name)
        q[joint.qposadr] = value
    keys = ET.SubElement(root, 'keyframe')
    ET.SubElement(keys, 'key', name='controller_zero', qpos=' '.join(map(str,q)))
    model_path = output / 'controller_zero_reference.xml'
    tree.write(model_path, encoding='utf-8', xml_declaration=True)
    model = mj.MjModel.from_xml_path(str(model_path))
    data = mj.MjData(model)
    renderer = mj.Renderer(model, 1000, 1200) if render else None
    report = {'physical_motion_allowed': False, 'metric_camera_calibration': False,
              'urdf_modified': False, 'source_urdf_sha256': hashlib.sha256(urdf.read_bytes()).hexdigest(),
              'mapping_sha256': hashlib.sha256(mapping_path.read_bytes()).hexdigest(),
              'reference_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
              'model': str(model_path), 'keyframe': 'controller_zero',
              'load_reference': 'mj_resetDataKeyframe(model, data, model.key("controller_zero").id); mj_forward(model, data)',
              'head_pose': 'vendor zero; head is outside this calibration',
              'manual_bracket_pose': 'nominal 0 rad; not an encoder reading or newly measured extrinsic',
              'variants': {}}
    try:
        option = mj.MjvOption()
        option.geomgroup[0] = 0  # show original visual meshes, hide collision duplicates
        for label in ('vendor_zero', 'controller_zero'):
            if label == 'vendor_zero': mj.mj_resetData(model, data)
            else: mj.mj_resetDataKeyframe(model, data, model.key('controller_zero').id)
            mj.mj_forward(model,data)
            row = {'joint_degrees': {name:float(np.rad2deg(data.qpos[model.joint(name).qposadr][0])) for name in targets}, 'cameras':{}}
            for arm,prefix in [('left','l'),('right','r')]:
                tip,cam=data.body(prefix+'_link_7'),data.body(prefix+'_camera_link')
                row['cameras'][arm]={'cad_origin_world_m':cam.xpos.tolist(),
                                     'wrist_origin_world_m':tip.xpos.tolist(),
                                     'height_above_wrist_m':float(cam.xpos[2]-tip.xpos[2]),
                                     'cad_frame_rotation_world':cam.xmat.reshape(3,3).tolist()}
            report['variants'][label]=row
            if renderer:
                from PIL import Image
                for azimuth,name in [(180,'front'),(110,'left'),(-110,'right')]:
                    camera=mj.MjvCamera();camera.lookat[:]=[0,0,1.05]
                    camera.distance=3.4;camera.azimuth=azimuth;camera.elevation=-8
                    renderer.update_scene(data,camera=camera,scene_option=option)
                    renderer.render()
                    Image.fromarray(renderer.render()).save(output/f'{label}_{name}.png')
    finally:
        if renderer: renderer.close()
    (output/'review.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,default=DEFAULT_REFERENCE)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--no-render',action='store_true')
    args=parser.parse_args()
    os.environ.setdefault('MUJOCO_GL','egl')
    r=build_review(args.reference,args.output,render=not args.no_render)
    print(json.dumps({'model':r['model'],'keyframe':r['keyframe'],'camera_heights_m':{k:{a:d['height_above_wrist_m'] for a,d in v['cameras'].items()} for k,v in r['variants'].items()}},indent=2))


if __name__=='__main__': main()
