"""Check archived RGB-D captures against recorded fixed-camera calibration context."""
import argparse
import json
from pathlib import Path
from cap_harness.realman.sim2real import fixed_camera_context, sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    sample_path=a.capture/'sample.json';sample=json.loads(sample_path.read_text())
    for name,digest in sample['sha256'].items():
        if sha256(a.capture/name)!=digest:raise ValueError('capture identity mismatch: '+name)
    result=fixed_camera_context(json.loads(a.calibration.read_text()),sample)
    result.update(sample_sha256=sha256(sample_path),calibration_sha256=sha256(a.calibration))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
