"""Wait for an identified offline runner, then archive and independently audit it.

This command cannot start simulations, restart a missing process or access a robot.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from cap_harness.realman.sim2real import recorded_service_success, sha256
from run_coffee_v58_reproduction import runtime_snapshot

REPO=Path(__file__).resolve().parents[2]


def process_identity(pid, runner):
    folder=Path('/proc')/str(pid)
    try:
        args=(folder/'cmdline').read_bytes().split(b'\0')
        stat=(folder/'stat').read_text()
    except FileNotFoundError:return None
    if os.fsencode(str(runner.resolve())) not in args:
        return None
    # proc stat fields follow a parenthesized comm which can itself contain spaces.
    rest=stat[stat.rfind(')')+2:].split()
    return rest[19]  # kernel start ticks, field 22


def write_new(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',type=Path);p.add_argument('--name',required=True)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--wait-pid',type=int)
    a=p.parse_args();case=a.case.resolve();trial=case/a.name
    command=json.loads((case/'command.json').read_text());runner=Path(command[1])
    variant=json.loads((case/'variant.json').read_text())
    if sha256(case/'review/model/scene.xml')!=variant['model_sha256']:raise ValueError('model changed since preparation')
    source=case/'runtime_sources'
    for relative,digest in variant['source_snapshot_sha256'].items():
        if sha256(source/relative)!=digest:raise ValueError('runtime source snapshot changed')
    with (case/'finalization.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=process_identity(a.wait_pid,runner) if a.wait_pid else None
        if a.wait_pid and identity is None:
            raise ValueError('requested runner PID is not live with the expected command; inspect result before finalizing without --wait-pid')
        print(json.dumps({'waiting_for_pid':a.wait_pid,'kernel_start_ticks':identity,'runner':str(runner)}),flush=True)
        while a.wait_pid and process_identity(a.wait_pid,runner)==identity:
            time.sleep(10)
        # We cannot obtain a non-child process exit code; recorded outcome is the
        # gate. Its original process code is deliberately not claimed verified.
        status=recorded_service_success(trial,expected_model_sha256=variant['model_sha256'],runner_exit_code=0)
        status.pop('passed')
        status['checks'].pop('runner_exit_code_zero')
        status['runner_exit_code_verified']=False
        status['passed']=all(status['checks'].values())
        write_new(case/'independent_terminal_status.json',status)
        if not status['passed']:
            print(json.dumps(status,indent=2),flush=True);return 1
        runtime_snapshot(source,trial,runner)
        env={**os.environ,'PYTHONPATH':str(source),'MUJOCO_GL':'egl','OPENBLAS_NUM_THREADS':'1'}
        checks=[]
        with (case/'independent_audits.log').open('x') as log:
            for script,args in [
                ('audit_coffee_delivery_session.py',['--expected-cups','3']),
                ('audit_coffee_speed_policy.py',['--output',str(trial/'speed_policy_audit.json')]),
                ('audit_coffee_soft_limits.py',['--snapshot',str(a.snapshot.resolve()),'--session-audit',str(trial/'audit.json'),'--output',str(trial/'controller_soft_limit_audit.json')]),
            ]:
                # The soft-limit auditor is new offline code; use the workspace
                # module source, preserving its own input hashes in the report.
                audit_env=env if script!='audit_coffee_soft_limits.py' else {**env,'PYTHONPATH':str(REPO/'src')}
                code=subprocess.run([sys.executable,str(REPO/'tools/realman'/script),str(trial),*args],cwd=REPO,env=audit_env,stdout=log,stderr=subprocess.STDOUT).returncode
                checks.append({'script':script,'returncode':code})
        result={'passed':all(c['returncode']==0 for c in checks),'checks':checks,'trial':str(trial),'physical_motion_allowed':False}
        write_new(case/'independent_audit_status.json',result)
        print(json.dumps(result,indent=2),flush=True)
        return 0 if result['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
