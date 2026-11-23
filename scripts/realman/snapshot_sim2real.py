"""Read-only inventory through the existing SSH MCP owner; archives raw schemas/results."""
import argparse
import asyncio
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# This list is deliberately limited to observation/query contracts.
QUERIES = [('cap_get_capabilities', {}, 'cap_get_capabilities'),
           ('cap_get_robot_state', {}, 'cap_get_robot_state'),
           ('cap_get_joint_limits', {'arm': 'left'}, 'left_limits'),
           ('cap_get_joint_limits', {'arm': 'right'}, 'right_limits'),
           ('cap_get_body_drive_limits', {}, 'body_limits')]


async def snapshot(output, *, rgbd_cameras=(), probe_feedback=False, handeye_arms=(), gripper_states=False, wrist_wrenches=False):
    output.mkdir(parents=True, exist_ok=False)
    summary = {'started_utc':datetime.now(timezone.utc).isoformat(), 'mode':'observation_only',
               'motion_dispatched':False, 'queries':{}}
    try:
        script = Path(__file__).with_name('connect_shared_mcp.sh').resolve()
        async with stdio_client(StdioServerParameters(command='bash', args=[str(script)])) as (r,w):
            async with ClientSession(r,w,read_timeout_seconds=timedelta(seconds=30)) as session:
                await session.initialize()
                schemas = await session.list_tools()
                (output/'tools.json').write_text(schemas.model_dump_json(indent=2)+'\n')
                available = {t.name for t in schemas.tools}
                queries=list(QUERIES)
                queries += [('cap_capture_rgbd',{'camera':c},'rgbd_'+c) for c in rgbd_cameras]
                queries += [('cap_capture_handeye_sample',{'arm':arm},'handeye_'+arm) for arm in handeye_arms]
                if gripper_states:
                    queries += [('cap_get_gripper_state',{'arm':arm},'gripper_'+arm) for arm in ('left','right')]
                if wrist_wrenches:
                    queries += [('cap_get_wrist_wrench',{'arm':arm},'wrench_'+arm) for arm in ('left','right')]
                if probe_feedback:
                    queries += [('cap_probe_feedback',{'arm':s},'feedback_'+s) for s in ('left','right')]
                for name, arguments, label in queries:
                    if name not in available:
                        summary['queries'][label] = 'not_exposed'
                        continue
                    intent = output/(label+'.intent.json')
                    intent.write_text(json.dumps({'tool':name,'arguments':arguments,'outcome':'pending_unknown'}))
                    try:
                        result = await session.call_tool(name,arguments)
                        (output/(label+'.json')).write_text(result.model_dump_json(indent=2)+'\n')
                        summary['queries'][label] = 'tool_error' if result.isError else 'ok'
                    except Exception as exc:
                        summary['queries'][label] = {'error':str(exc)}
    except BaseException as exc:
        summary['connection_error'] = str(exc)
        raise
    finally:
        summary['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (output/'snapshot_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rgbd-camera',action='append',default=[],choices=['head_depth_cam','chest_depth_cam','left_arm_depth_cam','right_arm_depth_cam'])
    p.add_argument('--probe-feedback',action='store_true')
    p.add_argument('--handeye-arm',action='append',default=[],choices=['left','right'])
    p.add_argument('--gripper-states',action='store_true')
    p.add_argument('--wrist-wrenches',action='store_true')
    a=p.parse_args()
    asyncio.run(snapshot(a.output,rgbd_cameras=a.rgbd_camera,probe_feedback=a.probe_feedback,handeye_arms=a.handeye_arm,gripper_states=a.gripper_states,wrist_wrenches=a.wrist_wrenches))
