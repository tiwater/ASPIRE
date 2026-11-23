"""Call the existing robot-local MCP owner over SSH; never replay unknown actions.

Usage: python scripts/realman/call_shared_mcp.py TOOL JSON_OR_@FILE NEW_OUTPUT_PREFIX
"""
import asyncio,json,sys
from pathlib import Path
from datetime import timedelta
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
async def main():
 name,args,label=sys.argv[1],json.loads(Path(sys.argv[2][1:]).read_text() if sys.argv[2].startswith("@") else sys.argv[2]),sys.argv[3]
 allowed={'cap_get_body_drive_limits','cap_capture_handeye_sample','cap_get_capabilities','cap_get_robot_state','cap_get_joint_limits','cap_capture_joint_calibration','cap_probe_feedback','cap_stop_calibration','cap_preview_calibration_step','cap_calibration_step'}
 assert name in allowed
 p=Path(label+'.json')
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists(): raise ValueError('evidence exists; never replay implicitly')
 async with stdio_client(StdioServerParameters(command='bash',args=['scripts/realman/connect_shared_mcp.sh'])) as (r,w):
  async with ClientSession(r,w,read_timeout_seconds=timedelta(seconds=45)) as s:
   await s.initialize()
   p.write_text(json.dumps({'tool':name,'arguments':args,'outcome':'pending_unknown'}))
   v=await s.call_tool(name,args)
   p.with_suffix('.raw.json').write_text(v.model_dump_json(indent=2))
   try: data=v.structuredContent or json.loads(next(c.text for c in v.content if c.type=='text'))
   except (ValueError, StopIteration): data={'text':[c.text for c in v.content if c.type=='text']}
   p.write_text(json.dumps({'tool':name,'arguments':args,'isError':v.isError,'result':data},indent=2))
   if v.isError: raise RuntimeError(str(data))
   if name=='cap_capture_joint_calibration': print(json.dumps({k:data[k] for k in ('path','drift_deg','stationary_endpoints')}))
   elif name=='cap_get_robot_state': print(json.dumps({'controller':{a:d['joint_deg'] for a,d in data['controller'].items()},'body':data['ros']['state']['body']}))
   else: print(json.dumps(data))
asyncio.run(main())
