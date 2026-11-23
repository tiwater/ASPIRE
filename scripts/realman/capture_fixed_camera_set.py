"""Acquire one read-only shared-board head/chest camera calibration set.

The robot is not moved. The operator must keep the board still for this set,
with the same board face visible to the selected wrist, head, and chest cameras.
The wrist samples bracket the head/chest observations in source time.
"""

import argparse
import asyncio
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


REQUIRED_TOOLS = {
    "cap_get_robot_state",
    "cap_capture_handeye_sample",
    "cap_observe",
}


def result_text(result):
    return [item.text for item in result.content if item.type == "text"]


def result_data(result):
    if result.structuredContent is not None:
        return result.structuredContent
    texts = result_text(result)
    if not texts:
        raise ValueError("MCP response has no structured data")
    return json.loads(texts[0])


def write_manifest(output, manifest):
    (output / "capture_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


async def acquire(output: Path, host: str, port: int, arm: str):
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "mode": "read_only_shared_board_capture",
        "reference_arm": arm,
        "status": "connecting",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "mcp_initialized": False,
        "motion_dispatched": False,
        "board_stationarity_verified": False,
        "handeye_qualified": False,
        "qualified_extrinsics": False,
        "tool_calls": [],
        "archive_downloads": [],
    }
    write_manifest(output, manifest)
    try:
        async with stdio_client(
            StdioServerParameters(
                command="bash", args=["scripts/realman/connect_shared_mcp.sh"]
            )
        ) as (reader, writer):
            async with ClientSession(
                reader, writer, read_timeout_seconds=timedelta(seconds=45)
            ) as session:
                await session.initialize()
                manifest["mcp_initialized"] = True
                schemas = await session.list_tools()
                available = {tool.name for tool in schemas.tools}
                missing = sorted(REQUIRED_TOOLS - available)
                if missing:
                    raise RuntimeError(
                        f"required read-only MCP tools unavailable: {missing}"
                    )
                (output / "tools.json").write_text(
                    schemas.model_dump_json(indent=2) + "\n"
                )

                receipts = {}
                wrist_before, wrist_after = f"{arm}_before", f"{arm}_after"
                for label, tool_name, arguments in [
                    ("state_before", "cap_get_robot_state", {}),
                    (wrist_before, "cap_capture_handeye_sample", {"arm": arm}),
                    ("head", "cap_observe", {"camera": "head_depth_cam"}),
                    ("chest", "cap_observe", {"camera": "chest_depth_cam"}),
                    (wrist_after, "cap_capture_handeye_sample", {"arm": arm}),
                    ("state_after", "cap_get_robot_state", {}),
                ]:
                    call_record = {
                        "label": label,
                        "tool": tool_name,
                        "arguments": arguments,
                        "outcome": "pending_unknown",
                    }
                    manifest["tool_calls"].append(call_record)
                    (output / f"{label}.intent.json").write_text(
                        json.dumps(call_record, indent=2) + "\n"
                    )
                    write_manifest(output, manifest)
                    result = await session.call_tool(tool_name, arguments)
                    (output / f"{label}.json").write_text(
                        result.model_dump_json(indent=2) + "\n"
                    )
                    call_record["outcome"] = (
                        "tool_error" if result.isError else "completed"
                    )
                    call_record["isError"] = result.isError
                    if result.isError:
                        write_manifest(output, manifest)
                        raise RuntimeError(f"{tool_name} failed; see {label}.json")
                    receipts[label] = result

                    if label in (wrist_before, wrist_after):
                        data = result_data(result)
                        call_record["timing_stationarity_passed"] = data.get(
                            "timing_stationarity_passed"
                        )
                        if not data.get("timing_stationarity_passed"):
                            write_manifest(output, manifest)
                            raise RuntimeError(
                                f"{label} did not pass timing/stationarity acquisition"
                            )
                    write_manifest(output, manifest)

                for label in (wrist_before, wrist_after):
                    data = result_data(receipts[label])
                    remote_path = data.get("path")
                    if not isinstance(remote_path, str) or not remote_path.startswith("/"):
                        raise ValueError(f"invalid archived sample path in {label}")
                    download = {
                        "label": label,
                        "remote_path": remote_path,
                        "outcome": "pending_unknown",
                    }
                    manifest["archive_downloads"].append(download)
                    write_manifest(output, manifest)
                    subprocess.run(
                        [
                            "scp",
                            "-P",
                            str(port),
                            "-q",
                            "-r",
                            f"{host}:{remote_path}",
                            str(output),
                        ],
                        check=True,
                    )
                    local_sample = output / Path(remote_path).name
                    if not (local_sample / "sample.json").is_file():
                        raise FileNotFoundError(
                            f"downloaded sample is incomplete: {local_sample}"
                        )
                    download["local_path"] = str(local_sample)
                    download["outcome"] = "downloaded"
                    write_manifest(output, manifest)

        manifest["status"] = "captured_unreviewed"
        manifest["sample"] = output.name
    except BaseException as exc:
        manifest["status"] = "failed_or_interrupted"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_manifest(output, manifest)

    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--host", default="realman@139.224.22.149")
    parser.add_argument("--port", type=int, default=7582)
    parser.add_argument("--arm", choices=("left", "right"), default="left",
                        help="validated wrist camera used as the shared-board reference")
    args = parser.parse_args()
    asyncio.run(acquire(args.output, args.host, args.port, args.arm))


if __name__ == "__main__":
    main()
