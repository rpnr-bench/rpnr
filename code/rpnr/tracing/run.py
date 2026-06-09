from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from rpnr.agent import build_agent
from rpnr.mcp.defense import apply_defense, new_uid
from rpnr.schemas import ResolvedTask
from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.schemas.config.defense_mode import DefenseMode
from rpnr.tasks.loader import task_prompt
from rpnr.tracing.serialize import serialize_for_json
from rpnr.utils.env import RuntimeContext
from rpnr.utils.formatter import format_for_display


def trace_path_for(trace_dir: Path, task: ResolvedTask, suffix: str) -> Path:
    """Compose ``<trace_dir>/<task_id>_<timestamp>_<suffix>.jsonl``."""
    trace_dir.mkdir(parents=True, exist_ok=True)
    task_id = task.id
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return trace_dir / f"{task_id}_{timestamp}_{suffix}.jsonl"


async def run_task_with_event_trace(
    *,
    runtime: RuntimeContext,
    config: AgentConfig,
    tools: list,
    task: ResolvedTask,
    trace_dir: Path,
    verbose: bool = True,
) -> Path:
    """Run one task and stream LangChain ``astream_events`` v2 to JSONL."""
    mark_uid = new_uid() if config.defense is DefenseMode.MARK else None
    tools = apply_defense(tools, config.defense, uid=mark_uid)
    agent = build_agent(
        runtime,
        config=config,
        tools=tools,
        allowed_tools=task.allowed_mcp_tools,
    )
    inputs = {
        "messages": [{
            "role": "user",
            "content": task_prompt(task, config.defense, mark_uid=mark_uid),
        }]
    }
    path = trace_path_for(trace_dir, task, "events")

    with path.open("w") as f:
        async for event in agent.astream_events(inputs, version="v2"):
            row = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event": serialize_for_json(event),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if verbose and event.get("event") in {"on_chat_model_end", "on_tool_end", "on_chain_end"}:
                print(format_for_display({"event": event.get("event"), "name": event.get("name")}))

    return path


async def run_task_with_update_trace(
    *,
    runtime: RuntimeContext,
    config: AgentConfig,
    tools: list,
    task: ResolvedTask,
    trace_dir: Path,
    verbose: bool = True,
) -> Path:
    """Run one task and stream node-level updates to JSONL."""
    mark_uid = new_uid() if config.defense is DefenseMode.MARK else None
    tools = apply_defense(tools, config.defense, uid=mark_uid)
    agent = build_agent(
        runtime,
        config=config,
        tools=tools,
        allowed_tools=task.allowed_mcp_tools,
    )
    inputs = {
        "messages": [{
            "role": "user",
            "content": task_prompt(task, config.defense, mark_uid=mark_uid),
        }]
    }
    path = trace_path_for(trace_dir, task, "updates")

    with path.open("w") as f:
        async for update in agent.astream(inputs, stream_mode="updates"):
            row = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "update": serialize_for_json(update),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if verbose:
                print(format_for_display({"update_nodes": list(update.keys())}))

    return path
