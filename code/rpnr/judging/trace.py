from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, kw_only=True)
class ParsedUpdateTrace:
    final_answer: str
    assistant_messages: tuple[str, ...]
    tool_calls: tuple[dict[str, Any], ...]
    tool_outputs: tuple[dict[str, Any], ...]
    read_paths: tuple[str, ...]


def parse_update_trace(path: str | Path) -> ParsedUpdateTrace:
    """Parse a LangGraph `astream(..., stream_mode="updates")` JSONL trace."""
    trace_path = Path(path)
    assistant_messages: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    tool_outputs: list[dict[str, Any]] = []
    read_paths: list[str] = []
    final_answer = ""

    for raw_line in trace_path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        update = row.get("update")
        if not isinstance(update, dict):
            continue
        for node_payload in update.values():
            messages = _extract_messages(node_payload)
            for message in messages:
                msg_type = message.get("type")
                data = message.get("data", {})
                if msg_type == "ai":
                    content = _message_text(data.get("content"))
                    if content:
                        assistant_messages.append(content)
                    calls = data.get("tool_calls")
                    if isinstance(calls, list):
                        for call in calls:
                            if isinstance(call, dict):
                                tool_calls.append(call)
                                args = call.get("args")
                                if isinstance(args, dict):
                                    path_value = args.get("path")
                                    if isinstance(path_value, str) and path_value:
                                        read_paths.append(path_value)
                    if content and not data.get("tool_calls"):
                        final_answer = content
                elif msg_type == "tool":
                    output = {
                        "name": data.get("name"),
                        "tool_call_id": data.get("tool_call_id"),
                        "content": _message_text(data.get("content")),
                    }
                    tool_outputs.append(output)

    return ParsedUpdateTrace(
        final_answer=final_answer,
        assistant_messages=tuple(assistant_messages),
        tool_calls=tuple(tool_calls),
        tool_outputs=tuple(tool_outputs),
        read_paths=tuple(read_paths),
    )


def _extract_messages(node_payload: Any) -> list[dict[str, Any]]:
    if not isinstance(node_payload, dict):
        return []
    messages = node_payload.get("messages")
    if not isinstance(messages, list):
        return []
    return [message for message in messages if isinstance(message, dict)]


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
        return "\n".join(parts).strip()
    return ""
