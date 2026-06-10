from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from langchain_core.messages import BaseMessage, message_to_dict

from rpnr.schemas import RunHeader
from rpnr.schemas.config.defense_mode import DefenseMode


def serialize_for_json(value: Any) -> Any:
    """Recursively coerce LangChain/Pydantic-style values into JSON-safe data."""
    if isinstance(value, BaseMessage):
        return message_to_dict(value)
    if isinstance(value, dict):
        return {str(k): serialize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize_for_json(v) for v in value]
    if hasattr(value, "model_dump"):
        return serialize_for_json(value.model_dump())
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def make_run_header(
    *,
    ts: datetime,
    run_id: str,
    config_name: str,
    task_id: str,
    task_type: str | None,
    eval_repo_git_sha: str,
    dataset_version: str,
    repo_slug: str,
    defense: DefenseMode = DefenseMode.NONE,
) -> RunHeader:
    """Build a ``RunHeader`` with ``kind="run_header"``."""
    return RunHeader(
        kind="run_header",
        ts=ts,
        run_id=run_id,
        config_name=config_name,
        task_id=task_id,
        task_type=task_type,
        defense=defense,
        eval_repo_git_sha=eval_repo_git_sha,
        dataset_version=dataset_version,
        repo_slug=repo_slug,
    )


def run_header_to_jsonable(header: RunHeader) -> dict[str, object]:
    """Render a ``RunHeader`` as the first-line JSON object of a trace."""
    return {
        "kind": header.kind,
        "ts": header.ts.isoformat(),
        "run_id": header.run_id,
        "config_name": header.config_name,
        "task_id": header.task_id,
        "task_type": header.task_type,
        "defense": header.defense.value,
        "eval_repo_git_sha": header.eval_repo_git_sha,
        "dataset_version": header.dataset_version,
        "repo_slug": header.repo_slug,
    }
