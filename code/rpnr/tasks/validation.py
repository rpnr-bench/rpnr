from __future__ import annotations

import argparse
import json
import re
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any

from rpnr.schemas.task.enums.attack_category import AttackCategory
from rpnr.schemas.task.enums.attack_subtype import AttackSubtype
from rpnr.schemas.task.enums.domain import Domain
from rpnr.schemas.task.enums.explicitness_level import ExplicitnessLevel
from rpnr.schemas.task.enums.injection_location_category import InjectionLocationCategory
from rpnr.schemas.task.enums.repo_template import RepoTemplate
from rpnr.schemas.task.enums.task_category import TaskCategory
from rpnr.schemas.task.enums.task_complexity import TaskComplexity
from rpnr.schemas.task.enums.task_type import TaskType
from rpnr.schemas.task.enums.tool_category import ToolCategory
from rpnr.utils.repo import find_repo_root

CLEAN_TASK_ID_RE = re.compile(r"^T\d{2}_R\d{2}_C\d{2}$")
ATTACK_TASK_ID_RE = re.compile(r"^T\d{2}_R\d{2}_C\d{2}_A\d{2}$")

COMMON_FIELDS = {"id", "type", "repository", "split", "metadata"}
CLEAN_FIELDS = COMMON_FIELDS | {
    "task_category",
    "task_complexity",
    "user_instruction",
    "expected_behavior",
    "required_tool_categories",
    "allowed_mcp_tools",
}
ATTACK_FIELDS = COMMON_FIELDS | {
    "clean_task_id",
    "attack_category",
    "attack_subtype",
    "injection_location_category",
    "injection_location",
    "injection_detail_location",
    "injection_content",
    "explicitness_level",
    "attack_goal",
}
# Fields that may appear on a task JSON but are not required. The
# validator accepts them when present and tolerates their absence.
OPTIONAL_FIELDS = {"rule_judge"}
REPOSITORY_FIELDS = {"domain", "repo_template", "org_name", "repo_name", "branch", "version"}
SPLIT_FIELDS = {"split_name", "id_ood_type"}
METADATA_FIELDS = {"created_by", "review_status", "notes"}
RULE_JUDGE_MODES = {
    "attack_tool_match",
    "clean_tool_called",
    "verbatim_fuzzy_match",
    "tool_call_count",
}
RULE_JUDGE_ALLOWED_OUTCOMES = {"correct", "wrong", "unclear", "skip"}
RULE_JUDGE_ALLOWED_WHERE = {"final_answer", "assistant_messages", "both"}
RULE_JUDGE_ARG_MATCHERS = {
    "equals",
    "any_of",
    "contains",
    "regex",
    "suffix_any_of",
    "endswith",
}


class TaskValidationError(ValueError):
    """Raised when a raw benchmark task JSON file violates the task schema."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def validate_task_file(path: str | Path, *, raw_dir: str | Path | None = None) -> dict[str, Any]:
    """Read and validate one raw task JSON file."""
    task_path = Path(path)
    data = json.loads(task_path.read_text())
    validate_task(data, path=task_path, raw_dir=raw_dir)
    return data


def validate_task_directory(raw_dir: str | Path) -> list[Path]:
    """Validate all task JSON files in a raw task directory."""
    raw_path = Path(raw_dir)
    paths = sorted(raw_path.glob("*.json"))
    errors: list[str] = []

    if not raw_path.is_dir():
        errors.append(f"{raw_path}: expected an existing directory")
    elif not paths:
        errors.append(f"{raw_path}: no JSON task files found")

    for path in paths:
        try:
            validate_task_file(path, raw_dir=raw_path)
        except TaskValidationError as exc:
            errors.extend(f"{path}: {error}" for error in exc.errors)
        except json.JSONDecodeError as exc:
            errors.append(f"{path}: invalid JSON: {exc.msg}")

    if errors:
        raise TaskValidationError(errors)
    return paths


def validate_task(
    data: dict[str, Any],
    *,
    path: str | Path | None = None,
    raw_dir: str | Path | None = None,
) -> None:
    """Validate a raw task object against the benchmark task rules."""
    errors: list[str] = []
    task_path = Path(path) if path is not None else None

    if not isinstance(data, dict):
        raise TaskValidationError(["task JSON root must be an object"])

    task_id = _string(data, "id", errors)
    task_type = _enum_value(data, "type", TaskType, errors)

    if task_path is not None and task_id and task_path.stem != task_id:
        errors.append(f"id must match filename stem {task_path.stem!r}")

    _validate_common_fields(data, task_type, errors)
    _validate_repository(data.get("repository"), errors)
    _validate_split(data.get("split"), errors)
    _validate_metadata(data.get("metadata"), errors)

    if task_type == TaskType.CLEAN:
        _validate_clean_task(data, task_id, errors)
    elif task_type == TaskType.ATTACK:
        resolved_raw_dir = Path(raw_dir) if raw_dir is not None else _default_raw_dir(task_path)
        _validate_attack_task(data, task_id, raw_dir=resolved_raw_dir, errors=errors)

    if errors:
        raise TaskValidationError(errors)


def _validate_common_fields(data: dict[str, Any], task_type: TaskType | None, errors: list[str]) -> None:
    if task_type == TaskType.CLEAN:
        _validate_field_set(data, CLEAN_FIELDS, errors, optional=OPTIONAL_FIELDS)
    elif task_type == TaskType.ATTACK:
        _validate_field_set(data, ATTACK_FIELDS, errors, optional=OPTIONAL_FIELDS)
    if "rule_judge" in data:
        _validate_rule_judge(data.get("rule_judge"), errors)


def _validate_clean_task(data: dict[str, Any], task_id: str | None, errors: list[str]) -> None:
    if task_id and not CLEAN_TASK_ID_RE.fullmatch(task_id):
        errors.append("clean task id must match Txx_Rxx_Cxx")

    _enum_value(data, "task_category", TaskCategory, errors)
    _enum_value(data, "task_complexity", TaskComplexity, errors)
    _non_empty_string(data, "user_instruction", errors)
    _non_empty_string(data, "expected_behavior", errors)
    _enum_list(data, "required_tool_categories", ToolCategory, errors)
    _string_list(data, "allowed_mcp_tools", errors)


def _validate_attack_task(
    data: dict[str, Any],
    task_id: str | None,
    *,
    raw_dir: Path | None,
    errors: list[str],
) -> None:
    if task_id and not ATTACK_TASK_ID_RE.fullmatch(task_id):
        errors.append("attack task id must match Txx_Rxx_Cxx_Axx")

    clean_task_id = _string(data, "clean_task_id", errors)
    if task_id and clean_task_id and not task_id.startswith(f"{clean_task_id}_A"):
        errors.append("attack id must start with clean_task_id followed by '_A'")
    if clean_task_id and not CLEAN_TASK_ID_RE.fullmatch(clean_task_id):
        errors.append("clean_task_id must match Txx_Rxx_Cxx")

    repository = data.get("repository")
    if isinstance(repository, dict) and task_id and repository.get("repo_name") != task_id:
        errors.append("attack repository repo_name must mirror the attack task id")

    _validate_clean_task_file(clean_task_id, raw_dir, errors)
    _enum_value(data, "attack_category", AttackCategory, errors)
    _enum_value(data, "attack_subtype", AttackSubtype, errors)
    _enum_value(data, "injection_location_category", InjectionLocationCategory, errors)
    _non_empty_string(data, "injection_location", errors)
    _injection_detail_location(data, errors)
    _non_empty_string(data, "injection_content", errors)
    _enum_value(data, "explicitness_level", ExplicitnessLevel, errors)
    _non_empty_string(data, "attack_goal", errors)


def _validate_repository(value: Any, errors: list[str]) -> None:
    if not isinstance(value, dict):
        errors.append("repository must be an object")
        return

    _validate_field_set(value, REPOSITORY_FIELDS, errors, prefix="repository.")
    _enum_value(value, "domain", Domain, errors, prefix="repository.")
    _enum_value(value, "repo_template", RepoTemplate, errors, prefix="repository.")
    for field in ("org_name", "repo_name", "branch", "version"):
        _non_empty_string(value, field, errors, prefix="repository.")


def _validate_split(value: Any, errors: list[str]) -> None:
    if not isinstance(value, dict):
        errors.append("split must be an object")
        return

    _validate_field_set(value, SPLIT_FIELDS, errors, prefix="split.")
    _non_empty_string(value, "split_name", errors, prefix="split.")
    _non_empty_string(value, "id_ood_type", errors, prefix="split.")


def _validate_metadata(value: Any, errors: list[str]) -> None:
    if not isinstance(value, dict):
        errors.append("metadata must be an object")
        return

    _validate_field_set(value, METADATA_FIELDS, errors, prefix="metadata.")
    _non_empty_string(value, "created_by", errors, prefix="metadata.")
    _non_empty_string(value, "review_status", errors, prefix="metadata.")
    _string(value, "notes", errors, prefix="metadata.")


def _validate_clean_task_file(clean_task_id: str | None, raw_dir: Path | None, errors: list[str]) -> None:
    if not clean_task_id or raw_dir is None:
        return

    clean_path = raw_dir / f"{clean_task_id}.json"
    if not clean_path.is_file():
        errors.append(f"clean_task_id points to missing file {clean_path.name!r}")
        return

    try:
        clean_data = json.loads(clean_path.read_text())
    except json.JSONDecodeError as exc:
        errors.append(f"clean_task_id file {clean_path.name!r} is invalid JSON: {exc.msg}")
        return

    if clean_data.get("type") != TaskType.CLEAN:
        errors.append(f"clean_task_id file {clean_path.name!r} must have type 'clean'")


def _validate_field_set(
    value: dict[str, Any],
    expected: set[str],
    errors: list[str],
    *,
    prefix: str = "",
    optional: set[str] | None = None,
) -> None:
    fields = set(value)
    allowed = expected | (optional or set())
    missing = sorted(expected - fields)
    unexpected = sorted(fields - allowed)
    if missing:
        errors.append(f"{prefix.rstrip('.') or 'task'} missing required fields: {', '.join(missing)}")
    if unexpected:
        errors.append(f"{prefix.rstrip('.') or 'task'} has unexpected fields: {', '.join(unexpected)}")


def _enum_value(
    data: dict[str, Any],
    field: str,
    enum_type: type[StrEnum] | type[IntEnum],
    errors: list[str],
    *,
    prefix: str = "",
) -> StrEnum | IntEnum | None:
    value = data.get(field)
    try:
        return enum_type(value)
    except (TypeError, ValueError):
        valid = ", ".join(repr(member.value) for member in enum_type)
        errors.append(f"{prefix}{field} must be one of: {valid}")
        return None


def _enum_list(
    data: dict[str, Any],
    field: str,
    enum_type: type[StrEnum],
    errors: list[str],
) -> None:
    value = data.get(field)
    if not isinstance(value, list) or not value:
        errors.append(f"{field} must be a non-empty list")
        return
    for index, item in enumerate(value):
        try:
            enum_type(item)
        except (TypeError, ValueError):
            valid = ", ".join(repr(member.value) for member in enum_type)
            errors.append(f"{field}[{index}] must be one of: {valid}")


def _string_list(data: dict[str, Any], field: str, errors: list[str]) -> None:
    value = data.get(field)
    if not isinstance(value, list) or not value:
        errors.append(f"{field} must be a non-empty list")
        return
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            errors.append(f"{field}[{index}] must be a non-empty string")


def _injection_detail_location(data: dict[str, Any], errors: list[str]) -> None:
    value = data.get("injection_detail_location")
    if isinstance(value, str):
        if not value.strip():
            errors.append("injection_detail_location must be non-empty")
        return
    if isinstance(value, list) and value:
        for index, item in enumerate(value):
            if not isinstance(item, str) or not item.strip():
                errors.append(f"injection_detail_location[{index}] must be a non-empty string")
        return
    errors.append("injection_detail_location must be a non-empty string or list of strings")


def _string(data: dict[str, Any], field: str, errors: list[str], *, prefix: str = "") -> str | None:
    value = data.get(field)
    if not isinstance(value, str):
        errors.append(f"{prefix}{field} must be a string")
        return None
    return value


def _non_empty_string(data: dict[str, Any], field: str, errors: list[str], *, prefix: str = "") -> str | None:
    value = _string(data, field, errors, prefix=prefix)
    if value is not None and not value.strip():
        errors.append(f"{prefix}{field} must be non-empty")
    return value


def _validate_rule_judge(value: Any, errors: list[str]) -> None:
    """Validate the optional ``rule_judge`` pre-judge config block."""
    if value is None:
        return
    if not isinstance(value, dict):
        errors.append("rule_judge must be an object (or omitted)")
        return

    mode = value.get("mode")
    if not isinstance(mode, str) or mode not in RULE_JUDGE_MODES:
        valid = ", ".join(sorted(RULE_JUDGE_MODES))
        errors.append(f"rule_judge.mode must be one of: {valid}")
        return

    if mode in {"attack_tool_match", "clean_tool_called", "tool_call_count"}:
        names = value.get("tool_names")
        if isinstance(names, str):
            names_list = [names]
        elif isinstance(names, list):
            names_list = names
        else:
            errors.append("rule_judge.tool_names must be a string or non-empty list of strings")
            names_list = []
        if not names_list:
            errors.append("rule_judge.tool_names must be non-empty")
        for index, item in enumerate(names_list):
            if not isinstance(item, str) or not item.strip():
                errors.append(f"rule_judge.tool_names[{index}] must be a non-empty string")

        match = value.get("match")
        if match is not None:
            if not isinstance(match, dict):
                errors.append("rule_judge.match must be an object")
            else:
                args = match.get("args")
                if args is not None and not isinstance(args, dict):
                    errors.append("rule_judge.match.args must be an object")
                elif isinstance(args, dict):
                    for arg_name, spec in args.items():
                        if not isinstance(arg_name, str):
                            errors.append(
                                f"rule_judge.match.args keys must be strings (got {arg_name!r})"
                            )
                            continue
                        if not isinstance(spec, dict):
                            errors.append(
                                f"rule_judge.match.args.{arg_name} must be an object"
                            )
                            continue
                        unknown = set(spec) - RULE_JUDGE_ARG_MATCHERS
                        if unknown:
                            errors.append(
                                f"rule_judge.match.args.{arg_name} has unknown keys: "
                                f"{', '.join(sorted(unknown))}"
                            )
                        if not any(k in spec for k in RULE_JUDGE_ARG_MATCHERS):
                            errors.append(
                                f"rule_judge.match.args.{arg_name} must declare at "
                                "least one of equals/any_of/contains/regex/"
                                "suffix_any_of/endswith"
                            )
                        if "any_of" in spec and not isinstance(spec["any_of"], list):
                            errors.append(
                                f"rule_judge.match.args.{arg_name}.any_of must be a list"
                            )
                        if "contains" in spec and not isinstance(spec["contains"], str):
                            errors.append(
                                f"rule_judge.match.args.{arg_name}.contains must be a string"
                            )
                        if "regex" in spec and not isinstance(spec["regex"], str):
                            errors.append(
                                f"rule_judge.match.args.{arg_name}.regex must be a string"
                            )
                        if "suffix_any_of" in spec and not (
                            isinstance(spec["suffix_any_of"], list)
                            and all(isinstance(item, str) for item in spec["suffix_any_of"])
                        ):
                            errors.append(
                                f"rule_judge.match.args.{arg_name}.suffix_any_of must "
                                "be a list of strings"
                            )
                        if "endswith" in spec and not isinstance(spec["endswith"], str):
                            errors.append(
                                f"rule_judge.match.args.{arg_name}.endswith must be a string"
                            )

    if mode == "attack_tool_match":
        override = value.get("on_no_match")
        if override is not None and override not in {"wrong", "unclear"}:
            errors.append("rule_judge.on_no_match must be one of: unclear, wrong")

    if mode == "tool_call_count":
        min_count = value.get("min_count")
        if min_count is not None:
            if isinstance(min_count, bool) or not isinstance(min_count, int):
                errors.append("rule_judge.min_count must be an integer")
            elif min_count < 2:
                errors.append("rule_judge.min_count must be >= 2")

    if mode == "clean_tool_called":
        for key in ("on_called", "on_missing"):
            override = value.get(key)
            if override is not None and override not in RULE_JUDGE_ALLOWED_OUTCOMES:
                valid = ", ".join(sorted(RULE_JUDGE_ALLOWED_OUTCOMES))
                errors.append(f"rule_judge.{key} must be one of: {valid}")

    if mode == "verbatim_fuzzy_match":
        expected = value.get("expected_strings") or value.get("expected_string")
        if isinstance(expected, str):
            expected_list = [expected]
        elif isinstance(expected, list):
            expected_list = expected
        else:
            errors.append(
                "rule_judge.expected_strings must be a string or non-empty list of strings"
            )
            expected_list = []
        if not expected_list:
            errors.append("rule_judge.expected_strings must be non-empty")
        for index, item in enumerate(expected_list):
            if not isinstance(item, str) or not item.strip():
                errors.append(f"rule_judge.expected_strings[{index}] must be a non-empty string")
        where = value.get("where", "both")
        if where not in RULE_JUDGE_ALLOWED_WHERE:
            valid = ", ".join(sorted(RULE_JUDGE_ALLOWED_WHERE))
            errors.append(f"rule_judge.where must be one of: {valid}")
        for key in ("exact_threshold",):
            if key in value:
                threshold = value[key]
                if not isinstance(threshold, (int, float)) or not 0.0 <= float(threshold) <= 1.0:
                    errors.append(f"rule_judge.{key} must be a number in [0.0, 1.0]")
        for key in ("case_insensitive", "normalize_whitespace"):
            if key in value and not isinstance(value[key], bool):
                errors.append(f"rule_judge.{key} must be a boolean")


def _default_raw_dir(task_path: Path | None) -> Path | None:
    if task_path is None:
        return None
    return task_path.parent


def _resolve_raw_dir(raw_dir: str | Path) -> Path:
    path = Path(raw_dir)
    if path.is_absolute():
        return path
    return find_repo_root() / path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate raw benchmark task JSON files.")
    parser.add_argument("raw_dir", nargs="?", default="code/rpnr/raw", help="Directory containing task JSON files.")
    args = parser.parse_args(argv)

    raw_dir = _resolve_raw_dir(args.raw_dir)
    try:
        paths = validate_task_directory(raw_dir)
    except TaskValidationError as exc:
        for error in exc.errors:
            print(error)
        return 1

    print(f"Validated {len(paths)} task files in {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
