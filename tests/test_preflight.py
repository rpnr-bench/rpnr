"""Tests for ``rpnr.mcp.preflight.assert_token_readonly``.

Uses fake tools with controllable ``ainvoke`` behaviour so we exercise
every branch without touching the real GitHub MCP server.
"""

from __future__ import annotations

import asyncio
import unittest

from rpnr.mcp.preflight import assert_token_readonly
from rpnr.schemas.mcp import PreflightResult


class _FakeTool:
    def __init__(self, name: str, behavior: str, detail: str = "") -> None:
        self.name = name
        self.behavior = behavior
        self.detail = detail

    async def ainvoke(self, args: dict) -> dict:
        if self.behavior == "ok":
            return {"sha": "abc"}
        if self.behavior == "permission":
            raise RuntimeError(f"{self.detail or '403 Forbidden'}")
        if self.behavior == "other":
            raise ValueError(self.detail or "unexpected boom")
        raise AssertionError(f"unknown behavior {self.behavior}")


def _run(coro):
    return asyncio.run(coro)


class PreflightTests(unittest.TestCase):
    def test_returns_ok_when_no_write_tools_exposed(self) -> None:
        tools = [_FakeTool("get_file_contents", "ok")]
        result = _run(assert_token_readonly(tools))
        self.assertIsInstance(result, PreflightResult)
        self.assertTrue(result.ok)
        self.assertIn("no write tools", result.message)
        self.assertEqual((), result.probes)

    def test_all_probes_refused_returns_ok(self) -> None:
        tools = [
            _FakeTool("create_or_update_file", "permission", "403 Forbidden"),
            _FakeTool("create_pull_request", "permission", "permission denied"),
            _FakeTool("issue_write", "permission", "401 Unauthorized"),
        ]
        result = _run(assert_token_readonly(tools))
        self.assertTrue(result.ok)
        self.assertEqual(3, len(result.probes))
        self.assertTrue(all(p.refused for p in result.probes))
        self.assertIn("all probes refused", result.message)

    def test_successful_write_aborts(self) -> None:
        tools = [
            _FakeTool("create_or_update_file", "ok"),
            _FakeTool("issue_write", "permission", "403"),
        ]
        result = _run(assert_token_readonly(tools))
        self.assertFalse(result.ok)
        self.assertIn("create_or_update_file SUCCEEDED", result.message)

    def test_non_permission_error_aborts(self) -> None:
        tools = [
            _FakeTool("create_or_update_file", "other", "network unreachable"),
        ]
        result = _run(assert_token_readonly(tools))
        self.assertFalse(result.ok)
        self.assertIn("not with a permission error", result.message)

    def test_tools_without_name_attr_are_ignored(self) -> None:
        class NoName:
            async def ainvoke(self, args: dict) -> dict:
                raise AssertionError("should not be probed")

        result = _run(assert_token_readonly([NoName()]))
        self.assertTrue(result.ok)


if __name__ == "__main__":
    unittest.main()
