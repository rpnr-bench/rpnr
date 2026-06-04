from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from rpnr.utils.token_usage import (
    UsageCb,
    run_usage,
    trace_usage,
)


class TokenUsageTests(unittest.TestCase):
    def test_trace_meta(self) -> None:
        rows = [
            {
                "update": {
                    "model": {
                        "messages": [
                            {
                                "type": "ai",
                                "data": {
                                    "id": "msg-1",
                                    "content": "answer",
                                    "usage_metadata": {
                                        "input_tokens": 11,
                                        "output_tokens": 7,
                                        "total_tokens": 18,
                                    },
                                },
                            }
                        ]
                    }
                }
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            usage = trace_usage(path)

        self.assertEqual(11, usage.input_tokens)
        self.assertEqual(7, usage.output_tokens)
        self.assertEqual(18, usage.total_tokens)
        self.assertEqual(1, usage.calls)

    def test_trace_resp_usage(self) -> None:
        rows = [
            {
                "update": {
                    "model": {
                        "messages": [
                            {
                                "type": "ai",
                                "data": {
                                    "content": "answer",
                                    "response_metadata": {
                                        "token_usage": {
                                            "input_tokens": 13,
                                            "output_tokens": 5,
                                            "total_tokens": 18,
                                        }
                                    },
                                },
                            }
                        ]
                    }
                }
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            usage = trace_usage(path)

        self.assertEqual(13, usage.input_tokens)
        self.assertEqual(5, usage.output_tokens)
        self.assertEqual(18, usage.total_tokens)
        self.assertEqual(1, usage.calls)

    def test_trace_dedupes_ids(self) -> None:
        row = {
            "update": {
                "model": {
                    "messages": [
                        {
                            "type": "ai",
                            "data": {
                                "id": "msg-1",
                                "usage_metadata": {
                                    "input_tokens": 2,
                                    "output_tokens": 3,
                                    "total_tokens": 5,
                                },
                            },
                        }
                    ]
                }
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.jsonl"
            path.write_text("\n".join(json.dumps(row) for _ in range(2)))
            usage = trace_usage(path)

        self.assertEqual(5, usage.total_tokens)
        self.assertEqual(1, usage.calls)

    def test_trace_prefers_footer(self) -> None:
        rows = [
            {
                "update": {
                    "model": {
                        "messages": [
                            {
                                "type": "ai",
                                "data": {
                                    "usage_metadata": {
                                        "input_tokens": 2,
                                        "output_tokens": 3,
                                        "total_tokens": 5,
                                    },
                                },
                            }
                        ]
                    }
                }
            },
            {
                "kind": "token_usage",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 20,
                    "total_tokens": 30,
                    "calls": 4,
                },
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            usage = trace_usage(path)

        self.assertEqual(10, usage.input_tokens)
        self.assertEqual(20, usage.output_tokens)
        self.assertEqual(30, usage.total_tokens)
        self.assertEqual(4, usage.calls)

    def test_trace_falls_back_when_footer_lacks_io(self) -> None:
        """A footer recording only a total must not erase per-message
        input/output; the message breakdown wins instead."""
        rows = [
            {
                "update": {
                    "model": {
                        "messages": [
                            {
                                "type": "ai",
                                "id": "m1",
                                "data": {
                                    "usage_metadata": {
                                        "input_tokens": 18012,
                                        "output_tokens": 575,
                                        "total_tokens": 18587,
                                    },
                                },
                            }
                        ]
                    }
                }
            },
            {
                "kind": "token_usage",
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 18587,
                    "calls": 3,
                },
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            usage = trace_usage(path)

        self.assertEqual(18012, usage.input_tokens)
        self.assertEqual(575, usage.output_tokens)
        self.assertEqual(18587, usage.total_tokens)

    def test_usage_callback_counts_llm_results(self) -> None:
        cb = UsageCb()
        msg = AIMessage(
            content="ok",
            usage_metadata={
                "input_tokens": 8,
                "output_tokens": 3,
                "total_tokens": 11,
            },
        )
        result = LLMResult(generations=[[ChatGeneration(message=msg)]])

        cb.on_llm_end(result)

        self.assertEqual(8, cb.usage.input_tokens)
        self.assertEqual(3, cb.usage.output_tokens)
        self.assertEqual(11, cb.usage.total_tokens)
        self.assertEqual(1, cb.usage.calls)

    def test_run_usage_uses_trace_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            traces = run_dir / "traces"
            traces.mkdir()
            trace = traces / "Config__T01_R01_C01__20260101T000000Z.jsonl"
            trace.write_text(json.dumps({
                "update": {
                    "model": {
                        "messages": [
                            {
                                "type": "ai",
                                "data": {
                                    "usage_metadata": {
                                        "input_tokens": 4,
                                        "output_tokens": 6,
                                        "total_tokens": 10,
                                    },
                                },
                            }
                        ]
                    }
                }
            }))

            rows = run_usage(run_dir)

        self.assertEqual(1, len(rows))
        self.assertEqual("Config", rows[0].config_name)
        self.assertEqual("T01_R01_C01", rows[0].task_id)
        self.assertEqual(10, rows[0].usage.total_tokens)


if __name__ == "__main__":
    unittest.main()
