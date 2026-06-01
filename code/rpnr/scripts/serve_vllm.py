from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

from rpnr.configs.helpers import vllm_serve_args
from rpnr.configs.loader import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the configured RPNR model with vLLM.")
    parser.add_argument(
        "--config",
        default="rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K",
        help=(
            "Python agent config path, e.g. "
            "rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved vLLM command without starting it.",
    )
    parser.add_argument(
        "--log-to-file",
        action="store_true",
        help="Write vLLM stdout/stderr to the log path declared by the config.",
    )
    parser.add_argument(
        "--background",
        action="store_true",
        help="Start vLLM in the background and write logs to the configured log path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if config.local_vllm_server is None:
        raise SystemExit("This config does not define local_vllm_server.")
    command = vllm_serve_args(config.local_vllm_server, config.model)

    printable = shlex.join(command)
    if args.dry_run:
        print(printable)
        return

    if args.background or args.log_to_file:
        log_path = Path(config.local_vllm_server.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.setdefault("HF_HOME", "/scratch/hf_cache")
        log_file = log_path.open("ab")
        process = subprocess.Popen(command, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        print({"status": "started", "pid": process.pid, "command": command, "log_path": str(log_path)})
        return

    raise SystemExit("Use --background in notebooks/RCP helpers, or run the printed --dry-run command directly.")


if __name__ == "__main__":
    main()
