from __future__ import annotations

import json
from pprint import pformat
from typing import Any


def format_for_display(value: Any) -> str:
    try:
        return json.dumps(value, indent=2, ensure_ascii=False, default=str)
    except TypeError:
        return pformat(value, sort_dicts=False)
