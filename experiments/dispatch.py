from __future__ import annotations

import importlib
import sys
from typing import Mapping


def dispatch(commands: Mapping[str, tuple[str, str]], *, program: str) -> None:
    width = max(map(len, commands))
    usage = [f"Usage: python scripts/{program}.py <command> [arguments]", "", "Commands:"]
    usage.extend(
        f"  {name:<{width}}  {description}"
        for name, (_module, description) in sorted(commands.items())
    )
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help", "--list"}:
        print("\n".join(usage))
        return
    name = sys.argv[1]
    if name not in commands:
        raise SystemExit(f"unknown command: {name}\n\n" + "\n".join(usage))
    module_name = commands[name][0]
    sys.argv = [f"{program}.py {name}", *sys.argv[2:]]
    entrypoint = getattr(importlib.import_module(module_name), "main", None)
    if entrypoint is None:
        raise RuntimeError(f"registered module has no main(): {module_name}")
    entrypoint()
