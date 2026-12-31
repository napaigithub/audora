"""Entry point: no arguments opens the app; `master ...` runs the command line."""
from __future__ import annotations

import sys
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        try:
            from audora.app import main as start_gui
        except ImportError as exc:
            print(f"The AUDORA window is not available here ({exc}). Use: audora master FILE...")
            return 2
        return start_gui()
    if args == ["--selftest"]:
        try:
            from audora.selftest import run_selftest
        except ImportError:
            print("selftest is not available in this build")
            return 2
        return run_selftest()
    from audora.cli import main as cli_main
    return cli_main(args)


def run() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    run()
