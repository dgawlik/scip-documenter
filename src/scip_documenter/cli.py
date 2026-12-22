"""CLI entrypoint for scip-documenter."""

from __future__ import annotations

import sys

from scip_documenter.config import ConfigError, parse_config
from scip_documenter.runner import run_documenter
from scip_documenter.ui import TerminalUI


def main(argv: list[str] | None = None) -> int:
    """Run the scip-documenter CLI and return a process exit code."""
    ui = TerminalUI()
    try:
        config = parse_config(argv)
    except ConfigError as exc:
        ui.print_banner()
        ui.print_error("Configuration Error", str(exc))
        return 2
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 0

    try:
        exit_code, _ = run_documenter(config, ui=ui)
        return exit_code
    except KeyboardInterrupt:
        ui.console.print()
        ui.print_warning("Interrupted by user. Any already-committed files remain on the branch.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
