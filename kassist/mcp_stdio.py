"""stdio transport entry point:  python -m kassist.mcp_stdio   (logs go to stderr; stdout carries only JSON-RPC)."""
import sys

from . import obslog
from .app import build_assistant
from .config import Settings
from .mcp_core import McpServer


def main() -> None:
    s = Settings()
    obslog.setup(s.log_level)
    McpServer(build_assistant(s)).serve_stdio(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
