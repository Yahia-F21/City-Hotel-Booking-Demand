"""Convenience launcher for the CSE382 City Hotel Interactive Web GUI.

Usage:
    python app.py
    python app.py --port 8000 --no-browser
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import handle_gui_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the City Hotel ML Studio Web GUI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000).")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser tab.")
    args = parser.parse_args()
    handle_gui_command(args)


if __name__ == "__main__":
    main()
