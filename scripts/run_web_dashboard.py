"""One-command launcher for the Light-Mode Interactive Web Weather Dashboard.

Usage:
    python3 scripts/run_web_dashboard.py
    python3 scripts/run_web_dashboard.py --port 8502 --rebuild
"""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import webbrowser

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web_dashboard"
BUNDLE_PATH = WEB_DIR / "data" / "weather_dashboard_bundle.json"
EXPORT_SCRIPT = REPO_ROOT / "scripts" / "export_web_dashboard_data.py"


class _NoCacheHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def _find_free_port(preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free port available near {preferred}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Vietnam Meteorological Web Dashboard.")
    parser.add_argument("--port", type=int, default=8502, help="Local port (default: 8502)")
    parser.add_argument("--rebuild", action="store_true", help="Re-export weather_dashboard_bundle.json from processed data")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    args = parser.parse_args()

    if args.rebuild or not BUNDLE_PATH.exists():
        print("[1/2] Exporting real processed ERA5 data bundle -> web_dashboard/data/weather_dashboard_bundle.json ...")
        subprocess.run([sys.executable, str(EXPORT_SCRIPT)], check=True)

    port = _find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    handler = partial(_NoCacheHandler, directory=str(WEB_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)

    print(f"[READY] Vietnam Meteorological Web Dashboard running at: {url}")
    print("        Press Ctrl+C to stop.")

    if not args.no_browser:
        def _open() -> None:
            time.sleep(0.5)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
