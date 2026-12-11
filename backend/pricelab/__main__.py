"""Run the app: `python -m pricelab [--port 8000] [--open] [--reload]` from the backend folder."""

from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(prog="pricelab", description="Run the PriceLab server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="open the browser once it is up")
    parser.add_argument("--reload", action="store_true", help="restart on code changes (dev)")
    args = parser.parse_args()

    if args.open:
        url = f"http://localhost:{args.port}"
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(
        "pricelab.main:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
