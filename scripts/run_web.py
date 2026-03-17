from __future__ import annotations

import argparse
import os
import sys

import uvicorn

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.app import app

DEFAULT_PORT = 8000
DEFAULT_HOST = "127.0.0.1"


def parse_args():
    parser = argparse.ArgumentParser(description="Run minimal aerator detection API")
    parser.add_argument("--host", default=DEFAULT_HOST, help="web server host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="web server port")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"API 服务器启动: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
