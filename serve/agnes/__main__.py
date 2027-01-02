"""python -m serve.agnes --engine BIN --weights DIR [--tokenizer HF_DIR]"""

import argparse
import os
from pathlib import Path

from aiohttp import web

from .server import application


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument("--lock-host", action="store_true", help="require resident PLE and token embeddings")
    parser.add_argument('--tokenizer', type=Path, help='HF tokenizer.json and chat_template.jinja (default: weights)')
    parser.add_argument('--ctx', type=int, default=500000)
    parser.add_argument('--draft', type=int, default=7)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    key = os.environ.pop('STRATA_API_KEY', '').strip()
    if not key or ',' in key:
        parser.error('set one STRATA_API_KEY')
    if args.ctx <= 0 or args.draft < 0:
        parser.error('invalid context or draft count')
    web.run_app(application(args, key), host=args.host, port=args.port, access_log=None)


if __name__ == '__main__':
    main()
