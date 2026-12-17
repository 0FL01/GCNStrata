"""python3 -m serve.nemo --engine /path/bin --model /path/model.gguf --ctx 8192"""

import argparse
import ipaddress
import os
import signal
import struct
import sys
from contextlib import closing

from .chat import EngineError
from .engine import Engine
from .server import Server
from .tekken import Tekken


def main():
    parser = argparse.ArgumentParser(description='Native NemoChonk text chat server')
    parser.add_argument('--model', required=True)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--ctx', type=int, default=8192)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--model-id', default='mistral-5-nano')
    parser.add_argument('--api-key', default=os.environ.get('STRATA_API_KEY'),
                        help='comma-separated keys (prefer STRATA_API_KEY)')
    args = parser.parse_args()
    if not 2 <= args.ctx <= 350000 or not 0 <= args.port <= 65535:
        parser.error('invalid context or port')
    keys = [key.strip() for key in (args.api_key or '').split(',') if key.strip()]
    if args.api_key is not None and not keys:
        parser.error('empty API key')
    if not keys and args.host != 'localhost':
        try:
            local = ipaddress.ip_address(args.host).is_loopback
        except ValueError:
            local = False
        if not local:
            parser.error('set STRATA_API_KEY for non-loopback serving')

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        tok = Tekken(args.model)
        with closing(Engine(args.engine, args.model, args.ctx)) as engine:
            with Server((args.host, args.port), engine, tok, args.model_id, keys) as server:
                print(f'NemoChonk ready on port {server.server_port}', file=sys.stderr, flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (OSError, EngineError):
        sys.exit('NemoChonk startup failed; check model, engine and listen address')
    except (KeyError, ValueError, IndexError, struct.error):
        sys.exit('Invalid NemoChonk GGUF tokenizer metadata')


if __name__ == '__main__':
    main()
