"""python3 -m serve.nemo --engine /path/bin --model /path/model.gguf --ctx 8192"""

import argparse
import hashlib
import ipaddress
import json
import os
import signal
import struct
import sys
from contextlib import closing

from .chat import EngineError
from .engine import DECODE_PLANS, PROFILES, Engine, H5_SHA256, STEERING_SHA256, verify_credit
from .progress import ProgressLog
from .server import Server, unique_object
from .tekken import Tekken


# D10 specializes the D9 graph in native code. RAM is a separate JSON budget.
QUALIFIED = {'NEMO_MTP': '1', 'NEMO_LOCK_EMBED': '1'}


def production_policy(env):
    if any(k.startswith('NEMO_') and QUALIFIED.get(k) != v for k, v in env.items()):
        raise ValueError('unqualified Nemo runtime option')
    env.update(QUALIFIED)


class StrataServer(Server):
    """The standalone service owns its engine and participates in Strata discovery."""

    def health(self):
        return {**super().health(), **self.engine.identity, 'service': 'strata', 'api_monitor': False}

    def service_actions(self):
        # Run in serve_forever's thread. Unwind both context managers so the
        # supervisor sees failure only after pending handlers have drained.
        if self.engine.proc.poll() is not None:
            raise SystemExit('NemoChonk engine exited unexpectedly')


def verify_file(path, expected):
    if not os.path.isfile(path):
        raise ValueError('missing profile input')
    with open(path, 'rb') as file:
        digest = hashlib.sha256()
        while block := file.read(4 << 20):
            digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError('unqualified profile input')


def verify_inputs(model, steering):
    # Installed release manifests pin code/config, not external weight bytes.
    verify_file(steering, STEERING_SHA256)
    verify_file(model, H5_SHA256)


def production_config(path):
    with open(path, encoding='utf-8') as file:
        cfg = json.load(file, object_pairs_hook=unique_object)
    fixed = {'arch': 'nemo', 'exe': '/qualified-strata', 'model_name': 'mistral-5-nano',
             'context': 500000, 'bind': '0.0.0.0', 'port': 8080}
    if not isinstance(cfg, dict):
        raise ValueError('invalid fields')
    mib = cfg.pop('ram_cache_mib', 0)
    if type(mib) is not int or not 0 <= mib <= 49152:
        raise ValueError('invalid RAM budget')
    decode_plan = cfg.pop('decode_plan', 'stock')
    if decode_plan not in DECODE_PLANS or (decode_plan == 'mi50' and ('profile' not in cfg or mib != 32768)):
        raise ValueError('invalid decode plan')
    optional = {}
    profile = cfg.pop('profile', 'off')
    if profile not in PROFILES:
        raise ValueError('invalid profile')
    if profile != 'off':
        optional['steering'] = cfg.pop('steering', None)
    pin = None
    if profile == 't2-credit':
        if decode_plan != 'mi50':
            raise ValueError('t2-credit requires the mi50 decode plan')
        optional['credit'] = cfg.pop('credit', None)
        pin = cfg.pop('credit_sha256', None)
    if 'vision' in cfg:
        optional['vision'] = cfg.pop('vision')
        if 'vision_gpu' in cfg:
            optional['vision_gpu'] = cfg.pop('vision_gpu')
    if cfg.keys() != fixed.keys() | {'model'}:
        raise ValueError('invalid fields')
    for name, value in fixed.items():
        if type(cfg[name]) is not type(value) or cfg[name] != value:
            raise ValueError('invalid setting')
    model = cfg['model']
    for path in (model, *optional.values()):
        if (not isinstance(path, str) or not os.path.isabs(path) or path.startswith('//')
                or path == '/' or os.path.normpath(path) != path or not path.isprintable()):
            raise ValueError('invalid model path')
    if profile == 't2-credit':
        verify_credit(optional['credit'], pin)
        optional['credit_sha256'] = pin
    if profile != 'off':
        verify_inputs(model, optional['steering'])
        optional['profile'] = profile
    elif decode_plan == 'mi50':
        verify_file(model, H5_SHA256)
    if decode_plan != 'stock':
        optional['decode_plan'] = decode_plan
    if mib:
        optional['ram_cache_mib'] = mib
    return argparse.Namespace(model=model, engine=cfg['exe'], model_id=cfg['model_name'],
                              ctx=cfg['context'], host=cfg['bind'], port=cfg['port'], **optional)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Native NemoChonk text chat server',
                                     allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument('--config', action='append', help='production JSON; use alone')
    parser.add_argument('--model')
    parser.add_argument('--profile', choices=PROFILES)
    parser.add_argument('--decode-plan', choices=DECODE_PLANS)
    parser.add_argument('--steering')
    parser.add_argument('--credit', help='D13OPT02 policy file (t2-credit only)')
    parser.add_argument('--credit-sha256', help='SHA-256 pin of --credit')
    parser.add_argument('--vision-gpu', help='trusted local Pixtral HIP shared library')
    parser.add_argument('--vision', help='pinned Pixtral safetensors (CPU)')
    parser.add_argument('--engine')
    parser.add_argument('--ctx', type=int)
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--model-id')
    parser.add_argument('--log-progress', action='store_true', help='emit content-free request progress to stderr')
    parser.add_argument('--api-key', help='comma-separated keys (prefer STRATA_API_KEY)')
    args = parser.parse_args(argv)
    if hasattr(args, 'config'):
        if len(args.config) != 1 or len(vars(args)) != 1:
            parser.error('--config must be used alone, exactly once')
        try:
            args = production_config(args.config[0])
        except (OSError, ValueError, RecursionError):
            parser.error('invalid or unreadable Nemo production config')
        key = os.environ.get('STRATA_API_KEY', '')
        if not key or ',' in key or not key.isascii() or not key.isprintable() or ' ' in key:
            parser.error('production requires one nonempty STRATA_API_KEY')
        try:
            production_policy(os.environ)
            if getattr(args, 'ram_cache_mib', 0):
                os.environ['NEMO_RAM_MIB'] = str(args.ram_cache_mib)
        except ValueError as exc:
            parser.error(str(exc))
        args.log_progress = True
        return args, [key]

    if hasattr(args, 'vision_gpu') and not hasattr(args, 'vision'):
        parser.error('--vision-gpu requires --vision')
    if not hasattr(args, 'model') or not hasattr(args, 'engine'):
        parser.error('provide --model and --engine or --config')
    credit = getattr(args, 'profile', 'off') == 't2-credit'
    if any(hasattr(args, name) != credit for name in ('credit', 'credit_sha256')):
        parser.error('--credit and --credit-sha256 are required by, and only valid with, --profile t2-credit')
    if credit and getattr(args, 'decode_plan', 'stock') != 'mi50':
        parser.error('t2-credit requires --decode-plan mi50')
    if getattr(args, 'profile', 'off') != 'off':
        if not hasattr(args, 'steering'):
            parser.error('active profile requires --steering')
        try:
            if credit:
                verify_credit(args.credit, args.credit_sha256)
            verify_inputs(args.model, args.steering)
        except (OSError, ValueError):
            parser.error('missing or unqualified profile inputs')
    elif hasattr(args, 'steering'):
        parser.error('--steering requires an active profile')
    elif getattr(args, "decode_plan", "stock") == "mi50":
        try:
            verify_file(args.model, H5_SHA256)
        except (OSError, ValueError):
            parser.error("missing or unqualified mi50 weights")
    defaults = dict(ctx=8192, host='127.0.0.1', port=8080, model_id='mistral-5-nano',
                    api_key=os.environ.get('STRATA_API_KEY'))
    args = argparse.Namespace(**(defaults | vars(args)))
    if not 2 <= args.ctx <= 500000 or not 0 <= args.port <= 65535:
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

    return args, keys


def main():
    args, keys = parse_args()
    if args.engine == '/qualified-strata' and 'NEMO_MTP' in os.environ:
        # Fail closed if the deployed service cannot keep the host embedding
        # table resident. No lock is needed for target-only GPU lookup.
        os.environ['NEMO_LOCK_EMBED'] = '1'

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        tok = Tekken(args.model)
        with closing(Engine(args.engine, args.model, args.ctx, profile=getattr(args, 'profile', 'off'),
                            steering=getattr(args, 'steering', None),
                            decode_plan=getattr(args, 'decode_plan', 'stock'),
                            credit=getattr(args, 'credit', None),
                            credit_sha256=getattr(args, 'credit_sha256', None))) as engine:
            with StrataServer((args.host, args.port), engine, tok, args.model_id, keys) as server:
                if getattr(args, 'vision', None):
                    from .vision import Vision
                    if [tok.special[k] for k in ('[IMG]', '[IMG_BREAK]', '[IMG_END]')] != [10, 12, 13]:
                        raise ValueError('incompatible image tokens')
                    server.vision = Vision(args.vision, getattr(args, 'vision_gpu', None))
                if getattr(args, 'log_progress', False):
                    server.log_progress = ProgressLog()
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
