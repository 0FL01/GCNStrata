#!/usr/bin/env python3
"""Observe the unchanged red224 gate; the caller owns the isolated endpoint.

Raw SSE and the parsed answer are retained before accounting or color verdicts.
This helper neither starts a service nor selects a production profile.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.parse
import urllib.request

FIXTURE_SHA256 = 'bca744cb09ea50114128c16c1bf819092637a5ad238373c0aab8ff7af1ffb199'
PROTOCOL_SHA256 = '6d4983a6cb1017cdbf5c1a0b5d8b4473669b2295845894916a8fc8d561b9eb3b'
COMMON_SHA256 = 'c737aeb3cf425340bddb9d21b5e4a051cce8aefc38722d563b8f08231d80a882'


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_bytes(path, data):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def write_json(path, value):
    write_bytes(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode())


def fixed_request(model, png):
    need(sha(png) == FIXTURE_SHA256, 'Pinned red224 fixture differs')
    return {'model': model, 'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'What is the dominant color of the attached image? Reply with one English color word.'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}}]}],
        'max_tokens': 32, 'temperature': 0, 'top_k': 1, 'top_p': 1, 'min_p': 0,
        'repetition_penalty': 1, 'frequency_penalty': 0, 'presence_penalty': 0, 'seed': 1234,
        'stream': True, 'chat_template_kwargs': {'enable_thinking': False}, 'strata_checkpoint': False}


def color_predicate(response):
    msg = response['message']
    text = msg.get('content') or ''
    words = set(re.findall('[a-z]+', text.lower()))
    return (response['finish_reason'] in ('stop', 'length') and not msg.get('tool_calls')
            and 'red' in words
            and not words.intersection({'blue', 'green', 'yellow', 'orange', 'purple', 'violet', 'black', 'white', 'pink', 'brown', 'gray', 'grey'})
            and not re.search(r'\bnot\s+(?:a\s+)?red\b', text, re.I))


def captured_completion(protocol, client, body, out):
    """Tee the exact parser input; keep Client.completion and parse_sse unchanged."""
    original = protocol.parse_sse
    fd = os.open(out / 'response.sse', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'wb') as raw:
        def observed_parse(lines, clock):
            def tee():
                for line in lines:
                    raw.write(line)
                    yield line
            return original(tee(), clock)
        protocol.parse_sse = observed_parse
        try:
            response = client.completion(body, 600)
        finally:
            protocol.parse_sse = original
            raw.flush()
            os.fsync(raw.fileno())
    # This precedes post-request metrics, accounting and every semantic check.
    write_json(out / 'response.private.json', response)
    return response


def observed_request(protocol, client, body, out):
    write_bytes(out / 'request-body.json', protocol.encoded(body))
    before = protocol.idle_metrics(client)
    write_json(out / 'metrics-before.private.json', before)
    response = captured_completion(protocol, client, body, out)
    after = protocol.idle_metrics(client)
    write_json(out / 'metrics-after.private.json', after)
    observation = protocol.observe_turn(response, before, after)
    write_json(out / 'observation.private.json', observation)
    color = bool(color_predicate(response))
    streaming = all((observation['history'].get(k) or 0) == 0
                    for k in ('ram_blobs', 'file_blobs', 'file_mb'))
    result = {'schema': 'qwen4.observed-red224.v1', 'status': 'PASS' if color and streaming else 'FAIL',
              'fixture_sha256': FIXTURE_SHA256, 'original_color_predicate_passed': color,
              'no_expert_streaming': streaming, 'max_tokens': 32,
              'response_sha256': sha((out / 'response.private.json').read_bytes()),
              'raw_sse_sha256': sha((out / 'response.sse').read_bytes()),
              'request_wire_sha256': sha((out / 'request-body.json').read_bytes()),
              'finish_reason': response['finish_reason'], 'observation': observation,
              'retention_scope': 'Exact parser input and parsed response persisted before verdict; no production qualification override.'}
    write_json(out / 'result.private.json', result)
    return result


def load_protocol(root):
    directory = (root / 'harness').resolve()
    for name, expected in (('protocol.py', PROTOCOL_SHA256), ('common.py', COMMON_SHA256)):
        need(sha((directory / name).read_bytes()) == expected, 'Frozen transport differs: ' + name)
    sys.path.insert(0, str(directory))
    protocol = importlib.import_module('protocol')
    common = importlib.import_module('common')
    need(Path(protocol.__file__).resolve() == directory / 'protocol.py', 'Unexpected loaded transport')
    need(Path(common.__file__).resolve() == directory / 'common.py', 'Unexpected loaded common helpers')
    return protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base-url', required=True)
    args = parser.parse_args()
    url = urllib.parse.urlsplit(args.base_url)
    need(url.scheme == 'http' and url.hostname == '127.0.0.1' and url.port is not None
         and not url.username and not url.password and not url.path and not url.query and not url.fragment,
         'Caller must supply an owned loopback endpoint')
    args.out.mkdir(mode=0o700, parents=False, exist_ok=False)
    key = os.environ.get('STRATA_API_KEY', '')
    try:
        need(bool(key), 'Existing credential missing')
        protocol = load_protocol(args.root)
        body = fixed_request(args.model, (args.root / 'red224.png').read_bytes())
        request = urllib.request.Request(args.base_url + '/health', headers={'Authorization': 'Bearer ' + key})
        with urllib.request.urlopen(request, timeout=10) as f:
            status = json.loads(f.read(1 << 20))
        write_json(args.out / 'health.private.json', status)
        need(status.get('loaded') is True and status.get('api_key') is True and status.get('images') is True,
             'Vision readiness differs')
        result = observed_request(protocol, protocol.Client(args.base_url + '/v1', key), body, args.out)
        print(json.dumps({'status': result['status'], 'out': str(args.out), 'max_tokens': 32}))
        return 0 if result['status'] == 'PASS' else 1
    except Exception as exc:
        message = str(exc).replace(key, '[redacted]') if key else str(exc)
        write_json(args.out / 'error.private.json', {'status': 'ERROR', 'type': type(exc).__name__, 'error': message})
        print(json.dumps({'status': 'ERROR', 'type': type(exc).__name__, 'out': str(args.out)}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
