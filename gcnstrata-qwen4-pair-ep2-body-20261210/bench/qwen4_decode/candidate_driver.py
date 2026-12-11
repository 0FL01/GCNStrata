#!/usr/bin/env python3
"""Pinned native candidate, frozen rendered AgentOps IDs and optional owned MoE capture.

The caller supplies the current lease. Render and runtime identities remain distinct.
This diagnostic does not establish HTTP replay, TTCR or committed-state equivalence.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


p = module('candidate_native_profile', HERE / 'profile_native.py')
q = p.q
exporter = module('candidate_capture_export', HERE / 'capture_export.py')
CAPTURE_DEFAULTS = {'STRATA_Q4_VERIFY_CAPTURE_T': '0', 'STRATA_Q4_VERIFY_CAPTURE_LAYERS': '0,3,20,23,32,39',
                    'STRATA_Q4_VERIFY_CAPTURE_WINDOWS': '16', 'STRATA_Q4_VERIFY_CAPTURE_SKIP': '8',
                    'STRATA_Q4_VERIFY_CAPTURE_EVERY': '1'}
HC_DEFAULTS = {'STRATA_Q4_HC_CAPTURE_T': '8', 'STRATA_Q4_HC_CAPTURE_LAYERS': '0,3,20,39',
               'STRATA_Q4_HC_CAPTURE_WINDOWS': '2', 'STRATA_Q4_HC_CAPTURE_SKIP': '4',
               'STRATA_Q4_HC_CAPTURE_EVERY': '1'}
MARKER = re.compile(r'^VERIFY_MOE_CAPTURE device=(\d+) layer=(\d+) window=(\d+) pos=(\d+) T=(\d+) '
                    r'groups=(\d+) flags=(\d+) file=(\S+)$')
HC_MARKER = re.compile(r'^VERIFY_HC_CAPTURE device=(\d+) layer=(\d+) half=(\d+) window=(\d+) pos=(\d+) '
                       r'T=(\d+) apply=(\d+) file=(\S+)$')
PW_MARKER = re.compile(r'^strata serve: --pipeline-windows (\d+): two verifiers per stage, (\d+) stages overlap across ')


def option(args, name, default=None):
    q.need(args.count(name) <= 1, 'Duplicate option: ' + name)
    if name not in args:
        return default
    at = args.index(name)
    q.need(at + 1 < len(args), 'Missing value: ' + name)
    return args[at + 1]


def controls(values, capture, kind='moe'):
    defaults = HC_DEFAULTS if kind == 'hc' else CAPTURE_DEFAULTS
    prefix = 'STRATA_Q4_HC_CAPTURE_' if kind == 'hc' else 'STRATA_Q4_VERIFY_CAPTURE_'
    result = dict(defaults) if capture else {}
    seen = set()
    for raw in values:
        key, sep, value = raw.partition('=')
        q.need(capture and sep and key in defaults and key not in seen,
               '--env permits only unique bounded controls of the selected capture kind')
        seen.add(key)
        result[key] = value
    if capture:
        for suffix, low, high in [('T', 0, 8), ('WINDOWS', 1, 16 if kind == 'hc' else 256), ('SKIP', 0, 1000000), ('EVERY', 1, 1000000)]:
            value = result[prefix + suffix]
            q.need(re.fullmatch(r'\d+', value) and low <= int(value) <= high, 'Invalid capture ' + suffix)
        text = result[prefix + 'LAYERS']
        q.need(re.fullmatch(r'\d+(?:,\d+)*', text), 'Invalid capture layer list')
        layers = list(map(int, text.split(',')))
        q.need(len(set(layers)) == len(layers) and all(0 <= x < 40 for x in layers), 'Invalid/duplicate capture layer')
        q.need(kind != 'hc' or len(layers) <= 8, 'HC capture admits at most eight layers')
    return result


def resolve(cfg, expected_spec, expected_pw, expected_drafter, mode, overrides):
    args = cfg.get('args')
    q.need(isinstance(args, list) and all(isinstance(x, str) for x in args), 'Invalid native args')
    for key, wanted in {'--spec': str(expected_spec), '--pipeline-windows': str(expected_pw),
                        '--prompt-cache': '0', '--adapt-every': '0'}.items():
        q.need(option(args, key) == wanted, 'Runtime profile expectation failed: ' + key)
    env = dict(cfg.get('env', {}))
    # This retained control selects drafter weight precision; it is not an observer.
    precision_profile = env.get('STRATA_DFLASH2_QWEN_PROFILE', 'native')
    q.need(precision_profile in ('native', 'mixed'), 'Invalid DFlash2 precision profile')
    q.clean_environment({key: value for key, value in env.items() if key != 'STRATA_DFLASH2_QWEN_PROFILE'})
    q.need('STRATA_SPEC_DEPTH' not in env, 'Base config contains a depth observer')
    mtp, df2 = bool(option(args, '--mtp', '')), bool(env.get('STRATA_DFLASH2'))
    q.need(not (mtp and df2), 'MTP and DFlash2 cannot both own the drafter')
    actual_drafter = 'mtp' if mtp else 'dflash2' if df2 else 'none'
    q.need(actual_drafter == expected_drafter, 'Runtime drafter expectation failed')
    q.need(not mtp or expected_spec >= 2, 'Native would ignore MTP at spec 1')
    q.need(not df2 or expected_spec >= 2 and expected_pw == 0, 'DFlash2 requires spec >=2 and PW0')
    q.need(expected_pw == 0 or mtp, 'PW2 requires the MTP drafter')
    q.need(mode != 'verify' or expected_pw == 0, 'Verifier profiler does not cover both PW2 parities')
    q.need(env.get('ROCR_VISIBLE_DEVICES', '0,1,2,3') == '0,1,2,3', 'Unexpected GPU visibility')
    env['ROCR_VISIBLE_DEVICES'] = '0,1,2,3'
    env.update(p.MODE_ENV['timing' if mode in ('capture', 'taps', 'hc') else mode])
    env.update(controls(overrides, mode in ('capture', 'hc'), 'hc' if mode == 'hc' else 'moe'))
    if mode == 'capture':
        env['STRATA_Q4_VERIFY_CAPTURE_DIR'] = exporter.CAPTURE_ROOT
        wanted = int(env['STRATA_Q4_VERIFY_CAPTURE_T'])
        q.need(wanted <= expected_spec, 'Capture width exceeds verifier capacity')
    if mode == 'hc':
        q.need(expected_pw == 0, 'HC capture requires ordinary PW0')
        env['STRATA_Q4_HC_CAPTURE_DIR'] = exporter.CAPTURE_ROOT
        q.need(int(env['STRATA_Q4_HC_CAPTURE_T']) <= expected_spec, 'HC capture width exceeds verifier capacity')
    if mode == 'taps':
        q.need(expected_pw == 0, 'Tap diagnostic requires PW0')
        env['STRATA_DFLASH2_TAPS_DUMP'] = exporter.CAPTURE_ROOT + '/' + exporter.TAPS_NAME
    return args, env


def validate_corpus(data, render_sha):
    q.need(re.fullmatch(r'[0-9a-f]{64}', render_sha) and data.get('config_sha256') == render_sha,
           'Immutable rendered corpus/config binding differs')
    sampling = data.get('sampling', {})
    for key, wanted in {'temperature': 0, 'top_k': 1, 'top_p': 1, 'seed': 1234,
                        'min_p': 0, 'repetition_penalty': 1, 'frequency_penalty': 0, 'presence_penalty': 0}.items():
        q.need(sampling.get(key) == wanted, 'Unsupported or missing corpus sampling: ' + key)


def export_capture(native, directory, binary, image, kind='moe'):
    inspected = subprocess.run(['docker', 'inspect', native.name], capture_output=True, text=True, timeout=15)
    q.need(inspected.returncode == 0, 'Cannot inspect owned capture container')
    values = json.loads(inspected.stdout)
    q.need(isinstance(values, list) and len(values) == 1, 'Expected one owned container')
    c = values[0]
    config = c.get('Config', {})
    labels = config.get('Labels') or {}
    q.need(c.get('Name') == '/' + native.name and re.fullmatch(r'[0-9a-f]{64}', c.get('Id', '')) and
           labels.get('qwen4.prefill.frontier') == 'owned' and labels.get('qwen4.qualification.owner') == native.owner,
           'Capture container ownership changed')
    q.need(c.get('State', {}).get('Running') is True and not c['State'].get('Paused') and
           c.get('Image') == image and config.get('Image') == image and
           config.get('Entrypoint') == ['/qualified-strata'] and config.get('User', '') in ('', '0', '0:0', 'root', 'root:root'),
           'Capture writer process/image changed')
    binds = [x for x in c.get('Mounts', []) if x.get('Type') == 'bind']
    writable = [x for x in binds if x.get('RW')]
    q.need(len(writable) == 1 and writable[0]['Source'] == str(directory) and
           writable[0]['Destination'] == exporter.CAPTURE_ROOT, 'Capture is not the sole writable host bind')
    elf = [x for x in binds if x.get('Destination') == '/qualified-strata']
    q.need(len(elf) == 1 and elf[0]['Source'] == binary and not elf[0].get('RW'), 'Capture ELF bind changed')
    q.need(not any(x.get('Destination', '').startswith(exporter.CAPTURE_ROOT + '/') for x in binds), 'Nested capture bind')
    variable = {'taps': 'STRATA_DFLASH2_TAPS_DUMP', 'hc': 'STRATA_Q4_HC_CAPTURE_DIR', 'moe': 'STRATA_Q4_VERIFY_CAPTURE_DIR'}[kind]
    value = exporter.CAPTURE_ROOT + '/' + exporter.TAPS_NAME if kind == 'taps' else exporter.CAPTURE_ROOT
    q.need([x for x in config.get('Env', []) if x.startswith(variable + '=')] ==
           [variable + '=' + value], 'Capture directory env changed')
    before = directory.stat()
    command = ['docker', 'exec', '--user', '0:0', c['Id'], 'python3', '-c',
               (HERE / 'capture_export.py').read_text(), str(os.getuid()), str(os.getgid()), kind]
    result = subprocess.run(command, capture_output=True, text=True, timeout=45)
    q.need(result.returncode == 0, 'Owned capture export failed: ' + result.stderr[-2000:])
    receipt = json.loads(result.stdout)
    q.need(receipt.get('status') == 'OWNED_CAPTURE_EXPORTED' and
           receipt.get('kind') == kind and
           (receipt.get('root_device'), receipt.get('root_inode')) == (before.st_dev, before.st_ino),
           'Capture export binding differs')
    return receipt


def index_capture(directory, results, env):
    reader = module('candidate_moe_capture', HERE / 'capture.py')
    frames = [reader.read_capture(x) for x in sorted(directory.iterdir())]
    markers = {}
    for row in results:
        for marker in row['capture_markers']:
            path = Path(marker['file'])
            q.need(str(path.parent) == exporter.CAPTURE_ROOT and path.name not in markers, 'Capture marker path/uniqueness')
            markers[path.name] = (row, marker)
    q.need(len(frames) == len(markers) > 0, 'Capture count/marker mismatch')
    for frame in frames:
        q.need(Path(frame['path']).name in markers, 'Capture has no request marker')
        row, marker = markers[Path(frame['path']).name]
        q.need(all(frame['meta'][key] == marker[key] for key in ('device', 'layer', 'window', 'pos', 'T', 'groups', 'flags')),
               'Capture metadata differs from ordered request marker')
        frame['meta'].update(corpus_index=row['corpus_index'], request_sha256=row['request_sha256'])
    wanted = int(env['STRATA_Q4_VERIFY_CAPTURE_T'])
    layers = set(map(int, env['STRATA_Q4_VERIFY_CAPTURE_LAYERS'].split(',')))
    q.need({x['meta']['layer'] for x in frames} == layers, 'Missing requested capture layer')
    q.need(not wanted or {x['meta']['T'] for x in frames} == {wanted}, 'Wrong actual capture width')
    return reader.route_report(frames)


def index_hc_capture(directory, results, env):
    reader = module('candidate_hc_capture', HERE / 'hc_capture.py')
    markers = {}
    for row in results:
        for marker in row['capture_markers']:
            path = Path(marker['file'])
            q.need(str(path.parent) == exporter.CAPTURE_ROOT and path.name not in markers, 'HC capture marker path/uniqueness')
            markers[path.name] = (row, marker)
    frames = []
    for path in sorted(directory.iterdir()):
        frame = reader.read_hc_capture(path)
        q.need(path.name in markers, 'HC capture has no request marker')
        row, marker = markers[path.name]
        q.need(all(frame['meta'][key] == marker[key] for key in ('device', 'layer', 'half', 'window', 'pos', 'T', 'apply_mask')),
               'HC metadata differs from ordered request marker')
        frames.append({'path': str(path), 'sha256': q.sha(path), 'meta': frame['meta'],
                       'corpus_index': row['corpus_index'], 'request_sha256': row['request_sha256']})
    q.need(len(frames) == len(markers) > 0, 'HC capture count/marker mismatch')
    wanted = int(env['STRATA_Q4_HC_CAPTURE_T'])
    layers = set(map(int, env['STRATA_Q4_HC_CAPTURE_LAYERS'].split(',')))
    q.need({(x['meta']['layer'], x['meta']['half']) for x in frames} == {(l, h) for l in layers for h in (0, 1)},
           'Missing requested HC layer/half')
    q.need(not wanted or {x['meta']['T'] for x in frames} == {wanted}, 'Wrong actual HC capture width')
    return {'status': 'ACTUAL_HC_REQUEST_BOUND', 'frames': frames, 'width_scope': 'actual captured verifier width'}


def run(a):
    q.clean_environment(os.environ)
    q.need('STRATA_SPEC_DEPTH' not in os.environ, 'Remove ambient depth observer')
    name = os.environ.get('QWEN4_LAB_NAME', '')
    q.need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+', name), 'Current admitted lease name required')
    q.need(re.fullmatch(r'[0-9a-f]{40}', a.source_commit) and re.fullmatch(r'sha256:[0-9a-f]{64}', a.image), 'Source/image pins required')
    binary = p.pinned(a.binary, a.elf_sha256, 'ELF')
    config = p.pinned(a.config, a.config_sha256, 'Runtime config')
    corpus = p.pinned(a.corpus, a.corpus_sha256, 'Corpus')
    cfg, data = json.loads(Path(config).read_text()), json.loads(Path(corpus).read_text())
    validate_corpus(data, a.render_config_sha256)
    args, env = resolve(cfg, a.expected_spec, a.expected_pipeline_windows, a.expected_drafter, a.mode, a.env)
    rows = p.corpus_rows(data, a.screen_cap, a.index)
    if a.mode == 'taps':
        q.need(len(rows) == 1 and len(rows[0]['ids']) <= 8192 and 16 <= rows[0]['effective_cap'] <= 128,
               'Tap diagnostic requires one request, <=8192 prompt tokens and cap16..128')
    mounts = [str(Path(x).absolute()) for x in a.mount]
    q.need(all(Path(x).is_dir() and ':' not in x for x in mounts) and ':' not in binary, 'Explicit safe model bind required')
    out = Path(a.out).absolute()
    q.need(':' not in str(out), 'Unsafe evidence bind path')
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    capture = out / 'capture' if a.mode in ('capture', 'taps', 'hc') else None
    if capture:
        capture.mkdir(mode=0o700)
    owner = uuid.uuid4().hex
    cmd = ['docker', 'run', '--rm', '--init', '-i', '--name', name,
           '--label', 'qwen4.prefill.frontier=owned', '--label', 'qwen4.qualification.owner=' + owner,
           '--pull', 'never', '--network', 'none', '--device=/dev/kfd', '--device=/dev/dri',
           '--group-add=video', '--ipc=host', '--ulimit', 'memlock=-1:-1', '-v', binary + ':/qualified-strata:ro']
    for path in mounts:
        cmd += ['-v', path + ':' + path + ':ro']
    if capture:
        cmd += ['-v', str(capture) + ':' + exporter.CAPTURE_ROOT + ':rw']
    for key, value in sorted(env.items()):
        q.need(re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', key) and '\x00' not in str(value), 'Invalid runtime environment entry')
        cmd += ['-e', key + '=' + str(value)]
    cmd += ['--entrypoint', '/qualified-strata', a.image, '--serve', *args]
    identity = {'schema': 'qwen4-native-candidate-v1', 'scope': 'NATIVE_DIAGNOSTIC', 'mode': a.mode,
                'source_commit': a.source_commit, 'elf_sha256': a.elf_sha256, 'runtime_config_sha256': a.config_sha256,
                'render_config_sha256': a.render_config_sha256, 'corpus_sha256': a.corpus_sha256,
                'image': a.image, 'expected_spec': a.expected_spec, 'expected_pipeline_windows': a.expected_pipeline_windows,
                'expected_drafter': a.expected_drafter, 'cmd': cmd, 'env': env, 'owner': owner,
                'indices': [r['corpus_index'] for r in rows], 'screen_cap': a.screen_cap,
                'tool_sha256': {x: q.sha(HERE / x) for x in ('candidate_driver.py', 'profile_native.py', 'capture_export.py')},
                'qualification_reader_sha256': q.sha(p.QUALIFY), 'http_replay': False, 'ttcr_measured': False,
                'state_hashes_compared': False, 'split_timing_covers_primary_parity_only': a.expected_pipeline_windows == 2}
    if a.mode == 'capture':
        identity['tool_sha256']['capture.py'] = q.sha(HERE / 'capture.py')
    if a.mode == 'taps':
        identity['tool_sha256']['dflash2_tap_fixture.py'] = q.sha(HERE / 'dflash2_tap_fixture.py')
    if a.mode == 'hc':
        identity['tool_sha256']['hc_capture.py'] = q.sha(HERE / 'hc_capture.py')
    q.dump(out / 'identity.private.json', identity)
    summary, results, native, complete = {'status': 'RUNNING', 'identity': identity}, [], None, False
    pw_messages = []
    q.dump(out / 'summary.private.json', summary)
    try:
        native = q.Native(cmd, name, owner, out / 'native.private.log', a.arm_timeout)
        raw_take = native.take
        def watch_startup(until):
            at, line = raw_take(until)
            marker = PW_MARKER.match(line)
            if marker:
                q.need(int(marker[1]) == a.expected_pipeline_windows and int(marker[2]) == 4,
                       'Resolved pipeline runtime differs from expectation')
                pw_messages.append(line.rstrip())
            return at, line
        native.take = watch_startup
        native.ready(a.startup_timeout)
        q.need(native.info.get('spec') == str(a.expected_spec), 'Resolved INFO spec differs')
        if a.expected_pipeline_windows == 2:
            until = time.monotonic() + 15
            while not pw_messages:
                native.take(until)
        q.dump(out / 'info.private.json', native.info)
        with (out / 'requests.private.jsonl').open('w', buffering=1) as stream:
            for source in rows:
                cap, markers = source['effective_cap'], []
                begin = time.monotonic_ns()
                native.send(q.native_request_line(source['ids'], cap, 0, None))
                until = time.monotonic() + a.request_timeout
                def take():
                    at, line = native.take(until)
                    match = (HC_MARKER if a.mode == 'hc' else MARKER).fullmatch(line.rstrip('\r\n'))
                    if match:
                        fields = ('device', 'layer', 'half', 'window', 'pos', 'T', 'apply_mask') if a.mode == 'hc' else ('device', 'layer', 'window', 'pos', 'T', 'groups', 'flags')
                        marker = dict(zip(fields, map(int, match.groups()[:-1])))
                        markers.append(dict(marker, file=match[8]))
                    return at, line
                row = p.receive_profile(take, native.send, source, cap, 'timing' if capture else a.mode, 4, begin)
                row['capture_markers'] = markers
                results.append(row)
                stream.write(json.dumps(row, sort_keys=True) + '\n')
                print(json.dumps({'index': source['corpus_index'], 'mode': a.mode, 'generated': row['generated'],
                                  'tg_ms': row['tg_ms'], 'pp_ms': row['pp_ms'], 'captures': len(markers)}), flush=True)
        if capture:
            kind = 'taps' if a.mode == 'taps' else 'hc' if a.mode == 'hc' else 'moe'
            q.dump(out / 'capture-export.private.json', export_capture(native, capture, binary, a.image, kind))
            if a.mode == 'capture':
                q.dump(out / 'capture-index.private.json', index_capture(capture, results, env))
            elif a.mode == 'hc':
                q.dump(out / 'capture-index.private.json', index_hc_capture(capture, results, env))
            else:
                fixture = module('candidate_dflash2_fixture', HERE / 'dflash2_tap_fixture.py')
                q.dump(out / 'tap-fixture.private.json', fixture.convert(
                    capture / exporter.TAPS_NAME, rows[0]['ids'], results[0]['tokens'], out / 'fixture'))
        complete = True
    except Exception as exc:
        summary.update(status='FAIL', error=str(exc))
        raise
    finally:
        try:
            if native:
                native.close(complete)
                native.p.stdin.close()
        except Exception as exc:
            summary.update(status='FAIL', close_error=str(exc))
            raise
        finally:
            summary.update(metrics=p.summarize(results))
            summary['pipeline_runtime_messages'] = pw_messages
            if complete and summary['status'] != 'FAIL':
                summary['status'] = 'PASS_NATIVE_DIAGNOSTIC'
            q.dump(out / 'summary.private.json', summary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'elf-sha256', 'source-commit', 'config', 'config-sha256',
                'corpus', 'corpus-sha256', 'render-config-sha256', 'out'):
        cli.add_argument('--' + key, required=True)
    cli.add_argument('--expected-spec', required=True, type=int, choices=range(1, 9))
    cli.add_argument('--expected-pipeline-windows', required=True, type=int, choices=(0, 2))
    cli.add_argument('--expected-drafter', required=True, choices=('mtp', 'dflash2', 'none'))
    cli.add_argument('--mode', choices=('clean', 'timing', 'verify', 'capture', 'taps', 'hc'), default='timing')
    cli.add_argument('--env', action='append', default=[])
    cli.add_argument('--mount', required=True, action='append')
    cli.add_argument('--image', default=q.IMAGE)
    cli.add_argument('--screen-cap', type=int)
    cli.add_argument('--index', type=int, action='append')
    cli.add_argument('--startup-timeout', type=int, default=300)
    cli.add_argument('--request-timeout', type=int, default=360)
    cli.add_argument('--arm-timeout', type=int, default=1800)
    a = cli.parse_args()
    q.need(a.screen_cap is None or a.screen_cap > 0, 'Positive screening cap required')
    q.need(min(a.startup_timeout, a.request_timeout, a.arm_timeout) > 0, 'Positive timeouts required')
    os.umask(0o077)
    run(a)


if __name__ == '__main__':
    main()
