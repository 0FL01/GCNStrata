#!/usr/bin/env python3
"""Cold native diagnostics on rendered AgentOps IDs; run only inside the admitted lease.

This does not acquire a lease, select a profile, render requests or qualify HTTP/TTCR.
It reuses the established whole-line stdout/stderr reader and DONE accounting.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
QUALIFY = ROOT / 'bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py'
spec = importlib.util.spec_from_file_location('decode_native_qualification', QUALIFY)
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

MODE_ENV = {
    'clean': {},
    'timing': {'STRATA_DECODE_TIMING': '1', 'STRATA_SPLIT_TIMING': '1', 'STRATA_SPEC_DEPTH': '1'},
    'verify': {'STRATA_DECODE_TIMING': '1', 'STRATA_SPLIT_TIMING': '1',
               'STRATA_SPEC_DEPTH': '1', 'STRATA_VERIFY_PROFILE': '1'},
}
TIMING_PREFIX = 'strata decode timing: '
DEPTH_PREFIX = 'strata serve: spec depth: accepted/tested '
TIMING_RE = re.compile(
    r'^strata decode timing: (\d+) windows, avg T ([0-9.]+), ([0-9.]+) tokens/window, '
    r'([0-9.]+) ms/window = verify ([0-9.]+) \(GPU-reach wait ([0-9.]+) \+ '
    r'per-layer host ([0-9.]+) \[plan ([0-9.]+) actq ([0-9.]+) jobs ([0-9.]+) '
    r'CPU ([0-9.]+)\] \+ stage ([0-9.]+)\) \+ commit/emit ([0-9.]+) \+ draft ([0-9.]+);')
TIMING_KEYS = ('avg_T', 'tokens_per_window_printed', 'ms_per_window_printed', 'verify_ms',
               'gpu_reach_wait_ms', 'layer_host_ms', 'plan_ms', 'activation_quant_ms',
               'jobs_ms', 'cpu_ms', 'staging_ms', 'commit_emit_ms', 'draft_ms')
SPLIT_RE = re.compile(
    r'^strata serve: stage (\d+): (\d+) windows; per window: wait for the GPU ([0-9.]+) ms, '
    r'pool \+ plan ([0-9.]+) ms, host staging ([0-9.]+) ms, commit ([0-9.]+) ms$')
GPU_RE = re.compile(r'^strata decode GPU stages(?:, stage (\d+))? \(ms/window\):'
                    r' GDN layers:(.*?) \| QSA layers:(.*?) \| total ([0-9.]+) ms/window over (\d+) windows$')
OPERATORS = ('-', 'hc-read0', 'q8+qkv/q-idx gemv', 'conv', 'ab', 'z', 'rec', 'q8+kv-idx',
             'k/v+norm-rope', 'kv+idx append', 'q+q-idx', 'scores+topk', 'kv-resolve',
             'attention', 'gate', 'out-proj', 'router+plan+bell', 'shared+quant', 'waitA',
             'VRAM hits', 'waitB', 'PCIe grp', 'waitCPU', 'copy+combine', '(gap)', 'head',
             'hc0 norm', 'hc0 down', 'hc0 up', 'hc1 norm', 'hc1 down', 'hc1 up')
OP_RE = re.compile(r'\s+(' + '|'.join(re.escape(x) for x in sorted(OPERATORS, key=len, reverse=True))
                   + r') ([0-9.]+)')


def finite(value):
    out = float(value)
    q.need(math.isfinite(out) and out >= 0, 'Non-finite or negative native measurement')
    return out


def operators(text):
    out, end = {}, 0
    for match in OP_RE.finditer(text):
        q.need(not text[end:match.start()].strip(), 'Unparsed GPU profile operator')
        key, value = match.groups()
        q.need(key not in out, 'Repeated GPU profile operator')
        out[key] = finite(value)
        end = match.end()
    q.need(not text[end:].strip(), 'Unparsed GPU profile suffix')
    return out


class Diagnostics:
    def __init__(self):
        self.raw, self.timing, self.depth, self.split, self.gpu = [], None, None, {}, {}

    def observe(self, line):
        line = line.rstrip('\r\n')
        q.need(not line.startswith(('ERR', 'FATAL', 'SERR')), line)
        if line.startswith(('strata decode ', 'strata dflash2:', DEPTH_PREFIX, 'strata serve: stage ')):
            self.raw.append(line)
        if line.startswith(TIMING_PREFIX):
            match = TIMING_RE.match(line)
            q.need(match is not None and self.timing is None, 'Malformed/repeated decode timing')
            self.timing = dict(zip(TIMING_KEYS, map(finite, match.groups()[1:])), windows=int(match[1]))
            q.need(self.timing['windows'] > 0, 'Empty decode timing window count')
        elif line.startswith(DEPTH_PREFIX):
            pairs = re.fullmatch(r'\d+/\d+(?: \d+/\d+){4}', line[len(DEPTH_PREFIX):])
            q.need(pairs is not None and self.depth is None, 'Malformed/repeated spec depth barrier')
            self.depth = []
            for value in line[len(DEPTH_PREFIX):].split():
                accepted, tested = map(int, value.split('/'))
                q.need(0 <= accepted <= tested, 'Invalid depth counters')
                self.depth.append({'accepted': accepted, 'tested': tested})
        elif line.startswith('strata serve: stage '):
            match = SPLIT_RE.fullmatch(line)
            q.need(match is not None, 'Malformed split timing')
            stage = int(match[1])
            q.need(stage not in self.split, 'Repeated split timing')
            self.split[stage] = dict(zip(('gpu_wait_ms', 'pool_plan_ms', 'staging_ms', 'commit_ms'),
                                       map(finite, match.groups()[2:])), cumulative_windows=int(match[2]))
        elif line.startswith('strata decode GPU stages'):
            match = GPU_RE.fullmatch(line)
            q.need(match is not None, 'Malformed GPU stage profile')
            stage = int(match[1] or 0)
            q.need(stage not in self.gpu, 'Repeated GPU stage profile')
            self.gpu[stage] = {'GDN': operators(match[2]), 'QSA': operators(match[3]),
                               'reported_total_ms_per_window': finite(match[4]), 'windows': int(match[5])}

    def finish(self, row, mode, stages):
        if mode == 'clean':
            q.need(self.timing is None and self.depth is None and not self.split and not self.gpu,
                   'Unexpected observer output in clean arm')
        else:
            q.need(self.depth is not None, 'Missing trailing spec-depth barrier')
            q.need(set(self.split) == set(range(stages)), 'Missing/extra split stage')
            q.need(row['generated'] <= 1 or self.timing is not None, 'Missing actual decode-window count')
            if self.timing is not None:
                self.timing['tokens_per_window_actual'] = row['generated'] / self.timing['windows']
                self.timing['ms_per_window_from_DONE'] = row['tg_ms'] / self.timing['windows']
            if mode == 'verify' and self.timing is not None:
                q.need(set(self.gpu) == set(range(stages)), 'Missing/extra verifier GPU stage')
            elif mode != 'verify':
                q.need(not self.gpu, 'Verifier observer appeared outside verify arm')
        return {'raw': self.raw, 'timing': self.timing, 'conditional_depth_first_five': self.depth,
                'split_cumulative': self.split, 'gpu_stages': self.gpu}


def receive_profile(take, send, source, cap, mode, stages=4, started=None):
    """Drain DONE+summary and then the *later* ordered stderr depth marker.

    That marker can also arrive before DONE because stdout/stderr are independent.
    The inherited reader assembles whole lines before merging the two streams.
    """
    diag = Diagnostics()
    def observed_take():
        at, line = take()
        diag.observe(line)
        return at, line
    row = q.receive(observed_take, send, source['ids'], cap, source['case'], False, started=started)
    if mode != 'clean':
        while diag.depth is None:
            _, line = observed_take()
            q.need(not line.startswith(('T ', 'DONE ', 'INFO ', 'READY ', 'PP ', 'RESUME ')),
                   'Protocol frame after request completion while waiting for depth')
    q.need(0 <= row['generated'] <= cap, 'Actual generated count exceeds request cap')
    q.need(row['reused'] == 0, 'Cold native diagnostic unexpectedly reused a prompt')
    q.need(row['finish'] != 'length' or row['generated'] == cap, 'Length finish before cap')
    finite(row['pp_ms'])
    finite(row['tg_ms'])
    row.update(diagnostics=diag.finish(row, mode, stages), request_sha256=source['request_sha256'],
               corpus_index=source['corpus_index'], frozen_generated_cap=source['frozen_generated_cap'],
               original_request_cap=source['cap'])
    return row


def corpus_rows(corpus, screen_cap, indices):
    q.need(isinstance(corpus, dict) and isinstance(corpus.get('rows'), list) and corpus['rows'], 'Expected nonempty corpus rows')
    selected = set(indices) if indices else set(range(len(corpus['rows'])))
    q.need(selected <= set(range(len(corpus['rows']))), 'Corpus index out of range')
    out = []
    for index, value in enumerate(corpus['rows']):
        if index not in selected:
            continue
        q.need(isinstance(value, dict) and isinstance(value.get('ids'), list) and value['ids'], 'Expected rendered token IDs')
        token_sha = q.ids_sha(value['ids'])
        for key in ('input_sha256', 'token_ids_sha256'):
            q.need(key not in value or value[key] == token_sha, 'Input token identity mismatch')
        q.need(isinstance(value.get('cap'), int) and not isinstance(value['cap'], bool) and value['cap'] > 0, 'Invalid frozen output cap')
        q.need(re.fullmatch(r'[0-9a-f]{64}', value.get('request_sha256', '')), 'Expected frozen request SHA-256')
        observed = value.get('expected_observation', {}).get('engine_generated', value['cap'])
        q.need(isinstance(observed, int) and not isinstance(observed, bool) and 0 < observed <= value['cap'],
               'Invalid frozen actual generated count')
        cap = min(observed, screen_cap) if screen_cap else observed
        q.need(len(value['ids']) + cap <= 350000, 'Request exceeds qualified context')
        out.append(dict(value, corpus_index=index, case='agentops/' + str(index),
                        frozen_generated_cap=observed, effective_cap=cap))
    return out


def summarize(rows):
    out = {'requests': len(rows), 'generated': sum(r['generated'] for r in rows),
           'read_n': sum(r['read_n'] for r in rows), 'accepted': sum(r['accept'] for r in rows),
           'offered': sum(r['offered'] for r in rows), 'tg_ms': sum(r['tg_ms'] for r in rows),
           'pp_ms': sum(r['pp_ms'] for r in rows), 'wall_ms': sum(r['wall_ms'] for r in rows)}
    out['pooled_tg_tps'] = 1000 * out['generated'] / out['tg_ms'] if out['tg_ms'] else None
    out['pooled_pp_tps'] = 1000 * out['read_n'] / out['pp_ms'] if out['pp_ms'] else None
    timings = [r['diagnostics']['timing'] for r in rows if r['diagnostics']['timing'] is not None]
    if timings:
        windows = sum(r['windows'] for r in timings)
        out['instrumented_windows'] = windows
        out['timing_requests'] = len(timings)
        out['weighted_ms_per_window'] = {key: sum(r[key] * r['windows'] for r in timings) / windows
                                         for key in TIMING_KEYS if key.endswith('_ms')}
        out['tokens_per_instrumented_window'] = sum(r['generated'] for r in rows if r['diagnostics']['timing']) / windows
    return out


def compare(reference, candidate):
    q.need(len(reference) == len(candidate), 'Unmatched profiling arms')
    keys = ('case', 'input_sha256', 'request_sha256', 'cap', 'tokens', 'finish', 'prompt',
            'reused', 'read_n', 'accept', 'offered')
    for a, b in zip(reference, candidate):
        for key in keys:
            q.need(a[key] == b[key], a['case'] + ': profiling trajectory mismatch in ' + key)
    return {'matched_requests': len(reference), 'output_ids_and_spec_counters_equal': True,
            'committed_state_compared': False}


def pinned(path, expected, label):
    q.need(re.fullmatch(r'[0-9a-f]{64}', expected) and q.sha(path) == expected, label + ' SHA-256 mismatch')
    return str(Path(path).resolve())


def run(a):
    q.clean_environment(os.environ)
    q.need('STRATA_SPEC_DEPTH' not in os.environ, 'Remove inherited STRATA_SPEC_DEPTH')
    name = os.environ.get('QWEN4_LAB_NAME', '')
    q.need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+', name),
           'Run inside the current admitted lease with its QWEN4_LAB_NAME')
    q.need(re.fullmatch(r'[0-9a-f]{40}', a.source_commit), 'Full source commit required')
    q.need(re.fullmatch(r'sha256:[0-9a-f]{64}', a.image), 'Pinned GPU runtime image required')
    binary = pinned(a.binary, a.elf_sha256, 'ELF')
    config = pinned(a.config, a.config_sha256, 'Config')
    corpus = pinned(a.corpus, a.corpus_sha256, 'Corpus')
    cfg = json.loads(Path(config).read_text())
    q.need(isinstance(cfg.get('args'), list) and all(isinstance(x, str) for x in cfg['args']), 'Invalid native args')
    for key in ('--prompt-cache', '--adapt-every', '--pipeline-windows'):
        q.need(cfg['args'].count(key) == 1 and cfg['args'].index(key) + 1 < len(cfg['args']) and
               cfg['args'][cfg['args'].index(key) + 1] == '0', 'This diagnostic requires explicit ' + key + ' 0')
    q.need(isinstance(cfg.get('env', {}), dict), 'Invalid profile environment')
    env = dict(cfg.get('env', {}))
    q.clean_environment(env)
    q.need('STRATA_SPEC_DEPTH' not in env, 'Base config contains a depth observer')
    q.need(all(re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', k) and '\x00' not in str(v) for k, v in env.items()), 'Invalid environment entry')
    q.need(env.get('ROCR_VISIBLE_DEVICES', '0,1,2,3') == '0,1,2,3', 'Unexpected GPU visibility')
    env['ROCR_VISIBLE_DEVICES'] = '0,1,2,3'
    mounts = []
    for value in a.mount:
        path = Path(value).absolute()
        q.need(path.is_dir() and ':' not in str(path), 'Expected explicit model directory')
        mounts.append(str(path))
    q.need(':' not in binary, 'Unsafe executable bind path')
    corpus_data = json.loads(Path(corpus).read_text())
    q.need(corpus_data.get('config_sha256', a.config_sha256) == a.config_sha256,
           'Rendered corpus/config binding differs')
    sampling = corpus_data.get('sampling', {})
    for key, value in {'temperature': 0, 'top_k': 1, 'top_p': 1, 'seed': 1234,
                       'min_p': 0, 'repetition_penalty': 1, 'frequency_penalty': 0,
                       'presence_penalty': 0}.items():
        q.need(sampling.get(key, value) == value, 'Unsupported corpus sampling: ' + key)
    rows = corpus_rows(corpus_data, a.screen_cap, a.index)
    modes = a.mode or ['clean', 'timing', 'verify']
    q.need(len(modes) == len(set(modes)), 'Repeated profiling mode')
    out = Path(a.out).absolute()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    identity = {'schema': 'qwen4-native-decode-profile-v1', 'scope': 'NATIVE_DIAGNOSTIC',
                'binary': binary, 'elf_sha256': a.elf_sha256, 'source_commit': a.source_commit,
                'config': config, 'config_sha256': a.config_sha256,
                'corpus': corpus, 'corpus_sha256': a.corpus_sha256, 'image': a.image,
                'driver_sha256': q.sha(__file__), 'qualification_reader_sha256': q.sha(QUALIFY),
                'modes': modes, 'corpus_indices': [r['corpus_index'] for r in rows], 'screen_cap': a.screen_cap,
                'sampling': {'temperature': 0, 'top_k': 1, 'top_p': 1, 'seed': 1234,
                             'min_p': 0, 'penalty_repeat': 1, 'penalty_freq': 0, 'penalty_present': 0},
                'ckpt': 0, 'per_request_pipe': None, 'state_hashes': False, 'ttcr_measured': False,
                'verify_profile_disables_fast_paths': True, 'split_timing_is_process_cumulative': True,
                'commit_timing_disabled': 'Static cross-device event-pair observer needs repair before use'}
    q.dump(out / 'identity.private.json', identity)
    summary, reference = {'status': 'RUNNING', 'identity': identity, 'arms': []}, None
    q.dump(out / 'summary.private.json', summary)
    try:
        for mode in modes:
            arm = out / mode
            arm.mkdir(mode=0o700)
            owner = uuid.uuid4().hex
            arm_env = dict(env, **MODE_ENV[mode])
            cmd = ['docker', 'run', '--rm', '--init', '-i', '--name', name,
                   '--label', 'qwen4.prefill.frontier=owned', '--label', 'qwen4.qualification.owner=' + owner,
                   '--pull', 'never', '--network', 'none', '--device=/dev/kfd', '--device=/dev/dri',
                   '--group-add=video', '--ipc=host', '--ulimit', 'memlock=-1:-1',
                   '-v', binary + ':/qualified-strata:ro']
            for path in mounts:
                cmd.extend(('-v', path + ':' + path + ':ro'))
            for key, value in sorted(arm_env.items()):
                cmd.extend(('-e', key + '=' + str(value)))
            cmd.extend(('--entrypoint', '/qualified-strata', a.image, '--serve', *cfg['args']))
            q.dump(arm / 'resolved.private.json', {'cmd': cmd, 'owner': owner, 'env': arm_env})
            native = q.Native(cmd, name, owner, arm / 'native.private.log', a.arm_timeout)
            results, complete = [], False
            try:
                native.ready(a.startup_timeout)
                q.dump(arm / 'info.private.json', native.info)
                with (arm / 'requests.private.jsonl').open('w', buffering=1) as stream:
                    for source in rows:
                        cap = source['effective_cap']
                        begin = time.monotonic_ns()
                        native.send(q.native_request_line(source['ids'], cap, 0, None))
                        until = time.monotonic() + a.request_timeout
                        row = receive_profile(lambda: native.take(until), native.send, source, cap,
                                              mode, int(native.info['prefill_stages']), begin)
                        results.append(row)
                        stream.write(json.dumps(row, sort_keys=True) + '\n')
                        print(json.dumps({'mode': mode, 'corpus_index': source['corpus_index'],
                                          'generated': row['generated'], 'tg_ms': row['tg_ms'],
                                          'pp_ms': row['pp_ms'], 'finish': row['finish']}), flush=True)
                complete = True
            finally:
                native.close(complete)
                if native.p.stdin:
                    native.p.stdin.close()
            arm_summary = dict(summarize(results), mode=mode)
            if reference is not None:
                arm_summary['parity'] = compare(reference, results)
            else:
                reference = results
            q.dump(arm / 'summary.private.json', arm_summary)
            summary['arms'].append(arm_summary)
            q.dump(out / 'summary.private.json', summary)
        summary['status'] = 'PASS_NATIVE_DIAGNOSTIC'
    except Exception as exc:
        summary.update(status='FAIL', error=str(exc))
        raise
    finally:
        q.dump(out / 'summary.private.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'elf-sha256', 'source-commit', 'config', 'config-sha256',
                'corpus', 'corpus-sha256', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--image', default=q.IMAGE)
    parser.add_argument('--mount', action='append', required=True)
    parser.add_argument('--mode', action='append', choices=sorted(MODE_ENV))
    parser.add_argument('--screen-cap', type=int)
    parser.add_argument('--index', type=int, action='append')
    parser.add_argument('--startup-timeout', type=int, default=300)
    parser.add_argument('--request-timeout', type=int, default=360)
    parser.add_argument('--arm-timeout', type=int, default=1800)
    args = parser.parse_args()
    q.need(args.screen_cap is None or args.screen_cap > 0, 'Screen cap must be positive')
    q.need(min(args.startup_timeout, args.request_timeout, args.arm_timeout) > 0, 'Timeouts must be positive')
    os.umask(0o077)
    run(args)


if __name__ == '__main__':
    main()
