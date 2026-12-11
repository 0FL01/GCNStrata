#!/usr/bin/env python3
"""One actual AgentOps request through clean dispatch with ROCprofv3 kernel/copy trace.

Run inside the current admitted owner lease. SDK observation is diagnostic overhead;
this is not a clean speed measurement, HTTP qualification or a production selector.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid
import candidate_driver as c
import trace_loader as l

p, q, HERE = c.p, c.q, Path(__file__).resolve().parent


def no_profiler_injection(env):
    forbidden = {'LD_PRELOAD', 'LD_AUDIT', 'LD_DEBUG', 'HIP_LAUNCH_BLOCKING', 'CUDA_LAUNCH_BLOCKING',
                 'AMD_SERIALIZE_KERNEL', 'AMD_SERIALIZE_COPY', 'HIP_TRACE_API', 'AMD_LOG_LEVEL'}
    q.need(not any(k.startswith(('ROCP', 'ROCTX_', 'HSA_TOOLS')) or k in forbidden for k in env),
           'Remove ambient profiler/serialization controls')


def clock_mapping(groups):
    rows = [x for group in groups for x in group]
    lo, hi = max(x['offset_min_ns'] for x in rows), min(x['offset_max_ns'] for x in rows)
    q.need(lo <= hi, 'BOOTTIME/MONOTONIC mapping changed during request')
    return {'boottime_minus_monotonic_min_ns': lo, 'boottime_minus_monotonic_max_ns': hi,
            'samples': len(rows), 'sdk_timestamp_domain': 'CLOCK_BOOTTIME', 'host_events_domain': 'CLOCK_MONOTONIC'}


def owned(native, image):
    r = subprocess.run(['docker', 'inspect', native.name], capture_output=True, text=True, timeout=15)
    q.need(r.returncode == 0, 'Owned trace container missing')
    value = json.loads(r.stdout)[0]
    labels = value['Config'].get('Labels') or {}
    q.need(value['Name'] == '/' + native.name and labels.get('qwen4.prefill.frontier') == 'owned' and
           labels.get('qwen4.qualification.owner') == native.owner and value['Image'] == image and
           value['State']['Running'] and not value['State']['Paused'], 'Trace owner/image/state differs')
    return value


def snapshot(native, image, out, tag):
    value = owned(native, image)
    argv = ['docker', 'exec', '--user', '0:0', value['Id'], '/usr/bin/python3', '-B', '/trace-loader.py', '--snapshot']
    r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    (out / (tag + '.stderr')).write_text(r.stderr)
    (out / (tag + '.stdout')).write_text(r.stdout)
    q.need(r.returncode == 0 and not r.stderr, 'Owned trace provider snapshot failed')
    result = json.loads(r.stdout)
    q.need(result['status'] == 'NATIVE_PROVIDERS_AND_ENV_VERIFIED' and result['time_namespace'] == l.time_namespace(),
           'Native provider or clock namespace check failed')
    q.dump(out / (tag + '.private.json'), result)
    return result


def run(a):
    q.clean_environment(os.environ)
    no_profiler_injection(os.environ)
    name = os.environ.get('QWEN4_LAB_NAME', '')
    q.need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+', name), 'Current admitted lease name required')
    q.need(re.fullmatch(r'[0-9a-f]{40}', a.source_commit) and re.fullmatch(r'sha256:[0-9a-f]{64}', a.image), 'Source/image pins required')
    binary = p.pinned(a.binary, a.elf_sha256, 'ELF')
    config = p.pinned(a.config, a.config_sha256, 'Runtime config')
    corpus = p.pinned(a.corpus, a.corpus_sha256, 'Corpus')
    manifest_path = p.pinned(a.sdk_manifest, a.sdk_manifest_sha256, 'SDK manifest')
    cfg, data, sdk = (json.loads(Path(x).read_text()) for x in (config, corpus, manifest_path))
    c.validate_corpus(data, a.render_config_sha256)
    args, env = c.resolve(cfg, a.expected_spec, a.expected_pipeline_windows, a.expected_drafter, 'clean', [])
    no_profiler_injection(env)
    q.need(sdk.get('schema') == 'qwen4.native64k.sdk-namespace.v2' and sdk.get('image') == a.image and
           sdk.get('host_runtime_libraries_copied') is False, 'Expected installed SDK closure for this image')
    sdk_root = Path(sdk['root'])
    q.need(sdk_root.is_dir() and sdk_root.resolve() == sdk_root, 'Canonical installed SDK root required')
    source = p.corpus_rows(data, a.cap, [a.index])[0]
    q.need(source['effective_cap'] == a.cap, 'Choose an actual request whose frozen generated count reaches the trace cap')
    mounts = [str(Path(x).resolve(strict=True)) for x in a.mount]
    q.need(all(Path(x).is_dir() for x in mounts), 'Explicit model directories required')
    out = Path(a.out).absolute()
    for path in [binary, str(sdk_root), str(out), str(HERE / 'trace_loader.py'), *mounts]:
        q.need(not any(x in path for x in ':,\n\r\x00'), 'Unsafe bind path')
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    trace = out / 'trace'
    trace.mkdir(mode=0o700)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', LC_ALL='C')
    spec = {'elf_sha256': a.elf_sha256, 'sdk_manifest_sha256': a.sdk_manifest_sha256, 'sdk': sdk,
            'native_argv': ['/qualified-strata', '--serve', *args], 'env': env}
    q.dump(out / 'trace-input.private.json', spec)
    owner = uuid.uuid4().hex
    cmd = ['docker', 'run', '--rm', '--init', '-i', '--name', name,
           '--label', 'qwen4.prefill.frontier=owned', '--label', 'qwen4.qualification.owner=' + owner,
           '--pull', 'never', '--network', 'none', '--device=/dev/kfd', '--device=/dev/dri',
           '--group-add=video', '--ipc=host', '--ulimit', 'memlock=-1:-1',
           '-v', binary + ':/qualified-strata:ro', '-v', str(sdk_root) + ':' + l.SDK + ':ro',
           '-v', str(HERE / 'trace_loader.py') + ':/trace-loader.py:ro',
           '-v', str(out / 'trace-input.private.json') + ':/trace-input.json:ro',
           '-v', str(trace) + ':' + l.OUT + ':rw']
    for path in mounts:
        cmd += ['-v', path + ':' + path + ':ro']
    for key, value in sorted(env.items()):
        q.need(re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', key) and '\x00' not in str(value), 'Invalid native environment')
        cmd += ['-e', key + '=' + str(value)]
    cmd += ['--entrypoint', '/usr/bin/python3', a.image, '-B', '/trace-loader.py', '--launch']
    identity = {'schema': 'qwen4-decode-rocprof-v1', 'scope': 'DIAGNOSTIC_CLEAN_DISPATCH_WITH_SDK_OVERHEAD',
                'source_commit': a.source_commit, 'elf_sha256': a.elf_sha256, 'runtime_config_sha256': a.config_sha256,
                'render_config_sha256': a.render_config_sha256, 'corpus_sha256': a.corpus_sha256,
                'sdk_manifest_sha256': a.sdk_manifest_sha256, 'image': a.image, 'owner': owner, 'cmd': cmd,
                'corpus_index': a.index, 'request_sha256': source['request_sha256'], 'cap': a.cap,
                'tool_sha256': {x: q.sha(HERE / x) for x in ('trace_native.py', 'trace_loader.py', 'candidate_driver.py', 'profile_native.py')},
                'qualification_reader_sha256': q.sha(p.QUALIFY), 'clean_performance_claim': False}
    q.dump(out / 'identity.private.json', identity)
    summary, native, complete, events = {'status': 'RUNNING', 'identity': identity}, None, False, []
    q.dump(out / 'summary.private.json', summary)
    try:
        native = q.Native(cmd, name, owner, out / 'native.private.log', a.arm_timeout)
        take = native.take
        pw_messages = []
        def watch(until):
            at, line = take(until)
            events.append({'at_ns': at, 'line': line.rstrip('\r\n')})
            match = c.PW_MARKER.match(line)
            if match:
                q.need(int(match[1]) == a.expected_pipeline_windows and int(match[2]) == 4, 'PW startup differs')
                pw_messages.append(line.rstrip())
            return at, line
        native.take = watch
        native.ready(a.startup_timeout)
        q.need(native.info.get('spec') == str(a.expected_spec), 'Native INFO spec differs')
        if a.expected_pipeline_windows == 2:
            until = time.monotonic() + 15
            while not pw_messages:
                native.take(until)
        q.dump(out / 'info.private.json', native.info)
        before = snapshot(native, a.image, out, 'before')
        pregen = l.clocks()
        begin = time.monotonic_ns()
        native.send(q.native_request_line(source['ids'], a.cap, 0, None))
        until = time.monotonic() + a.request_timeout
        row = p.receive_profile(lambda: native.take(until), native.send, source, a.cap, 'clean', 4, begin)
        done = time.monotonic_ns()
        postgen = l.clocks()
        q.need(row['generated'] > 1, 'No decode interval captured')
        row.update(host_gen_before_ns=begin, host_done_observed_ns=done)
        q.dump(out / 'request.private.json', row)
        after = snapshot(native, a.image, out, 'after')
        q.need(before['pid'] == after['pid'] and before['providers'] == after['providers'] and
               before['controlled_env'] == after['controlled_env'], 'Native/provider identity changed across GEN')
        q.dump(out / 'clocks.private.json', {'mapping': clock_mapping([pregen, postgen, before['clock_brackets'], after['clock_brackets']]),
               'before_gen': pregen, 'after_gen': postgen, 'container_before': before['clock_brackets'],
               'container_after': after['clock_brackets']})
        complete = True
        summary.update(status='REQUEST_COMPLETE_AWAITING_SDK_FLUSH', row=row)
    except Exception as e:
        summary.update(status='FAIL', error=repr(e))
        raise
    finally:
        if native is not None:
            try:
                native.close(complete)
            except Exception as e:
                summary.update(status='FAIL', close_error=repr(e))
                q.dump(out / 'summary.private.json', summary)
                raise
        q.dump(out / 'native-events.private.json', events)
        q.dump(out / 'summary.private.json', summary)
    try:
        files = [x for x in trace.iterdir() if x.name not in ('loader.private.json', 'loader-commands.private.json')]
        q.need(0 < len(files) <= 16 and all(x.is_file() and not x.is_symlink() for x in files) and
               sum(x.stat().st_size for x in files) <= 512 << 20, 'No bounded regular SDK outputs')
        json_files = [x for x in files if x.suffix == '.json']
        q.need(json_files and all(x.stat().st_size > 0 for x in json_files), 'No JSON trace emitted')
        for x in json_files:
            json.loads(x.read_text())
    except Exception as e:
        summary.update(status='FAIL', trace_error=repr(e))
        q.dump(out / 'summary.private.json', summary)
        raise
    summary.update(status='ONE_REQUEST_AND_RAW_TRACE_CAPTURED_SCHEMA_REVIEW_REQUIRED',
                   trace_files={x.name: {'sha256': q.sha(x), 'bytes': x.stat().st_size} for x in sorted(files)},
                   clean_performance_claim=False, actual_dispatch_names_interpreted=False)
    q.dump(out / 'summary.private.json', summary)
    print(json.dumps({'status': summary['status'], 'generated': row['generated'], 'out': str(out)}, sort_keys=True))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'elf-sha256', 'source-commit', 'config', 'config-sha256', 'corpus', 'corpus-sha256',
                'render-config-sha256', 'sdk-manifest', 'sdk-manifest-sha256', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--mount', action='append', required=True)
    parser.add_argument('--image', default=q.IMAGE)
    parser.add_argument('--expected-spec', type=int, choices=range(1, 9), required=True)
    parser.add_argument('--expected-pipeline-windows', type=int, choices=(0, 2), required=True)
    parser.add_argument('--expected-drafter', choices=('mtp', 'dflash2', 'none'), required=True)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--cap', type=int, choices=range(2, 129), default=128)
    parser.add_argument('--startup-timeout', type=float, default=360)
    parser.add_argument('--request-timeout', type=float, default=360)
    parser.add_argument('--arm-timeout', type=float, default=1200)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
