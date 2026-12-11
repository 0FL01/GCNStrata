#!/usr/bin/env python3
"""Filled 350K capacity appendix for an already pinned cache6 native profile.

No build, deployment or lease action. Real 349000+16 and a safe own-prefix
append execute twice across a complete native process reset. Trace timing is
diagnostic; task quality and whole-state equality belong to separate gates.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import uuid

SCHEMA = 'qwen4.warm-cache-filled-capacity.v1'


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(a):
    path = Path(a.plan)
    if not path.is_absolute() or sha(path) != a.plan_sha256:
        raise RuntimeError('Capacity plan pin differs')
    plan = load(path)
    row = plan['state_driver']
    if sha(row['path']) != row['sha256']:
        raise RuntimeError('Preserved warm state driver changed')
    spec = importlib.util.spec_from_file_location('capacity_pinned_warm_support', row['path'])
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    W.need(plan['schema'] == SCHEMA and plan['production_actions'] is False and
           plan['capacity'] == {'cold_prompt_tokens':349000, 'cold_output_tokens':16,
                               'append_output_tokens':16, 'max_context':350000}, 'Capacity gate scope differs')
    state_plan = load(W.pin(plan['state_plan']))
    Q, binary, args, env, _, mounts = W.support(state_plan)
    Q.q.clean_environment(os.environ)
    fixture = load(W.pin(plan['fixtures']))['349000']
    ids = fixture['ids']
    W.need(len(ids) == 349000 and Q.q.ids_sha(ids) == fixture.get('input_sha256', fixture.get('sha256')),
           'Original actual 349000-token capacity fixture changed')
    W.need(Q.c.option(args, '--max-context') == '350000', 'Capacity runtime context differs')
    if a.check_only:
        print(json.dumps({'status':'WARM_CAPACITY_CPU_ADMISSION_PASS','plan_sha256':a.plan_sha256,
                          'actual_prompt_tokens':len(ids),'gpu_execution':False},sort_keys=True))
        return
    Q.inherited_locks(state_plan['locks'])
    name = os.environ.get('QWEN4_LAB_NAME', '')
    W.need(re.fullmatch(r'qwen4-prefill-frontier-[A-Za-z0-9_.-]+', name), 'Admitted sole campaign lease required')
    out = Path(a.out).absolute()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    summary = {'status':'RUNNING','plan':plan,'plan_sha256':a.plan_sha256,'driver_sha256':sha(__file__),
               'warm_profile':state_plan['profile'],'cache_policy':state_plan['cache_policy'],
               'diagnostic_trace':True,'clean_performance_claim':False,'state_hash_equality_claim':False,
               'task_quality_qualified':False,'production_selected':False,'arms':[]}
    reference = None
    def interrupted(sig, _):
        raise KeyboardInterrupt('campaign signal ' + str(sig))
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        for arm in ('first', 'fresh-replay'):
            root = out / arm
            root.mkdir(mode=0o700)
            resolved_env = dict(env, STRATA_TRACE='1')
            owner = uuid.uuid4().hex
            cmd = Q.command(name, owner, state_plan['image'], binary, args, resolved_env, mounts, [])
            W.dump(root / 'resolved.private.json', {'args':args,'env':resolved_env,'cmd':cmd,
                   'profile':state_plan['profile'],'same_existing_elf':True})
            native, complete, rows = None, False, []
            try:
                native = Q.q.Native(cmd, name, owner, root / 'native.private.log', a.arm_timeout)
                native.ready(a.startup_timeout)
                W.need(native.info.get('spec') == '8', 'Actual DFlash verifier capacity differs')
                W.dump(root / 'info.private.json', native.info)
                cold = native.request(ids, 16, 1, None, 'capacity/349000', False, a.request_timeout)
                rows.append(cold)
                W.need((cold['read_n'],cold['reused'],cold['generated']) == (349000,0,16),
                       'Actual cold 349000+16 capacity work incomplete')
                appended = ids + cold['tokens']
                W.need(len(appended) + 16 <= 350000, 'Warm append would exceed actual context capacity')
                warm = native.request(appended, 16, 1, None, 'capacity/own-append', False, a.request_timeout)
                rows.append(warm)
                W.need((warm['prompt'],warm['reused'],warm['read_n'],warm['generated']) == (349016,349015,1,16),
                       'Filled cache did not reuse its complete compatible live prefix')
                for result in rows:
                    W.need(int(result['tail']['experts_streamed']) == 0, 'Capacity lost full expert residency')
                if reference is not None:
                    for previous, result in zip(reference, rows, strict=True):
                        for key in ('input_sha256','tokens','finish','prompt','reused','read_n','generated'):
                            W.need(previous[key] == result[key], 'Own filled-capacity replay differs: ' + key)
                        W.need([int(x[0]) for x in previous['progress']] == [int(x[0]) for x in result['progress']],
                               'Own filled-capacity replay changed prefill boundaries')
                complete = True
            finally:
                W.dump(root / 'result.private.json', {'complete':complete,'rows':rows})
                if native is not None:
                    native.close(complete)
            log = (root / 'native.private.log').read_text()
            W.need('ERR ' not in log and 'FATAL ' not in log, 'Native capacity error in retained log')
            banks = None
            if state_plan['profile']['numerical_profile'] == 'qsa-output':
                dot = Q.numerical_policy.resolved_implementation(resolved_env)
                banks = Q.numerical_policy.bank_witness(log, dot)
                Q.numerical_policy.runtime_witness(log, dot)
            reference = rows
            summary['arms'].append({'arm':arm,'rows':rows,'numerical_banks':banks,
                 'native_log_sha256':sha(root/'native.private.log'),'native_zero_exit':True,
                 'no_expert_streaming':True,'no_host_parking':True})
            W.dump(out / 'summary.private.json', summary)
        W.need(sha(binary) == state_plan['profile']['binary']['sha256'], 'Existing capacity ELF changed')
        summary.update(status='WARM_FILLED_CAPACITY_OWN_REPLAY_PASS',own_replay_equal=True,
                       actual_filled_prompt_tokens=349000,actual_appended_prompt_tokens=349016)
    except BaseException as error:
        summary.update(status='FAIL',error=repr(error))
        raise
    finally:
        W.dump(out / 'summary.private.json', summary)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--startup-timeout',type=float,default=240)
    parser.add_argument('--request-timeout',type=float,default=600)
    parser.add_argument('--arm-timeout',type=float,default=840)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
