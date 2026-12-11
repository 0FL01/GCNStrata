#!/usr/bin/env python3
"""CPU-stage, or run one inherited Phase coefficient component screen."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys


MATH = 'qwen4-expert-affine-w4a4-phase-coeff16-rne-v1'
R11_SHA = 'f0b2391fca7afd17c7ff8e8409f70f0d159d7f9b3c47956e995573e0f9c615b0'
NAMES = {'narrow': '071-phase-coeff16-narrow', 'prefill': '072-phase-coeff16-prefill'}
LIMITS = {'narrow': 240, 'prefill': 1050}


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    path = Path(path)
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), f'Noncanonical pin: {path}')
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(path, expected):
    need(sha(path) == expected, f'Changed immutable input: {path}')
    return Path(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with path.open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
    path.chmod(0o400)
    return sha(path)


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def analyze(text, mode):
    rows = [json.loads(x) for x in text.splitlines() if x.startswith('{')]
    widths = [2, 3] if mode == 'narrow' else [512]
    iters = 80 if mode == 'narrow' else 8
    need(len(rows) == 4 * len(widths) + 1, 'Wrong output ledger row count')
    data = []
    for ordinal, width in enumerate(widths):
        start = ordinal * 4
        timing, case = rows[start:start+3], rows[start+3]
        qa = []
        for i, t in enumerate(timing):
            need(t['kind'] == 'timing' and t['T'] == width and t['round'] == i and t['iterations'] == iters and
                 t['order'] == 'fp32,fp16,fp16,fp32' and len(t['ms']) == 4 and
                 all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in t['ms']), 'Malformed matched ABBA timing')
            a, b, c, d = t['ms']
            qa.append((b+c)/(a+d))
        bulk = mode == 'prefill'
        need(case['kind'] == 'case' and case['T'] == width and case['layer'] == 10 and
             case['capture_T'] == (512 if bulk else 2) and case['entries'] == width * 8 and
             case['dataflow'] == ('g32-bulk4' if bulk else 'g16-narrow') and
             case['resident_experts'] == (198 if bulk else 12) and
             case['synthetic_common_combine'] is bulk and
             all(case[k] is True for k in ('oracle_both_arms', 'readback_both_banks', 'guards', 'graph_reset')) and
             all(type(case[k]) in (int,float) and math.isfinite(case[k]) and case[k] > 0 for k in ('changed_words','nrmse','max_abs')),
             'Component capture/oracle/graph/readback evidence differs')
        data.append({'T': width, 'candidate_to_control_ratios': qa, 'median_ratio': sorted(qa)[1],
                     'replicated_sub5pct_regression_screen': max(qa) <= 1.05, 'fixture': case})
    end = rows[-1]
    # Each arm is checked independently in the initial and changed-input runs;
    # the narrow arm additionally has its spare-capacity run.
    checked_entries = sum(widths) * 8 * (6 if mode == 'narrow' else 4)
    checked_outputs = sum(widths) * 2048 * (6 if mode == 'narrow' else 4)
    need(end['status'] == 'PASS_COEFF16_COMPONENT' and end['math'] == MATH and
         end['old_expert_bytes'] == 2359296 and end['new_expert_bytes'] == 1966080 and
         end['cpu_gu_words'] == checked_entries * 1024 and end['cpu_down_words'] == checked_entries * 2048 and
         end['cpu_combine_words'] == checked_outputs and end['cpu_a4_image_bytes'] > 0 and
         all(end[k] is False for k in ('runtime_changed','quality_qualified','capacity_qualified')),
         'Missing independent complete operator comparisons')
    return data


def stage(a):
    c = Path(a.campaign).resolve(strict=True)
    d = Path(a.build_receipt).resolve(strict=True).parent
    here = Path(__file__).resolve()
    out = Path(a.out).resolve()
    need(out.parent == d and not out.exists() and c.parent == d.parent, 'Private fresh output and explicit adjacent campaign required')
    b = read(check(a.build_receipt, a.build_receipt_sha256))
    need(b['status'] == 'PASS_COEFF16_CPU_ONLY' and b['math'] == MATH and b['gpu_execution'] is False and
         b['runtime_changed'] is False and b['source_files'][str(here.relative_to(d/'source'))] == sha(here), 'Wrong build/source identity')
    lease = read(check(c/'lease-plan.private.json', a.lease_sha))
    binding = read(check(c/'binding.private.json', a.binding_sha))
    need(lease['base'] == str(c) and lease['identity'] == binding['identity'] and
         lease['identity']['source_commit'] == 'e12e899feb9d40353267c149f2876946aa184e56', 'Expected selected e12 lease binding')
    r11_path = d.parent/'w4a4-g16-aac7269-r11-v1/plan.private.json'
    r11 = read(check(r11_path, R11_SHA))
    core = [here, Path(a.build_receipt), Path(b['elf']), c/'lease-plan.private.json', c/'binding.private.json',
            c/'campaign_resources.py', c/'campaign_worker.py', c/'lease.sh', r11_path]
    pins = {str(f): sha(f) for f in core}
    need(pins[b['elf']] == b['elf_sha256'], 'Build ELF changed')
    for mode, name in NAMES.items():
        need(not (c/'jobs'/f'{name}.json').exists() and not (c/name).exists(), 'Job name already used')
    sys.path.insert(0,str(c))
    worker = module(c/'campaign_worker.py')
    out.mkdir(mode=0o700)
    jobs = {}
    for mode, name in NAMES.items():
        f = r11['fixtures']['narrow' if mode == 'narrow' else 'actual_prefill']
        paths = {k: f[k] for k in ('bank','capture','manifest')}
        local_pins = dict(pins, **{v: r11['pins'][v] for v in paths.values()})
        p = {'mode': mode, 'job': name, 'campaign': str(c), 'selected': lease['identity'], 'lease_sha': a.lease_sha,
             'binding_sha': a.binding_sha, 'timing_primary': 'complete_op_native_same_elf_ABBA',
             'source_commit': b['source_commit'], 'elf': b['elf'], 'elf_sha256': b['elf_sha256'],
             'target_path': r11['fixtures']['narrow']['manifest_value']['model_path'],
             'paths': paths, 'pins': local_pins}
        plan = out/f'{name}.plan.private.json'
        ph = write(plan,p)
        argv = [sys.executable,'-B',str(here),'run','--plan',str(plan),'--plan-sha',ph]
        r = subprocess.run(argv+['--check-only'],check=True,capture_output=True,timeout=300)
        need(json.loads(r.stdout)['status'] == 'PASS_CPU_ADMISSION', 'Expected read-only admission')
        job = out/f'{name}.json'
        deps = ['001-target-pin'] if mode == 'narrow' else ['001-target-pin', NAMES['narrow']]
        jobs[job.name] = write(job, {'argv':argv,'cwd':str(c),'resources':{'gpus':[0,1,2,3],'exclusive':True},
                              'depends_on':deps,'timeout_seconds':LIMITS[mode], 'pins':dict(local_pins, **{str(plan):ph})})
        need(worker.parse_job(job,c)['job_sha256'] == jobs[job.name], 'Invalid worker job packet')
    rc = {'status':'STAGED_CPU_ONLY_NO_ENQUEUE','jobs':jobs,'runtime_changed':False,'quality_qualified':False}
    write(out/'staged.private.json',rc)
    print(json.dumps(rc, sort_keys=True))


def terminal(c, name):
    job = c/'jobs'/f'{name}.json'
    r = read(job.with_suffix('.result.json'))
    need(r['job_sha256'] == sha(job) and r['returncode'] == 0 and r['timed_out'] is False and
         r['cleanup_error'] is None, f'Unclosed same-campaign dependency {name}')
    return sha(job)


def run(a):
    p = read(check(a.plan,a.plan_sha))
    need(p['job'] == NAMES[p['mode']] and p['elf_sha256'] == p['pins'][p['elf']], 'Manifest/job binding differs')
    for path, digest in p['pins'].items():
        check(path,digest)
    if a.check_only:
        print(json.dumps({'status':'PASS_CPU_ADMISSION','mode':p['mode'],'gpu_execution':False}))
        return
    c = Path(p['campaign'])
    r = module(c/'campaign_resources.py')
    lease = lambda: r.validate_lease(c,c/'lease-plan.private.json',p['lease_sha'])
    owner = lease()
    need(owner['binding_sha256'] == p['binding_sha'], 'Unexpected installed binding')
    reg = r.read_registry(c)['jobs']
    j = c/'jobs'/f'{p["job"]}.json'
    need(len(reg) == 1 and reg[0]['job'] == os.environ.get('QWEN4_CAMPAIGN_JOB') == p['job'] and
         reg[0]['job_sha256'] == sha(j) and a.plan_sha in read(j)['argv'] and
         reg[0]['resources'] == {'gpus':[0,1,2,3],'exclusive':True,'labels':[]} and
         os.environ.get('ROCR_VISIBLE_DEVICES') == '0,1,2,3' and
         r.is_descendant(os.getpid(),reg[0]['pid'],reg[0]['start_ticks']), 'Exclusive job binding is required')
    target_job = terminal(c,'001-target-pin')
    target = read(c/'target-sha256.private.json')
    fields={'device':'st_dev','inode':'st_ino','bytes':'st_size','mtime_ns':'st_mtime_ns','ctime_ns':'st_ctime_ns'}
    def fingerprint():
        st = Path(target['path']).stat()
        return {k:getattr(st,v) for k,v in fields.items()}
    initial = fingerprint()
    need(target['status'] == 'FULL_TARGET_SHA256_PINNED' and target['lease_name'] == owner['owner'] and
         target['lease_plan_sha256'] == p['lease_sha'] and target['lease_binding_sha256'] == p['binding_sha'] and
         target['path'] == p['target_path'] and all(target[k] == v for k,v in initial.items()), 'Fresh target pin unproved')
    mode = p['mode']
    if mode == 'prefill':
        ph = terminal(c,NAMES['narrow']); prior = read(c/NAMES['narrow']/'receipt.private.json')
        need(prior['status'] == 'PASS_COMPONENT_MEASURED' and prior['owner'] == owner and
             prior['elf_sha256'] == p['elf_sha256'] and prior['job_sha256'] == ph and prior['target_job_sha256'] == target_job and
             prior['kfd_after']['status'] == 'OWN_DEVICES_EMPTY', 'Fresh narrow predecessor required')
        check(c/NAMES['narrow']/'probe.private.log', prior['log_sha256'])
    r.campaign_kfd([0,1,2,3], timeout=30)
    out = c/p['job']
    out.mkdir(mode=0o700)
    log = out/'probe.private.log'
    gpu = 0 if mode == 'narrow' else 3
    env = {k:v for k,v in os.environ.items() if not k.startswith(('STRATA_', 'HIP_', 'ROCR_', 'HSA_', 'CUDA_', 'GPU_'))}
    env['ROCR_VISIBLE_DEVICES'] = str(gpu)
    argv = [p['elf'],'0','80' if mode=='narrow' else '8',mode,p['paths']['bank'],p['paths']['capture']]
    result = {'status':'ERROR','owner':owner,'job_sha256':sha(j),'plan_sha256':a.plan_sha,'elf_sha256':p['elf_sha256'],
              'target_job_sha256':target_job,'physical_gpu':gpu,'runtime_changed':False,'quality_qualified':False,'capacity_qualified':False}
    try:
        with log.open('xb') as f:
            child = subprocess.run(argv,cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=LIMITS[mode]-55)
        need(child.returncode == 0, 'Probe returned failure; inspect private log')
        result['evidence'] = analyze(log.read_text(), mode)
        check(p['elf'],p['elf_sha256'])
        need(lease() == owner and read(c/'target-sha256.private.json') == target and
             fingerprint() == initial, 'Final lease/target identity differs')
        result['status'] = 'PASS_COMPONENT_MEASURED'
    finally:
        try:
            result['kfd_after'] = r.campaign_kfd([0,1,2,3], timeout=30)
        except BaseException:
            result['status'] = 'ERROR_CLOSURE'
            raise
        finally:
            if log.exists(): result['log_sha256'] = sha(log)
            write(out/'receipt.private.json',result)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    s = sub.add_parser('stage')
    for arg in ('campaign','out','build-receipt','build-receipt-sha256','lease-sha','binding-sha'):
        s.add_argument('--'+arg,required=True)
    r = sub.add_parser('run')
    for arg in ('plan','plan-sha'): r.add_argument('--'+arg,required=True)
    r.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    (stage if args.command=='stage' else run)(args)


if __name__ == '__main__':
    main()
