#!/usr/bin/env python3
"""Produce a pinned real GENI fixture with the selected CPU image encoder only.

No target engine, HTTP service, GPU device, or model configuration is changed.
The fixed32 request is preserved byte-for-byte. Derived SVE files are labeled
cache/admission fixtures, not new images or task-quality observations.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys

REQUEST_SHA = 'f37edd2df2baac300e0e79f954470e3490853bcbd9312312e3ddf7cec70015c7'
CONFIG_SHA = '860168c06d5ca213d7853bf7291dfe827617c5cd00117364eead536f5f75b37a'
IMAGE_SHA = 'bca744cb09ea50114128c16c1bf819092637a5ad238373c0aab8ff7af1ffb199'

def need(value, why):
    if not value: raise RuntimeError(why)

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''): digest.update(block)
    return digest.hexdigest()

def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()

def write(path, raw):
    with Path(path).open('xb') as stream: stream.write(raw)

def run(a):
    need(not Path('/dev/kfd').exists() and not Path('/dev/dri').exists(), 'CPU fixture must expose no GPU device')
    need(sha(a.request) == REQUEST_SHA and sha(a.config) == CONFIG_SHA, 'Exact selected request/config required')
    need(sha(a.renderer) == a.renderer_sha256, 'Frozen renderer helper changed')
    out = Path(a.out); need(out.is_dir() and not list(out.iterdir()), 'Fresh output directory required')
    sys.path.insert(0, str(Path(a.renderer).parent))
    spec = importlib.util.spec_from_file_location('modality_selected_renderer', a.renderer)
    renderer_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(renderer_module)
    renderer = renderer_module.Renderer(a.source_root, a.config)
    need(sha(a.renderer_admission) == a.renderer_admission_sha256, 'Frozen selected renderer admission changed')
    admission = json.loads(Path(a.renderer_admission).read_text())
    need(admission['selected_config_sha256'] == CONFIG_SHA and renderer.identity == admission['renderer'],
         'Actual selected frontend overlays/tokenizer/settings must match before CPU encoding')
    S, service = renderer.S, renderer.service
    cfg = copy.deepcopy(renderer.cfg['vision'])
    need(cfg.get('gpu') is False, 'The selected image encoder must already be configured for CPU')
    deps = {key: {'path':str(Path(cfg[key]).resolve()), 'sha256':sha(cfg[key]),
                  'bytes':Path(cfg[key]).stat().st_size} for key in ('exe','mmproj','model')}
    before = {key:(Path(row['path']).stat().st_size, Path(row['path']).stat().st_mtime_ns,
                   Path(row['path']).stat().st_ino) for key,row in deps.items()}
    # This changes only CPU-process lifetime: exact selected argv/numerics are retained.
    cfg['elastic'] = False
    body = json.loads(Path(a.request).read_text())
    need(body['max_tokens'] == 32, 'The original fixed32 generation budget must be preserved')
    vision = None
    try:
        with (out/'encoder.private.log').open('xb') as log:
            vision = S.Vision(cfg, log=log, lazy=False)
            need(vision.on_cpu and not vision.elastic and vision.alive(), 'CPU image encoder failed to start')
            service.vision = vision
            request = service.with_shared(copy.deepcopy(body), 'openai')
            need(not request.get('strata_mcp') and not request.get('strata_prefix'), 'Ordinary fixed32 image request required')
            messages, tools, kwargs = S.openai_to_messages(request, keep_tool_ids=service.call_format == 'inkling')
            if S.tool_choice_of(request.get('tool_choice'))[0] == 'none': tools = None
            force = S.forced_call(request.get('tool_choice'), tools, service.call_format)
            service.reasoning_budget(request); S.stop_strings(request); S.check_request_sampling(request)
            ids, thinking, cap = service.prepare(messages, tools, kwargs, int(request['max_tokens']), force=force, req=request)
            need(len(ids) == 91 and cap == 32, 'Actual selected image request geometry changed')
            path = Path(service.embeddings.path); raw = path.read_bytes()
            need(len(raw) >= 20, 'Truncated actual SVE output')
            magic, n, nx, ny, width = struct.unpack('<5i', raw[:20])
            need(magic == 0x31455653 and n > 0 and nx * ny == n and width == 2048 and
                 len(raw) == 20 + n * width * 4, 'Exactly one actual width2048 image required')
            floats = struct.unpack('<' + str(n * width) + 'f', raw[20:])
            need(all(math.isfinite(value) for value in floats), 'Actual image embeddings are non-finite')
            pad = service.embeddings.pad; positions = [i for i,value in enumerate(ids) if value == pad]
            need(len(positions) == n and positions == list(range(positions[0], positions[0]+n)) and
                 positions[0] > 1 and positions[-1] < len(ids)-1, 'Actual image pad span differs')
            sources = S.images_of(messages); need(len(sources) == 1, 'Exactly one image source required')
            normalized = S.Vision.normalize(S.Vision.load(sources[0]))
            need(hashlib.sha256(normalized).hexdigest() == IMAGE_SHA, 'Original red image bytes changed')
            keys = service.embeddings.keys
            need(keys == [IMAGE_SHA[:16]], 'Actual normalized image key differs')
            write(out/'image.sve', raw)
            changed = bytearray(raw)
            index = next(i for i,value in enumerate(floats) if value != 0.0)
            struct.pack_into('<f', changed, 20 + index * 4, -floats[index])
            need(changed != raw, 'Derived finite embedding fixture did not change')
            write(out/'image-derived.sve', bytes(changed))
            write(out/'image-truncated.sve', raw[:-4])
            nonfinite = bytearray(raw); struct.pack_into('<I', nonfinite, 20, 0x7fc00000)
            write(out/'image-nonfinite.sve', bytes(nonfinite))
            fixture = {'schema':'qwen4.modality-image-fixture.v1','request_sha256':REQUEST_SHA,
                'selected_config_sha256':CONFIG_SHA,'normalized_image_sha256':IMAGE_SHA,
                'ids':ids,'input_ids_sha256':hashlib.sha256(struct.pack('<'+'I'*len(ids),*ids)).hexdigest(),
                'max_tokens':cap,'thinking':thinking,'image_pad':pad,'image_keys':keys,
                'image_span':{'start':positions[0],'tokens':n,'nx':nx,'ny':ny,'width':width},
                'checkpoint_root':min(16, positions[0]-1),
                'derived_finite_fixture':{'name':'image-derived.sve','source':'image.sve','float_index':index,
                    'operation':'negate one finite nonzero F32; omit img_keys to test embedding-hash cache identity',
                    'actual_image_quality_claim':False},
                'malformed_fixtures':{'image-truncated.sve':'missing final F32','image-nonfinite.sve':'first F32 quiet NaN'},
                'renderer':renderer.identity,'encoder_dependencies':deps,
                'encoder_argv':vision.spawn[0],'cpu_lifetime_override':{'elastic':False},
                'target_model_execution':False,'gpu_execution':False,'service_actions':False}
            write(out/'fixture.private.json', encoded(fixture))
    finally:
        service.drop_embeddings()
        if vision is not None: vision.shutdown()
    for key,row in deps.items():
        p=Path(row['path']); need(before[key] == (p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino),
                                'Encoder dependency metadata changed during read: ' + key)
    files = {p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    receipt = {'schema':'qwen4.modality-image-fixture-result.v1','status':'PASS_ACTUAL_CPU_IMAGE_FIXTURE',
        'source_sha256':sha(__file__),'renderer_sha256':a.renderer_sha256,'files_sha256':files,
        'renderer_admission_sha256':a.renderer_admission_sha256,
        'request_sha256':REQUEST_SHA,'selected_config_sha256':CONFIG_SHA,'prompt_tokens':91,'image_tokens':n,
        'encoder_cpu':True,'gpu_devices_exposed':False,'target_model_execution':False,
        'service_actions':False,'encoder_shutdown':True,'temporary_encoder_directory_removed':not vision.dir.exists()}
    need(receipt['temporary_encoder_directory_removed'], 'Temporary encoder workspace leaked')
    write(out/'receipt.private.json',encoded(receipt))
    print(json.dumps({'status':receipt['status'],'out':str(out),'receipt_sha256':sha(out/'receipt.private.json'),
                      'prompt_tokens':91,'image_tokens':n},sort_keys=True))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root','config','request','renderer','renderer-sha256',
                 'renderer-admission','renderer-admission-sha256','out'):
        parser.add_argument('--'+name,required=True)
    os.umask(0o077); run(parser.parse_args())
