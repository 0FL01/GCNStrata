#!/usr/bin/env python3
"""NC-only: bind a reviewed lease kit to actual successful T1 cutover receipts.

No SSH, Docker, HTTP, build, inference or production changes. --check-source-only
needs no deployment and writes nothing. Freezing requires concrete local copies
of completed deployed/qualification/config/compose/identity/smoke/tool receipts.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import re
import sys
import tarfile

sys.dont_write_bytecode = True
A = Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
DRAFT = A / 't1-hc-postpromotion-lease-draft-v1'
HISTORY = A / 't1-stock-i15-baseline-v2-raw/harness'
ORIGINAL_INNER_NC = Path('/home/opencode/ai/strata-mi50-lain/artifacts/qwen38-looped-recon-20261201/run_loop_mtp_lab.sh')
OPERATOR = A / 't1-selected-operator-source-v1/stratactl'
OPERATOR_SHA = '01b0dced081a6ee27da6394f8f4448135bf9fdec380bd903fcd0ed8a442f8fd4'
OPERATOR_REVIEW = A / 't1-selected-operator-source-v1/independent-review.json'
OPERATOR_REVIEW_SHA = 'e77016e3bcaaffbea7fc8fae0d4b593ff3d7607698eea39ce3c0948bb5269876'
EXPECTED_TOOL_PINS = {
    'production_common.py': '440b471b6b99678398ff4b1201ecd0cea9390ebd7475780aac2b0be9b7171259',
    'verify_selected_hc.py': 'ad780bcd830518eccd2aabb7a2d31a30334c88ad0495d39dea0666c1f9af6c87',
    'hc_policy.py': '189857d6b3da8ec9d81d52fed74ac77a8bd88de9f2c636c3480b47fd0730e777',
    'selected_r1.py': '4a48e048319c153541ba394aa716841145a1813cbafa6ae0961afea0453d59c9',
}
EXPECTED_TOOLS_MANIFEST_SHA = '529dbd937add862301608338d156c25c40975b50ed79cbc89e31983bdbb680be'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_selected_common(local_tools):
    """Import exactly the pinned HC dependencies, without borrowing ambient modules."""
    lease.pinned(local_tools / 'production_common.py', EXPECTED_TOOL_PINS['production_common.py'])
    saved = {}
    try:
        for name in ('hc_policy', 'selected_r1'):
            path = local_tools / (name + '.py')
            lease.pinned(path, EXPECTED_TOOL_PINS[name + '.py'])
            previous = sys.modules.get(name)
            if previous is not None:
                lease.require(Path(previous.__file__).resolve() == path.resolve(),
                              'foreign ambient verifier dependency: ' + name)
            saved[name] = previous
            sys.modules[name] = load_module(name, path)
        common = load_module('selected_hc_production_common', local_tools / 'production_common.py')
        lease.require(common.hp is sys.modules['hc_policy'] and common.r1 is sys.modules['selected_r1'],
                      'HC production dependency identity mismatch')
        return common
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


lease = load_module('reviewed_hc_t1_lease_runtime', DRAFT / 't1_lease_runtime.py')


def read(path):
    return json.loads(Path(path).read_text())


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()


def put_bytes(path, value):
    with path.open('xb') as f:
        f.write(value)


def transport_sources():
    """Recover pinned original bytes from immutable NC receipts, without execution."""
    lease.pinned(A / 't1-stock-i15-baseline-v2/lease.sh', lease.BASELINE_LEASE_SHA)
    lease.pinned(HISTORY / 'outer.sh', lease.GENERATED_OUTER_SHA)
    lease.pinned(HISTORY / 'inner.sh', lease.BASELINE_INNER_SHA)
    lease.pinned(HISTORY / 'run-lease.sh', 'e5403cfe30496d6118a4e0ef228927f0768ea84e42171ff8ffd104e793d5d700')
    lease.pinned(ORIGINAL_INNER_NC, lease.INNER_SHA)
    lease.pinned(OPERATOR, OPERATOR_SHA)
    lease.pinned(OPERATOR_REVIEW, OPERATOR_REVIEW_SHA)
    outer = lease.replace_once((HISTORY / 'outer.sh').read_text(), 'exec sh "$PWD/inner.sh"',
                               'exec sh "$P/decode-fast64-20261202T181846Z/run_loop_mtp_lab.sh"').encode()
    lease.require(lease.digest(outer) == lease.OUTER_SHA, 'original outer recovery failed')
    text = (HISTORY / 'run-lease.sh').read_bytes()
    begin = text.index(b"python3 - <<'FIX_KFD'\n")
    end = text.index(b'FIX_KFD\n', begin + 1) + len(b'FIX_KFD\n')
    text = text[:begin] + text[end:]
    template = lease.replace_once(text.decode(), 'export BASE_ELF=' + lease.BASE_ELF,
        'export BASE_ELF=dbe83a4efd35190b7d74da1b393fdcc373cfeeb73b549ceb16dab7cb4c45230a').encode()
    lease.require(lease.digest(template) == lease.TEMPLATE_SHA, 'original template recovery failed')
    original = ORIGINAL_INNER_NC.read_text()
    tail = original[original.index('cat "$lab/requests.jsonl"\ngrep -E '):]
    intermediate = (HISTORY / 'inner.sh').read_text().replace(
        '$(ls -A /sys/class/kfd/kfd/proc || echo unreadable-KFD)', '$(ls -A /sys/class/kfd/kfd/proc)')
    intermediate = lease.replace_once(intermediate,
        'set -- --no-prefill-borrow --loop-adapter /loop.safetensors', 'set -- --loop-adapter /loop.safetensors')
    intermediate = lease.replace_once(intermediate,
        'echo "Stock T1 runs finished; see the lease result directory"\n', tail).encode()
    lease.require(lease.digest(intermediate) == lease.INTERMEDIATE_INNER_SHA, 'template intermediate recovery failed')
    lease.require(lease.baseline_inner(intermediate).encode() == (HISTORY / 'inner.sh').read_bytes(),
                  'historical baseline materialization not byte-exact')
    generated = {'run-lease.sh': lease.selected_template(template),
                 'outer.sh': (HISTORY / 'outer.sh').read_bytes(),
                 'inner.sh': lease.selected_inner(intermediate)}
    return generated


def remote_child(value, parent, label):
    path = Path(value)
    lease.require(path.is_absolute() and path.parent == parent and re.fullmatch('[a-zA-Z0-9._-]+', path.name),
                  'unexpected ' + label + ' path')
    return path


def validated_binding(args):
    depdir = Path(args.deployment_directory)
    deployed_path = depdir / 'deployed.json'
    lease.pinned(deployed_path, args.deployed_sha256)
    dep = read(deployed_path)
    lease.require(dep['status'] == 'QUALIFIED_STOCK_T1_HC_SELECTED' and dep['actual_ELF'] == lease.ELF,
                  'actual successful HC R2 cutover is required')
    lease.require(re.fullmatch('[0-9a-f]{40}', dep['commit']) and dep['commit'] == lease.COMMIT, 'invalid actual commit')
    lease.require((depdir / 'deploy.exit').read_text().strip() == '0', 'cutover did not complete successfully')
    lease.require(not (depdir / 'failure.json').exists() and not (depdir / 'recovery-failure.json').exists(),
                  'failed cutover cannot bind an experiment baseline')
    lease.require(dep['clocks_voltage_system_settings_reserves_changed'] is False
                  and dep['T2_snapshots_imported'] is False, 'unreviewed model/system policy')
    release = remote_child(dep['release'], lease.PROD / 'releases', 'selected release')
    remote_deploy = remote_child(args.remote_deployment_directory, lease.ROOT, 'deployment receipt directory')
    remote_tools = remote_child(args.remote_tools_directory, lease.ROOT, 'production tools directory')
    qualification_path, config_path, compose_path = map(Path, (args.qualification, args.config, args.compose))
    lease.pinned(qualification_path, dep['qualification_sha256'])
    lease.pinned(config_path, dep['config_sha256'])
    lease.pinned(compose_path, dep['compose_sha256'])
    q, cfg = read(qualification_path), read(config_path)
    lease.require(q['status'] == 'STOCK_T1_HC_RELEASE_PREPARED_NOT_SELECTED' and q['commit'] == dep['commit']
                  and q['elf'] == lease.ELF and q['base_elf'] == lease.ROLLBACK_ELF
                  and q['build_base_elf'] == lease.BASE_ELF and q['base_commit'] == lease.ROLLBACK_COMMIT,
                  'qualification identity mismatch')
    config_remote = remote_child(q['config'], lease.PROD / 'configs', 'selected config')
    candidate_compose = remote_child(q['candidate_compose'], lease.ROOT, 'qualified compose')
    lease.require(q['config_sha256'] == dep['config_sha256']
                  and q['candidate_compose_sha256'] == dep['compose_sha256'], 'qualified config/compose mismatch')
    lease.require(q['qualification_bundle_sha256'] == dep['root_qualification_bundle_sha256'] == lease.ROOT_PROOF_SHA, 'root proof mismatch')
    lease.require(q['logical_layers'] == 48 and q['owners'] == 4 and q['loop_adapter'] is False
                  and q['mtp_width'] == 2 and q['configured_capacity'] == 393216
                  and q['working_context_qualified'] == 262144
                  and q['physical_expert_slots'] == [4271, 4026, 4098, 3549], 'selected T1 shape mismatch')
    lease.require(q['T2_conversation_snapshots_imported'] is False
                  and q['new_process_and_empty_T1_conversation_cache'] is True, 'snapshot origin mismatch')
    lease.require(q['original_UD_weights_HC194_BF16_INT8_KV_native_MTP'] is True
                  and q['reserves_mib'] == [1600, 2300], 'model precision or reserve policy changed')
    local_tools = Path(args.tools_directory)
    tools_manifest = local_tools / 'production-tools-manifest.json'
    lease.pinned(tools_manifest, dep['production_tools_manifest_sha256'])
    lease.require(dep['production_tools_manifest_sha256'] == EXPECTED_TOOLS_MANIFEST_SHA,
                  'unreviewed HC production tools manifest')
    tm = read(tools_manifest)
    lease.require(tm['schema'] == 'stock-t1-hc-v5-production-tools-v1', 'wrong production tools manifest')
    lease.require(set(EXPECTED_TOOL_PINS) <= set(tm['files']), 'selected verifier dependencies missing')
    for name, value in tm['files'].items():
        lease.require('/' not in name and name not in ('.', '..'), 'unsafe tool filename')
        lease.pinned(local_tools / name, value)
    for name, value in EXPECTED_TOOL_PINS.items():
        lease.require(tm['files'][name] == value, 'selected verifier source changed; review a new lease draft')
    common = load_selected_common(local_tools)
    lease.require(common.ELF == lease.ELF and common.SOURCE == lease.SOURCE, 'common source identity mismatch')
    common.validate_config(cfg, release)
    lease.require(common.BASE_ELF == lease.ROLLBACK_ELF and common.hp.BUILD_BASE_ELF == lease.BASE_ELF,
                  'R1 rollback and I15 build donor were conflated')
    lease.require(q['runtime_sources'] == common.hp.RUNTIME_SOURCES == lease.RUNTIME_SOURCES
                  and q['static_libraries'] == common.LIBRARIES
                  and q['all_static_libraries'] == common.hp.ALL_LIBRARIES
                  and q['N4_kernel_object_sha256'] == common.hp.N4_SHA == lease.N4_SHA,
                  'qualified HC source/library/kernel identity changed')
    lease.require(q['HC_default_OFF'] is True and q['HC_production_opt_in'] == common.hp.HC_ENV_DELTA == lease.HC_ENV_DELTA,
                  'HC default/production opt-in policy changed')
    lease.require(q['inherited_R1_qualification_sha256'] == common.r1.QUAL_SHA
                  and q['selected_R1_deployed_sha256'] == common.r1.DEPLOYED_SHA,
                  'immediate selected R1 provenance mismatch')
    identities = []
    for name, key in [('selected-before-smoke.json', 'identity_before_smoke_sha256'),
                      ('selected-after-smoke.json', 'identity_after_smoke_sha256')]:
        lease.pinned(depdir / name, dep[key]);identity = read(depdir / name)
        lease.require(identity['status'] == 'ACTUAL_SELECTED_STOCK_T1_HC_IDENTITY_PASS'
                      and identity['actual_elf'] == lease.ELF and identity['release'] == str(release)
                      and identity['commit'] == dep['commit'], 'deployed native identity mismatch')
        lease.require(identity['compose_sha256'] == dep['compose_sha256']
                      and identity['qualification_sha256'] == dep['qualification_sha256']
                      and identity['config_sha256'] == dep['config_sha256'], 'deployed policy identity mismatch')
        health = identity['authenticated_health']
        lease.require(health['loaded'] and health['authenticated'] and health['unauthenticated'] == 401
                      and health['busy'] is False and health['queued'] == 0, 'deployed health not qualified')
        identities.append(identity)
    lease.require(identities[0] == identities[1], 'actual engine/identity changed during selected smoke')
    lease.pinned(depdir / 'http-smoke.json', dep['authenticated_http_smoke_sha256'])
    lease.require(read(depdir / 'http-smoke.json')['status'] == 'SELECTED_T1_AUTHENTICATED_HTTP_SMOKE_PASS',
                  'selected authenticated HTTP smoke missing')
    rollback = dep['rollback']
    rollback_compose = remote_child(rollback['compose'], lease.PROD, 'explicit immediate T1R1 rollback compose')
    lease.require(rollback['ELF'] == lease.ROLLBACK_ELF and rollback['compose_sha256'] == common.BASE_COMPOSE
                  and rollback['release'] == str(common.BASE_RELEASE), 'immediate T1R1 rollback provenance changed')
    selected = dict(commit=dep['commit'], release=str(release), ELF=lease.ELF, source_sha256=lease.SOURCE,
                    config=str(config_remote), config_sha256=dep['config_sha256'],
                    compose=str(lease.PROD / 'compose.yaml'), compose_sha256=dep['compose_sha256'],
                    candidate_compose=str(candidate_compose), qualification_sha256=dep['qualification_sha256'])
    remote = {str(remote_deploy / 'deployed.json'): args.deployed_sha256,
              str(remote_deploy / 'deploy.exit'): lease.sha(depdir / 'deploy.exit'),
              str(remote_deploy / 'selected-before-smoke.json'): dep['identity_before_smoke_sha256'],
              str(remote_deploy / 'selected-after-smoke.json'): dep['identity_after_smoke_sha256'],
              str(remote_deploy / 'http-smoke.json'): dep['authenticated_http_smoke_sha256'],
              str(release / 'qualification.json'): dep['qualification_sha256'],
              str(config_remote): dep['config_sha256'], str(candidate_compose): dep['compose_sha256'],
              str(remote_tools / 'production-tools-manifest.json'): dep['production_tools_manifest_sha256'],
              str(rollback_compose): rollback['compose_sha256'],
              str(common.r1.RELEASE / 'qualification.json'): common.r1.QUAL_SHA,
              str(common.r1.CONFIG): common.r1.CONFIG_SHA, str(common.r1.DEPLOYED): common.r1.DEPLOYED_SHA}
    return dict(selected=selected, deployed_sha256=args.deployed_sha256,
                deployment_receipt_directory=str(remote_deploy), production_tools_directory=str(remote_tools),
                production_tool_files=tm['files'], remote_artifacts=remote,
                T1R1_explicit_rollback=rollback, automatic_I15_fallback=False, automatic_previous_baseline_fallback=False,
                root_qualification_bundle_sha256=dep['root_qualification_bundle_sha256'],
                operator_sha256=OPERATOR_SHA, operator_source_review_sha256=OPERATOR_REVIEW_SHA)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check-source-only', action='store_true')
    for name in ('deployment-directory', 'deployed-sha256', 'qualification', 'config', 'compose',
                 'tools-directory', 'remote-deployment-directory', 'remote-tools-directory', 'out'):
        ap.add_argument('--' + name)
    args = ap.parse_args()
    lease.require(not sys.flags.optimize, 'do not use Python -O')
    generated = transport_sources()
    if args.check_source_only:
        lease.require(all(getattr(args, name) is None for name in (
            'deployment_directory', 'deployed_sha256', 'qualification', 'config', 'compose',
            'tools_directory', 'remote_deployment_directory', 'remote_tools_directory', 'out')),
            '--check-source-only does not accept or freeze deployment bindings')
        print(json.dumps(dict(status='POSTPROMOTION_HC_R2_LEASE_SOURCE_DRAFT_CHECKED_ONLY',
            template_sha256=lease.TEMPLATE_SHA, original_outer_sha256=lease.OUTER_SHA,
            original_inner_sha256=lease.INNER_SHA, baseline_I15_lease_sha256=lease.BASELINE_LEASE_SHA,
            generated_scripts={name: lease.digest(data) for name, data in generated.items()},
            runtime_sha256=lease.sha(DRAFT / 't1_lease_runtime.py'), operator_sha256=OPERATOR_SHA,
            operator_source_review_sha256=OPERATOR_REVIEW_SHA,
            deployment_assumed=False, selected_lease_kit_created=False, hardware_launched=False), indent=2))
        return
    lease.require(all(getattr(args, name) for name in (
        'deployment_directory', 'deployed_sha256', 'qualification', 'config', 'compose',
        'tools_directory', 'remote_deployment_directory', 'remote_tools_directory', 'out')),
        'freezing requires every explicit actual deployment input')
    binding = validated_binding(args)
    out = Path(args.out)
    lease.require(out.parent == A and re.fullmatch('t1-selected-hc-lease-[a-z0-9-]+', out.name)
                  and not out.exists() and not out.is_symlink(), 'new owned NC lease-kit directory required')
    runtime = (DRAFT / 't1_lease_runtime.py').read_bytes()
    template_pin = (lease.TEMPLATE_SHA + '\n').encode()
    pins = dict(schema='actual-selected-stock-t1-hc-lease-v1', **binding,
                source_preparer_sha256=lease.sha(Path(__file__)),
                kit_files={'t1_lease_runtime.py': lease.digest(runtime),
                           'lease-template.sha256': lease.digest(template_pin)},
                generated_scripts={name: lease.digest(data) for name, data in generated.items()},
                protocol=dict(template_sha256=lease.TEMPLATE_SHA, original_outer_sha256=lease.OUTER_SHA,
                    original_inner_sha256=lease.INNER_SHA, original_I15_lease_sha256=lease.BASELINE_LEASE_SHA,
                    retained_outer=True, GPU_lock_descriptor=9, KFD_unreadable_fail_closed=True,
                    compact0_read_only=True, active_STOP_refusal_never_force_stops_production=True,
                    recovery_checks_selected_T1_under_lock=True, experimental_driver_policy_unchanged=True))
    pins_data = encoded(pins)
    files = {'t1_lease_runtime.py': runtime, 'lease-template.sha256': template_pin,
             't1-lease-pins.json': pins_data, 'lease.sh': lease.lease_wrapper(lease.digest(pins_data))}
    manifest = dict(schema='selected-T1-HC-lease-kit-v1', frozen=True,
                    scope='transport kit only; must be bound into a new frozen experiment manifest before launch',
                    files={name: lease.digest(data) for name, data in files.items()},
                    selected_ELF=lease.ELF, deployed_sha256=args.deployed_sha256,
                    experiment_or_GPU_launched=False, original_I15_lease_preserved=True)
    out.mkdir()
    for name, data in files.items():
        put_bytes(out / name, data)
    put_bytes(out / 'kit-manifest.json', encoded(manifest))
    archive = out / 'lease-kit.tar.gz'
    with archive.open('xb') as target:
        with gzip.GzipFile(fileobj=target, mode='wb', filename='', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as tar:
                for name, data in sorted(files.items()):
                    member = tarfile.TarInfo(name);member.size = len(data);member.mode = 0o644
                    member.uid = member.gid = member.mtime = 0;member.uname = member.gname = ''
                    tar.addfile(member, io.BytesIO(data))
    with tarfile.open(archive, 'r:gz') as tar:
        actual = {m.name: tar.extractfile(m).read() for m in tar}
    lease.require(actual == files, 'lease-kit archive readback mismatch')
    receipt = dict(status='ACTUAL_SELECTED_HC_R2_LEASE_KIT_FROZEN_NOT_LAUNCHED',
                   name=out.name, directory=str(out), archive=str(archive),
                   sha256=lease.sha(archive), bytes=archive.stat().st_size,
                   manifest_sha256=lease.sha(out / 'kit-manifest.json'),
                   pins_sha256=lease.digest(pins_data), selected=binding['selected'],
                   deployed_sha256=args.deployed_sha256, production_changed=False,
                   hardware_launched=False, automatic_I15_fallback=False, automatic_previous_baseline_fallback=False,
                   integration_requires_new_experiment_version=True)
    put_bytes(out / 'lease-inputs.json', encoded(receipt))
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
