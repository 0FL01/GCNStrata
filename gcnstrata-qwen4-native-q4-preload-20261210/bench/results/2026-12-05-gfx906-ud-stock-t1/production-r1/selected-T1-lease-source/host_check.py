#!/usr/bin/env python3
"""NC-only syntax, source-delta, receipt-ABI and simulated STOP-classifier checks."""
from pathlib import Path
from unittest import mock
import ast
import difflib
import importlib.util
import json
import subprocess
import sys

sys.dont_write_bytecode = True
D = Path(__file__).resolve().parent
A = D.parent
spec = importlib.util.spec_from_file_location('postpromotion_preparer', A / 'prepare_t1_pw2_postpromotion_lease_v2.py')
prep = importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
lease = prep.lease


def string_subscripts(node, variable):
    return {x.slice.value for x in ast.walk(node) if isinstance(x, ast.Subscript)
            and isinstance(x.value, ast.Name) and x.value.id == variable
            and isinstance(x.slice, ast.Constant) and isinstance(x.slice.value, str)}


def output_dict_keywords(path, output=None, assigned=None):
    tree = ast.parse(path.read_bytes())
    if assigned:
        calls = [x.value for x in ast.walk(tree) if isinstance(x, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == assigned for t in x.targets)]
    else:
        calls = [x.args[1] for x in ast.walk(tree) if isinstance(x, ast.Call) and len(x.args) >= 2
                 and isinstance(x.func, ast.Attribute) and x.func.attr == 'put'
                 and isinstance(x.args[0], ast.BinOp) and isinstance(x.args[0].right, ast.Constant)
                 and x.args[0].right.value == output]
    assert len(calls) == 1 and isinstance(calls[0], ast.Call) and isinstance(calls[0].func, ast.Name)
    assert calls[0].func.id == 'dict'
    return {x.arg for x in calls[0].keywords}


def main():
    assert not sys.flags.optimize
    generated = prep.transport_sources()
    baseline = (prep.HISTORY / 'inner.sh').read_text()
    selected = generated['inner.sh'].decode()
    marker = 'if test "${LOOP_MTP_PROFILE:-0}" = 1;'
    assert baseline[baseline.index(marker):] == selected[selected.index(marker):]
    assert generated['outer.sh'] == (prep.HISTORY / 'outer.sh').read_bytes()
    assert selected.count('flock -xn 9') == 1 and selected.count('unreadable-KFD') == 5
    assert 'docker compose --env-file /home/radneon/llama/.env stop strata' not in selected
    assert 'stopped=1\nleft=30\nwhile test -n' in selected
    assert 'trap restore EXIT' in selected and "trap 'exit 130' INT" in selected and "trap 'exit 143' TERM" in selected
    assert selected.index('locked-preflight') > selected.index('flock -xn 9')
    restore = selected[selected.index('restore() {'):selected.index('trap restore EXIT')]
    assert restore.index('cleanup-owned') < restore.index('remaining=30') < restore.index('before-restore')
    assert restore.index('before-restore') < restore.index('./stratactl start') < restore.index('after-restore')
    assert 'exit "$rc"' in restore
    wrapper = lease.lease_wrapper('0' * 64)  # syntax sample only; not a deployment binding
    assert b"printf '%s\\n' \"$rc\" >lease.exit\n" in wrapper
    for name, data in {**generated, 'lease.sh': wrapper}.items():
        result = subprocess.run(['sh', '-n'], input=data, capture_output=True)
        assert result.returncode == 0, (name, result.stderr.decode())
    for path in (Path(__file__), A / 'prepare_t1_pw2_postpromotion_lease_v2.py', D / 't1_lease_runtime.py'):
        ast.parse(path.read_bytes())

    tree = ast.parse((A / 'prepare_t1_pw2_postpromotion_lease_v2.py').read_bytes())
    binding = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'validated_binding')
    tools = A / 't1-pw2-release-preparation-v1'
    qualification_keys = output_dict_keywords(tools / 'prepare_release_t1.py', assigned='prepared')
    deployment_keys = output_dict_keywords(tools / 'promote_t1.py', output='deployed.json')
    assert string_subscripts(binding, 'q') <= qualification_keys
    assert string_subscripts(binding, 'dep') <= deployment_keys

    class Kfd:
        def __init__(self, names=(), unreadable=False):
            self.names = names;self.unreadable = unreadable
        def iterdir(self):
            if self.unreadable:
                raise PermissionError('synthetic unreadable KFD')
            return iter(Path('/synthetic-kfd') / n for n in self.names)

    outcomes = []
    for label, names, holders, running, elf, unreadable, want in [
        ('fully_stopped_partial_failure', [], [], False, None, False, 10),
        ('same_T1_active_do_not_force', ['strata-api'], ['123'], True, lease.ELF, False, 20),
        ('foreign_ELF_do_not_touch', ['strata-api'], ['123'], True, lease.BASE_ELF, False, 21),
        ('foreign_running_container', ['other'], ['123'], True, lease.ELF, False, 21),
        ('unknown_KFD_holder', [], ['123'], False, None, False, 21),
        ('unreadable_KFD_fail_closed', [], [], False, None, True, PermissionError),
    ]:
        writes = []
        def fake_output(argv, **kwargs):
            if argv[:3] == ['docker', 'ps', '--format']:
                return '\n'.join(names) + ('\n' if names else '')
            if argv[:3] == ['sudo', '-n', 'sha256sum']:
                assert elf is not None
                return elf + '  /proc/123/exe\n'
            raise AssertionError('unexpected command in simulated classifier: ' + repr(argv))
        state = {'State': {'Running': running}}
        with mock.patch.object(lease, 'binding_files', return_value={}), \
             mock.patch.object(lease, 'KFD', Kfd(holders, unreadable)), \
             mock.patch.object(lease, 'inspect_container', return_value=state), \
             mock.patch.object(lease.subprocess, 'check_output', side_effect=fake_output), \
             mock.patch.object(lease, 'put', side_effect=lambda p, v: writes.append(v)):
            try:
                actual = lease.stop_failure({}, Path('/synthetic-owned-run'))
            except PermissionError:
                assert want is PermissionError
                actual = 'PermissionError'
            else:
                assert actual == want
        assert all(x['force_stop'] is False for x in writes)
        outcomes.append(dict(case=label, result=actual, scope='simulated classifier only; no Docker/GPU/HTTP call'))

    # This runtime cannot silently select either compose or I15: its only
    # mutation of production is the retained inner stratactl stop/start path.
    runtime_text = (D / 't1_lease_runtime.py').read_text()
    assert 'os.replace(' not in runtime_text and 'shutil.copy' not in runtime_text
    assert 'verify_selected_i15.py' not in runtime_text
    assert 'automatic_I15_fallback=False' in runtime_text
    report = dict(status='POSTPROMOTION_T1_LEASE_HOST_SOURCE_REVIEW_PASS_NOT_BOUND',
        files={str(p.relative_to(A)): lease.sha(p) for p in (A / 'prepare_t1_pw2_postpromotion_lease_v2.py', D / 't1_lease_runtime.py', Path(__file__))},
        donor_lease_sha256=lease.BASELINE_LEASE_SHA, template_sha256=lease.TEMPLATE_SHA,
        original_outer_sha256=lease.OUTER_SHA, original_inner_sha256=lease.INNER_SHA,
        generated_scripts={name: lease.digest(data) for name, data in generated.items()},
        unchanged_outer_byte_exact=True, unchanged_experimental_CLI_env_transport_suffix=True,
        historical_baseline_inner_byte_exact=True, shell_syntax_only=True,
        pinned_operator_sha256=prep.OPERATOR_SHA,
        receipt_ABI=dict(qualification_required_fields=sorted(string_subscripts(binding, 'q')),
                         deployed_required_fields=sorted(string_subscripts(binding, 'dep')), actual_source_keys_match=True),
        simulated_STOP_classifier=outcomes,
        inner_delta='\n'.join(difflib.unified_diff(baseline.splitlines(), selected.splitlines(),
                           fromfile='executed-baseline-v2-inner', tofile='selected-T1-inner', lineterm='')),
        verified_recovery_policy='before start, selected T1 compose/config/qual/tool/ELF pins must hold; after start actual T1 identity is verified under gpu.lock; I15 is explicit rollback metadata only',
        generated_deployment_binding=False, packet_frozen=False, actual_T1_selection_assumed=False,
        GPU_MI50_HTTP_build_or_production_action=False, original_I15_lease_or_frozen_packet_modified=False,
        remaining=['actual deployed.json/qualification/config/compose/tools and selected identity/smoke receipts',
                   'actual amude stratactl SHA must equal pinned reviewed operator',
                   'root source review before freezing actual lease kit',
                   'new experiment version must include4kit files in its own frozen manifest',
                   'new experiment recovery metadata/analyzer expectations must select T1, while immutable I15 asset donors remain allowed'])
    out = D / 'host-source-review.json'
    with out.open('x') as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status=report['status'], receipt=str(out), sha256=lease.sha(out)), indent=2))


if __name__ == '__main__':
    main()
