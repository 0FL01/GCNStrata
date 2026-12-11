"""Versioned model-facing diagnostic normalization; raw test evidence stays intact.

Only the frozen SAVE liveness subtest's function-object addresses, and
socketserver's anchored localhost ephemeral-port diagnostic, are normalized.
No assertion, traceback, code, test outcome, count, or tool argument is changed.
This module is a new harness policy, not a reinterpretation of older runs.
"""
import copy
import hashlib
import re

POLICY = 'frozen-save-subtest-address-and-socketserver-loopback-port-v1'
FUNCTION_ADDRESS = re.compile(
    r'^(frozen_0\.Retry\.test_process_death_or_replacement_ends_wait '
    r'\(change=<function Retry\.test_process_death_or_replacement_ends_wait'
    r'\.<locals>\.<lambda> at )0x([0-9a-f]+)(>\))\Z')
SOCKETSERVER_PORT = re.compile(
    r"^(Exception occurred during processing of request from \('127\.0\.0\.1', )([1-9][0-9]{0,4})(\))$",
    re.MULTILINE)


def normalize_test_feedback(result):
    """Return a deep copy plus a narrow, auditable replacement ledger."""
    normalized = copy.deepcopy(result)
    changes = []
    function_ordinals = {}
    if not isinstance(normalized, dict):
        return normalized, changes

    def note(path, kind, before, after, count):
        if count:
            changes.append(dict(path=path, kind=kind, replacements=count,
                before_sha256=hashlib.sha256(before.encode()).hexdigest(),
                after_sha256=hashlib.sha256(after.encode()).hexdigest()))

    for collection in ('errors', 'failures'):
        values = normalized.get(collection)
        if not isinstance(values, list):
            continue
        for index, value in enumerate(values):
            if not isinstance(value, dict) or not isinstance(value.get('test'), str):
                continue
            before = value['test']
            def replace_address(match):
                # Preserve distinct callback identities and repeated references
                # within this result; first-appearance order is deterministic.
                ordinal = function_ordinals.setdefault(match[2], len(function_ordinals) + 1)
                return match[1] + f'0xFUNCTION_{ordinal}' + match[3]
            after, count = FUNCTION_ADDRESS.subn(replace_address, before)
            value['test'] = after
            note(f'/{collection}/{index}/test', 'function_object_address', before, after, count)

    before = normalized.get('captured_output')
    if isinstance(before, str):
        count = 0
        def replace_port(match):
            nonlocal count
            if not 0 < int(match[2]) <= 65535:
                return match[0]
            count += 1
            return match[1] + '<ephemeral-port>' + match[3]
        after = SOCKETSERVER_PORT.sub(replace_port, before)
        normalized['captured_output'] = after
        note('/captured_output', 'socketserver_loopback_port', before, after, count)
    return normalized, changes
