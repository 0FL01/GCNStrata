#!/usr/bin/env python3
"""Independent, CPU-only replay of the frozen T1 profile candidate.

Reads existing NC artifacts and git objects. Does not import/run the candidate
preparer, write a profile, invoke SSH/Docker/the model, or alter frozen inputs.
--write creates a new review receipt outside the candidate directory.
"""
import argparse
import ast
import calendar
import collections
import datetime
import fractions
import hashlib
import json
from pathlib import Path
import re
import shlex
import struct
import subprocess

A = Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
G = Path('/home/opencode/ai/GCNStrata-ud-loopfast-20261204')
D = A / 't1-profile-transplant-v1'
RAW = A / 't1-pw2-default-agentops-routing-v2-raw'
RUN = RAW / 'run/00-N1'
V4 = A / 't1-roleview-i15-runtime-v4'
BASE = 'ef72eed8cf764cc9f1d6b836504dfc3d4ec60c8a'
SLOTS = (4271, 4026, 4098, 3549)
CUTS = (0, 10, 23, 36, 48)
TASKS = ('parser-hold', 'tokenizer-spans', 'runconfig-atomic')
ELF = '404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb'
PINS = {
    D / 'expert-profile-t1-layer-preserving.bin': '1f7aa0949e310394dba2da8a289184ba1893d77993b06cdb4399492435b0cfcd',
    D / 'analysis.json': 'ce05c99ce44c8ec910eab97ed8ca7df62942b7e68245201e48529a5b38a9f1a1',
    D / 'inputs/deployed-profile.bin': '7f2f9d765097d6e9f031f4ae013386515e073e21db7e10313c73c29857b7daf7',
    D / 'inputs/native_experts.txt': 'e1f1dc0cc984b2a7469b27a8095bfa38d7908c71bf8f77e3cfc931c7aa73fd50',
    D / 'allocation-source-proof.json': 'f83475f28e03314c4362f89c1216c3f812455a8e9c3a1cb3201f6a548bb88221',
    A / 't1-pw2-default-agentops-routing-v2-root-analysis.json': 'fd0728ec890944b38607208dc2726c953203ae09d1cfffb0b414d0b3116856fa',
    RUN / 'routing-evidence.json': '6bf33917fd6d0b2841a80755da9447b302384169beba078ce93781f29e94f9e2',
    RUN / 'routing.bin': '877ab99cc3d05a9cebb1bc701b1230246a835ec9a6eee6378990511252c1ca7b',
    V4 / 'src/program/generate.cpp': '5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934',
    A / 't1-roleview-i15-runtime-v4-source-receipt.json': '045c57256337aee68be11655c3b1600fd6dce4d02fa079789319109986f1a772',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def owner(layer):
    return next(i for i in range(4) if CUTS[i] <= layer < CUTS[i + 1])


def utc_ns(value):
    dt = datetime.datetime.fromisoformat(value)
    return calendar.timegm(dt.utctimetuple()) * 1_000_000_000 + dt.microsecond * 1000


def decode_profile(path):
    blob = Path(path).read_bytes()
    assert len(blob) == 24 + 24576 * 4 + 24576 * 4
    assert struct.unpack_from('<4s5I', blob) == (b'STRP', 1, 48, 512, 24576, 24576)
    pairs = list(struct.iter_unpack('<HH', blob[24:24 + 24576 * 4]))
    assert len(set(pairs)) == 24576
    assert set(pairs) == {(l, e) for l in range(48) for e in range(512)}
    reverse = struct.unpack_from('<24576i', blob, 24 + 24576 * 4)
    assert sorted(reverse) == list(range(24576))
    for rank, (layer, expert) in enumerate(pairs):
        assert reverse[512 * layer + expert] == rank
    return pairs


def encode_profile(pairs):
    reverse = [None] * 24576
    for rank, (layer, expert) in enumerate(pairs):
        reverse[512 * layer + expert] = rank
    return (struct.pack('<4s5I', b'STRP', 1, 48, 512, 24576, 24576)
            + b''.join(struct.pack('<HH', *pair) for pair in pairs)
            + struct.pack('<24576i', *reverse))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--output', type=Path, default=A / 't1-profile-transplant-v1-independent-review.json')
    args = parser.parse_args()
    for path, digest in PINS.items():
        assert sha(path) == digest, str(path)
    packet_before = {str(p.relative_to(D)): sha(p) for p in sorted(D.rglob('*')) if p.is_file()}
    analysis = read(D / 'analysis.json')
    root = read(A / 't1-pw2-default-agentops-routing-v2-root-analysis.json')
    evidence = read(RUN / 'routing-evidence.json')
    # Independently rehash every raw file, not just the derived frequency JSON.
    assert root['raw_files_verified'] == len(root['raw_files']) == 606
    for relative, digest in root['raw_files'].items():
        path = RAW / relative
        assert path.resolve().is_relative_to(RAW.resolve())
        assert sha(path) == digest, relative

    old = decode_profile(D / 'inputs/deployed-profile.bin')
    candidate = decode_profile(D / 'expert-profile-t1-layer-preserving.bin')
    assert [l for l, _ in old] == [l for l, _ in candidate]
    old_rank = {p: i for i, p in enumerate(old)}
    done = [json.loads(line) for line in (RUN / 'native-done.jsonl').read_text().splitlines()]
    assert [x['sequence'] for x in done] == list(range(1, 28))
    assert len(evidence['done_spans']) == 27
    summaries = [read(RUN / 'agentops' / task / 'summary.json') for task in TASKS]
    assert [s['task_id'] for s in summaries] == list(TASKS)
    assert [s['status'] for s in summaries] == ['passed', 'passed', 'turn_limit']
    assert summaries[2]['turns'] == 12 and summaries[2]['first_tests_pass_wall_s'] is None
    begin = [utc_ns(s['started_utc']) for s in summaries]
    end = begin[1:] + [read(RUN / 'routing-after-tasks.json')['clock']['wall_time_ns']]
    before_tasks = read(RUN / 'routing-before-tasks.json')
    assert before_tasks['warmup_done_sequence'] == 1 and before_tasks['routing_byte_end'] == 29568
    trace = (RUN / 'routing.bin').read_bytes()
    assert len(trace) == 85251408 and len(trace) % 88 == 0
    frequency = [[[0] * 512 for _ in range(48)] for _ in TASKS]
    layer_rows = [[0] * 48 for _ in TASKS]
    sequences = [[] for _ in TASKS]
    warm_rows = 0
    cursor = 0
    for record, observed in zip(done, evidence['done_spans']):
        span = record['routing']
        start, stop = span['byte_start'], span['byte_end']
        assert start == cursor and stop > start and (stop - start) % 88 == 0
        assert observed['sequence'] == record['sequence']
        assert observed['byte_start'] == start and observed['byte_end'] == stop
        assert observed['raw_DONE'] == record['raw']
        assert span['bytes'] == stop - start and span['records'] == (stop - start) // 88
        assert span['record_bytes'] == 88 and span['boundary'] == 'native fflush before DONE'
        task = next((i for i in range(3) if begin[i] <= record['wall_time_ns'] < end[i]), None)
        assert observed['task_id'] == (TASKS[task] if task is not None else None)
        assert (task is None) == (record['sequence'] == 1)
        if task is not None:
            sequences[task].append(record['sequence'])
        rows = [0] * 48
        for row in struct.iter_unpack('<12i10I', memoryview(trace)[start:stop]):
            layer, k = row[:2]
            ids = row[2:12]
            assert 0 <= layer < 48 and k == 10
            assert len(set(ids)) == 10 and all(0 <= expert < 512 for expert in ids)
            assert row[12:] == (0,) * 10  # zero placeholders, not probability-zero experts
            rows[layer] += 1
            if task is not None:
                layer_rows[task][layer] += 1
                for expert in ids:
                    frequency[task][layer][expert] += 1
            else:
                warm_rows += 1
        assert rows == observed['layer_records']
        cursor = stop
    assert cursor == len(trace) and warm_rows == 336
    assert sum(map(sum, layer_rows)) == 968430
    assert sum(sum(row) for f in frequency for row in f) == 9684300
    assert [sum(layer_rows[t][l] for t in range(3)) for l in range(48)] == root['layer_records']
    for i, task in enumerate(evidence['tasks']):
        assert task['task_id'] == TASKS[i] and task['status'] == summaries[i]['status']
        assert task['wall_start_ns'] == begin[i] and task['wall_end_ns'] == end[i]
        assert task['frequencies'] == frequency[i] and task['layer_records'] == layer_rows[i]
        assert task['done_sequences'] == sequences[i]
        assert task['records'] == sum(layer_rows[i]) and task['entries'] == 10 * sum(layer_rows[i])
        assert all(sum(frequency[i][l]) == layer_rows[i][l] * 10 > 0 for l in range(48))

    def rank(training):
        by_layer = []
        for layer in range(48):
            scores = {expert: sum((fractions.Fraction(frequency[t][layer][expert], layer_rows[t][layer])
                                   for t in training), fractions.Fraction()) for expert in range(512)}
            order = sorted(range(512), key=lambda expert: (-scores[expert], old_rank[(layer, expert)]))
            by_layer.append(iter(order))
        return [(layer, next(by_layer[layer])) for layer, unused in old]

    def resident(pairs):
        return {p for i in range(4) for p in [x for x in pairs if owner(x[0]) == i][:SLOTS[i]]}

    reconstructed = rank(range(3))
    assert reconstructed == candidate
    assert encode_profile(reconstructed) == (D / 'expert-profile-t1-layer-preserving.bin').read_bytes()
    old_set, new_set = resident(old), resident(candidate)
    assert len(old_set) == len(new_set) == sum(SLOTS) == 15944
    assert len(new_set - old_set) == len(old_set - new_set) == 2231
    quotas = [sum(layer == l for layer, expert in old_set) for l in range(48)]
    assert quotas == [sum(layer == l for layer, expert in new_set) for l in range(48)] == analysis['layer_resident_quotas']
    blobs = {}
    # Read literal type/block tables without importing or executing the packer.
    geometry = {}
    for node in ast.parse((G / 'tools/gguf_reader.py').read_text()).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in ('GGML_TYPES', 'BLOCK_GEOMETRY'):
                geometry[node.target.id] = ast.literal_eval(node.value)
    assert set(geometry) == {'GGML_TYPES', 'BLOCK_GEOMETRY'}
    native_layout = []
    offset = 0
    for line in (D / 'inputs/native_experts.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        fields = line.split()
        layer, gu, down, start, size = map(int, fields[:5])
        assert layer == len(blobs) and start == offset and size > 0 and size % 256 == 0
        gu_name, down_name = (geometry['GGML_TYPES'][t] for t in (gu, down))
        gu_block, gu_bytes = geometry['BLOCK_GEOMETRY'][gu_name]
        down_block, down_bytes = geometry['BLOCK_GEOMETRY'][down_name]
        assert 2560 % gu_block == 0 and 640 % down_block == 0
        gu_row = 2560 // gu_block * gu_bytes
        down_row = 640 // down_block * down_bytes
        assert size == 2 * gu_row * 640 + down_row * 2560
        native_layout.append(dict(layer=layer, gu_type=gu_name, down_type=down_name,
                                  gu_row_bytes=gu_row, down_row_bytes=down_row, blob_bytes=size))
        blobs[layer] = size
        offset += size * 512
    assert len(blobs) == 48 and offset == 56177459200
    owner_result = []
    for i in range(4):
        before = [p for p in old if owner(p[0]) == i]
        after = [p for p in candidate if owner(p[0]) == i]
        assert [p[0] for p in before] == [p[0] for p in after]
        # All prefix sums equal, including prefixes beyond currently selected slots.
        for guard in (0, 1, 80, 256, 4096):
            a = b = 0
            for left, right in zip(before, after):
                a += (blobs[left[0]] + guard + 255) // 256 * 256
                b += (blobs[right[0]] + guard + 255) // 256 * 256
                assert a == b
        wanted = sum(blobs[layer] for layer, expert in before[:SLOTS[i]])
        assert wanted == sum(blobs[layer] for layer, expert in after[:SLOTS[i]])
        additions = len(set(after[:SLOTS[i]]) - set(before[:SLOTS[i]]))
        removals = len(set(before[:SLOTS[i]]) - set(after[:SLOTS[i]]))
        assert additions == removals == analysis['owners'][i]['added_resident_pairs']
        assert wanted == analysis['owners'][i]['requested_slot_bytes_guard0']
        owner_result.append(dict(owner=i, slots=SLOTS[i], bytes=wanted, replacements=additions,
                                 all_prefix_strides_equal=True))
    assert [r['bytes'] for r in owner_result] == [9459891200, 9384524800, 9300428800, 8098073600]

    def measure(task, selected):
        hits = sum(frequency[task][layer][expert] for layer, expert in selected)
        entries = 10 * sum(layer_rows[task])
        owners = []
        for i in range(4):
            n = 10 * sum(layer_rows[task][CUTS[i]:CUTS[i + 1]])
            h = sum(frequency[task][l][e] for l, e in selected if owner(l) == i)
            owners.append(dict(owner=i, hits=h, misses=n - h, entries=n, hit_fraction=h / n))
        return dict(hits=hits, misses=entries - hits, entries=entries, hit_fraction=hits / entries, owners=owners)

    estimates = []
    for i, task in enumerate(TASKS):
        old_count, fit = measure(i, old_set), measure(i, new_set)
        loo = measure(i, resident(rank([j for j in range(3) if j != i])))
        result = dict(task_id=task, actual_task_status=summaries[i]['status'], old=old_count,
                      training_fit=fit, leave_one_task_out=loo,
                      fit_miss_reduction_percent=100 * (old_count['misses'] - fit['misses']) / old_count['misses'],
                      leave_one_task_out_miss_reduction_percent=100 * (old_count['misses'] - loo['misses']) / old_count['misses'])
        assert result == analysis['estimates'][i]
        estimates.append(result)

    source_proof = read(D / 'allocation-source-proof.json')
    v4_text = (V4 / 'src/program/generate.cpp').read_text()
    excerpt_checks = []
    for relative, proof in source_proof['sources'].items():
        source = G / relative
        assert sha(source) == proof['sha256']
        lines = source.read_text().splitlines()
        for excerpt in proof['excerpts']:
            actual = '\n'.join(lines[excerpt['first'] - 1:excerpt['last']])
            assert actual == excerpt['text']
            check = dict(source=relative, first=excerpt['first'], last=excerpt['last'], G_bytes_exact=True)
            if relative == 'src/program/generate.cpp':
                assert v4_text.count(actual) == 1
                check['v4_first'] = v4_text[:v4_text.index(actual)].count('\n') + 1
                check['v4_bytes_exact'] = True
            excerpt_checks.append(check)
    source_ranges = {
        'CMakeLists.txt': [(161, 172)],
        'include/strata/core/expert_cache.hpp': [(98, 100), (152, 163)],
        'include/strata/kernels/cpu/expert_layout.hpp': [(18, 40)],
        'include/strata/kernels/cpu/expert.hpp': [(36, 49)],
        'src/kernels/cpu/expert_layout.cpp': [(432, 446), (479, 491)],
        'src/kernels/cpu/native_expert.cpp': [(59, 96), (133, 149), (194, 205)],
        'src/prefill/moe_mmq.cu': [(181, 183), (676, 682)],
        'src/prefill/prefill.cpp': [(2618, 2622), (4774, 4782)],
        'src/core/expert_cache.cpp': [(75, 141), (572, 590)],
        'src/core/expert_source.cpp': [(3652, 3658), (3805, 3850), (3883, 3925), (4021, 4053), (4070, 4105)],
        'src/core/verify.cpp': [(100, 113), (152, 159), (4732, 4760)],
        'tools/make_profile.py': [(47, 70)],
        'tools/gguf_reader.py': [(19, 48)],
    }
    sources = {}
    for relative, ranges in source_ranges.items():
        path = G / relative
        data = path.read_bytes()
        # v4 has only a generate.cpp delta; these sources must be the actual I15/v4 sources.
        baseline = subprocess.run(['git', '-C', str(G), 'show', BASE + ':' + relative],
                                  check=True, stdout=subprocess.PIPE).stdout
        assert data == baseline, relative
        lines = data.decode().splitlines()
        sources[relative] = dict(sha256=sha(path), byte_equal_v4_base=True,
                                 excerpts=[dict(first=a, last=b, text='\n'.join(lines[a - 1:b])) for a, b in ranges])
    v4_ranges = [(1376, 1422), (6480, 6505), (6618, 6669), (6786, 6865),
                 (9862, 9899), (11682, 11694), (16675, 16693), (17930, 17942)]
    # Position-sensitive snippets already checked above. Extra v4 excerpts are evidence,
    # not assertions that unrelated G offsets are universal across runtime versions.
    v4_lines = v4_text.splitlines()
    sources['v4/src/program/generate.cpp'] = dict(sha256=sha(V4 / 'src/program/generate.cpp'),
        excerpts=[dict(first=a, last=b, text='\n'.join(v4_lines[a - 1:b])) for a, b in v4_ranges])
    build = read(A / 't1-roleview-i15-runtime-v4-build-receipt.json')
    source_receipt = read(A / 't1-roleview-i15-runtime-v4-source-receipt.json')
    assert build['ELF'] == ELF and build['all_existing_libraries_byte_identical']
    assert build['source_receipt_sha256'] == sha(A / 't1-roleview-i15-runtime-v4-source-receipt.json')
    assert source_receipt['base_commit'] == BASE and source_receipt['only_source_delta'] == ['src/program/generate.cpp']
    assert '-DSTRATA_HIP_GFX906=ON' in source_receipt['configure']
    assert '-DCMAKE_HIP_ARCHITECTURES=gfx906' in source_receipt['configure']

    manifest = read(RUN / 'manifest.json')
    runtime = read(RUN / 'runtime-evidence.json')
    flags = manifest['owned_environment']['flags']
    assert manifest['engine_sha256'] == ELF and manifest['profile_sha256'] == sha(D / 'inputs/deployed-profile.bin')
    assert runtime['owner_slots'] == list(SLOTS) and runtime['native_MTP_width'] == 2 and runtime['verifier_capacity'] == 6
    assert flags['STRATA_ROUTE_TAIL_SKIP'] == '0' and flags['STRATA_UD_T1_CPU_ROLE_VIEW'] == '1'
    assert not set(flags) & {'STRATA_ROUTE_RESIDENT', 'STRATA_ROUTE_RESIDENT_MTP', 'STRATA_ROUTE_RESIDENT_RANKS',
                             'STRATA_FS_SLOTS', 'STRATA_IQ_MT_MIN', 'STRATA_IQ3S_MT1'}
    engine_log = (RUN / 'engine.log').read_text()
    command = shlex.split(engine_log.splitlines()[0].split('engine started: ', 1)[1])
    expected_options = {'--adapt-every': '0', '--pcie-frac': '0', '--layer-split': '10,23,36',
                        '--prefill': '4096', '--pipeline-windows': '2', '--spec': '6', '--mtp-max-t': '2',
                        '--vram-reserve-mib': '1600', '--vram-reserve-later-mib': '2300',
                        '--kv': 'int8', '--kv-resident': '32768', '--max-context': '393216',
                        '--dump-routing': '/work/routing.bin', '--suffix-draft': '0'}
    for option, value in expected_options.items():
        assert command.count(option) == 1 and command[command.index(option) + 1] == value
    assert '--no-prefill-borrow' in command and '--mmap-experts' in command
    assert '--loop-adapter' not in command and '--expert-profile-save' not in command
    raw_slots = [int(re.search(r'expert cache (\d+) slots,', engine_log).group(1))]
    raw_slots += [int(x[1]) for x in re.findall(r'layer split: CUDA([123]) runs layers \d+-\d+, expert cache (\d+) slots', engine_log)]
    assert raw_slots == list(SLOTS)
    swap_counts = re.findall(r'([\d.]+) swaps/window', engine_log)
    assert len(swap_counts) == 27 and all(float(x) == 0 for x in swap_counts)
    assert 'route-resident:' not in engine_log and 'Foresight:' not in engine_log
    assert evidence['includes_rejected_and_known_rows'] and evidence['already_executed_doomed_rows_retained']
    assert evidence['cpu_adaptation'] == 0 and not evidence['accepted_only'] and not evidence['bulk_prefill_included']
    assert analysis['actual_speed_gain_claim'] is False and analysis['production_promoted'] is False
    assert root['all_tasks_passed'] is False and root['tests_passed'] == 2 and root['tests_failed'] == 1
    packet_after = {str(p.relative_to(D)): sha(p) for p in sorted(D.rglob('*')) if p.is_file()}
    assert packet_after == packet_before
    report = dict(
        status='INDEPENDENT_NC_PROFILE_BINARY_RAW_FREQUENCY_RANKING_ALLOCATION_REPLAY_PASS',
        GPU_launched=False, HTTP_launched=False, MI50_accessed=False, frozen_inputs_mutated=False,
        reviewed_preparer_sha256=sha(A / 'prepare_t1_profile_transplant_v1.py'),
        reproducer_sha256=sha(Path(__file__)), input_pins={str(p): h for p, h in PINS.items()},
        packet_files_sha256=packet_after, raw_files_verified=606,
        binary=dict(bytes=196632, header=[1, 48, 512, 24576, 24576], unique_pairs=24576,
                    reverse_map_exact=True, independent_encoded_bytes_exact=True, full_layer_sequence_exact=True),
        raw_routing=dict(total_records_including_warmup=len(trace) // 88, excluded_warmup_records=warm_rows,
                         excluded_warmup_bytes=29568, measured_records=968430, expert_ID_entries=9684300,
                         placeholders_all_zero=True, frequencies_recomputed_from_binary=True,
                         per_DONE_spans_and_task_association_replayed=True,
                         rejected_known_and_executed_doomed_retained=True, accepted_only=False, bulk_prefill=False),
        ranking=dict(exact_Fraction=True, equal_task_weight_per_layer=True, old_global_rank_ties=True,
                     candidate_byte_exact=True, LOO_recomputed=True),
        owner_ledger=owner_result, native_layout_formula_check=native_layout,
        added_resident_pairs=2231, removed_resident_pairs=2231,
        estimates=estimates, allocation_proof_excerpts=excerpt_checks, supplemental_source_proof=sources,
        actual_runtime=dict(ELF=ELF, owner_slots=raw_slots, no_IQ_overrides=True, roleview=True,
                            PW=2, spec=6, MTP=2, adapt_every=0, swap_counts_all_zero=True,
                            route_resident_bias_absent=True, Foresight_absent=True, owned_PP=4096,
                            unchanged_native_blob_formats=True),
        blockers=[], findings=[
            'All nine original allocation excerpts match their pinned G source bytes; all five generate excerpts occur exactly once unchanged in actual v4.',
            'Every owner-filtered slot keeps its original layer. Since native blob_bytes depends on layer only, all byte-prefix sums and offsets are equal for any unchanged guard.',
            'Guard zero is established by actual gfx906 build config plus moe_mmq.cu HIP/gfx906 definition and direct_slot_guard; it is not inferred solely from GPU identity.',
            'The profile header slots=24576 is the full ranking length, not an instruction to allocate 24576 GPU slots; per-owner byte budgets select prefixes.',
            'Native ordinary verify uses host_res and static plan. It does not enter the single-token compulsory-miss path; that path rejects native. Adaptation is explicitly off, not universally disabled merely because weights are native.',
            'The old profile fully fills each selected cache. Roleview admission rejects adaptation, Foresight, peers/helpers and elastic growth; owned prefill excludes cache loans.',
            'Warmup excluded; parser/tokenizer passed, runconfig remained turn_limit with no post-edit tests-pass time. No task failure was promoted to PASS.',
            'The original allocation proof ranges are correct but omit the supplemental compile define, native layout lookup, cache-open retry/shrink and static-dispatch evidence retained here.',
        ], limitations=[
            'No actual candidate process has allocated these bytes. Prefix invariance assumes identical available memory, startup policy and successful allocation. Check actual slots, allocation retries and per-owner bytes in both arms.',
            'Bytes are requested native slot payload/guard0 arena bytes, not total owner VRAM or allocator rounded physical backing.',
            'Frequency misses count expert-ID row entries. They are not distinct CPU jobs, weight-byte traffic, accepted-token misses or the DONE hit/miss denominator.',
            'LOO is offline reuse of three observed trajectories, including one failed task. It is not independent hardware generalization or measured speed.',
            'Moving experts CPU to GPU or GPU to CPU changes numerical reduction/activation paths even with identical quantized weights; this is a numerical placement policy, not an exact arithmetic optimization.',
            'Default IQ grouping remains unchanged, but changed routing trajectories and MTP acceptance can change later work. Fewer predicted misses cannot establish E2E speed or AgentOps quality.',
            'Direct resident prefill versus staged prefill can also change the selected computation path; this trace does not measure bulk-prefill demand.',
            'No main-state, long-context, HTTP, task quality or production qualification is awarded to the new placement by this host review.',
        ], next_measurement='One-variable same-ELF/default-CPU/PW2 roleON old-profile versus candidate-profile paired fresh processes, fixed owner budgets/reserves and owned PP4096. Fail closed on slot/geometry drift; measure PP, TG, TTFT, CPU jobs, per-owner time and native acceptance separately. Then unchanged AgentOps tasks/budgets with separate heldout semantic review; cross-placement token equality is recorded, not assumed.')
    if args.write:
        assert args.output.resolve().parent == A.resolve() and not args.output.exists()
        with args.output.open('x') as out:
            json.dump(report, out, indent=2)
            out.write('\n')
        print(json.dumps({'status': report['status'], 'output': str(args.output), 'sha256': sha(args.output)}))
    else:
        print(json.dumps({'status': report['status'], 'owner_ledger': owner_result,
                          'LOO_miss_reduction_percent': [e['leave_one_task_out_miss_reduction_percent'] for e in estimates],
                          'no_files_written': True}))


if __name__ == '__main__':
    main()
