"""One cold native Nemo pass, sibling questions, cancelled continuation and full KV.

From the repo root (requires regex, as for serve.nemo):
  python3 -B tools/nemo_oracle/retrieval.py --engine ./strata-nemo \
      --model /path/model.gguf --corpus /path/english-book.txt [--ctx 8192]

Supply enough UTF-8 English prose for the context. No cycling or downloads.
Timings are synchronous native protocol round trips including IPC, not GPU time.
"""

import argparse
import hashlib
import json
import sys
from contextlib import closing
from itertools import islice
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.nemo.chat import Output, render
from serve.nemo.engine import Engine
from serve.nemo.tekken import Tekken


def report(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def template(tok, user):
    return render(tok, {'reasoning_effort': 'low', 'messages': [
        {'role': 'user', 'content': user}]}, 4096)


def passage(tok, source, start, size):
    # Cut before a word rather than inside a UTF-8 code point or BPE word.
    end = start + size
    check(size > 32 and end < len(source), 'invalid passage budget')
    while end > start and not tok.raw[source[end]].startswith((b' ', b'\n')):
        end -= 1
    check(end > start + size - 32, 'expected space-separated English prose')
    return source[start:end]


def document(tok, source, ctx):
    # The checkpoint is inside the open user turn, just before any question.
    intro = ('Read the following annotated book. The archive staff inserted transfer '
             'notices among the paragraphs. Use those notices to answer the question.\n\n')
    prefix = template(tok, intro)[:-1]
    towns = 'Milton Dover Bristol Lincoln Oxford York Richmond Durham Chester Salem Kent Portland'.split()
    seals = '819463 572804 931257 426019 748532 163895 294671 650328 387156 514792 862043 705381'.split()
    cursor = 0
    positions = []
    budget = ctx - 1536
    for i, (town, seal) in enumerate(zip(towns, seals)):
        target = budget * (2 * i + 1) // (2 * len(towns))
        part = passage(tok, source, cursor, target - len(prefix))
        prefix.extend(part)
        cursor += len(part)
        positions.append(len(prefix))
        prefix.extend(tok.encode(f'\n\nArchive transfer notice: The collection from {town} '
                                 f'arrived intact. The seal on its crate bore the number {seal}.\n\n'))
    # Keep the common question wording on this side of the checkpoint so
    # even a 16K boundary inside a question cannot extend sibling reuse.
    lead = list(tok.encode('\n\nQuestion about the collection from'))
    part = passage(tok, source, cursor, budget - len(prefix) - len(lead))
    prefix.extend(part)
    cursor += len(part)
    prefix.extend(lead)
    questions = []
    for i in (1, 6, 3):
        text = (f' {towns[i]}: What seal number was recorded for that collection? '
                'Reply with only the six digits, no explanation.')
        suffix = [*tok.encode(text), tok.special['[/INST]']]
        if i == 3:  # Follow-up starts a new turn without the shared question lead.
            suffix = lead + suffix
        questions.append((suffix, seals[i]))
    (a, _), (b, _), _ = questions
    check(a[0] != b[0], 'siblings must immediately diverge')
    report('document', tokens=len(prefix), notice_offsets=positions, queried_indices=[1, 6, 3])
    return prefix, questions, cursor


def prefill(engine, name, ids, reused, cancel=False):
    command = 'P ' + ' '.join(map(str, ids))
    start = perf_counter_ns()
    previous = reused
    while True:
        kind, value = engine._exchange(command)
        elapsed = (perf_counter_ns() - start) / 1e9
        if kind == 'OK':
            check(not cancel, 'continuation ended without a cancellable MORE')
            check(value == reused, f'{name}: reused {value}, expected {reused}')
            report(name, tokens=len(ids), reused=value, seconds=elapsed,
                   new_tps=round((len(ids) - value) / elapsed, 2))
            return len(ids)
        check(kind == 'MORE' and previous < value < len(ids), f'{name}: invalid progress')
        if cancel:
            check(engine._exchange('X') == ('OK', 0), 'cancellation not acknowledged')
            report(name, committed=value, pending=len(ids) - value, seconds_to_more=elapsed)
            return value
        if name == 'cold' and (value == 8192 or value % 16384 == 0):
            report('cold_progress', tokens=value, seconds=elapsed, tps=round(value / elapsed, 2))
        previous = value
        command = 'C'


def decode(engine, tok, name, limit, expected=None, failures=None):
    output = Output(tok, [], allow_tools=False)
    ids, text = [], []
    start = perf_counter_ns()
    for _ in range(limit):
        token = engine.sample(0, 1, 1, 0)
        ids.append(token)
        text.extend(d.get('content', '') for d in output.feed(token))
        if output.done:
            break
    elapsed = (perf_counter_ns() - start) / 1e9
    text.extend(d.get('content', '') for d in output.finish())
    answer = ''.join(text).strip()
    report(name, generated=len(ids), seconds=elapsed, tps=round(len(ids) / elapsed, 2),
           eos=ids[-1] == tok.eos, expected=expected, content=answer[:96])
    if expected is not None and (ids[-1] != tok.eos or answer != expected):
        failures.append(name)
    check(not output.stopped, f'{name}: unexpected tool call')
    return ids


def probe(engine, tok, source, prefix, questions, cursor):
    failures = []
    base = prefill(engine, 'cold', prefix, 0)
    for name, index in [('A', 0), ('B', 1), ('replay_A', 0)]:
        suffix, expected = questions[index]
        prompt = prefix + suffix
        prefill(engine, 'branch_' + name, prompt, base)
        generated = decode(engine, tok, name, 160, expected, failures)
        if name == 'A':
            original = generated
    check(generated == original, 'rollback changed greedy tokens including reasoning')

    # Keep the actual assistant turn (including THINK and EOS). X drops pending
    # work, not the already committed rows. Require exact reuse on resubmission.
    history = prompt + generated
    suffix, expected = questions[2]
    turn = [tok.special['[INST]']] + list(tok.encode('Further pages from the book:\n\n'))
    size = engine.ctx - 256 - len(history) - len(turn) - len(suffix)
    prompt = history + turn + passage(tok, source, cursor, size) + suffix
    committed = prefill(engine, 'cancel', prompt, len(history), cancel=True)
    prefill(engine, 'resume', prompt, committed)
    history = prompt + decode(engine, tok, 'follow_up', 160, expected, failures)

    # Capacity is a separate check, not a claim that filler is retrieval. End
    # on a real sampled token, never pad with EOS or count allocated slots.
    task = 'Write a detailed 600-word essay about how archives preserve historical records.'
    prompt = history + [tok.special['[INST]'], *tok.encode(task), tok.special['[/INST]']]
    prefill(engine, 'continue', prompt, len(history))
    tail = decode(engine, tok, 'capacity', engine.ctx - len(prompt))
    check(len(prompt) + len(tail) == engine.ctx, 'early stop before full context')
    report('filled', prompt=len(prompt), output=len(tail), total=engine.ctx, failed_retrieval=failures)
    check(not failures, f'retrieval failed: {failures}')
    report('pass')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--ctx', type=int, default=350000)
    args = parser.parse_args()
    if not 4096 <= args.ctx <= 350000:
        parser.error('expected 4096 <= ctx <= 350000')
    tok = Tekken(args.model)
    prose = args.corpus.read_text(encoding='utf-8')
    source = list(islice(tok.encode(prose), args.ctx))
    if len(source) < args.ctx:
        parser.error(f'need {args.ctx} corpus tokens, got {len(source)}; supply more prose or lower --ctx')
    report('input', ctx=args.ctx, corpus_sha256=hashlib.sha256(prose.encode()).hexdigest())
    prepared = document(tok, source, args.ctx)
    with closing(Engine(args.engine, args.model, args.ctx)) as engine:
        probe(engine, tok, source, *prepared)


if __name__ == '__main__':
    main()
