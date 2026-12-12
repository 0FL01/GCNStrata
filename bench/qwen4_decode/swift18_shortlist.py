"""CPU-only train fit and separate unlabelled native inputs. Run in the compact lab."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

LAB = Path('/home/radneon/strata-rd/swift18-compact')
RD = LAB.parent
V, K = 248320, 98304
TRAIN = 'a0fa020640ec80fe01fef862fc43c57ed1415d08905e3c75757891ba7cd52bd0'


def rank(ids):
    if ids.min() < 0 or ids.max() >= V:
        raise ValueError('bad candidate ID')
    freq = np.bincount(ids.ravel(), minlength=V)
    return np.sort(np.lexsort((np.arange(V), -freq))[:K]).astype('<i4')


def fit(r):
    path = RD/'swift16-hidden/train/pilot/hidden.bin'
    assert r.sha(path) == TRAIN
    tape = np.memmap(path, r.TRACE, 'r')
    assert len(tape) == 10655 and tape['ids'].shape == (10655, 7, 16)
    assert np.unique(tape['ids']).size == 19571
    # No generated text, proposal outcomes, reference labels or qualification inputs.
    return rank(tape['ids'])


def test(ids):
    assert len(ids) == K and ids[0] >= 0 and ids[-1] < V and (np.diff(ids) > 0).all()
    assert ids[-1] >= K
    # Independent membership oracle, including a tie across the cutoff.
    toy = np.arange(1, K + 2)
    assert np.array_equal(rank(np.append(toy, K+1)), np.r_[1:K, K+1])
    # Model both local and global top16 with ties and a sparse GPU3 winner.
    score = np.arange(V) % 97
    score[ids[-1]] = 100
    def top(rows):
        return np.lexsort((np.arange(len(rows)), -score[rows]))[:16]
    local = np.concatenate([top(rows) + i * (K//4) for i, rows in enumerate(np.split(ids, 4))])
    got = ids[local[top(ids[local])]]
    expected = sorted(ids.tolist(), key=lambda i: (-score[i], i))[:16]
    assert got.tolist() == expected and got[0] == ids[-1]


TASKS = {
    'planetarium': [
        'Верни интервалы видимости звезды по минутным отсчётам высоты над горизонтом. Ноль не считается. Ответь по-русски.',
        'Разбери журнал наблюдений: «Луна», «Юпитер», «а́льфа». Сгруппируй по NFC и сохрани первое написание. Ответь по-русски.'],
    'embroidery': [
        'По рядам схемы вышивки посчитай серии одинаковых стежков, не объединяя разные ряды. Используй символы 🧵, 🌿, ✨.',
        'Rotate a rectangular embroidery chart of Unicode strings by 90 degrees clockwise. A cell may contain 👩🏽‍🎨 or é.'],
    'tidepool': [
        'Interpolate tide heights at query times given strictly increasing timestamps. Handle exact endpoints and reject extrapolation.',
        'Emit a JSON array of contiguous low tide periods for an hourly sample list with null gaps. Gaps interrupt a period.'],
    'puppetry': [
        'Parse a puppet cue sheet with quoted CSV fields (台詞, 秒, 人形), preserving line breaks in quoted speech.',
        'Распредели роли кукольного спектакля по сценам. Выведи JSON со списком конфликтов, если актёр играет две роли одновременно.']}


def fresh(r):
    st = RD.parent/'strata'
    sys.path[:0] = [str(st/'serve'), str(st/'tools')]
    from frontend import ChatTemplate
    from strata_tokenizer import Tokenizer
    cfg = RD/'pp-screen-r1/swift12.json'
    assert r.sha(cfg) == 'f6832c5e7d92b07b1ad0ecb29b986b70db33738240c3f329e3d57f8fc7c901e2'
    path = Path(json.loads(cfg.read_text())['tokenizer'])
    tok = Tokenizer.from_dir(path)
    template = ChatTemplate(path/'chat_template.jinja')
    rows = []
    for family, tasks in TASKS.items():
        for j, task in enumerate(tasks):
            messages = [dict(role='system', content='Write a Python 3 function and two tests. Answer in the language of the question.'),
                        dict(role='user', content=task)]
            prompt = template.render(messages, tools=None, enable_thinking=False)
            ids = tok.encode(prompt, parse_special=True)
            assert tok.decode(ids) == prompt and task in prompt
            rows.append(dict(case=f'{family}-{j}', family=family, ids=ids, cap=384, effective_cap=384,
                             corpus_index=len(rows), input_sha256=r.ids_sha(ids),
                             request_sha256=hashlib.sha256(json.dumps(messages).encode()).hexdigest()))
    assert len({x['input_sha256'] for x in rows}) == 8
    r.disjoint(r.inputs('train'), rows)
    return rows


if __name__ == '__main__':
    if not __debug__ or Path.cwd() != LAB:
        raise SystemExit('run without -O in the compact lab')
    os.umask(0o077)
    sys.path.insert(0, str(RD/'swift16-hidden'))
    import swift16_hidden as r
    assert r.sha(r.__file__) == 'cc12c99682038c52e9b1c29cac22099cf220789d273edc021d0c8935a65555bb'
    ids = fit(r)
    test(ids)
    dest = LAB/'head4.bin'
    with dest.open('xb') as f:
        f.write(ids.tobytes())
    print('train-only', K, 'rows', r.sha(dest), flush=True)
    rows = fresh(r)
    dest = LAB/'fresh.private.jsonl'
    with dest.open('x') as f:
        for row in rows:
            print(json.dumps(row, sort_keys=True), file=f)
    print('fresh', len(rows), 'rows', r.sha(dest))
