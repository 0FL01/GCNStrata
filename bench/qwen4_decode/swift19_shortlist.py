"""CPU-only train fit and separate unlabelled native inputs. Run in the compact lab."""
import hashlib
import json
import os
from pathlib import Path
import sys

import unicodedata

import numpy as np
import regex

LAB = Path('/home/radneon/strata-rd/swift19-compact')
RD = LAB.parent
V, K = 248320, 98304
TRAIN = 'a0fa020640ec80fe01fef862fc43c57ed1415d08905e3c75757891ba7cd52bd0'


def rank(ids):
    if ids.min() < 0 or ids.max() >= V:
        raise ValueError('bad candidate ID')
    freq = np.bincount(ids.ravel(), minlength=V)
    return np.sort(np.lexsort((np.arange(V), -freq))[:K]).astype('<i4')


def vocabulary(r):
    cfg = RD/'pp-screen-r1/swift12.json'
    assert r.sha(cfg) == 'f6832c5e7d92b07b1ad0ecb29b986b70db33738240c3f329e3d57f8fc7c901e2'
    path = Path(json.loads(cfg.read_text())['tokenizer'])
    assert r.sha(path/'vocab.json') == '4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4'
    assert r.sha(path/'token_type.json') == '4b6efcb1612066847b5ad7522d44908d311484f022bd521f470daa621c29db36'
    vocab = json.loads((path/'vocab.json').read_text())
    types = json.loads((path/'token_type.json').read_text())
    assert sorted(vocab.values()) == list(range(V)) and len(types) == V
    return path, vocab, types


def fit(r):
    from strata_tokenizer import UNICODE_TO_BYTE
    path = RD/'swift16-hidden/train/pilot/hidden.bin'
    assert r.sha(path) == TRAIN
    tape = np.memmap(path, r.TRACE, 'r')
    assert len(tape) == 10655 and tape['ids'].shape == (10655, 7, 16)
    trained = set(np.unique(tape['ids']).tolist())
    assert len(trained) == 19571
    original = rank(tape['ids'])
    assert hashlib.sha256(original.tobytes()).hexdigest() == '1eb2c4ee1e6b656c1420b38ea79bc4f8f3a01292db2b84ce5cddbdd8862a80dc'
    # No evaluation inputs, generated text, labels or proposal outcomes. GPT-2
    # byte alphabet characters must be inverted *before* classifying scripts.
    _, vocab, types = vocabulary(r)
    cy = regex.compile(r'\p{Script_Extensions=Cyrillic}')
    special, single_byte, cyrillic, fragments, symbols, singleton = (set() for _ in range(6))
    for token, i in vocab.items():
        if types[i] != 1:
            special.add(i)
            continue
        raw = bytes(map(UNICODE_TO_BYTE.__getitem__, token))
        if len(raw) == 1:
            single_byte.add(i)
        text = raw.decode('utf8', 'surrogateescape')
        if cy.search(text):
            cyrillic.add(i)
        if any(0xdc80 <= ord(x) <= 0xdcff for x in text):
            fragments.add(i)
        elif all(unicodedata.category(x)[0] in 'SPZMC' for x in text):
            symbols.add(i)
        elif not text.isascii() and len(text.strip()) == 1:
            singleton.add(i)
    assert len(single_byte) == 256 and len(special) == 276 and len(cyrillic) == 18582
    required = trained | special | single_byte | cyrillic | fragments | symbols | singleton
    assert len(required) < K
    fill = [i for i in range(V) if i not in required][:K-len(required)]
    ids = np.array(sorted(required.union(fill)), dtype='<i4')
    assert required <= set(ids) and len(set(ids) - trained) == 78733
    print('required', len(required), 'prefix fill', len(fill), 'last', fill[-1],
          'changed', len(set(ids) - set(original)), 'fragments', len(fragments),
          'symbols', len(symbols), 'singletons', len(singleton))
    return original, ids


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


# The first request warms the server. Every multilingual case is priced.
TASKS = [
    ('seed', 'sundials', 'Find the longest shadow in each hourly group of timestamped measurements.'),
    ('ru', 'beekeeping', 'По записям пасечника вычисли прирост массы каждого улья за неделю. Обработай пропуски и повторные даты.'),
    ('ru', 'restoration', 'В журнале реставратора названия красок записаны с разным регистром и буквой ё. Объедини записи без потери исходных вариантов.'),
    ('uk', 'weaving', 'За списком кольорів ниток знайди найкоротший повторюваний візерунок. Поясни випадок неповного повторення.'),
    ('el', 'fountains', 'Βρες το πρώτο χρονικό διάστημα που όλα τα σιντριβάνια είναι ανοιχτά, με δεδομένες λίστες διαστημάτων.'),
    ('ar', 'calligraphy', 'احسب عدد الحروف في كل سطر من مخطوطة عربية بعد تجاهل علامات التشكيل والمسافات. احتفظ بترتيب السطور.'),
    ('hi', 'monsoon', 'दैनिक वर्षा के आँकड़ों से लगातार बारिश वाले सबसे लंबे दौर की शुरुआत और अवधि निकालें। खाली दिन को विराम मानें।'),
    ('zh', 'tea', '根据茶叶批次、采摘日期和重量计算每月总重量，按时间排序，拒绝无效日期。'),
    ('ja', 'onsen', '温泉の温度記録から指定範囲を外れた連続区間を抽出し、欠測値で区間を分けてください。'),
    ('ko', 'ceremony', '행사별 시작 시각과 종료 시각을 받아 동시에 진행되는 행사의 최대 개수를 구하세요. 경계가 같은 경우를 설명하세요.'),
    ('th', 'orchids', 'จัดกลุ่มกล้วยไม้ตามเดือนที่ออกดอกและเรียงชื่อในแต่ละเดือนโดยไม่ให้ซ้ำกัน'),
    ('ka', 'vineyard', 'ყურძნის მოსავლის ჩანაწერებიდან იპოვე თითოეული ჯიშის საშუალო წონა და გამოტოვე ცარიელი ჩანაწერები.'),
    ('fr', 'heraldry', 'Regroupe les blasons par devise normalisée en NFC sans casser les symboles ⚜️ et 🛡️. Exporte le résultat en JSON UTF-8.')]


def fresh(r):
    from frontend import ChatTemplate
    from strata_tokenizer import Tokenizer
    path, _, _ = vocabulary(r)
    tok = Tokenizer.from_dir(path)
    template = ChatTemplate(path/'chat_template.jinja')
    rows = []
    for lang, family, task in TASKS:
        messages = [dict(role='system', content='Write a Python 3 function and two tests. Explain the approach in the language of the question.'),
                    dict(role='user', content=task)]
        prompt = template.render(messages, tools=None, enable_thinking=False)
        ids = tok.encode(prompt, parse_special=True)
        assert tok.decode(ids) == prompt and task in prompt
        rows.append(dict(case=f'{lang}-{family}', family=family, ids=ids, cap=384, effective_cap=384,
                         corpus_index=len(rows), input_sha256=r.ids_sha(ids),
                         request_sha256=hashlib.sha256(json.dumps(messages).encode()).hexdigest()))
    assert len({x['input_sha256'] for x in rows}) == 13
    r.disjoint(r.inputs('train'), rows)
    return rows


if __name__ == '__main__':
    if not __debug__ or Path.cwd() != LAB:
        raise SystemExit('run without -O in the compact lab')
    os.umask(0o077)
    sys.path.insert(0, str(RD/'swift16-hidden'))
    import swift16_hidden as r
    assert r.sha(r.__file__) == 'cc12c99682038c52e9b1c29cac22099cf220789d273edc021d0c8935a65555bb'
    sys.path[:0] = [str(RD.parent/'strata/serve'), str(RD.parent/'strata/tools')]
    for name, ids in zip(('original', 'unicode'), fit(r), strict=True):
        test(ids)
        dest = LAB/(name+'.bin')
        with dest.open('xb') as f:
            f.write(ids.tobytes())
        print(name, K, 'rows', r.sha(dest), flush=True)
    rows = fresh(r)
    dest = LAB/'fresh.private.jsonl'
    with dest.open('x') as f:
        for row in rows:
            print(json.dumps(row, sort_keys=True), file=f)
    print('fresh', len(rows), 'rows', r.sha(dest))
