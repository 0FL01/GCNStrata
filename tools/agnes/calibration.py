"""A3 expert ranking split. Deliberately disjoint from both held-out panels."""
import json
from pathlib import Path


def cases(chat):
    root=Path(__file__).resolve().parents[2]
    rows=[row for row in json.loads(Path(__file__).with_name('oracle_cases.json').read_text())
          if row['split']=='calibration']
    def add(name,ids):
        rows.append(dict(split='calibration',category=name,ids=ids))
    # Text from tracked code unrelated to the two private Solo projects.
    for path in ('tools/agnes/source.py','tools/agnes/ple.py','src/agnes/gdn.hip'):
        add(path,chat.tok.encode((root/path).read_text(),add_special_tokens=False).ids[:640])
    def prompt(messages,tools=None):
        return chat.prepare(dict(messages=messages,tools=tools or [],seed=0,reasoning_effort='xhigh'),2048,0).ids
    def reply(plan,text,calls=None):
        return dict(role='assistant',reasoning_content=plan,content=text,tool_calls=calls or [])
    add('proof',prompt([
        dict(role='user',content='Докажи по индукции, что сумма первых n нечётных чисел равна квадрату n. Покажи, как это проверить в Python.'),
        reply('Удобно начать с пустой суммы и перейти от n к n+1, прибавив 2n+1. Проверка не заменяет доказательство.',
              'При n=0 обе части равны нулю. Пусть сумма первых n нечётных чисел равна n². Следующее число — 2n+1. '
              'Новая сумма равна n²+2n+1=(n+1)², что и требовалось.\n\n```python\nfor n in range(101):\n    assert sum(range(1, 2*n, 2)) == n**2\n```')]))
    fn=dict(type='function',function=dict(name='read',description='Read one project file.',
            parameters=dict(type='object',properties=dict(path=dict(type='string')),required=['path'])))
    def read(name):
        return [dict(type='function',id=name,function=dict(name='read',arguments=dict(path=name)))]
    add('tools',prompt([
        dict(role='user',content='Check which limit is applied by the export worker. Cite the setting and the call site.'),
        reply('Trace the configuration to its consumer before answering.', '',read('settings.py')),
        dict(role='tool',tool_call_id='settings.py',content='BATCH_LIMIT = 500\nQUEUE_LIMIT = 8192'),
        reply('Two different limits. Check whether the exporter uses the batch or queue limit.', '',read('worker.py')),
        dict(role='tool',tool_call_id='worker.py',content='from settings import BATCH_LIMIT\nexport(items[:BATCH_LIMIT])'),
        reply('The slice takes at most BATCH_LIMIT values.', 'At most 500 items per export. `settings.py` defines `BATCH_LIMIT = 500`, and `worker.py` passes `items[:BATCH_LIMIT]` to `export`.')],[fn]))
    for r in rows:
        r.update(length=len(r['ids']),positions=[])
        if r['length']>1100: raise ValueError('calibration context')
    return rows
