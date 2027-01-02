"""Synthetic teacher-forced holdout. No engine, external services or calibration rows."""
import json
from datetime import date, timedelta
from statistics import median


def user(text):
    return dict(role='user', content=text)


def answer(rationale, text):
    return dict(role='assistant', reasoning_content=rationale, content=text)


def dialogue(name, category, *messages):
    return name, category, messages, []


def conversations():
    yield dialogue('returns', 'reasoning',
        user('Our online shop had fewer returns in both product lines this quarter, according to the '
             'team leads. Finance says the company return rate went up. Last quarter: 8 returns on '
             '400 standard orders and 10 on 100 custom orders. This quarter: 1 on 100 standard and '
             '36 on 400 custom. These are all the orders. Can both reports be right? Please check '
             'the numbers and suggest a fair comparison for the team meeting.'),
        answer('The leads might mean counts or rates. Compute both, then hold the product mix fixed '
               'to isolate the within-line change. The two quarters happen to have equal total volume.',
               'Both reports are right **if the leads mean return rates**, not counts.\n\n'
               '| Line | Last quarter | This quarter |\n|---|---:|---:|\n'
               '| Standard | 8/400 = 2% | 1/100 = 1% |\n'
               '| Custom | 10/100 = 10% | 36/400 = 9% |\n'
               '| Overall | 18/500 = 3.6% | 37/500 = 7.4% |\n\n'
               'Custom orders rose from 20% to 80% of sales by order count. That line still has '
               'the higher return rate, so the shift more than offset both improvements. Custom '
               'return **counts** actually rose from 10 to 36.\n\n'
               'For the meeting, show the actual overall rates alongside a comparison at last '
               'quarter’s mix. At 400 standard and 100 custom orders, this quarter’s rates imply '
               '4 + 9 = 13 returns, or **2.6%**, down one percentage point from 3.6%.'),
        user('Would the improvement disappear if we chose a 50/50 mix instead?'),
        answer('Each line has the same absolute rate change, so any common weights give that change.',
               'No. Equal weights give (2% + 10%)/2 = 6% last quarter and (1% + 9%)/2 = 5% '
               'this quarter. The drop is one percentage point for any fixed mix.'))

    yield dialogue('flooring', 'reasoning',
        user('Помоги заказать доску для настила. Надо 7 деталей по 170 см и 5 по 120 см. '
             'На складе доски только по 4 метра. Склеивать обрезки нельзя, шириной пропила '
             'пока пренебрегаем. Продавец сложил длины и предлагает 5 досок. Хватит? '
             'Если нет, сколько брать и как раскроить?'),
        answer('Общая длина даёт только нижнюю границу. На одной доске три детали помещаются '
               'лишь в комбинации из трёх коротких: 170 + 120 + 120 уже больше 400. '
               'Пяти коротких хватит только на одну такую тройку.',
               'Нужно **6 досок**. Вот раскрой в сантиметрах:\n\n'
               '- 3 доски: по 170 + 170;\n- 1 доска: 170 + 120;\n'
               '- 2 доски: по 120 + 120.\n\n'
               'Получится 6 + 1 = 7 длинных деталей и 1 + 4 = 5 коротких.\n\n'
               'Продавец прав насчёт общей длины: нужно 17,9 м, а в пяти досках есть 20 м. '
               'Но для 12 деталей на пяти досках хотя бы две доски должны дать по три детали: '
               'четыре не поместятся даже короткие. Единственная возможная тройка — три по 120, '
               'ведь 170 + 120 + 120 = 410. Для двух троек нужно шесть коротких деталей, '
               'а в заказе их только пять.'),
        user('А если пила съедает 4 мм на каждый рез? Торцы уже ровные.'),
        answer('Проверить самую плотную пару с двумя резами. Потери не могут сделать пять досок достаточными.',
               'Раскрой остаётся тем же. Даже на самой загруженной доске уйдёт '
               '2 × 1700 + 2 × 4 = 3408 мм из 4000. Берите шесть.'))

    yield dialogue('standby', 'reasoning',
        user('We have two spare pumps. On a given day there is a 4% chance of a shared power '
             'outage, which disables both. Otherwise each spare independently fails to start '
             'with probability 10%. A technician tested the first spare today and it failed. '
             'What is the chance the second will work? No other information is available. '
             'Explain why the unconditional reliability figure might mislead the dispatcher.'),
        answer('Separate outage days from powered days before conditioning. The observed failure '
               'includes all outage days and one tenth of powered days. Only powered days can '
               'contribute a working second pump.',
               'The second pump has about a **63.5%** chance of starting. Imagine 10,000 days '
               'with these probabilities. The expected counts are:\n\n'
               '- 400 outage days: both fail.\n- 9,600 powered days: the first fails on 960, '
               'and on 90% of those (864 days) the second works.\n\n'
               'The first failed on 400 + 960 = 1,360 days, so the conditional probability is '
               '864/1,360 = 54/85. Before testing, the second pump’s chance was '
               '0.96 × 0.90 = 86.4%. A failed first test makes a shared outage more likely; '
               'independence applies only when we know power is available.'),
        user('We can check the power indicator for free. If it confirms power, should I use 86.4%?'),
        answer('With power confirmed the outage branch drops out. The first test then carries no information about the second.',
               'Use **90%**, assuming the indicator is accurate and power stays on. The 86.4% '
               'figure includes a risk of no power that you have just ruled out.'))

    yield dialogue('gaps', 'coding',
        user('I need a Python function gaps(lo, hi, bookings) for a calendar. All intervals are '
             'half-open integer minutes. Return free intervals inside [lo, hi), sorted, with '
             'no empty entries. Bookings is an unsorted one-shot iterable of pairs. Entries '
             'can overlap or extend past the window. Ignore empty or reversed entries. '
             'Please include tests and the time and space costs.'),
        answer('Sweep by start time with a cursor marking the first unprocessed minute. Nested '
               'bookings must not move it backwards. Clipping also handles entries outside the window.',
               '''```python
def gaps(lo, hi, bookings):
    if hi <= lo:
        return []
    free = []
    cursor = lo
    for start, end in sorted(bookings):
        start = max(start, lo)
        end = min(end, hi)
        if end <= start:
            continue
        if cursor < start:
            free.append((cursor, start))
        cursor = max(cursor, end)
        if cursor == hi:
            break
    if cursor < hi:
        free.append((cursor, hi))
    return free

slots = iter([(8, 15), (3, 7), (-1, 2), (4, 5), (8, 6), (2, 2)])
assert gaps(0, 10, slots) == [(2, 3), (7, 8)]
assert gaps(1, 4, []) == [(1, 4)]
assert gaps(1, 4, [(1, 3), (3, 4)]) == []
assert gaps(5, 5, []) == []
```

Once the next valid start is beyond `cursor`, no later booking can cover the gap before that start. Taking the maximum end keeps nested bookings from reopening busy time. Sorting consumes the iterable once and dominates the cost: O(n log n) time and O(n) space.'''),
        user('What changes if the feed is already ordered by start, but not by end?'),
        answer('Equal starts only affect the maximum end. Sorting by the second coordinate is unnecessary.',
               'Replace `for start, end in sorted(bookings):` with `for start, end in bookings:`. '
               'Ties can arrive in either order. The scan now takes O(n) time and O(1) extra '
               'space besides the returned list, and can stop consuming the feed early.'))

    yield dialogue('readings', 'coding',
        user('В SQLite есть sensors(id INTEGER PRIMARY KEY, label TEXT) и '
             'samples(seq INTEGER PRIMARY KEY, sensor_id INTEGER, ts INTEGER, value REAL). '
             'Нужна строка на каждый датчик, даже если данных нет: id, label, время и значение '
             'последнего замера строго до :cutoff. При совпадении времени брать больший seq. '
             'NULL в value — настоящий замер, не пропускаем. Как написать запрос и какой '
             'индекс добавить? Замеров миллионы, датчиков несколько сотен.'),
        answer('Для малого числа датчиков выгодно искать один ключ на датчик в упорядоченном '
               'индексе. Внешнее соединение сохранит датчики без подходящего ключа.',
               '''```sql
CREATE INDEX IF NOT EXISTS samples_latest
    ON samples(sensor_id, ts DESC, seq DESC);

SELECT s.id, s.label, m.ts, m.value
FROM sensors AS s
LEFT JOIN samples AS m ON m.seq = (
    SELECT x.seq
    FROM samples AS x
    WHERE x.sensor_id = s.id AND x.ts < :cutoff
    ORDER BY x.ts DESC, x.seq DESC
    LIMIT 1
)
ORDER BY s.id;
```

Подзапрос ищет `seq` отдельно для каждого датчика. Индекс позволяет начать с нужного датчика и границы времени, а при равном времени первым будет наибольший `seq`. Само значение читаем по первичному ключу.

Если замера нет, `LEFT JOIN` вернёт `NULL` в обоих полях замера. Если замер есть, но значение отсутствует, время останется видимым. Условие по времени важно применить **до** `LIMIT 1`, а не во внешнем `WHERE`.'''),
        user('Как быстро проверить крайние случаи на пустой базе с этими таблицами?'),
        answer('Нужны совпадение времён, запись ровно на границе и датчик без записей.',
               '''Вставьте тестовые данные и выполните запрос с `:cutoff = 100`:

```sql
INSERT INTO sensors VALUES (1, 'A'), (2, 'B');
INSERT INTO samples VALUES
    (7, 1, 90, 2.5), (8, 1, 90, NULL), (9, 1, 100, 4.0);
```

Ожидаются `(1, 'A', 90, NULL)` и `(2, 'B', NULL, NULL)`. Запись 9 исключается, а из записей 7 и 8 побеждает 8.'''))

    yield dialogue('chunks', 'coding',
        user('My Node.js importer receives an async iterable of Uint8Array chunks, not lines. '
             'Write an async generator for UTF-8 lines without third-party packages. Accept LF '
             'and CRLF, including across chunks. Preserve blank lines and lone carriage returns, '
             'emit a final unterminated line, and reject malformed UTF-8. Avoid rescanning long '
             'partial lines every time another chunk arrives.'),
        answer('Use one streaming decoder, including a final flush for truncated code points. '
               'Search only newly decoded text. Strip a single CR only when an LF has actually '
               'arrived, after assembling any previous fragments.',
               '''```js
async function* lines(chunks) {
  const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
  let parts = [];
  for await (const chunk of chunks) {
    const text = decoder.decode(chunk, { stream: true });
    let start = 0;
    for (;;) {
      const end = text.indexOf('\\n', start);
      if (end < 0) break;
      parts.push(text.slice(start, end));
      const line = parts.join('');
      parts = [];
      yield line.endsWith('\\r') ? line.slice(0, -1) : line;
      start = end + 1;
    }
    if (start < text.length) parts.push(text.slice(start));
  }
  parts.push(decoder.decode());
  const tail = parts.join('');
  if (tail.length) yield tail;
}
```

`stream: true` retains incomplete byte sequences. The final `decode()` throws if one is still incomplete. `ignoreBOM: true` preserves an initial U+FEFF as data. Each fragment is scanned once for LF and joined once per line, so processing is linear in input size. Memory depends on the largest line and chunk, not the number of lines.'''),
        user('Show a regression test that splits both a character and a CRLF. Use Node assert.'),
        answer('The two bytes C3 A9 encode é. Follow the split delimiter with a second LF and an unterminated CR.',
               '''Append this in an ES module:

```js
import assert from 'node:assert/strict';

const input = [Uint8Array.of(0xc3), Uint8Array.of(0xa9, 13),
               Uint8Array.of(10, 10, 120, 13)];
const result = [];
for await (const line of lines(input)) result.push(line);
assert.deepEqual(result, ['é', '', 'x\\r']);
```'''))


def check(actual, expected):
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f'panel fixture mismatch: {actual!r} != {expected!r}')
    return actual


class Trace:
    """Run each call against a fresh local fixture before serializing its observation."""
    def __init__(self, prompt, function, description, **types):
        self.messages = [user(prompt)]
        self.function = function
        props = {k: dict(type=v) for k, v in types.items()}
        self.schema = dict(name=function.__name__, description=description,
                           parameters=dict(type='object', properties=props, required=list(props)))

    def call(self, rationale, expected, **args):
        result = check(self.function(**args), expected)
        key = str(len(self.messages))
        fn = dict(name=self.schema['name'], arguments=args)
        request = dict(id=key, type='function', function=fn)
        self.messages.append(dict(answer(rationale, ''), tool_calls=[request]))
        self.messages.append(dict(role='tool', tool_call_id=key,
                                  content=json.dumps(result, ensure_ascii=False)))
        return result

    def finish(self, name, category, rationale, text):
        self.messages.append(answer(rationale, text))
        return name, category, self.messages, [dict(type='function', function=self.schema)]


def traces():
    def meter(site, day):
        readings = {'Elm': [8842, 8875, 8927, 8970]}
        return dict(kWh=readings[site][date.fromisoformat(day).day - 1])

    t = Trace('What did electricity cost at Elm for April 2 and 3, 2026 combined? '
              'We pay 19 cents per kWh plus 65 cents per day. Show the breakdown.',
              meter, 'Cumulative electricity reading at local midnight starting day (YYYY-MM-DD).',
              site='string', day='string')
    a = t.call('Start at midnight on April 2, before either day of usage.',
               {'kWh': 8875}, site='Elm', day='2026-04-02')
    b = t.call('The closing boundary is midnight on April 4, not April 3.',
               {'kWh': 8970}, site='Elm', day='2026-04-04')
    cost = check((b['kWh'] - a['kWh']) * 19 + 2 * 65, 1935)
    yield t.finish('meter', 'tools', 'Subtract the cumulative readings and add two daily charges.',
                   f'The total was **${cost / 100:.2f}**. Usage was 8,970 − 8,875 = 95 kWh, '
                   'costing $18.05. The two daily charges add $1.30.')

    def library(code):
        return {'Река': dict(id='B17', days=21), 'B17': dict(loan='2028-02-15')}[code]

    t = Trace('Когда мне вернуть книгу «Река»? Прибавь срок выдачи к дате получения. '
              'Напомни за три дня — просто укажи дату, ничего не ставь.',
              library, 'По названию — код и срок в днях, по коду — дата выдачи.', code='string')
    book = t.call('Сначала узнаю код книги и срок выдачи.', {'id': 'B17', 'days': 21}, code='Река')
    loan = t.call('По коду проверю дату получения экземпляра.', {'loan': '2028-02-15'}, code=book['id'])
    due = date.fromisoformat(loan['loan']) + timedelta(days=book['days'])
    check([due.isoformat(), (due - timedelta(days=3)).isoformat()], ['2028-03-07', '2028-03-04'])
    yield t.finish('loan', 'tools', 'В феврале 2028 года 29 дней. После 15 февраля остаётся 14 дней, ещё 7 приходятся на март.',
                   'Верните «Реку» **7 марта 2028 года** (15 февраля + 21 день). Дата для напоминания — '
                   '**4 марта**. Напоминание не устанавливал.')

    def sample(page):
        values = [18, None, 9, 25, 10, 11, 42, 13]
        return dict(ms=values[page:page+4], next=page+4 if page+4 < len(values) else None)

    t = Trace('Find the median latency over the whole run, ignoring missing readings. '
              'How many valid samples exceeded 20 ms?', sample,
              'Read latency samples from offset page (start at 0). Null next means done.', page='integer')
    first = t.call('Check the first page for missing values and a continuation offset.',
                   dict(ms=[18, None, 9, 25], next=4), page=0)
    last = t.call('Combine individual observations rather than averaging page medians.',
                  dict(ms=[10, 11, 42, 13], next=None), page=first['next'])
    valid = sorted(x for x in first['ms'] + last['ms'] if x is not None)
    check([median(valid), sum(x > 20 for x in valid)], [13, 2])
    yield t.finish('latency', 'tools', 'Seven valid readings put the median at the fourth value.',
                   'The median was **13 ms**. Two samples exceeded 20 ms: 25 and 42 ms. '
                   'The sorted readings were 9, 10, 11, 13, 18, 25, 42; one reading was missing.')

    stock = {'A': 6, 'B': 11}

    def reserve(bin, count):
        if count > stock[bin]:
            return dict(short=True, available=stock[bin])
        stock[bin] -= count
        return dict(reserved=count, left=stock[bin])

    t = Trace('Reserve eight brackets from A. If A is short, use B for the entire order. '
              'Check the remaining balance in the chosen bin.', reserve,
              'Atomic reservation from one bin; count zero checks balance.', bin='string', count='integer')
    t.call('Try the preferred bin first; a failed reservation cannot partially fill the order.',
           dict(short=True, available=6), bin='A', count=8)
    t.call('A is two short. Reserve all eight from B instead.', dict(reserved=8, left=3), bin='B', count=8)
    t.call('Read back B without making a second reservation.', dict(reserved=0, left=3), bin='B', count=0)
    check(stock, {'A': 6, 'B': 3})
    yield t.finish('brackets', 'agent', 'The balance matches the reservation receipt.',
                   'Reserved all **8 brackets from B** and verified that 3 remain. A had only 6, so I left it untouched.')

    agenda = {'зал': [9, 10, 12, 14, 15], 'Оля': [9, 12, 13, 14, 15], 'Игорь': [10, 12, 14, 15]}

    def free(name):
        return agenda[name]

    t = Trace('Найди самое раннее время для двухчасовой встречи Оли и Игоря в зале. '
              'Ничего не бронируй.', free, 'Начала свободных часовых слотов сегодня. Укажи имя или «зал».', name='string')
    room = t.call('Проверю, когда зал свободен два часа подряд.', [9, 10, 12, 14, 15], name='зал')
    olga = t.call('Из двух вариантов, в 9 и в 14, нужно выбрать доступные Оле.', [9, 12, 13, 14, 15], name='Оля')
    igor = t.call('Остаётся начало в 14. Проверю оба часа у Игоря.', [10, 12, 14, 15], name='Игорь')
    common = set(room).intersection(olga, igor)
    check(sorted(h for h in common if h+1 in common), [14])
    yield t.finish('meeting', 'agent', 'Общий час в 12 не подходит: в 13 зал занят.',
                   'Самое раннее время — **с 14:00 до 16:00**. Зал и оба участника свободны все два часа. Бронь не оформлял.')

    draft = ['pears', 'oats', 'tea']

    def basket(action, item):
        if action == 'remove':
            draft.remove(item)
        elif action != 'list':
            raise ValueError(action)
        return draft.copy()

    t = Trace('Check my grocery draft. If both tea and oats are there, remove only tea. '
              'Verify the final list. Do not place an order.', basket,
              'Draft actions: list (empty item) or remove (exact item).', action='string', item='string')
    before = t.call('Check both prerequisites before editing.', ['pears', 'oats', 'tea'], action='list', item='')
    if {'tea', 'oats'} <= set(before):
        t.call('Both are present, so remove tea and leave oats alone.', ['pears', 'oats'], action='remove', item='tea')
    after = t.call('Read the draft again to verify the change persisted.', ['pears', 'oats'], action='list', item='')
    check(after, [x for x in before if x != 'tea'])
    yield t.finish('basket', 'agent', 'The two remaining items match the original list minus tea.',
                   'I removed tea and confirmed that the draft now contains **pears and oats**. No order was placed.')


def cases(chat):
    """Stratify over generated tokens only. Spans are half-open target ID indices."""
    end = chat.tok.token_to_id('<|im_end|>')
    rows = []
    for name, category, messages, tools in [*conversations(), *traces()]:
        def render(history):
            return chat.prepare(dict(messages=list(history), tools=tools, reasoning_effort='xhigh',
                                     seed=0), 2048, 0).ids

        # Strip the trailing generation prompt. For every assistant turn, the live
        # prompt already includes the opening think tag and newline; do not score them.
        ids = render(messages)
        ids = ids[:len(ids) - ids[::-1].index(end)]
        spans, positions = [], []
        for i, message in enumerate(messages):
            if message['role'] != 'assistant':
                continue
            prefix = render(messages[:i])
            start = len(prefix)
            check(ids[:start], prefix)
            stop = ids.index(end, start) + 1
            spans.append([start, stop])
            positions.extend(range(start-1, stop-1))
        n = len(positions)
        if len(ids) > 1100 or n < 96:
            raise ValueError(f'{name}: length={len(ids)}, assistant={n}')
        selected = [positions[(2*i+1)*n//192] for i in range(96)]
        rows.append(dict(name=name, category=category, split='heldout', ids=ids, length=len(ids),
                         assistant_spans=spans, positions=selected))
    if sum(row['length'] for row in rows) > 10000:
        raise ValueError('panel token budget exceeded')
    return rows
