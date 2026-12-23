"""Service order by conversation lineage (NEMO_ORDER, lab only).

One slot serves a conversation and everything it delegated. The order does not
change the cost of a request, only what the next one can already know.
Text stays in this process, bounded, and never reaches a log or a counter.
"""

import json
import threading
import time


ORDERS = ('observe', 'returns')
GRACE_S = 3.0  # A conversation that called a tool is expected back within this.
HOLD_S = 120.0  # Then a held request is served anyway, e.g. to deal with a runaway child.
POLL_S = 0.1
MATCH = 24  # Shorter arguments are too common to identify a conversation.
HEAD = 65536
CONVERSATIONS = 64


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from strings(item)


def outline(request):
    """First user text and the call arguments of a request that render() accepted."""
    text, args = None, {}
    for message in request['messages']:
        if text is None and message['role'] == 'user':
            text = message['content']
            if not isinstance(text, str):
                text = '\n'.join(part['text'] for part in text if part.get('type') == 'text')
            text = text.strip()[:HEAD]
        for call in message.get('tool_calls') or ():
            value = call['function']['arguments']
            try:
                found = list(strings(json.loads(value) if isinstance(value, str) else value))
            except (ValueError, RecursionError):
                continue  # The model may have written malformed arguments.
            for item in found:
                item = item.strip()[:HEAD]
                if len(item) >= MATCH:
                    args[item] = None
    return text, tuple(args)


def delegates(arg, text):
    # Clients may add notes around a delegated prompt. A command quoted in one is not a delegation.
    return len(arg) <= len(text) and (text.startswith(arg) or 2 * len(arg) >= len(text) and arg in text)


class Talk:
    def __init__(self, space, text, serial):
        self.space = space
        self.text = text
        self.serial = serial
        self.parent = 0
        self.children = set()
        self.jobs = 0
        self.until = 0.0

    def same(self, text):
        short = min(len(self.text), len(text))
        return short >= MATCH and self.text[:short] == text[:short]


class Visit:
    """One request, from its arrival in the queue until it gives back the slot."""

    def __init__(self, order, space, outline, check):
        self.order = order
        self.space = space
        self.text, self.args = outline
        self.check = check
        self.talk = None
        self.open = False  # Set by the caller if the client will come back with results.
        self.blind = False
        self.held = self.started = None
        self.left = False

    def __enter__(self):
        self.order.arrive(self)
        return self

    def __exit__(self, *_):
        self.order.leave(self)

    def start(self):
        self.order.start(self)

    def end(self):
        self.order.leave(self)

    def fields(self):
        held = self.started - self.held if self.held is not None else 0.0
        return f'talk={self.talk.serial} parent={self.talk.parent} blind={int(self.blind)} held_s={held:.3f}'


class Order:
    def __init__(self, mode, clock=time.monotonic):
        if mode not in ORDERS:
            raise ValueError('invalid service order')
        self.mode = mode
        self.clock = clock
        self.changed = threading.Condition()
        self.talks = []  # Least recently used first.
        self.waiting = []  # In order of arrival.
        self.running = None
        self.free_at = clock()
        self.serial = 0
        self.counts = {'delegated': 0, 'turns': 0, 'turn_s': 0.0, 'blind': 0, 'blind_s': 0.0,
                       'held': 0, 'held_s': 0.0, 'expired': 0, 'idle_s': 0.0}

    def visit(self, space, outline, check):
        return Visit(self, space, outline, check)

    def report(self):
        with self.changed:
            return {'mode': self.mode, 'talks': self.serial,
                    **{k: round(v, 3) for k, v in self.counts.items()}}

    def _talk(self, space, text):
        mine = [t for t in self.talks if t.space == space]
        talk = next((t for t in mine if t.text == text), None) or next((t for t in mine if t.same(text)), None)
        if talk:
            self.talks.remove(talk)
        else:
            self.serial += 1
            talk = Talk(space, text, self.serial)
        self.talks.append(talk)
        for old in self.talks[:-CONVERSATIONS]:
            if not old.jobs:
                self.talks.remove(old)
                for other in self.talks:
                    other.children.discard(old)
        return talk

    def _link(self, talk, args, other):
        # Only a later conversation can be a child, so there are no cycles to wait on.
        if (other.serial > talk.serial and other.space == talk.space and other not in talk.children
                and any(delegates(arg, other.text) for arg in args)):
            talk.children.add(other)
            if not other.parent:
                other.parent = talk.serial
                self.counts['delegated'] += 1

    def _awaited(self, talk, now):
        """Is anything this conversation delegated, at any depth, still being worked on?"""
        seen, stack = set(), list(talk.children)
        while stack:
            child = stack.pop()
            if child in seen:
                continue
            if child.jobs or now < child.until:
                return True
            seen.add(child)
            stack.extend(child.children)
        return False

    def _mark(self, now):
        for visit in self.waiting:
            visit.blind = visit.blind or self._awaited(visit.talk, now)

    def _next(self, now):
        for visit in self.waiting:
            if now - visit.arrived >= HOLD_S or not self._awaited(visit.talk, now):
                return visit
            if visit.held is None:
                visit.held = now
        return None

    def _admit(self, visit):
        with self.changed:
            if self.running is None and self._next(self.clock()) is visit:
                self.running = visit
                return True
            self.changed.wait(POLL_S)
            return False

    def arrive(self, visit):
        with self.changed:
            talk = visit.talk = self._talk(visit.space, visit.text)
            for other in self.talks:
                self._link(talk, visit.args, other)
            for other in self.waiting:
                self._link(other.talk, other.args, talk)
            talk.jobs += 1
            visit.arrived = self.clock()
            self.waiting.append(visit)
            self._mark(visit.arrived)
        if self.mode == 'returns':
            try:
                while not self._admit(visit):
                    visit.check()
            except BaseException:
                self.leave(visit)
                raise

    def start(self, visit):
        """The caller holds the engine."""
        with self.changed:
            now = visit.started = self.clock()
            self._mark(now)
            self.counts['idle_s'] += max(0.0, now - max(self.free_at, min(v.arrived for v in self.waiting)))
            self.waiting.remove(visit)
            self.running = visit
            if visit.held is not None:
                self.counts['held'] += 1
                self.counts['held_s'] += now - visit.held
                self.counts['expired'] += self._awaited(visit.talk, now)

    def leave(self, visit):
        with self.changed:
            if visit.left:
                return
            visit.left = True
            now = self.clock()
            if visit in self.waiting:
                self.waiting.remove(visit)
            if self.running is visit:
                self.running = None
                self.free_at = now
            visit.talk.jobs -= 1
            visit.talk.until = now + GRACE_S if visit.open else 0.0
            if visit.started is not None:
                seconds = now - visit.started
                self.counts['turns'] += 1
                self.counts['turn_s'] += seconds
                if visit.blind:
                    self.counts['blind'] += 1
                    self.counts['blind_s'] += seconds
            self.changed.notify_all()
