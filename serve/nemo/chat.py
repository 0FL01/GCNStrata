"""Text subset of mistral-common InstructTokenizerV15 and incremental output."""

import codecs
import json
import uuid
from itertools import groupby


class Invalid(ValueError):
    """Only constant, client-safe messages belong here."""


class EngineError(RuntimeError):
    pass


def require(condition, message='invalid chat request'):
    if not condition:
        raise Invalid(message)


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def function(item):
    require(isinstance(item, dict) and item.get('type', 'function') == 'function')
    fn = item.get('function')
    require(isinstance(fn, dict) and isinstance(fn.get('name'), str) and fn['name'].strip())
    return fn


def tools_for(request):
    choice = request.get('tool_choice', 'auto')
    require(choice in ('auto', 'none'), 'only auto and none tool_choice are supported')
    tools = request.get('tools', [])
    require(isinstance(tools, list))
    result = []
    names = set()
    for tool in tools:
        fn = function(tool)
        require(fn['name'] not in names, 'duplicate tool name')
        names.add(fn['name'])
        description = fn.get('description', '')
        parameters = fn.get('parameters', {})
        require(isinstance(description, str) and isinstance(parameters, dict))
        result.append({'type': 'function', 'function': {
            'name': fn['name'], 'description': description, 'parameters': parameters}})
    return result if choice == 'auto' else []


def chunks(message, assistant):
    for key in ('reasoning_content', 'reasoning'):
        require(message.get(key) is None or (assistant and isinstance(message[key], str)))
    require(assistant or message.get('tool_calls') is None, 'tool calls require assistant role')
    reasoning = message.get('reasoning_content') or message.get('reasoning')
    if reasoning:
        require(assistant and isinstance(reasoning, str))
        yield 'thinking', reasoning
    content = message.get('content')
    if content is None and assistant:
        return
    if isinstance(content, str):
        yield 'text', content
        return
    require(isinstance(content, list))
    for part in content:
        require(isinstance(part, dict))
        kind = part.get('type')
        require(kind == 'text' or (assistant and not reasoning and kind == 'thinking'),
                'unsupported content part; text only')
        require(isinstance(part.get(kind), str))
        if kind == 'thinking':
            closed = part.get('closed', True)
            require(type(closed) is bool, 'invalid thinking.closed')
            yield 'thinking' if closed else 'open_thinking', part[kind]
        else:
            yield kind, part[kind]


def render(tok, request, ctx):
    messages = request.get('messages')
    require(isinstance(messages, list) and messages and all(isinstance(m, dict) for m in messages))
    effort = request.get('reasoning_effort')
    if effort is None:
        effort = 'high'
    require(effort in ('low', 'high', 'max'), 'reasoning_effort must be low, high or max')
    tools = tools_for(request)
    ids = [tok.bos]

    def text(value):
        for token in tok.encode(value):
            ids.append(token)
            require(len(ids) < ctx, 'context length exceeded')

    def block(tag, value):
        ids.append(tok.special[f'[{tag}]'])
        text(value)
        ids.append(tok.special[f'[/{tag}]'])

    first = True
    pending = []
    for role, group in groupby(messages, key=lambda m: m.get('role')):
        batch = list(group)
        if role == 'tool':
            results = {}
            for m in batch:
                key = m.get('tool_call_id') or m.get('call_id')
                require(isinstance(key, str) and key not in results, 'invalid tool result id')
                results[key] = m
            require(set(pending) == results.keys(), 'tool results do not match tool calls')
            for key in pending:
                block('TOOL_RESULTS', ''.join(v for _, v in chunks(results[key], False)))
            pending.clear()
            continue
        require(not pending, 'missing tool results')
        if role in ('system', 'developer'):
            for m in batch:
                block('SYSTEM_PROMPT', ''.join(v for _, v in chunks(m, False)))
        elif role == 'user':
            if first:
                if tools:
                    block('AVAILABLE_TOOLS', dumps(tools))
                block('MODEL_SETTINGS', dumps({'reasoning_effort': effort}))
                first = False
            turns = (''.join(v for _, v in chunks(m, False)) for m in batch)
            block('INST', '\n\n'.join(filter(None, turns)))
        elif role == 'assistant':
            calls = []
            for i, m in enumerate(batch):
                if i and m.get('content'):
                    text('\n\n')
                for kind, value in chunks(m, True):
                    if kind == 'open_thinking':
                        ids.append(tok.special['[THINK]'])
                        text(value)
                    elif kind == 'thinking':
                        block('THINK', value)
                    else:
                        text(value)
                entries = m.get('tool_calls')
                if entries is None:
                    entries = []
                require(isinstance(entries, list))
                require(entries or m.get('content') or m.get('reasoning_content') or m.get('reasoning'),
                        'empty assistant message')
                calls.extend(entries)
            for call in calls:
                fn = function(call)
                key = call.get('id')
                require(isinstance(key, str) and key and key not in pending, 'invalid tool call id')
                pending.append(key)
                # The v15 chat template passes string arguments through verbatim.
                # Preserve the generated prefix, even when the harness is feeding
                # back an argument error so the model can correct its next call.
                args = fn.get('arguments')
                require(isinstance(args, (dict, str)), 'expected tool arguments')
                ids.append(tok.special['[TOOL_CALLS]'])
                text(fn['name'])
                ids.append(tok.special['[ARGS]'])
                text(args if isinstance(args, str) else dumps(args))
            ids.append(tok.eos)
        else:
            raise Invalid('unsupported message role')
    require(not first and not pending, 'expected user message and completed tool results')
    require(len(ids) < ctx, 'context length exceeded')
    return ids


class Output:
    """Interpret control IDs only. Never scan decoded user-visible text for tags."""
    def __init__(self, tok, stops, allow_tools=True):
        self.tok = tok
        self.decoder = codecs.getincrementaldecoder('utf8')('replace')
        self.mode = 'content'
        self.allow_tools = allow_tools
        self.stops = stops
        self.stopped = False
        self.held = ''
        self.done = False
        self.name = ''
        self.index = -1
        self.reasoning_tokens = 0

    def _emit(self, value, final=False):
        if self.stops:
            value = self.held + value
            self.held = ''
            pos = min((value.find(s) for s in self.stops if s in value), default=-1)
            if pos >= 0:
                value = value[:pos]
                self.done = self.stopped = True
            elif not final:
                keep = max((i for s in self.stops for i in range(1, min(len(value) + 1, len(s)))
                            if value.endswith(s[:i])), default=0)
                if keep:
                    self.held = value[-keep:]
                    value = value[:-keep]
        if self.mode == 'name':
            self.name += value
            return []
        if self.mode == 'args':
            return [{'tool_calls': [{'index': self.index, 'function': {'arguments': value}}]}] if value else []
        if not value:
            return []
        if self.mode == 'reasoning':
            return [{'reasoning_content': value, 'reasoning': value}]
        return [{'content': value}]

    def finish(self):
        return self._emit(self.decoder.decode(b'', final=True), final=True)

    def feed(self, token):
        if not 0 <= token < len(self.tok.raw):
            raise EngineError()
        if token >= self.tok.count:
            self.reasoning_tokens += self.mode == 'reasoning'
            return self._emit(self.decoder.decode(self.tok.raw[token]))
        deltas = self.finish()
        self.decoder.reset()
        special = self.tok.special
        if token == self.tok.eos and self.mode == 'name':
            raise EngineError()
        if self.done or token == self.tok.eos:
            self.done = True
        elif token == special['[THINK]'] and self.mode == 'content':
            self.mode = 'reasoning'
        elif token == special['[/THINK]'] and self.mode == 'reasoning':
            self.mode = 'content'
        elif token == special['[TOOL_CALLS]'] and self.mode in ('content', 'args'):
            if not self.allow_tools:
                self.done = self.stopped = True
            else:
                self.mode = 'name'
                self.name = ''
        elif token == special['[ARGS]'] and self.mode == 'name' and self.name.strip():
            self.mode = 'args'
            self.index += 1
            deltas.append({'tool_calls': [{'index': self.index, 'type': 'function',
                                           'id': 'call_' + uuid.uuid4().hex,
                                           'function': {'name': self.name.strip(), 'arguments': ''}}]})
        else:
            raise EngineError()
        return deltas
