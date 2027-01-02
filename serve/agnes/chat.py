"""Text-only Agnes 3.1 Pro: pinned HF Jinja/BPE input and incremental output."""

import codecs
import json
import re
import secrets
from dataclasses import dataclass

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

EOS = (248046, 248044)
THINK, END_THINK = 248068, 248069
CALL, END_CALL = 248058, 248059


class Invalid(ValueError):
    pass


def require(ok, message='invalid chat request'):
    if not ok:
        raise Invalid(message)


def fail(message):
    raise Invalid(message)


def text(content):
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    require(isinstance(content, list))
    parts = []
    for item in content:
        require(isinstance(item, dict) and item.get('type') in ('text', 'input_text', 'output_text')
                and isinstance(item.get('text'), str), 'Agnes serving accepts only text')
        parts.append(item['text'])
    return ''.join(parts)


def history(messages):
    """The template has one system slot and positional (not ID-based) tool responses."""
    require(isinstance(messages, list) and messages)
    out, systems, pending, results = [], [], [], {}
    for m in messages:
        require(isinstance(m, dict))
        role, content = m.get('role'), text(m.get('content'))
        if role == 'tool':
            key = m.get('tool_call_id')
            require(key in pending and key not in results, 'unmatched tool result')
            results[key] = dict(role=role, content=content)
            if len(results) == len(pending):
                out.extend(results[k] for k in pending)
                pending.clear()
                results.clear()
            continue
        require(not pending, 'missing tool results')
        if role in ('system', 'developer'):
            require(not out, 'system messages must precede conversation')
            systems.append(content)
            continue
        require(role in ('user', 'assistant'), 'unsupported role')
        item = dict(role=role, content=content)
        if role == 'assistant':
            reasoning = m.get('reasoning_content')
            item['reasoning_content'] = text(m.get('reasoning') if reasoning is None else reasoning)
            item['tool_calls'] = []
            for call in m.get('tool_calls') or []:
                key, fn = call['id'], call['function']
                require(isinstance(key, str) and key and key not in pending, 'invalid tool call id')
                pending.append(key)
                args = fn.get('arguments') or {}
                if isinstance(args, str):
                    args = json.loads(args)
                require(isinstance(args, dict) and isinstance(fn['name'], str), 'invalid tool call')
                item['tool_calls'].append(dict(name=fn['name'], arguments=args))
        out.append(item)
    require(not pending, 'missing tool results')
    if systems:
        out.insert(0, dict(role='system', content='\n\n'.join(systems)))
    return out


@dataclass
class Prompt:
    ids: list
    thinking: bool
    schemas: dict
    stops: list
    command: bytes


class Chat:
    def __init__(self, path):
        # Author defaults from the sealed checkpoint. Do not silently import
        # penalties, min-p, or temperature conventions from a different model.
        config = json.loads((path / 'generation_config.json').read_text(encoding='utf-8'))
        require(config.get('do_sample') is True and config.get('eos_token_id') == list(EOS) and
                (config.get('temperature'), config.get('top_k'), config.get('top_p')) == (1., 20, .95),
                'unexpected Agnes generation profile')
        self.sampling = {k: config[k] for k in ('temperature', 'top_k', 'top_p')}
        self.neutral = dict(min_p=0., repetition_penalty=1., presence_penalty=0., frequency_penalty=0.)
        require(all(config.get(k, v) == v for k, v in self.neutral.items()), 'unexpected Agnes filters')
        self.tok = Tokenizer.from_file(str(path / 'tokenizer.json'))
        require(self.tok.get_vocab_size()==248089, 'wrong Agnes vocabulary')
        for name, token in zip(('<|im_end|>', '<|endoftext|>', '<think>', '</think>',
                                '<tool_call>', '</tool_call>'), (*EOS, THINK, END_THINK, CALL, END_CALL)):
            require(self.tok.token_to_id(name) == token, 'wrong Agnes tokenizer')
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals['raise_exception'] = fail
        # Transformers uses plain json.dumps, not Jinja's sorted HTML-safe tojson.
        env.filters['tojson'] = lambda x: json.dumps(x, ensure_ascii=False, allow_nan=False)
        source = (path / 'chat_template.jinja').read_text(encoding='utf-8')
        # HF generation blocks mark assistant masks only; preserve whitespace control.
        self.template = env.from_string(source.replace('{%- generation %}', '{%- if true %}')
                                       .replace('{%- endgeneration %}', '{%- endif %}'))

    def prepare(self, body, ctx, draft):
        try:
            return self._prepare(body, ctx, draft)
        except Invalid:
            raise
        except (KeyError, AttributeError, TypeError, ValueError, RecursionError, TemplateError):
            raise Invalid('invalid chat request') from None

    def _prepare(self, body, ctx, draft):
        opts = body.get('chat_template_kwargs') or {}
        thinking = opts.get('enable_thinking', body.get('enable_thinking', True))
        preserve = opts.get('preserve_thinking', True)
        require(type(thinking) is bool and type(preserve) is bool)
        effort = opts.get('reasoning_effort', body.get('reasoning_effort')) or 'xhigh'
        if effort in ('high', 'max'):  # OpenCode effort aliases
            effort = 'xhigh'
        require(effort in ('low', 'medium', 'xhigh'), 'expected low, medium or xhigh effort')
        tools = body.get('tools') or []
        choice = body.get('tool_choice') or 'auto'
        if choice == 'none':
            tools = []
        else:
            require(choice == 'auto', 'only auto and none tool_choice supported')
        require(isinstance(tools, list))
        schemas = {}
        for tool in tools:
            fn = tool['function']
            name = fn['name']
            require(tool.get('type') == 'function' and isinstance(name, str) and name and name not in schemas)
            props = (fn.get('parameters') or {}).get('properties', {})
            require(isinstance(props, dict))
            schemas[name] = props
        rendered = self.template.render(messages=history(body['messages']), tools=tools,
                                        enable_thinking=thinking, preserve_thinking=preserve,
                                        reasoning_effort=effort, add_generation_prompt=True)
        ids = self.tok.encode_batch_fast([rendered], add_special_tokens=False)[0].ids
        require(0 < len(ids) < ctx, 'context length exceeded')
        limit = body.get('max_completion_tokens')
        if limit is None:
            limit = body.get('max_tokens')
        if limit is None:
            limit = ctx - len(ids)
        require(type(limit) is int and limit > 0 and body.get('n', 1) == 1)
        limit = min(limit, ctx - len(ids))
        seed = body.get('seed')
        if seed is None:
            seed = secrets.randbits(64)
        for key, neutral in self.neutral.items():
            value = body.get(key)
            require(value is None or (type(value) in (float, int) and value == neutral),
                    f'unsupported non-neutral {key}')
        temp, k, p = (default if body.get(key) is None else body[key] for key, default in self.sampling.items())
        require(type(seed) is int and -(2**63) <= seed < 2**64 and type(k) is int and 0 <= k <= 248320
                and type(temp) in (float, int) and 0 <= temp <= 2 and type(p) in (float, int)
                and 0 < p <= 1, 'invalid sampling options')
        stops = body.get('stop') or []
        if isinstance(stops, str):
            stops = [stops]
        require(isinstance(stops, list) and len(stops) <= 16 and
                all(isinstance(s, str) and 0 < len(s) <= 512 for s in stops), 'invalid stop')
        header = f'G {limit} {seed % 2**64} {temp} {k} {p} {draft} {len(ids)} '
        return Prompt(ids, thinking, schemas, stops, (header + ' '.join(map(str, ids)) + '\n').encode())


FUNCTION = re.compile(r'\s*<function=([^>\s]+)>(.*?)</function>\s*', re.S)
PARAM = re.compile(r'\s*<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>', re.S)


def parse_call(raw, schemas):
    match = FUNCTION.fullmatch(raw)
    if not match or match[1] not in schemas:
        return None
    name, body = match.groups()
    args, pos = {}, 0
    while pos < len(body):
        match = PARAM.match(body, pos)
        if not match:
            if body[pos:].strip():
                return None
            break
        key, value = match.groups()
        if key in args:
            return None
        schema = schemas[name].get(key)
        kind = schema.get('type') if isinstance(schema, dict) else None
        if kind != 'string' and not (isinstance(kind, list) and 'string' in kind):
            try:
                parsed = json.loads(value)
                json.dumps(parsed, allow_nan=False)
                value = parsed
            except (ValueError, RecursionError):
                pass
        args[key] = value
        pos = match.end()
    return dict(id='call_' + secrets.token_hex(12), type='function',
                function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)))


# Invert the pinned ByteLevel alphabet so a token split inside UTF-8 is lossless.
_VISIBLE = [i for i in range(256) if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255]
_BYTES = {chr(i): i for i in _VISIBLE}
_BYTES.update({chr(256 + j): i for j, i in enumerate(i for i in range(256) if i not in _VISIBLE)})


class Output:
    def __init__(self, tok, prompt):
        self.tok, self.prompt = tok, prompt
        self.decoder = codecs.getincrementaldecoder('utf8')('replace')
        self.thinking = prompt.thinking
        self.done = False
        self.reasoning_tokens = self.calls = 0
        self.pending = ''
        self.tool = None
        self.tool_match = ''
        self.incomplete = False

    def stop_markup(self, chunk):
        if not self.prompt.stops:
            return False
        self.tool_match += chunk
        if any(s in self.tool_match for s in self.prompt.stops):
            return True
        self.tool_match = self.tool_match[-max(map(len, self.prompt.stops)):]
        return False

    def text(self, chunk, flush=False):
        value = self.pending + chunk
        self.pending = ''
        if self.prompt.stops:
            end = min((value.index(s) for s in self.prompt.stops if s in value), default=None)
            if end is not None:
                self.done = True
                value = value[:end]
            elif not flush:
                hold = max((i for s in self.prompt.stops for i in range(1, min(len(value)+1, len(s)))
                            if value.endswith(s[:i])), default=0)
                if hold:
                    value, self.pending = value[:-hold], value[-hold:]
        if value:
            yield dict(reasoning=value, reasoning_content=value) if self.thinking else dict(content=value)

    def feed(self, token):
        if self.done:
            return
        if token in EOS:
            yield from self.finish()
            self.done = True
            return
        if self.tool is not None:
            part = ('</tool_call>' if token == END_CALL else
                    self.decoder.decode(bytes(_BYTES[c] for c in self.tok.id_to_token(token))))
            if self.stop_markup(part):
                yield from self.text('<tool_call>' + ''.join(self.tool) + part, flush=True)
                self.tool = None
                self.incomplete = True
                return
            if token != END_CALL:
                self.tool.append(part)
                return
            raw = ''.join(self.tool) + self.decoder.decode(b'', final=True)
            self.tool = None
            call = parse_call(raw, self.prompt.schemas)
            if call:
                yield dict(tool_calls=[dict(index=self.calls, **call)])
                self.calls += 1
            else:
                yield from self.text('<tool_call>' + raw + '</tool_call>')
            return
        if token in (THINK, END_THINK) or (token == CALL and self.prompt.schemas and not self.thinking):
            yield from self.text(self.decoder.decode(b'', final=True), flush=True)
            if token == CALL:
                self.tool_match = ''
                if self.stop_markup('<tool_call>'):
                    yield from self.text('<tool_call>', flush=True)
                    return
                self.tool = []
            else:
                self.thinking = token == THINK
            return
        self.reasoning_tokens += self.thinking
        piece = self.tok.id_to_token(token)
        if piece is None:
            raise RuntimeError('invalid native token')
        yield from self.text(self.decoder.decode(bytes(_BYTES[c] for c in piece)))

    def finish(self):
        if not self.done:
            tail = self.decoder.decode(b'', final=True)
            if self.tool is not None:
                self.incomplete = True
                tail = '<tool_call>' + ''.join(self.tool) + tail
                self.tool = None
            yield from self.text(tail, flush=True)
