"""AGNES_HF_DIR=... python -m unittest serve.agnes.test_adapter (no native runtime)."""

import asyncio
import json
import os
import secrets
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from .chat import Chat, Invalid, Output, parse_call
from .server import MODEL, application

HF = os.getenv('AGNES_HF_DIR')
CHAT = '/v1/chat/completions'
TOOLS = [{'type': 'function', 'function': {'name': 'run', 'parameters': {'type': 'object',
          'properties': {'command': {'type': 'string'}, 'timeout': {'type': 'integer'}}}}}]
MESSAGES = [{'role': 'system', 'content': 'OpenCode'}, {'role': 'developer', 'content': 'agent'},
            {'role': 'user', 'content': [{'type': 'text', 'text': '你好'}]}]

STUB = '''#!/usr/bin/env python3
import os, sys
assert 'STRATA_API_KEY' not in os.environ
assert sys.argv[1] == '--weights' and sys.argv[3:] == ['--ctx', '500000', '--draft', '7']
previous = []
print('READY', flush=True)
for line in sys.stdin:
    if line.strip() == 'STOP':
        continue
    g, limit, seed, temp, k, p, draft, n, *ids = line.split()
    assert g == 'G' and len(ids) == int(n) and draft == '7'
    assert (temp, k, p) == ('1.0', '20', '0.95')
    if seed == '5':
        print('E stub failure', flush=True)
        continue
    reuse = 0
    for a, b in zip(previous, ids):
        if a != b:
            break
        reuse += 1
    previous = ids
    print('P', reuse, len(ids)-reuse, flush=True)
    if seed == '2':
        assert next(sys.stdin).strip() == 'STOP'
        tokens = []
    elif seed == '3':
        tokens = [99496,9008,100,103,248069,271,248058,198,27,1628,28,5917,29,198,27,15704,28,
                  5454,29,198,15,15,16,198,510,15704,29,198,27,15704,28,13745,29,198,24,15,198,
                  510,15704,29,198,510,1628,29,198,248059,248046]
    elif seed == '4':
        tokens = [9419,10838,100,103,0,248046]
    else:
        tokens = [99496,9008,100,103,248069,271,9419,10838,100,103,0,248046]
    tokens = tokens[:int(limit)]
    for token in tokens:
        print('T', token)
    print('D', len(tokens), 1, 2, 0.1, 0.2, flush=True)
'''


class ToolTest(unittest.TestCase):
    def test_multiline(self):
        raw = '<function=run>\n<parameter=command>\n  a\nb\n\n</parameter>\n</function>'
        call = parse_call(raw, {'run': {'command': {'type': 'string'}}})
        self.assertEqual(json.loads(call['function']['arguments']), {'command': '  a\nb\n'})
        self.assertIsNone(parse_call(raw, {}))
        self.assertIsNone(parse_call(raw[:-1], {'run': {}}))


@unittest.skipUnless(HF, 'set AGNES_HF_DIR to pinned HF tokenizer/template directory')
class TemplateTest(unittest.TestCase):
    def test_profile(self):
        chat = Chat(Path(HF))
        prompt = chat.prepare(dict(messages=MESSAGES, seed=25, min_p=0, repetition_penalty=1), 4096, 7)
        self.assertEqual(prompt.command.split()[2:7], [b'25', b'1.0', b'20', b'0.95', b'7'])
        for param in ('min_p', 'presence_penalty', 'frequency_penalty', 'repetition_penalty'):
            with self.assertRaises(Invalid):
                chat.prepare(dict(messages=MESSAGES, **{param:.2}), 4096, 7)

    def test_tool_stop(self):
        chat = Chat(Path(HF))
        prompt = chat.prepare(dict(messages=MESSAGES, tools=TOOLS, enable_thinking=False, stop='END'), 4096, 7)
        xml = '<tool_call>\n<function=run>\n<parameter=command>\nabcENDdef\n</parameter>\n</function>\n</tool_call>'
        output = Output(chat.tok, prompt)
        emitted = [d for t in chat.tok.encode(xml).ids for d in output.feed(t)]
        self.assertTrue(output.done)
        self.assertFalse(output.calls)
        self.assertEqual(''.join(d['content'] for d in emitted), xml.split('END')[0])
        output = Output(chat.tok, prompt)
        for t in chat.tok.encode(xml.replace('END','') + '<tool_call>\n<function=run>').ids:
            list(output.feed(t))
        list(output.finish())
        self.assertEqual(output.calls,1)
        self.assertTrue(output.incomplete)

    def test_history(self):
        chat = Chat(Path(HF))
        messages = MESSAGES + [dict(role='assistant', reasoning='plan', content=None,
                                    tool_calls=[dict(id=k, function=dict(name='run', arguments='{"command":"<a>"}'))
                                                for k in ('a', 'b')]),
                               dict(role='tool', tool_call_id='b', content='second'),
                               dict(role='tool', tool_call_id='a', content='first')]
        for effort in ('xhigh', 'medium', 'low'):
            prompt = chat.prepare(dict(messages=messages, tools=TOOLS, reasoning_effort=effort), 500000, 7)
            text = chat.tok.decode(prompt.ids, skip_special_tokens=False)
            self.assertIn('OpenCode\n\nagent<|im_end|>', text)
            self.assertIn('<think>\nplan\n</think>\n\n<tool_call>', text)
            self.assertIn('<parameter=command>\n<a>\n</parameter>', text)
            self.assertIn('first\n</tool_response>\n<tool_response>\nsecond', text)
            self.assertEqual('Reasoning effort is set to ' + effort in text, effort != 'medium')
            self.assertTrue(text.endswith('<|im_start|>assistant\n<think>\n'))
        with self.assertRaises(Invalid):
            chat.prepare(dict(messages=messages[:-1]), 500000, 7)
        with self.assertRaises(Invalid):
            chat.prepare(dict(messages=MESSAGES), 10, 7)


@unittest.skipUnless(HF, 'set AGNES_HF_DIR to pinned HF tokenizer/template directory')
class ServiceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        stub = Path(directory.name) / 'stub'
        stub.write_text(STUB)
        stub.chmod(0o700)
        args = Namespace(engine=str(stub), tokenizer=Path(HF), weights=Path(directory.name), ctx=500000, draft=7)
        key = secrets.token_hex(16)
        self.headers = {'Authorization': 'Bearer ' + key}
        self.client = TestClient(TestServer(application(args, key)))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def post(self, seed=1, **opts):
        return await self.client.post(CHAT, headers=self.headers,
                                      json=dict(model=MODEL, messages=MESSAGES, seed=seed, **opts), timeout=5)

    async def test_complete(self):
        self.assertTrue((await (await self.client.get('/health')).json())['loaded'])
        self.assertEqual((await self.client.get('/v1/models')).status, 401)
        self.assertEqual((await self.post(5)).status, 502)
        result = await (await self.post()).json()
        message = result['choices'][0]['message']
        self.assertEqual(message['reasoning_content'], '思考🧪')
        self.assertEqual(message['content'], '\n\nHello 🧪!')
        self.assertEqual(result['usage']['completion_tokens'], 12)
        self.assertEqual(result['timings']['predicted_per_second'],55)
        short = await (await self.post(max_tokens=1)).json()
        self.assertEqual(short['choices'][0]['finish_reason'], 'length')
        self.assertEqual(short['timings']['cache_n'], result['usage']['prompt_tokens'])
        direct = await (await self.post(4, chat_template_kwargs={'enable_thinking': False}, stop=' 🧪')).json()
        self.assertEqual(direct['choices'][0]['message'], dict(role='assistant', content='Hello'))
        self.assertEqual(direct['usage']['completion_tokens'],4)
        partial = await (await self.post(3, tools=TOOLS,max_tokens=46)).json()
        self.assertEqual(partial['choices'][0]['finish_reason'],'length')
        call = await (await self.post(3, tools=TOOLS)).json()
        fn = call['choices'][0]['message']['tool_calls'][0]['function']
        self.assertEqual(json.loads(fn['arguments']), dict(command='001', timeout=90))

    async def test_stream_cancel(self):
        active = await self.post(2, stream=True)
        identity = json.loads((await active.content.readline())[6:])['id']
        queued_cancel = await self.post(1, stream=True)
        waiting_id = json.loads((await queued_cancel.content.readline())[6:])['id']
        result = await self.client.post(f'{CHAT}/{waiting_id}/cancel', headers=self.headers)
        self.assertTrue((await result.json())['cancelled'])
        self.assertIn('request cancelled', await queued_cancel.text())
        queued = await self.post(3, stream=True, tools=TOOLS, stream_options={'include_usage': True})
        status = await (await self.client.get('/v1/status', headers=self.headers)).json()
        self.assertEqual(status['activity']['in_flight'], 2)
        response = await self.client.post('/v1/cancel', headers=self.headers, json=dict(id=identity))
        self.assertTrue((await response.json())['cancelled'])
        self.assertIn('request cancelled', await active.text())
        events = (await queued.text()).strip().split('\n\n')
        self.assertEqual(events.pop(), 'data: [DONE]')
        chunks = [json.loads(e[6:]) for e in events]
        self.assertEqual(chunks.pop()['usage']['completion_tokens'], 47)
        self.assertEqual(chunks.pop()['choices'][0]['finish_reason'], 'tool_calls')
        deltas = [c['choices'][0]['delta'] for c in chunks]
        self.assertEqual(''.join(d.get('reasoning_content', '') for d in deltas), '思考🧪')
        self.assertEqual(deltas[-1]['tool_calls'][0]['index'], 0)
        active = await self.post(2, stream=True)
        await active.content.readline()
        active.close()
        self.assertEqual((await self.post()).status, 200)
        metrics = await (await self.client.get('/metrics', headers=self.headers)).json()
        self.assertEqual(metrics['live']['state'], 'idle')
        self.assertEqual(metrics['requests'][0]['drafts_accepted'], 1)
