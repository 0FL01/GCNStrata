"""One persistent Agnes process. The admission lock owns G through D/E, including STOP drain."""

import asyncio
import hmac
import json
import math
import os
import secrets
import time
from contextlib import suppress

from aiohttp import web

from .chat import Chat, EOS, Invalid, Output, require

MODEL = 'agnes-3.1-pro'
DONE = b'data: [DONE]\n\n'


def error(code, message):
    return web.json_response({'error': {'message': message, 'type': 'invalid_request_error'
                              if code < 500 else 'server_error', 'code': code}}, status=code)


def event(obj):
    return ('data: ' + json.dumps(obj, allow_nan=False) + '\n\n').encode()


class Engine:
    def __init__(self, args):
        self.args = args
        self.chat = Chat(args.tokenizer or args.weights)
        self.lock = asyncio.Lock()
        self.preparation = asyncio.Lock()
        self.jobs = {}
        self.total = 0
        self.latest = None
        self.active = None
        self.proc = None
        self.ready = False

    async def lifetime(self, app):
        args = self.args
        self.proc = await asyncio.create_subprocess_exec(
            args.engine, '--weights', args.weights, '--ctx', str(args.ctx), '--draft', str(args.draft),
            *(["--lock-host"] if getattr(args, "lock_host", False) else []),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            env={**{k: v for k, v in os.environ.items() if k != 'STRATA_API_KEY'},
                 'HSA_SCRATCH_SINGLE_LIMIT': str(8 << 20)})
        try:
            if (await asyncio.wait_for(self.proc.stdout.readline(), 1800)).strip() != b'READY':
                raise RuntimeError('Agnes engine failed to start')
            self.ready = True
            yield
        finally:
            self.ready = False
            self.proc.stdin.close()
            try:
                await asyncio.wait_for(self.proc.wait(), 10)
            except asyncio.TimeoutError:
                self.fail()
                await self.proc.wait()

    def fail(self):
        self.ready = False
        with suppress(ProcessLookupError):
            self.proc.kill()

    @property
    def loaded(self):
        return self.ready and self.proc.returncode is None

    def metrics(self):
        live = dict(state='busy' if self.jobs else 'idle', running=int(bool(self.active)),
                    queued=len(self.jobs) - int(bool(self.active)))
        if self.active:
            live['progress'] = self.active.progress
        return dict(engine=dict(context=self.args.ctx, model=MODEL), totals=dict(requests=self.total),
                    live=live, requests=[self.latest] if self.latest else [])

    async def shutdown(self, app):
        self.ready = False
        for job in self.jobs.values():
            job.cancel()


class Job:
    def __init__(self, engine, request, body):
        self.engine, self.request, self.body = engine, request, body
        self.id = 'chatcmpl-' + secrets.token_hex(16)
        self.base = dict(id=self.id, created=int(time.time()), model=MODEL,
                         object='chat.completion.chunk' if body.get('stream') else 'chat.completion')
        self.sse = None
        self.cancelled = self.running = False
        self.deadline = None
        self.waiter = None
        self.progress = {}
        self.content, self.reasoning, self.calls = [], [], []
        self.count = self.reused = self.delivered = 0
        self.keepalive = time.monotonic()

    def stop(self):
        if self.running and self.deadline is None:
            self.engine.proc.stdin.write(b'STOP\n')
            self.deadline = asyncio.get_running_loop().call_later(60, self.engine.fail)

    def cancel(self):
        self.cancelled = True
        if self.waiter:
            self.waiter.cancel()
        self.stop()

    async def watch(self):
        while not self.cancelled:
            transport = self.request.transport
            if not transport or transport.is_closing():
                self.cancel()
                return
            if self.sse and time.monotonic() - self.keepalive >= 10:
                try:
                    await self.write(b': keep-alive\n\n')
                except (ConnectionError, asyncio.TimeoutError):
                    self.cancel()
                    return
            await asyncio.sleep(.2)

    async def write(self, data):
        self.keepalive = time.monotonic()
        await asyncio.wait_for(self.sse.write(data), 30)

    async def emit(self, delta, finish=None):
        if self.sse:
            choice = dict(index=0, delta=delta, finish_reason=finish)
            await self.write(event(dict(self.base, choices=[choice])))
        elif 'reasoning_content' in delta:
            self.reasoning.append(delta['reasoning_content'])
        elif 'content' in delta:
            self.content.append(delta['content'])
        elif 'tool_calls' in delta:
            for call in delta['tool_calls']:
                call.pop('index')
                self.calls.append(call)

    async def run(self):
        engine = self.engine
        async with engine.preparation:
            if self.cancelled:
                return error(409, 'request cancelled')
            prompt = await asyncio.to_thread(engine.chat.prepare, self.body,
                                             min(engine.args.ctx, getattr(engine.args, 'admission', engine.args.ctx)),
                                             engine.args.draft)
        self.out = Output(engine.chat.tok, prompt)
        self.progress = dict(phase='prefill', prompt=len(prompt.ids), position=0)
        if self.body.get('stream'):
            self.sse = web.StreamResponse(headers={'Content-Type': 'text/event-stream',
                                                   'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
            await self.sse.prepare(self.request)
            await self.emit(dict(role='assistant'))
        if self.cancelled:
            return await self.abort(409, 'request cancelled')
        # Cancelling a queued request must not wait for, or STOP, its predecessor.
        self.waiter = asyncio.create_task(engine.lock.acquire())
        try:
            await self.waiter
        except asyncio.CancelledError:
            if not self.cancelled:
                raise
            return await self.abort(409, 'request cancelled')
        finally:
            self.waiter = None
        try:
            if self.cancelled:
                return await self.abort(409, 'request cancelled')
            if not engine.loaded:
                return await self.abort(503, 'engine unavailable')
            engine.active = self
            stats = await self.generate(prompt)
        finally:
            engine.active = None
            engine.lock.release()
        if self.cancelled:
            return await self.abort(409, 'request cancelled')
        if stats is None:
            return await self.abort(502, 'native generation failed')
        for delta in self.out.finish():
            await self.emit(delta)
        return await self.complete(len(prompt.ids), *stats)

    async def generate(self, prompt):
        proc = self.engine.proc
        self.running = True
        try:
            proc.stdin.write(prompt.command)
            await proc.stdin.drain()
            while True:
                fields = (await proc.stdout.readline()).split()
                if not fields:
                    raise RuntimeError('native EOF')
                tag = fields[0]
                if tag == b'E':
                    self.running = False
                    return None
                if tag == b'D':
                    self.running = False
                    _, n, accepted, attempted, pp, tg = fields
                    accepted, attempted, pp, tg = int(accepted), int(attempted), float(pp), float(tg)
                    if not (int(n) == self.count and 0 <= accepted <= attempted and
                            0 <= pp < math.inf and 0 <= tg < math.inf):
                        raise RuntimeError('invalid native totals')
                    return accepted, attempted, pp, tg
                if tag == b'P':
                    _, reuse, fresh = fields
                    self.reused = int(reuse)
                    position = self.reused + int(fresh)
                    if not 0 <= self.reused <= position <= len(prompt.ids):
                        raise RuntimeError('invalid native progress')
                    self.progress.update(reused=self.reused, position=position)
                elif tag == b'T' and len(fields) == 2:
                    self.count += 1
                    if self.cancelled or self.out.done:
                        continue
                    self.delivered += 1
                    token = int(fields[1])
                    for delta in self.out.feed(token):
                        await self.emit(delta)
                    if self.out.done and token not in EOS:
                        self.stop()
                    self.progress.update(phase='think' if self.out.thinking else 'decode',
                                         generated=self.count, reasoning=self.out.reasoning_tokens)
                else:
                    raise RuntimeError('invalid native protocol')
        finally:
            # Never release the lane with an outstanding response, even if a
            # client vanishes during an SSE write or detokenization fails.
            if self.running:
                self.stop()
                try:
                    while line := await proc.stdout.readline():
                        if line.split()[:1] in ([b'D'], [b'E']):
                            self.running = False
                            break
                finally:
                    if self.running:
                        self.engine.fail()
            if self.deadline:
                self.deadline.cancel()

    async def abort(self, code, message):
        response = error(code, message)
        if not self.sse:
            return response
        await self.write(event(json.loads(response.text)) + DONE)
        return self.sse

    async def complete(self, size, accepted, attempted, pp, tg):
        fresh, count, reasoning = size - self.reused, self.delivered, self.out.reasoning_tokens
        self.engine.latest = dict(prompt_total=size, prompt_read=fresh, reused=self.reused,
                                  engine_generated=self.count, output_tokens=count, drafts_offered=attempted,
                                  drafts_accepted=accepted, reasoning_tokens=reasoning, reasoning_recoveries=0)
        usage = dict(prompt_tokens=size, completion_tokens=count, total_tokens=size + count,
                     prompt_tokens_details=dict(cached_tokens=self.reused),
                     completion_tokens_details=dict(reasoning_tokens=reasoning))
        timings = dict(prompt_n=fresh, cache_n=self.reused, predicted_n=count, draft_n=attempted,
                       draft_n_accepted=accepted, prompt_ms=pp*1000, predicted_ms=tg*1000,
                       prompt_per_second=fresh/pp if pp else None, predicted_per_second=(count-1)/tg if tg and count>1 else None)
        finish = 'length' if not self.out.done or (self.out.incomplete and self.out.calls) else (
            'tool_calls' if self.out.calls else 'stop')
        if self.sse:
            await self.emit({}, finish)
            if (self.body.get('stream_options') or {}).get('include_usage'):
                await self.write(event(dict(self.base, choices=[], usage=usage, timings=timings)))
            await self.write(DONE)
            return self.sse
        message = dict(role='assistant', content=''.join(self.content) or (None if self.calls else ''))
        if self.reasoning:
            message['reasoning'] = message['reasoning_content'] = ''.join(self.reasoning)
        if self.calls:
            message['tool_calls'] = self.calls
        choice = dict(index=0, message=message, finish_reason=finish)
        return web.json_response(dict(self.base, choices=[choice], usage=usage, timings=timings))


def application(args, key):
    if not key or not key.strip():
        raise ValueError('STRATA_API_KEY required')
    engine = Engine(args)

    @web.middleware
    async def auth(request, handler):
        if request.path not in ('/health', '/api/health'):
            given = request.headers.get('x-api-key', '')
            scheme, _, value = request.headers.get('Authorization', '').partition(' ')
            if scheme.lower() == 'bearer':
                given = value
            if not hmac.compare_digest(given.strip().encode(), key.encode()):
                return error(401, 'unauthorized')
        try:
            return await handler(request)
        except Invalid as exc:
            return error(400, str(exc))
        except (json.JSONDecodeError, UnicodeError, RecursionError):
            return error(400, 'invalid JSON')

    async def status(request):
        loaded = engine.loaded
        info = dict(status='ok' if loaded else 'unavailable', loaded=loaded, model=MODEL,
                    max_context=args.ctx, api_key=True, images=False)
        if request.path == '/v1/status':
            info['activity'] = dict(in_flight=len(engine.jobs))
            info['sampling_defaults'] = dict(engine.chat.sampling, **engine.chat.neutral, do_sample=True)
        return web.json_response(info, status=200 if loaded or request.path == '/v1/status' else 503)

    async def models(request):
        model = dict(id=MODEL, object='model', created=0, owned_by='strata', context_length=args.ctx,
                     modalities=dict(input=['text'], output=['text']))
        return web.json_response(dict(object='list', data=[model]))

    async def metrics(request):
        return web.json_response(engine.metrics())

    async def cancel(request):
        identity = request.match_info.get('id')
        if not identity:
            data = await request.json()
            require(isinstance(data, dict))
            identity = data.get('id')
        require(isinstance(identity, str))
        job = engine.jobs.get(identity)
        if job:
            job.cancel()
        return web.json_response(dict(cancelled=bool(job)), status=200 if job else 404)

    async def chat(request):
        if not engine.loaded:
            return error(503, 'engine unavailable')
        body = await request.json()
        require(isinstance(body, dict) and type(body.get('stream', False)) is bool and
                isinstance(body.get('stream_options') or {}, dict))
        if body.get('model', MODEL) != MODEL:
            return error(404, 'unknown model')
        if len(engine.jobs) >= 16:
            return error(429, 'queue full')
        job = Job(engine, request, body)
        engine.jobs[job.id] = job
        engine.total += 1
        watcher = asyncio.create_task(job.watch())
        try:
            return await job.run()
        except Invalid:
            raise
        except (ConnectionError, asyncio.TimeoutError):
            if not request.transport or request.transport.is_closing():
                raise
            return await job.abort(502, 'engine disconnected')
        except Exception:
            return await job.abort(502, 'engine error')
        finally:
            watcher.cancel()
            del engine.jobs[job.id]

    app = web.Application(middlewares=[auth], client_max_size=32 << 20)
    app.cleanup_ctx.append(engine.lifetime)
    app.on_shutdown.append(engine.shutdown)
    for path in ('/health', '/api/health', '/v1/status'):
        app.router.add_get(path, status)
    for prefix in ('', '/v1'):
        app.router.add_get(prefix + '/models', models)
        app.router.add_post(prefix + '/chat/completions', chat)
    app.router.add_get('/metrics', metrics)
    app.router.add_post('/v1/cancel', cancel)
    app.router.add_post('/v1/chat/completions/{id}/cancel', cancel)
    return app
