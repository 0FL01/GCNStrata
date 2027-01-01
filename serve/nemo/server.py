"""OpenAI chat completions over HTTP/1.1. One request per connection."""

import hmac
import json
import math
import random
import secrets
import select
import socket
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .chat import EngineError, Invalid, Output, dumps, render, require, tool_policy
from .engine import Cancelled, DEFAULT_MIN_P
from .progress import Progress
from .memory23 import eligible
from .swarm import Coordinator, Lane


def forecast_draws(rng):
    """The request owns its RNG. Draw i is unchanged even on a draft miss."""
    a, b = rng.getrandbits(63), rng.getrandbits(63)
    while True:
        c = rng.getrandbits(63)
        yield a, (b, c)
        a, b = b, c


KEEPALIVE_S = 10.0
MAX_CONNECTIONS = 32
MAX_PREPARING = 2
MAX_JOBS = 8
SAMPLING_DEFAULTS = {'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'min_p': DEFAULT_MIN_P}


class Server(ThreadingHTTPServer):
    # Drain workers before shutting down the subprocess.
    daemon_threads = False
    auto_swarm = False

    def __init__(self, address, engine, tok, model, keys=()):
        self.vision = None
        self.vision_space = None
        self.engine = engine
        self.tok = tok
        self.model = model
        self.keys = keys
        if len(keys) > 1:
            tok.cache_blocks = False
        self.spaces = [secrets.token_bytes(32) for _ in keys or (None,)]
        self.connections = set()
        self.connection_lock = threading.RLock()
        self.preparing = 0
        self.jobs = {}
        self.total = 0
        self.latest = None
        self.swarm = getattr(engine, 'swarm', None)
        # A lab may lend a coordinator across listeners. Only probe and
        # own one when attaching it to a qualified standalone server.
        attach = self.auto_swarm and self.swarm is None and getattr(engine, 'swarm_eligible', False)
        if attach:
            engine.verify_swarm()
        self.owns_swarm = False
        capacity = Coordinator.capacity if attach else (1 if self.swarm is None else self.swarm.capacity)
        if type(capacity) is not int or not 1 <= capacity <= MAX_JOBS:
            raise ValueError('invalid session capacity')
        if self.swarm is not None and engine.profile != 'off':
            raise ValueError('swarm does not support steering')
        self.active = [None] * capacity
        self.last_prompt = [0] * capacity
        self.log_progress = None
        self.mutex = threading.Lock()
        self.jobs_drained = threading.Condition(self.mutex)
        self.stopping = threading.Event()
        super().__init__(address, Handler)
        if attach:
            try:
                self.swarm = Coordinator(engine)
                self.owns_swarm = True
            except BaseException:
                self.server_close()
                raise

    sampling_defaults = SAMPLING_DEFAULTS

    def health(self):
        # Engine construction waits for READY before the listener is created.
        loaded = self.engine.proc.poll() is None and not self.stopping.is_set()
        return {'status': 'ok' if loaded else 'unavailable', 'loaded': loaded,
                'model': self.model, 'max_context': self.engine.ctx,
                'api_key': bool(self.keys), 'images': self.vision is not None}

    @contextmanager
    def slot(self, check, progress, space=None, exclusive=False):
        # The coordinator owns admission and the native pipe, including during
        # exclusive Vision turns. Never race it via a direct engine.session().
        session = (self.engine.session(check) if self.swarm is None else
                   self.swarm.session(check, space, exclusive=exclusive))
        with session as lane:
            with self.mutex:
                index = self.active.index(None)
                self.active[index] = progress
            try:
                yield lane
                with self.mutex:
                    self.last_prompt[index] = progress.prompt
            finally:
                with self.mutex:
                    self.active[index] = None

    def slots(self):
        if not self.health()['loaded']:
            return []
        with self.mutex:
            return [{'id': i, 'n_ctx': self.engine.ctx, 'is_processing': p is not None,
                     'n_prompt_tokens': p.prompt if p else self.last_prompt[i]}
                    for i, p in enumerate(self.active)]

    def metrics(self):
        # AgentOps counters only. No prompts, IDs, arguments or output text.
        counters = self.swarm.metrics() if isinstance(self.swarm, Coordinator) else {}
        with self.mutex:
            admitted = len(self.jobs) + self.preparing
            active = [p.live for p in self.active if p]
            running = len(active)
            live = {'state': 'busy' if admitted else 'idle', 'running': running, 'queued': admitted - running}
            if active:
                live['progress'] = active[0]
                if self.swarm is not None:
                    live['lanes'] = active
            return {'engine': {'context': self.engine.ctx, **self.engine.identity}, 'totals': {'requests': self.total, **counters},
                    'live': live,
                    'requests': [self.latest] if self.latest else []}

    def process_request(self, request, client_address):
        # Bound workers before ThreadingMixIn creates a thread, even for peers
        # that have not sent a request line yet. Never block the accept loop.
        with self.connection_lock:
            full = len(self.connections) >= MAX_CONNECTIONS
            if not full:
                self.connections.add(request)
        if full:
            with suppress(OSError):
                request.send(b'HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n'
                             b'Content-Length: 0\r\n\r\n', socket.MSG_DONTWAIT)
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        try:
            super().shutdown_request(request)
        finally:
            with self.connection_lock:
                self.connections.discard(request)

    def server_close(self):
        self.stopping.set()
        # Unblock incomplete headers/bodies, preserving writes for final errors.
        with self.connection_lock:
            for conn in self.connections:
                with suppress(OSError):
                    conn.shutdown(socket.SHUT_RD)
        # Let normal cancellation drain first. Don't wait a full IPC deadline
        # on intentional shutdown; service_actions is no longer running here.
        if self.swarm is not None:
            # The pipe lock can be free between two steps of an active lane.
            with self.jobs_drained:
                drained = self.jobs_drained.wait_for(lambda: not self.jobs, timeout=2)
            if not drained:
                self.engine.proc.kill()
        elif self.engine.lock.acquire(timeout=2):
            self.engine.lock.release()
        else:
            self.engine.proc.kill()
        super().server_close()
        if self.log_progress is not None:
            self.log_progress.close()
            self.log_progress = None
        if self.owns_swarm:
            self.owns_swarm = False
            self.swarm.close()

    def handle_error(self, request, client_address):
        # Never dump raw request lines, headers, prompts or backend diagnostics.
        pass


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def finite_number(value):
    number = float(value)
    require(math.isfinite(number), 'invalid JSON number')
    return number


def options(req, ctx, size, defaults=SAMPLING_DEFAULTS):
    require(not ('max_tokens' in req and 'max_completion_tokens' in req), 'conflicting token limits')
    limit = req.get('max_completion_tokens', req.get('max_tokens'))
    if limit is None:
        limit = ctx - size
    require(type(limit) is int and limit > 0, 'expected a positive token limit')
    temp = defaults['temperature'] if req.get('temperature') is None else req['temperature']
    top_p = defaults['top_p'] if req.get('top_p') is None else req['top_p']
    top_k = req.get('top_k', defaults['top_k'])
    min_p = req.get('min_p', defaults['min_p'])
    seed = req.get('seed')
    require(type(temp) in (int, float) and 0 <= temp <= 2, 'invalid temperature')
    require(type(top_p) in (int, float) and 0 < top_p <= 1, 'invalid top_p')
    require(type(top_k) is int and 0 <= top_k <= 262144, 'invalid top_k')
    require(type(min_p) in (int, float) and 0 <= min_p <= 1, 'invalid min_p')
    require(seed is None or type(seed) is int, 'invalid seed')
    require(type(req.get('n', 1)) is int and req.get('n', 1) == 1, 'only n=1 is supported')
    for key, default in (('repetition_penalty', 1), ('frequency_penalty', 0), ('presence_penalty', 0)):
        value = req.get(key, default)
        require(type(value) in (int, float) and value == default, 'unsupported sampling option')
    require(req.get('logprobs', False) is False and req.get('logit_bias', {}) == {}, 'unsupported sampling option')
    require(req.get('response_format') in (None, {'type': 'text'}), 'only text output is supported')
    stops = req.get('stop')
    if stops is None:
        stops = []
    if isinstance(stops, str):
        stops = [stops]
    require(isinstance(stops, list) and len(stops) <= 4 and
            all(isinstance(s, str) and 0 < len(s) <= 256 for s in stops), 'invalid stop')
    stream = req.get('stream', False)
    stream_options = req.get('stream_options')
    if stream_options is None:
        stream_options = {}
    require(type(stream) is bool and isinstance(stream_options, dict), 'invalid streaming options')
    require(type(stream_options.get('include_usage', False)) is bool, 'invalid include_usage')
    return (min(limit, ctx - size), temp, top_p, top_k, min_p, random.Random(seed), stops,
            stream, stream_options.get('include_usage', False),
            tool_policy(req))


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 30
    streaming = False

    def log_message(self, *args):
        pass

    def headers_for(self, status, mime, size=None):
        self.close_connection = True
        self.send_response(status)
        self.send_header('Connection', 'close')
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        if size is not None:
            self.send_header('Content-Length', str(size))
        if hasattr(self, 'job_id'):
            self.send_header('X-Request-Id', self.job_id)
        self.end_headers()

    def reply(self, obj, status=200):
        data = dumps(obj).encode()
        self.headers_for(status, 'application/json', len(data))
        self.wfile.write(data)

    def event(self, obj):
        self.wfile.write(b'data: ' + dumps(obj).encode() + b'\n\n')

    def error(self, code, message):
        obj = {'error': {'message': message, 'type': 'server_error' if code >= 500 else 'invalid_request_error',
                         'code': code}}
        if self.streaming:
            self.event(obj)
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            self.reply(obj, code)

    def authorized(self):
        auth = self.headers.get('Authorization', '').split(None, 1)
        given = self.headers.get('x-api-key', '').strip()
        if len(auth) == 2 and auth[0].lower() == 'bearer':
            given = auth[1].strip()
        for i, key in enumerate(self.server.keys or (None,)):
            if key is None or hmac.compare_digest(given.encode(), key.encode()):
                self.space = self.server.spaces[i]
                return True
        self.error(401, 'unauthorized')
        return False

    def do_GET(self):
        path = self.path.partition('?')[0]
        if path in ('/health', '/api/health'):
            health = self.server.health()
            self.reply(health, 200 if health['loaded'] else 503)
        elif self.authorized():
            if path == '/v1/status':
                status = self.server.health()
                with self.server.mutex:
                    status['activity'] = {'in_flight': len(self.server.jobs) + self.server.preparing}
                self.reply(status)
            elif path == '/slots':
                self.reply(self.server.slots())
            elif path == '/props':
                if not self.server.health()['loaded']:
                    self.error(503, 'the engine is not running')
                    return
                self.reply({'total_slots': len(self.server.active), 'model_alias': self.server.model,
                            'modalities': {'vision': self.server.vision is not None},
                            'default_generation_settings': {'n_ctx': self.server.engine.ctx,
                                                            'params': {**self.server.sampling_defaults, 'n_predict': -1}}})
            elif path == '/metrics':
                self.reply(self.server.metrics())
            elif path in ('/models', '/v1/models'):
                self.reply({'object': 'list', 'data': [{'id': self.server.model, 'object': 'model',
                            'created': 0, 'owned_by': 'strata',
                            'modalities': {'input': ['text', 'image'] if self.server.vision else ['text'],
                                           'output': ['text']}, 'context_length': self.server.engine.ctx}]})
            else:
                self.error(404, 'not found')

    def body(self, maximum=16 * 1024 * 1024):
        lengths = self.headers.get_all('Content-Length', [])
        require(len(lengths) == 1 and lengths[0].isascii() and lengths[0].isdigit()
                and 'Transfer-Encoding' not in self.headers, 'expected Content-Length')
        size = int(lengths[0])
        require(0 < size <= maximum, 'invalid request size')
        raw = self.rfile.read(size)
        require(len(raw) == size)
        obj = json.loads(raw.decode(), object_pairs_hook=unique_object,
                         parse_float=finite_number, parse_constant=finite_number)
        require(isinstance(obj, dict))
        return obj

    def prepare(self):
        request = self.body()
        require(request.get('model', self.server.model) == self.server.model, 'unknown model')
        self.images = [] if self.server.vision else None
        ids = render(self.server.tok, request, self.server.engine.ctx, self.images)
        settings = options(request, self.server.engine.ctx, len(ids), self.server.sampling_defaults)
        self.memory = (eligible(request, settings) if not self.images and
                       getattr(self.server.engine, 'memory23', False) else None)
        self.job_id = 'chatcmpl-' + uuid.uuid4().hex
        self.cancel = threading.Event()
        self.peer = select.poll()
        self.peer.register(self.connection, select.POLLIN if request.get('stream') else 0)
        return ids, settings, request.get('reasoning_effort') or 'high'

    def do_POST(self):
        received = time.monotonic()
        if not self.authorized():
            return
        path = self.path.partition('?')[0]
        try:
            if path == '/v1/cancel' or (path.startswith('/v1/chat/completions/') and path.endswith('/cancel')):
                key = self.body(4096).get('id') if path == '/v1/cancel' else path.split('/')[-2]
                require(isinstance(key, str))
                with self.server.mutex:
                    owner, job = self.server.jobs.get(key, (None, None))
                    if owner != self.space:
                        job = None
                    if job:
                        job.set()
                self.reply({'cancelled': bool(job)}, 200 if job else 404)
                return
            if path not in ('/v1/chat/completions', '/chat/completions'):
                self.error(404, 'not found')
                return
            with self.server.mutex:
                busy = (self.server.preparing >= max(MAX_PREPARING, len(self.server.active)) or
                        len(self.server.jobs) + self.server.preparing >= MAX_JOBS)
                if not busy:
                    self.server.preparing += 1
            if busy:
                self.error(429, 'server busy')
                return
            try:
                ids, settings, effort = self.prepare()
            except BaseException:
                with self.server.mutex:
                    self.server.preparing -= 1
                raise
        except Invalid as exc:
            self.error(400, str(exc))
            return
        except (ValueError, RecursionError, TypeError, OverflowError):
            self.error(400, 'invalid request')
            return
        with self.server.mutex:
            self.server.preparing -= 1
            self.server.jobs[self.job_id] = self.space, self.cancel
            self.server.total += 1
            number = self.server.total
            pending = len(self.server.jobs) - 1
        progress = Progress(number, received, len(ids), self.server.log_progress)
        try:
            finish = self.complete(ids, progress, effort, pending, *settings)
        except Cancelled:
            progress.end('CANCEL', f'stage={progress.stage}')
            self.error(409, 'request cancelled')
        except EngineError:
            progress.end('ERROR', f'stage={progress.stage} code=502')
            self.error(502, 'native engine failed')
        except OSError:
            progress.end('CANCEL', f'stage={progress.stage} cause=connection')
            raise
        except Exception:
            progress.end('ERROR', f'stage={progress.stage} cause=internal')
            raise
        else:
            progress.end('DONE', f'finish={finish}')
        finally:
            with self.server.jobs_drained:
                del self.server.jobs[self.job_id]
                if not self.server.jobs:
                    self.server.jobs_drained.notify_all()

    @contextmanager
    def keepalive(self):
        if not self.streaming:
            yield
            return
        # A blocking command or buffered decode can exceed an HTTP idle timeout. Only
        # write SSE comments here; the handler owns all native IPC and resets.
        done = threading.Event()

        def heartbeat():
            while not done.wait(KEEPALIVE_S):
                try:
                    with self.comment_lock:
                        self.wfile.write(b': keep-alive\n\n')
                except OSError:
                    self.cancel.set()
                    return

        worker = threading.Thread(target=heartbeat)
        worker.start()
        try:
            yield
        finally:
            done.set()
            worker.join()

    def check(self):
        if self.cancel.is_set() or self.server.stopping.is_set():
            raise Cancelled()
        # A FIN can be a valid shutdown(SHUT_WR), not a disconnect. A reset
        # or failed write is definitive. Probe a streaming FIN once with a
        # legal SSE comment; never send speculative headers for JSON replies.
        for _, events in self.peer.poll(0):
            if events & (select.POLLERR | select.POLLHUP | select.POLLNVAL):
                raise ConnectionAbortedError()
            if events & select.POLLIN:
                self.peer.modify(self.connection, 0)  # Keep watching for resets, not read EOF.
                with self.comment_lock:
                    self.wfile.write(b':\n\n')
                if self.peer.poll(10):
                    raise ConnectionAbortedError()

    def complete(self, ids, progress, effort, pending, limit, temp, top_p, top_k, min_p, rng,
                 stops, stream, include_usage, allow_tools):
        progress.log('REQ', f'prompt={len(ids)} effort={effort} stream={int(stream)} '
                            f'limit={limit} pending={pending}')
        base = {'id': self.job_id, 'model': self.server.model, 'created': int(time.time()),
                'object': 'chat.completion.chunk' if stream else 'chat.completion'}
        content, reasoning, calls = [], [], []
        output = Output(self.server.tok, stops, allow_tools, ids)

        def emit(delta, finish=None):
            if stream:
                choice = {'index': 0, 'delta': delta, 'finish_reason': finish}
                with self.comment_lock:
                    self.event({**base, 'choices': [choice]})
                    if progress.first_delta is None and delta and 'role' not in delta:
                        progress.first_delta = time.monotonic() - progress.started
            elif 'content' in delta:
                content.append(delta['content'])
            elif 'reasoning_content' in delta:
                reasoning.append(delta['reasoning_content'])
            elif 'tool_calls' in delta:
                call, = delta['tool_calls']
                if 'id' in call:
                    calls.append({k: v for k, v in call.items() if k != 'index'})
                else:
                    calls[-1]['function']['arguments'] += call['function']['arguments']

        if stream:
            self.headers_for(200, 'text/event-stream; charset=utf-8')
            self.comment_lock = threading.Lock()
            self.streaming = True
            emit({'role': 'assistant'})
        queued_at = time.monotonic()
        exclusive = bool(self.images) or (temp, top_p, top_k, min_p) != (1, 1, 0, .005)
        slot = (self.server.slot(self.check, progress, self.space, exclusive) if self.server.swarm
                else self.server.slot(self.check, progress))
        with self.keepalive(), slot as engine:
            # Snapshot only this lane. Process-wide deltas would include other
            # requests, including cancelled ones.
            lane = isinstance(engine, Lane)
            if not lane:
                before = engine.engram_stats()
            progress.start(queued_at)
            started = time.monotonic()
            previous = engine.position
            # A single credential is already partitioned by process lifetime.
            # Never silently downgrade multi-key engines to an unscoped pipe.
            if self.server.swarm is not None:
                # The coordinator already bound this credential's namespace.
                if self.images and self.server.vision_space != self.space:
                    self.server.vision.clear()
                    self.server.vision_space = self.space
                elif exclusive and not self.images and engine.visual:
                    engine.bind_visual((), b'V 0\n', 0)
            elif len(self.server.keys) > 1 or engine.ram_enabled:
                if engine.bind_space(self.space) and self.server.vision:
                    self.server.vision.clear()
            visual = hits = ms = 0
            if self.server.vision and (self.server.swarm is None or self.images):
                visual, hits, ms = self.server.vision.bind(engine, self.images, self.check)
            if visual:
                progress.log('VISION', f'images={len(self.images)} rows={visual} hits={hits} encode_ms={ms:.1f}')
            reused = engine.prefill(ids, self.check, progress.more)
            prompt_s = time.monotonic() - started
            progress.prefilled(reused, engine.previous if lane else previous, prompt_s, engine.ram_stats)
            # Each P/K resets native Y, also after a cancelled or truncated turn.
            pulse = engine.profile == 't2-think'
            thinking = False
            y_changes = y_draws = 0
            decode_s = 0.0
            hints = None
            if (temp, top_p, top_k, min_p) == (1, 1, 0, 0) and engine.identity.get('engram_scope') == 'content-v3':
                hints = forecast_draws(rng)
            memory = self.memory if lane else None
            if memory:
                memory.start(engine)
            for count in range(1, limit + 1):
                self.check()
                started = time.monotonic()
                if pulse:
                    wanted = output.mode == 'reasoning'
                    if wanted != thinking:
                        engine.set_think(wanted)
                        thinking = wanted
                        y_changes += 1
                    y_draws += thinking
                if memory and memory.head:
                    token = engine.sample(temp, top_p, top_k, rng.getrandbits(63), min_p, head=memory.head)
                elif hints is None:
                    token = engine.sample(temp, top_p, top_k, rng.getrandbits(63), min_p)
                else:
                    seed, future = next(hints)
                    token = engine.sample(temp, top_p, top_k, seed, min_p, future)
                now = time.monotonic()
                decode_s += now - started
                progress.sampled(count, decode_s, now, engine)
                self.check()
                deltas = output.feed(token)
                if memory:
                    memory.advance(engine, output, token, deltas)
                progress.decoded(output.mode == 'reasoning', output.reasoning_tokens, now)
                for delta in deltas:
                    emit(delta)
                if output.done:
                    break
            if not output.done:
                for delta in output.finish():
                    emit(delta)
            fresh = len(ids) - reused
            offered, accepted = progress.offered, progress.accepted
            if not lane:
                after = engine.engram_stats()
                delta = {k: v - before[k] for k, v in after.items()}
        # Session exit drains WS/WL or fences the last solo draw. Never
        # publish success if that fails, or attribute shared reads to a lane.
        if lane:
            delta = engine.engram_delta
        latest = {'prompt_total': len(ids), 'prompt_read': fresh, 'reused': reused,
                  'engine_generated': count, 'output_tokens': count,
                  'drafts_offered': offered, 'drafts_accepted': accepted,
                  'reasoning_tokens': output.reasoning_tokens, 'reasoning_recoveries': 0,
                  'sampler': dict(temperature=temp, top_p=top_p, top_k=top_k,
                                  min_p=min_p, forecast=hints is not None)}
        if delta:
            latest['engram'] = delta
        if pulse:
            latest.update(y_changes=y_changes, y_draws=y_draws)
        with self.server.mutex:
            self.server.latest = latest
        progress.stage = 'response'
        timings = {'prompt_n': fresh, 'cache_n': reused, 'predicted_n': count,
                   'draft_n': offered, 'draft_n_accepted': accepted,
                   'prompt_ms': prompt_s * 1000, 'predicted_ms': decode_s * 1000,
                   'prompt_per_second': fresh / prompt_s if prompt_s else None,
                   'predicted_per_second': count / decode_s if decode_s else None}
        finish = ('tool_calls' if output.index >= 0 and not output.stopped else 'stop') if output.done else 'length'
        usage = {'prompt_tokens': len(ids), 'completion_tokens': count, 'total_tokens': len(ids) + count,
                 'prompt_tokens_details': {'cached_tokens': reused},
                 'completion_tokens_details': {'reasoning_tokens': output.reasoning_tokens}}
        if pulse:
            timings.update(y_changes=y_changes, y_draws=y_draws)
        if visual:
            timings.update(vision_ms=ms, vision_cache_hits=hits)
            usage['prompt_tokens_details']['image_tokens'] = visual
        if stream:
            emit({}, finish)
            if include_usage:
                self.event({**base, 'choices': [], 'usage': usage, 'timings': timings})
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            message = {'role': 'assistant', 'content': ''.join(content) or (None if calls else '')}
            if reasoning:
                message['reasoning_content'] = message['reasoning'] = ''.join(reasoning)
            if calls:
                message['tool_calls'] = calls
            choice = {'index': 0, 'message': message, 'finish_reason': finish}
            self.reply({**base, 'choices': [choice], 'usage': usage, 'timings': timings})
        return finish
