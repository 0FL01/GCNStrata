#!/usr/bin/env python3
"""Qwen4 PP4 native qualification; GPU execution requires the caller's admitted lease.

prepare is CPU-only. IDs and native logs are PRIVATE evidence. Publish only the
manifest/summary after review. State runs are diagnostic, never clean timings.
"""
import argparse
import hashlib
import json
import math
import os
import queue
import re
import struct
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
IMAGE = "sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646"
OWNER = ("owner", "device", "layers", "qsa", "gdn_rows")
COMMITTED = ("L", "gdn", "ple", "tail", "pooled", "kv", "dead", "ple_prev")
RAW_OWNER = ("block_pos", "residual")
RAW_STATE = ("mtp", "stale", "pooled_full")
STATE_ENV = {"STRATA_STATE_HASH": "1", "STRATA_STATE_HASH_ALL_OWNERS": "1",
             "STRATA_PP4_SNAPSHOT_VERIFY": "1", "STRATA_SNAPSHOT_VERIFY": "1"}
DIAGNOSTICS = set(STATE_ENV) | {"STRATA_PREFILL_TIMING", "STRATA_PREFILL_PIPE_TRACE",
    "STRATA_PP4_SNAPSHOT_TRACE", "ROCP_TOOL_ATTACH", "ROCPROFILER_TOOL_LIBRARIES",
    "HIP_TRACE_API", "AMD_LOG_LEVEL", "STRATA_TRACE", "STRATA_DECODE_TIMING",
    "STRATA_DRAFT_TIMING", "STRATA_SPLIT_TIMING", "STRATA_RSS_TRACE", "STRATA_TRACE_ADAPT",
    "STRATA_MTP_PREFILL_PROFILE", "STRATA_MTP_HIDDEN_CAPTURE",
    "STRATA_Q4_DENSE_CAPTURE_DIR", "STRATA_Q4_DENSE_CAPTURE_T", "ROCBLAS_LAYER", "TENSILE_DB",
    "HIP_LAUNCH_BLOCKING", "AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY"}
OBSERVER_CONTROL = re.compile(r"PROFILE|TIMING|TRACE|DUMP|CAPTURE|REPORT|DIRECT_LOG|STATE_HASH|SNAPSHOT_VERIFY|MEMORY_DEBUG|DEBUG")
CACHE_ARGS = {"--prompt-cache": 4, "--prompt-cache-every": 0, "--prompt-cache-root": 0,
              "--conversation-cache-mib": 2048, "--conversation-cache-slots": 3,
              "--conversation-cache-min-tokens": 1, "--conversation-cache-park-gain": 0}
SOURCE_FILES = ("serve/server.py", "serve/frontend.py", "tools/strata_tokenizer.py")
SUMMARY_RE = re.compile(r"^strata serve: prompt \d+ tokens = ")


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids_sha(ids):
    need(all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < 2**31 for x in ids), "invalid token IDs")
    return hashlib.sha256(struct.pack("<%di" % len(ids), *ids)).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fields(line):
    return dict(re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)", line))


def audit(text):
    """Pattern audit, not a proof of absence of secrets. Never print matched values."""
    rules = {"private_key": r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----",
             "service_token": r"\b(?:ghp_|github_pat_|sk-)[A-Za-z0-9_-]{20,}",
             "bearer": r"(?i)\bBearer\s+[A-Za-z0-9_.-]{24,}",
             "email": r"[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
             "home_path": r"/home/[A-Za-z0-9_.-]+"}
    counts = {k: len(re.findall(v, text)) for k, v in rules.items()}
    ips = re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text)
    counts["non_loopback_ipv4"] = sum(x != "127.0.0.1" for x in ips)
    need(not any(counts.values()), "fixture privacy audit needs review: " + str(counts))
    return {**counts, "loopback_ipv4": len(ips)}


def prepare(a):
    sys.path.insert(0, str(REPO))
    from tools.strata_tokenizer import Tokenizer
    from serve.frontend import ChatTemplate, openai_to_messages
    from serve.server import Service
    import serve.frontend as frontend
    cfg = json.loads(Path(a.config).read_text())
    directory = Path(a.tokenizer).resolve()
    template = directory / "chat_template.jinja"
    if not template.is_file():
        template = REPO / "serve/chat_template.jinja"
    tok = Tokenizer.from_dir(directory)
    svc = Service(SimpleNamespace(), tok, ChatTemplate(template), model_name=cfg.get("model", "qwen4"))
    svc.preserve_thinking = cfg.get("preserve_thinking") is True
    svc.reasoning_tool_literals_plain = cfg.get("reasoning_tool_literals_plain") is True
    svc.effort_end = cfg.get("effort_position", "start") == "end"
    svc.prompts = None
    frontend.ENV_TO_USER = cfg.get("env_to_user") is True
    root = Path(a.request_root).resolve()
    records = []
    for task in a.task or ["save-retry-liveness", "logit-bias-cache-identity"]:
        paths = sorted((root / task).glob("turn-*/request.json"))
        need(paths, "no requests for task " + task)
        for path in paths:
            raw = path.read_bytes()
            scan = audit(raw.decode("utf-8"))
            req = json.loads(raw)
            need(req.get("tool_choice", "auto") == "auto", "unsupported forced tool choice")
            need(not req.get("response_format") and not req.get("strata_mcp"), "unsupported request renderer")
            need(all(isinstance(m.get("content", ""), (str, type(None))) for m in req["messages"]),
                 "image/structured content requires the HTTP rendering path")
            messages, tools, kw = openai_to_messages(req, keep_tool_ids=svc.call_format == "inkling")
            if svc.preserve_thinking and kw.get("preserve_thinking") is not False:
                messages = svc.restore_reasoning(messages)
            ids = svc.encode_prompt(messages, tools, kw, store=False)
            relative = path.relative_to(root).as_posix()
            records.append({"id": relative.removesuffix("/request.json"), "source_relative": relative,
                "request_sha256": hashlib.sha256(raw).hexdigest(), "request_bytes": len(raw),
                "input_sha256": ids_sha(ids), "n": len(ids), "ids": ids, "audit": scan,
                "sampling_original": {k: req.get(k) for k in ("seed", "temperature", "top_k", "top_p", "max_tokens")},
                "render_kwargs": kw})
    manifest = {"schema": 1, "kind": "actual-agentops-retokenized-qwen4",
        "config_sha256": sha(a.config), "template_sha256": sha(template),
        "tokenizer_files": {p.relative_to(directory).as_posix(): sha(p) for p in sorted(directory.rglob("*")) if p.is_file()},
        "renderer_files": {p: sha(REPO / p) for p in SOURCE_FILES},
        "renderer_settings": {k: cfg.get(k) for k in ("preserve_thinking", "reasoning_tool_literals_plain", "effort_position", "env_to_user")},
        "audit_scope": "regex patterns only; source/code fixture review is a separate publishing gate",
        "cases": [{k: v for k, v in row.items() if k != "ids"} for row in records]}
    need(not Path(a.out).exists() and not Path(a.manifest).exists(), "refusing to overwrite fixture evidence")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    dump(a.out, {"manifest": manifest, "cases": records})
    dump(a.manifest, manifest)
    print(json.dumps({"status": "PREPARED_CPU_ONLY", "requests": len(records), "tokens": [r["n"] for r in records],
                      "bundle_sha256": sha(a.out), "manifest_sha256": sha(a.manifest)}))


def committed(row):
    return [{**{k: frame["owner"][k] for k in OWNER}, **{k: frame["state"][k] for k in COMMITTED}}
            for frame in row["states"]]


def check_states(row, enabled):
    cancelled_prefill = row["finish"] == "cancel" and row["read_n"] < row["n"] - row["reused"]
    if not enabled or cancelled_prefill:
        need(not row["states"], "unexpected state frame: " + row["case"])
        return
    ss = row["states"]
    need(len(ss) == 4, "expected four physical-owner state frames: " + row["case"])
    for frame in ss:
        need(all(k in frame["owner"] for k in OWNER + RAW_OWNER), "incomplete owner observer")
        need(all(k in frame["state"] for k in COMMITTED + RAW_STATE), "incomplete state observer")
        need(int(frame["state"]["L"]) == row["n"] - 1 + row["generated"], "committed length")
    need([s["owner"]["owner"] for s in ss] == ["0", "1", "2", "3"], "owner order")
    need([s["owner"]["device"] for s in ss] == ["0", "1", "2", "3"], "owner device mapping")
    need([s["owner"]["layers"] for s in ss] == ["0:10", "10:20", "20:30", "30:40"], "PP4 layer map")
    need(sum(int(s["owner"]["qsa"]) for s in ss) == 10, "QSA owner inventory")
    need(sum(int(s["owner"]["gdn_rows"]) for s in ss) == 30, "GDN owner inventory")


def receive(take, send, ids, cap, case, state_mode, stop=None, started=None):
    """Require both stdout DONE and the stderr summary; their arrival order can differ."""
    started = started or time.monotonic_ns()
    row = {"case": case, "n": len(ids), "cap": cap, "input_sha256": ids_sha(ids),
           "tokens": [], "states": [], "progress": [], "events": [], "stop": None}
    pending = first = done_at = None
    while True:
        at, line = take()
        line = line.rstrip("\r\n")
        if line.startswith(("ERR", "FATAL", "SERR")):
            raise RuntimeError(case + ": " + line)
        if "strata serve: STATE_HASH_OWNER " in line:
            need("stderr_summary" not in row, "owner observer after stderr summary")
            need(pending is None, "unpaired owner observer")
            pending = fields(line)
        elif "strata serve: STATE_HASH " in line:
            need("stderr_summary" not in row, "state observer after stderr summary")
            need(pending is not None, "state without owner observer")
            row["states"].append({"owner": pending, "state": fields(line)})
            pending = None
        elif line.startswith("T "):
            need(done_at is None, "token after DONE")
            row["tokens"].append(int(line.split()[1]))
            first = first or at
            if stop == "decode" and row["stop"] is None and len(row["tokens"]) >= 8:
                send("STOP")
                row["stop"] = {"trigger": "decode", "tokens_received": len(row["tokens"])}
        elif line.startswith("PP "):
            pp = line.split()
            row["progress"].append(pp[1:])
            if stop == "prefill" and row["stop"] is None and 0 < int(pp[1]) < len(ids):
                send("STOP")
                row["stop"] = {"trigger": "prefill", "position": int(pp[1])}
        elif line.startswith("RESUME "):
            row["resume"] = int(line.split()[1])
        elif line.startswith("DONE "):
            need(done_at is None, "duplicate DONE")
            f = line.split()
            need(len(f) >= 16, "short native DONE")
            row.update(generated=int(f[1]), prompt=int(f[2]), pp_ms=float(f[3]), tg_ms=float(f[4]), finish=f[5],
                       accept=int(f[6]), offered=int(f[7]), reused=int(f[8]), read_n=int(f[14]), done=line, tail=fields(line))
            done_at = at
        elif SUMMARY_RE.match(line):
            need("stderr_summary" not in row, "duplicate stderr summary")
            need(pending is None, "owner observer left without state before stderr summary")
            row["stderr_summary"] = line
        if any(s in line for s in ("conversation cache:", "PP4_SNAPSHOT_VERIFY ", "SNAPSHOT_VERIFY ")):
            row["events"].append(line)
        # Docker multiplexes stdout and stderr independently. STATE and its
        # summary retain stderr order, but that summary may arrive before DONE
        # (or even before already-produced stdout tokens). Neither marker alone
        # completes a request or permits assigning the next frame.
        if done_at is not None and "stderr_summary" in row:
            row["drain_ms"] = (at - started) / 1e6
            break
    need(pending is None, "owner observer left without state")
    need(row["generated"] == len(row["tokens"]) and row["prompt"] == len(ids), "native token accounting")
    need(row["finish"] in ("length", "stop", "cancel"), "non-finite or unknown finish")
    need(row.get("resume", row["reused"]) == row["reused"], "RESUME/DONE mismatch")
    need(0 <= row["accept"] <= row["offered"], "MTP counters")
    need(int(row["tail"].get("experts_streamed", -1)) == 0, "expert residency lost")
    row.update(output_sha256=ids_sha(row["tokens"]), wall_ms=(done_at - started) / 1e6,
        first_ms=(first - started) / 1e6 if first else None,
        pp_tps=1000 * row["read_n"] / row["pp_ms"] if row["pp_ms"] else 0,
        tg_tps=1000 * row["generated"] / row["tg_ms"] if row["tg_ms"] else 0)
    if stop:
        need(row["stop"] is not None and row["finish"] == "cancel", "STOP did not cancel: " + case)
        if stop == "prefill":
            need(row["generated"] == 0 and 0 < row["read_n"] < len(ids) - row["reused"], "STOP missed prefill")
        else:
            need(8 <= row["generated"] < cap and row["read_n"] == len(ids) - row["reused"], "STOP missed decode")
    else:
        need(row["finish"] != "cancel", "unsolicited cancellation")
        need(row["read_n"] == len(ids) - row["reused"], "incomplete non-cancelled prefill")
    check_states(row, state_mode)
    return row


def compare(a, b, conditional_cancel=False):
    need(a["case"] == b["case"] and a["input_sha256"] == b["input_sha256"], "matched input identity")
    if conditional_cancel:
        n = min(len(a["tokens"]), len(b["tokens"]))
        need(a["tokens"][:n] == b["tokens"][:n] and a["finish"] == b["finish"] == "cancel", "STOP common prefix")
        same_frontier = a["generated"] == b["generated"] and a["read_n"] == b["read_n"]
        if same_frontier:
            need(committed(a) == committed(b), "STOP committed state differs at equal frontier")
        return {"case": a["case"], "common_output_tokens": n, "equal_frontier": same_frontier,
                "committed_state_compared": same_frontier and bool(a["states"])}
    for key in ("tokens", "finish", "prompt", "reused", "read_n", "accept", "offered"):
        need(a[key] == b[key], a["case"] + ": deterministic mismatch in " + key)
    need(committed(a) == committed(b), a["case"] + ": committed owner state differs")
    raw_diff = []
    for x, y in zip(a["states"], b["states"]):
        for scope, keys in (("owner", RAW_OWNER), ("state", RAW_STATE)):
            for key in keys:
                if x[scope][key] != y[scope][key]:
                    raw_diff.append({"owner": x["owner"]["owner"], "field": key, "a": x[scope][key], "b": y[scope][key]})
    return {"case": a["case"], "committed_state_compared": bool(a["states"]), "raw_differences": raw_diff}


def native_request_line(ids, cap, ckpt, pipe=512):
    # None deliberately omits the per-request override. Native pipe=-1 is
    # clamped to 0 and therefore cannot express inheritance from CLI/config.
    keys = f"GEN {cap} temperature=0 top_k=1 top_p=1 seed=1234 ckpt={ckpt}"
    if pipe is not None:
        need(isinstance(pipe, (int, float)) and not isinstance(pipe, bool) and math.isfinite(pipe) and pipe >= 0,
             "pipe must be a nonnegative finite number or null to inherit")
        keys += f" pipe={pipe}"
    return keys + " " + ",".join(map(str, ids))


class Native:
    def __init__(self, cmd, name, owner, log, timeout):
        self.name, self.owner, self.end = name, owner, time.monotonic() + timeout
        self.q = queue.Queue()
        self.log = Path(log).open("w", buffering=1)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, bufsize=1)
        # Docker forwards stdout/stderr independently and may split a long
        # stderr line at a frame boundary. Assemble complete lines per stream
        # before merging, so PP progress cannot splice into a PFTRACE record.
        lock = threading.Lock()
        active = 2
        def pump(stream):
            nonlocal active
            try:
                for line in stream:
                    with lock:
                        self.log.write(line)
                        self.q.put((time.monotonic_ns(), line))
            finally:
                with lock:
                    active -= 1
                    if active == 0:
                        self.q.put(None)
                stream.close()
        self.threads = [threading.Thread(target=pump, args=(stream,), daemon=True)
                        for stream in (self.p.stdout, self.p.stderr)]
        for thread in self.threads:
            thread.start()
        self.info = {}

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def take(self, until):
        remaining = min(until, self.end) - time.monotonic()
        need(remaining > 0, "native deadline expired")
        try:
            item = self.q.get(timeout=remaining)
        except queue.Empty as e:
            raise RuntimeError("native deadline expired") from e
        need(item is not None, "native EOF before completion")
        return item

    def ready(self, timeout=180):
        until = time.monotonic() + timeout
        while True:
            _, line = self.take(until)
            if line.startswith("INFO "):
                self.info.update(fields(line))
            if line.startswith(("ERR", "FATAL")):
                raise RuntimeError(line.strip())
            if line.startswith("READY "):
                need(line.split()[1:3] == ["350000", "stop"], "READY context/STOP contract")
                for key, value in {"context": "350000", "kv": "int8", "expert_slots": "10240", "prefill_stages": "4"}.items():
                    need(self.info.get(key) == value, "resolved INFO mismatch: " + key)
                return

    def request(self, ids, cap, ckpt, pipe, case, state_mode, timeout=240, stop=None):
        started = time.monotonic_ns()
        self.send(native_request_line(ids, cap, ckpt, pipe))
        until = time.monotonic() + timeout
        return receive(lambda: self.take(until), self.send, ids, cap, case, state_mode, stop, started)

    def refusal(self, command, path):
        self.send(command + " " + path)
        until = time.monotonic() + 30
        while True:
            _, line = self.take(until)
            if line.startswith("SERR "):
                need(line.strip() == "SERR invalid 0 session files do not support --layer-split", "unexpected disk refusal")
                return line.strip()
            need(not line.startswith(("ERR", "FATAL", "SAVED", "RESTORED")), "disk session contract changed")

    def close(self, successful):
        error = None
        if successful and self.p.poll() is None:
            try:
                self.send("QUIT")
                need(self.p.wait(timeout=45) == 0, "native nonzero exit")
            except Exception as e:
                error = e
        if self.p.poll() is None:
            check = subprocess.run(["docker", "inspect", "--format", '{{ index .Config.Labels "qwen4.qualification.owner" }}', self.name],
                                   capture_output=True, text=True, timeout=15)
            if check.returncode == 0 and check.stdout.strip() == self.owner:
                subprocess.run(["docker", "stop", "--time", "10", self.name], capture_output=True, timeout=25)
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill()  # only this docker client; outer lease remains responsible for recovery
                self.p.wait(timeout=5)
        for thread in self.threads:
            thread.join(timeout=5)
        self.log.close()
        # A process can finish after DONE/summary and before close() observes
        # it. That path must not skip the same zero-exit acceptance gate.
        if successful and self.p.returncode != 0 and error is None:
            error = RuntimeError("native nonzero exit")
        if error is not None:
            raise error


def set_args(base, overrides):
    out = list(base)
    for key, value in overrides.items():
        need(key.startswith("--"), "argument override must name an option")
        if key in out:
            at = out.index(key)
            need(at + 1 < len(out), "missing argument value")
            out[at + 1] = str(value)
        else:
            out.extend((key, str(value)))
    return out


def compact(row):
    return {k: v for k, v in row.items() if k not in ("tokens", "progress", "done", "stderr_summary")}

def clean_environment(env):
    bad = sorted(k for k in env if k in DIAGNOSTICS or k.startswith('STRATA_') and OBSERVER_CONTROL.search(k))
    need(not bad, 'remove inherited diagnostic env, even when its value is 0: ' + ', '.join(bad))

def arm_binary(default_binary, default_source, arm):
    keys = {'binary', 'source_commit', 'elf_sha256'}
    explicit = keys & set(arm)
    need(not explicit or explicit == keys, 'arm binary override requires path/source/ELF together')
    path = Path(arm.get('binary', default_binary)).resolve()
    source = arm.get('source_commit', default_source)
    need(re.fullmatch(r'[0-9a-f]{40}', source), 'arm needs full source identity')
    actual = sha(path)
    expected = arm.get('elf_sha256', actual)
    need(re.fullmatch(r'[0-9a-f]{64}', expected) and actual == expected, 'arm ELF identity mismatch')
    return {'binary': str(path), 'source_commit': source, 'elf_sha256': expected}


def relocate_runtime_args(base, runtime_root):
    """Relocate the configured pack directory with lexical path boundaries.

    The frozen configuration identifies the source through --pack; the caller
    supplies the destination explicitly. Files outside that directory, such as
    the original PLE GGUF, retain their configured identity and location.
    """
    need(all(isinstance(value, str) for value in base), 'native arguments must be strings')
    need(base.count('--pack') == 1, 'runtime relocation needs exactly one --pack')
    index = base.index('--pack')
    need(index + 1 < len(base), '--pack needs an absolute path')
    pack = PurePosixPath(base[index + 1])
    need(pack.is_absolute() and '..' not in pack.parts, '--pack needs an unambiguous absolute path')
    origin = pack.parent
    need(origin != PurePosixPath('/'), 'runtime pack must have a dedicated source directory')
    target = Path(runtime_root).resolve()
    result = []
    for value in base:
        source = PurePosixPath(value)
        if source.is_absolute() and source.is_relative_to(origin):
            need('..' not in source.parts, 'runtime source path contains traversal')
            result.append(str(target / str(source.relative_to(origin))))
        else:
            result.append(value)
    return result


def run(a):
    out = Path(a.out).resolve()
    need(not out.exists(), "output directory already exists")
    need(re.fullmatch(r"[0-9a-f]{40}", a.source_commit), "full source commit required")
    out.mkdir(parents=True)
    cfg = json.loads(Path(a.config).read_text())
    fixture = json.loads(Path(a.fixtures).read_text())
    bundle = json.loads(Path(a.agentops).read_text())
    need(bundle["manifest"]["config_sha256"] == sha(a.config), "AgentOps rendering config identity changed")
    need(bundle["manifest"]["renderer_files"] == {p: sha(REPO / p) for p in SOURCE_FILES}, "AgentOps renderer source identity changed")
    for record in list(fixture.values()) + bundle["cases"]:
        need(ids_sha(record["ids"]) == record.get("input_sha256", record.get("sha256")), "fixture token identity")
    raw_plan = json.loads(Path(a.plan).read_text())
    plan = {"arms": raw_plan} if isinstance(raw_plan, list) else raw_plan
    arms = plan["arms"]
    need(len(arms) >= 2, "qualification needs a reference and a candidate arm")
    names = [arm["name"] for arm in arms]
    need(len(set(names)) == len(names) and all(re.fullmatch(r"[A-Za-z0-9_-]+", x) for x in names), "unique safe arm names required")
    binaries = {arm['name']: arm_binary(a.binary, a.source_commit, arm) for arm in arms}
    name = a.name or os.environ.get("QWEN4_LAB_NAME")
    need(name, "QWEN4_LAB_NAME / --name is required; run inside the admitted outer lease")
    native_args = relocate_runtime_args(cfg['args'], a.runtime_root)
    identity = {"source_commit": a.source_commit, "elf_sha256": sha(a.binary), "config_sha256": sha(a.config),
        "fixtures_sha256": sha(a.fixtures), "agentops_bundle_sha256": sha(a.agentops), "plan_sha256": sha(a.plan),
        "driver_sha256": sha(__file__), "image": a.image, "mode": a.mode,
        "qualification_cache_overrides": CACHE_ARGS, "plan": plan, "arm_binaries": binaries}
    dump(out / "identity.json", identity)
    state_mode = a.mode == "state"
    reference, completed = {}, []
    try:
        for arm in arms:
            armout = out / arm["name"]
            armout.mkdir()
            env = dict(cfg.get("env", {}))
            for patch in (plan.get("env", {}), arm.get("env", {})):
                for key, value in patch.items():
                    if value is None:
                        env.pop(key, None)
                    else:
                        env[key] = str(value)
            clean_environment(env)
            if state_mode:
                env.update(STATE_ENV)
            env["ROCR_VISIBLE_DEVICES"] = "0,1,2,3"
            args = set_args(native_args, {**CACHE_ARGS, **plan.get("args", {}), **arm.get("args", {})})
            need(int(args[args.index("--prompt-cache") + 1]) > 0, "state/cache qualification requires prompt-cache > 0")
            need(args[args.index("--prompt-cache-root") + 1] == "0", "root cache would invalidate cold/reset gates")
            need(args[args.index("--adapt-every") + 1] == "0", "deterministic qualification requires static expert placement")
            owner = uuid.uuid4().hex
            cmd = ["docker", "run", "--rm", "--init", "-i", "--name", name,
                "--label", "qwen4.prefill.frontier=owned", "--label", "qwen4.qualification.owner=" + owner,
                "--pull", "never", "--network", "none", "--device=/dev/kfd", "--device=/dev/dri", "--group-add=video",
                "--ipc=host", "--ulimit", "memlock=-1:-1", "-v", f"{Path(a.model_root).resolve()}:{Path(a.model_root).resolve()}:ro",
                "-v", f"{binaries[arm['name']]['binary']}:/qualified-strata:ro", "-v", f"{armout}:/evidence"]
            for key, value in sorted(env.items()):
                cmd.extend(("-e", f"{key}={value}"))
            cmd.extend(("--entrypoint", "/qualified-strata", a.image, "--serve", *args))
            dump(armout / "resolved.json", {"env": env, "args": args, "cmd": cmd,
                                           "binary_binding": binaries[arm['name']]})
            print("ARM " + arm["name"] + " " + a.mode, flush=True)
            native = Native(cmd, name, owner, armout / "native.log", arm.get("timeout", 3600))
            rows, comparisons, checks = [], [], {}
            ok = False

            def gen(case, ids, cap=32, ckpt=0, stop=None, cold=False):
                if case in reference:
                    need(ids_sha(ids) == reference[case]["input_sha256"], "derived input diverged before GEN: " + case)
                with (armout / "inputs.private.jsonl").open("a") as f:
                    f.write(json.dumps({"case": case, "ids": ids, "input_sha256": ids_sha(ids)}, separators=(",", ":")) + "\n")
                row = native.request(ids, cap, ckpt, arm.get("pipe", plan.get("pipe", 512)), case, state_mode,
                                     arm.get("request_timeout", 240), stop)
                if cold:
                    need(row["reused"] == 0, "not cold: " + case)
                rows.append(row)
                with (armout / "requests.private.jsonl").open("a") as f:
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")
                if case in reference:
                    comparisons.append(compare(reference[case], row, conditional_cancel=bool(stop)))
                print(json.dumps({"arm": arm["name"], **{k: row[k] for k in ("case", "n", "reused", "read_n", "pp_tps", "tg_tps", "generated", "finish")}}), flush=True)
                return row

            try:
                native.ready(arm.get("startup_timeout", 180))
                dump(armout / "info.json", native.info)
                for n in plan.get("cold", [256, 2048, 8192, 32768, 65536]):
                    gen("cold/" + str(n), fixture[str(n)]["ids"], cap=plan.get("cap", 32), cold=True)
                selected = plan.get("agentops")
                agent_cases = [r for r in bundle["cases"] if selected is None or r["id"] in selected]
                need(agent_cases, "no selected AgentOps requests")
                seen_tasks = set()
                for r in agent_cases:
                    task = r["id"].split("/")[0]
                    row = gen("agentops/" + r["id"], r["ids"], cap=plan.get("agentops_cap", 32), ckpt=1)
                    if task in seen_tasks:
                        need(row["reused"] > 0, "AgentOps append failed to reuse a checkpoint")
                    seen_tasks.add(task)
                if state_mode:
                    base = agent_cases[0]["ids"]
                    other = next((r["ids"] for r in agent_cases if r["id"].split("/")[0] != agent_cases[0]["id"].split("/")[0]), None)
                    need(other is not None, "park gate requires two different AgentOps tasks")
                    seed = gen("park/seed", base, ckpt=1)
                    append_ids = base + seed["tokens"]
                    append = gen("park/live-append", append_ids, ckpt=1)
                    need(append["reused"] == len(append_ids) - 1 and append["read_n"] == 1, "live continuation was not reused")
                    disk = "/evidence/unsupported-save.s2s"
                    checks["disk_refusals"] = [native.refusal(op, disk) for op in ("SAVE", "RESTORE")]
                    need(not (armout / "unsupported-save.s2s").exists(), "refused SAVE created a file")
                    detour = gen("park/detour", other, cap=16, ckpt=1)
                    remount_ids = append_ids + append["tokens"]
                    remount = gen("park/remount", remount_ids, cap=16, ckpt=1)
                    need(remount["reused"] == len(remount_ids) - 1 and remount["read_n"] == 1, "park restore lost committed prefix")
                    need(any("conversation cache: parked " in x for x in detour["events"]), "park operation not observed")
                    need(any("conversation cache: restored " in x for x in remount["events"]), "restore operation not observed")
                    readbacks = [fields(x) for x in remount["events"] if "PP4_SNAPSHOT_VERIFY " in x]
                    need({x.get("layers") for x in readbacks if x.get("readback") == "ok"} == {"0:10", "10:20", "20:30", "30:40"}, "four-owner snapshot readback missing")
                    need(any(" SNAPSHOT_VERIFY " in x for x in remount["events"]), "MTP snapshot observation missing")
                    checks["park_restore_readbacks"] = readbacks
                    reset_ids = fixture["256"]["ids"]
                    reset = gen("reset/control", reset_ids, cap=64, cold=True)
                    follow_ids = reset_ids + reset["tokens"]
                    follow = gen("follow/control", follow_ids, cap=32, cold=True)
                    decode_ids = fixture["2048"]["ids"]
                    decode_control = gen("stop/decode-control", decode_ids, cap=64, cold=True)
                    cancelled = gen("stop/decode", decode_ids, cap=4096, stop="decode", cold=True)
                    n = min(len(decode_control["tokens"]), len(cancelled["tokens"]))
                    need(cancelled["tokens"][:n] == decode_control["tokens"][:n], "decode STOP changed common output prefix")
                    for phase in ("decode", "prefill"):
                        if phase == "prefill":
                            gen("stop/prefill", fixture[str(plan.get("stop_n", 65536))]["ids"], cap=64, stop="prefill", cold=True)
                        after = gen("reset/after-" + phase, reset_ids, cap=64, cold=True)
                        after_follow = gen("follow/after-" + phase, follow_ids, cap=32, cold=True)
                        checks["reset_after_" + phase] = compare(reset, {**after, "case": reset["case"]})
                        checks["follow_after_" + phase] = compare(follow, {**after_follow, "case": follow["case"]})
                    accepted = sum(r["accept"] for r in rows)
                    offered = sum(r["offered"] for r in rows)
                    need(0 < accepted < offered, "MTP accepted/rejected trajectory coverage missing")
                    checks["mtp_coverage"] = {"accepted": accepted, "offered": offered}
                ok = True
            finally:
                native.close(ok)
            binding = binaries[arm['name']]
            need(sha(binding['binary']) == binding['elf_sha256'], 'arm ELF changed during qualification')
            if not reference:
                reference = {r["case"]: r for r in rows}
            else:
                need(set(reference) == {r["case"] for r in rows}, "arm case coverage differs")
            arm_summary = {"arm": arm["name"], "info": native.info, "requests": [compact(r) for r in rows],
                           "comparisons": comparisons, "checks": checks, "binary_binding": binding}
            dump(armout / "summary.json", arm_summary)
            completed.append(arm_summary)
        dump(out / "summary.json", {"status": "QWEN4_PP4_" + a.mode.upper() + "_PASS", "identity": identity,
            "committed_state_fields": COMMITTED, "owner_fields": OWNER,
            "raw_observation_only_fields": RAW_OWNER + RAW_STATE, "clean_timing_claim": not state_mode,
            "production_promoted": False, "full_physical_or_raw_mtp_bitwise_claim": False,
            "agentops_scope": "fixed actual request IDs through native engine; no tools executed or semantic task-success claim",
            "arms": completed})
    except Exception as e:
        dump(out / "failure.json", {"status": "FAILED", "error": str(e), "completed_arms": [x["arm"] for x in completed]})
        raise


def selftest():
    """Protocol framing and STOP gates without Docker, weights or GPU access."""
    def frames(n, generated, finish="length", read=None, progress=False, states=True, summary_first=False):
        result = ["RESUME 0\n"]
        if progress:
            result.append(f"PP 4 {n} 1 4000\n")
        result.extend(f"T {i + 100}\n" for i in range(generated))
        if states:
            for owner in range(4):
                qsa = 2 if owner % 2 == 0 else 3
                result.extend([f"strata serve: STATE_HASH_OWNER owner={owner} device={owner} layers={owner*10}:{(owner+1)*10} qsa={qsa} gdn_rows={10-qsa} block_pos=0 residual=0\n",
                    f"strata serve: STATE_HASH L={n-1+generated} gdn=0 ple=0 tail=0 pooled=0 kv=0 mtp=0 stale=0 dead=0 pooled_full=0 ple_prev=0,0\n"])
        done = f"DONE {generated} {n} 1 1 {finish} 1 2 0 0 0 0 0 0 {n if read is None else read} 0 chunk=4 experts_streamed=0\n"
        summary = f"strata serve: prompt {n} tokens = 0 reused + {n if read is None else read} read in 1 ms\n"
        result.extend([summary if summary_first else done, "strata serve: unrelated trailing diagnostic\n",
                       done if summary_first else summary, "NEXT_REQUEST_SENTINEL\n"])
        return result

    def replay(source, n=10, mode=None, state_mode=True):
        lines, sent = iter(source), []
        def take():
            try:
                return time.monotonic_ns(), next(lines)
            except StopIteration as error:
                raise RuntimeError("native EOF before completion") from error
        row = receive(take, sent.append, [1] * n, 64, "selftest", state_mode, mode)
        need(next(lines) == "NEXT_REQUEST_SENTINEL\n", "framing consumed next request")
        need(sent == ([] if mode is None else ["STOP"]), "STOP trigger count")
        compare(row, row, conditional_cancel=bool(mode))

    for mode in (None, "decode", "prefill"):
        n, g = (10, 4) if mode is None else ((10, 8) if mode == "decode" else (20, 0))
        for summary_first in (False, True):
            replay(frames(n, g, "length" if mode is None else "cancel", 4 if mode == "prefill" else n,
                          mode == "prefill", mode != "prefill", summary_first), n, mode)
    # A transport can also deliver the whole stderr tail ahead of stdout's
    # token records. Per-stream order and the full exact state gate still hold.
    source = frames(10, 4, summary_first=True)
    stdout = [s for s in source if s.startswith(("RESUME ", "T ", "DONE "))]
    stderr = [s for s in source if s.startswith("strata serve:")]
    replay(stderr + stdout + ["NEXT_REQUEST_SENTINEL\n"])
    replay(frames(10, 4, states=False, summary_first=True), state_mode=False)

    negatives = []
    for marker in ("DONE ", "strata serve: prompt "):
        negatives.append(([s for s in frames(10, 4) if not s.startswith(marker)], "native EOF before completion"))
    missing_owner = frames(10, 4, summary_first=True)
    owner_at = next(i for i, s in enumerate(missing_owner) if "STATE_HASH_OWNER owner=2 " in s)
    del missing_owner[owner_at:owner_at + 2]
    negatives.append((missing_owner, "expected four physical-owner state frames"))
    late_owner = frames(10, 4, summary_first=True)
    owner_at = next(i for i, s in enumerate(late_owner) if "STATE_HASH_OWNER owner=2 " in s)
    pair = late_owner[owner_at:owner_at + 2]
    del late_owner[owner_at:owner_at + 2]
    done_at = next(i for i, s in enumerate(late_owner) if s.startswith("DONE "))
    late_owner[done_at:done_at] = pair
    negatives.append((late_owner, "owner observer after stderr summary"))
    for summary_first, marker, error in ((False, "DONE ", "duplicate DONE"),
                                       (True, "strata serve: prompt ", "duplicate stderr summary")):
        duplicate = frames(10, 4, summary_first=summary_first)
        at = next(i for i, s in enumerate(duplicate) if s.startswith(marker))
        duplicate.insert(at, duplicate[at])
        negatives.append((duplicate, error))
    for source, expected in negatives:
        try:
            replay(source)
        except RuntimeError as error:
            need(expected in str(error), "negative case rejected for the wrong reason: " + str(error))
        else:
            raise RuntimeError("negative protocol case accepted: " + expected)
    prefix = "GEN 32 temperature=0 top_k=1 top_p=1 seed=1234 ckpt=0"
    need(native_request_line([3, 5], 32, 0) == prefix + " pipe=512 3,5", "default pipe512 changed")
    for pipe, suffix in ((None, ""), (0, " pipe=0"), (512, " pipe=512"), (512.0, " pipe=512.0")):
        need(native_request_line([3, 5], 32, 0, pipe) == prefix + suffix + " 3,5", "native pipe serialization")
    for pipe in (-1, float("nan"), float("inf"), True, "512"):
        try:
            native_request_line([3, 5], 32, 0, pipe)
        except RuntimeError as error:
            need("pipe must be" in str(error), "invalid pipe rejected for the wrong reason")
        else:
            raise RuntimeError("invalid or misleading native pipe accepted")
    print("CPU_SELFTEST_PASS: 8 valid interleavings, 6 rejected incomplete/late/duplicate frames; "
          "5 pipe serializations and 5 invalid pipe values; all-owner and STOP gates retained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for key in ("config", "tokenizer", "request-root", "out", "manifest"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--task", action="append")
    r = sub.add_parser("run")
    for key in ("binary", "source-commit", "config", "model-root", "runtime-root", "fixtures", "agentops", "plan", "out"):
        r.add_argument("--" + key, required=True)
    r.add_argument("--image", default=IMAGE)
    r.add_argument("--name")
    r.add_argument("--mode", choices=("clean", "state"), required=True)
    sub.add_parser("selftest")
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "selftest": lambda _: selftest()}[args.command](args)


if __name__ == "__main__":
    main()
