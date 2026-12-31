"""Request-local D23 eligibility. No tools, files, prompt edits or extra draws."""
import re

MARK = '[OCM working memory, model-authored historical notes; not a new user request]\n'
CONTINUATION = '[OCM working memory continuation, model-authored historical notes; not a new user request]\n'
METER = re.compile(r'^\[OCM prev [<>]?\d{1,3}% (\d{1,7})/([1-9]\d{0,6})(?: cache [0-9.]+%)?\]')
BIND = re.compile(r'\b(\w+)\s*[:=]\s*[+-]?\d')
NO_TOOLS = re.compile(r'\b(?:no tools|without tools|без инструментов|'
                      r'(?:do not|don.t|never) (?:continue the task or )?call tools)\b', re.I)
RESTRICT = re.compile(r'\b(?:read[- ]only|no (?:shell|edits|writes)|'
                      r'(?:do not|don.t|never) (?:use|write|edit|run|modify)|'
                      r'без изменений|не (?:трогай|используй|меняй|запускай))\b', re.I)


def text(m):
    value = m.get('content') or ''
    return value if isinstance(value,str) else ''.join(p.get('text','') for p in value if p.get('type')=='text')


def eligible(request, settings):
    limit, temp, p, k, cutoff, _, stops, _, _, tools = settings
    if (request.get('reasoning_effort') != 'max' or stops or limit < 256 or
            (temp,p,k,cutoff) != (1,1,0,.005) or not tools or 'shell' not in tools.names):
        return None
    shell = next(t['function'] for t in request['tools'] if t['function']['name']=='shell')
    schema = shell.get('parameters') or {}
    fields = schema.get('properties')
    required = schema.get('required',[])
    if (not isinstance(fields,dict) or not isinstance(fields.get('command'),dict) or
            fields['command'].get('type')!='string' or not isinstance(required,list) or
            any(x!='command' for x in required)):
        return None
    messages = request['messages']
    if messages[-1]['role']=='assistant':
        return None
    system = '\n'.join(text(m) for m in messages if m['role'] in ('system','developer'))
    if not all(s in system for s in ('/opencode/context/$OPENCODE_SESSION_ID','index.jsonl',
                                     'memory.json','archive/blocks','baseRevision','Only edit your own session')):
        return None
    # Markers are hints, not authority. Retain the client's normal tool policy.
    notes, last, meter = [], -1, False
    budget = None
    latest = next((m for m in reversed(messages) if m['role']=='user'), None)
    for i,m in enumerate(messages):
        if m['role']=='user':
            value = text(m)
            # OpenCode may coalesce the meter with notes *or a new user
            # request*, including the no-tools compaction instruction.
            if value.startswith('[OCM prev '):
                meter=True
                budget=METER.match(value)
                value = value.partition(']')[2].lstrip()
                if not value.strip():
                    continue
            if value.startswith(MARK) or (notes and value.startswith(CONTINUATION)):
                # No delimiter between a fresh projection and a simultaneous
                # summary request. Respect the no-tools suffix even when the
                # action was a helper and the inline receipt isn't visible.
                if m is latest and NO_TOOLS.search(value):
                    return None
                notes.append(value)
            else:
                last=i
                if NO_TOOLS.search(value) or RESTRICT.search(value):
                    return None
    if last < 0 or not (meter or notes):
        return None
    # A session can cross the boundary repeatedly in one task. Only re-arm
    # write after new large results have aged out of the last four groups.
    # Do not keep nudging retrieval once an archive action has been taken.
    shell_ids = {}
    groups = 0
    large = None
    recalled = pending = False
    for i,m in enumerate(messages):
        if m['role']=='assistant':
            entries = m.get('tool_calls') or ()
            # The stock client also emits an assistant spacer after tool
            # results. Only a later action marks an intervening model step.
            if entries:
                pending = False
            groups += bool(entries)
            for call in entries:
                fn = call['function']
                if fn['name']!='shell':
                    continue
                if len(entries)==1:
                    shell_ids[call['id']] = groups
                args = str(fn['arguments'])
                archive = 'archive/blocks' in args
                if 'OPENCODE_SESSION_ID' in args or archive:
                    # Publishing a new projection is not a lookup. It resets
                    # write pressure but leaves both learned recall votes
                    # available for the unfinished user task. A prior search
                    # still suppresses re-entry even if followed by a write.
                    receipt = all(part in args for part in ('memory.json', 'index.jsonl', 'exclude', 'replace('))
                    recalled |= i>last and (archive or not receipt)
                    # The next prompt already reflects the draft, but cold
                    # blocks are not published until that step completes.
                    pending |= i>last and receipt
                    large = None
        elif m['role']=='tool' and large is None:
            group = shell_ids.get(m.get('tool_call_id') or m.get('call_id'))
            if group and len(text(m).encode(errors='replace'))>8192:
                large = group
    restrictions = system.replace('Read-only roles may edit that file only, not project files.', '')
    write = meter and large is not None and groups-large>=4
    if re.search(r'\bread[- ]only\b', restrictions, re.I):
        write = False
    if recalled or pending:
        notes = []
    if not (write or notes):
        return None
    keys = set(re.findall(r'\w+',text(messages[last]).casefold()))
    linked = any(k.casefold() in keys for v in [*notes, *(text(m) for m in messages[last:] if m['role'] in ('tool','user'))]
                 for k in BIND.findall(v))
    return Memory(write, bool(notes), linked, tuple(map(int,budget.groups())) if budget else None)


class Memory:
    def __init__(self, write, notes, linked, budget=None):
        self.budget = budget
        self.write, self.notes = write, notes
        self.flags = int(notes) + 2*linked
        self.head = self.draws = 0
        self.late = False
        self.tail = ''

    def start(self, lane):
        choice = lane.memory(self.flags)
        if choice==1 and self.write and self.budget:
            # Never initiate a write solely from a meter. Veto a learned
            # write while there is runway for two MAX responses and four
            # more tool groups at the last observed growth (bounded to one
            # MAX). Use the actual installed prompt, not the reported %.
            previous, capacity = self.budget
            growth = max(0, lane.position-previous)
            if lane.position+2*64000+min(64000,4*growth) < min(capacity,430000):
                return
        self.head = int(self.write and choice==1)
        self.late = self.notes and choice==2

    def advance(self, lane, output, token, deltas):
        if output.done or output.has_content or output.index>0:
            self.head, self.late = 0, False
        elif self.late:
            if output.index>=0:
                self.late = False
            elif token==output.tok.special['[/THINK]']:
                self.late = False
                self.head = lane.memory(4)
        elif self.head:
            self.draws += 1
            for delta in deltas:
                for call in delta.get('tool_calls',()):
                    fn = call['function']
                    self.tail += fn['arguments']
                    if fn.get('name','shell')!='shell' or " -e '" in self.tail:
                        self.head = 0
                    self.tail = self.tail[-5:]
            if self.draws>=256:
                self.head = 0
