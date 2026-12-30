"""Request-local D23 eligibility. No tools, files, prompt edits or extra draws."""
import re

MARK = '[OCM working memory, model-authored historical notes; not a new user request]\n'
BIND = re.compile(r'\b(\w+)\s*[:=]\s*[+-]?\d')
RESTRICT = re.compile(r'\b(?:read[- ]only|without tools|no (?:shell|tools|edits|writes)|'
                      r'(?:do not|don.t|never) (?:use|write|edit|run|modify)|'
                      r'без (?:инструментов|изменений)|не (?:трогай|используй|меняй|запускай))\b', re.I)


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
    if (not isinstance(fields,dict) or not {'command','description'} <= fields.keys() or
            not isinstance(required,list) or any(x not in ('command','description') for x in required)):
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
    for i,m in enumerate(messages):
        if m['role']=='user':
            value = text(m)
            if value.startswith(MARK):
                notes.append(value)
            elif value.startswith('[OCM prev '):
                meter=True
            else:
                last=i
                if RESTRICT.search(value):
                    return None
    if last < 0 or not (meter or notes):
        return None
    # At most one assisted action before the next task. Also avoid repeated
    # no-op consolidation when the source was recent, small or already hidden.
    large = False
    shell_ids = set()
    for i,m in enumerate(messages):
        if m['role']=='assistant':
            for call in m.get('tool_calls') or ():
                fn = call['function']
                if fn['name']!='shell':
                    continue
                shell_ids.add(call['id'])
                args = fn['arguments']
                if 'OPENCODE_SESSION_ID' in str(args) or 'archive/blocks' in str(args):
                    if i>last:
                        return None
                    large=False
        elif (m['role']=='tool' and i<len(messages)-8 and
              (m.get('tool_call_id') or m.get('call_id')) in shell_ids and len(text(m).encode())>65536):
            large=True
    restrictions = system.replace('Read-only roles may edit that file only, not project files.', '')
    write = large and meter and not re.search(r'\bread[- ]only\b', restrictions, re.I)
    if not (write or notes):
        return None
    keys = set(re.findall(r'\w+',text(messages[last]).casefold()))
    linked = any(k.casefold() in keys for v in [*notes, *(text(m) for m in messages[last:] if m['role'] in ('tool','user'))]
                 for k in BIND.findall(v))
    return Memory(write, bool(notes), linked)


class Memory:
    def __init__(self, write, notes, linked):
        self.write, self.notes = write, notes
        self.flags = int(notes) + 2*linked
        self.head = self.draws = 0
        self.late = False
        self.tail = ''

    def start(self, lane):
        choice = lane.memory(self.flags)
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
