import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from serve.nemo.memory23 import eligible, MARK, CONTINUATION
from serve.nemo.server import options


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.messages = [dict(role='system',content='/opencode/context/$OPENCODE_SESSION_ID index.jsonl '
                              'memory.json archive/blocks baseRevision Only edit your own session'),
                         dict(role='user',content=MARK+'cost=9'),dict(role='user',content='what cost?')]
        shell = dict(name='shell',parameters=dict(properties=dict(command={'type':'string'}),required=['command'],additionalProperties=False))
        self.req = dict(messages=self.messages,reasoning_effort='max',tools=[dict(type='function',function=shell)])

    def policy(self):
        return eligible(self.req,options(self.req,500000,20000))

    def test_scoped(self):
        self.assertEqual(self.policy().flags,3)
        for k,v in [('min_p',0),('tool_choice','none'),('stop','x'),('max_tokens',240)]:
            self.req[k]=v
            self.assertIsNone(self.policy())
            del self.req[k]
        self.messages.append(dict(role='user',content='no shell'))
        self.assertIsNone(self.policy())
        self.messages.pop()
        self.messages[0]['role']='user'
        self.assertIsNone(self.policy())

    def test_stock_wire(self):
        self.messages[1]['content']='[OCM prev 79% 338000/430000 cache 0%]\n'+MARK+'cost=9'
        self.assertEqual(self.policy().flags,3)
        self.req['tools'][0]['function']['parameters']['required'].append('description')
        self.assertIsNone(self.policy())

    def test_meter_is_not_the_entire_turn(self):
        for prefix in ('','[OCM prev 99% 425000/430000 cache 0%]\n','[OCM prev 99%]'):
            self.messages.append(dict(role='user',content=prefix+'You MUST summarize the conversation above into a structured summary.\nDo not continue the task or call tools.'))
            self.assertIsNone(self.policy())
            self.messages.pop()
        self.messages.append(dict(role='user',content='[OCM prev 32%]\nWhat changed?'))
        self.assertEqual(self.policy().flags,1)
        self.messages.append(dict(role='user',content='[OCM prev 41%]\n'+CONTINUATION+'changed=4'))
        self.assertEqual(self.policy().flags,3)
        self.messages.pop(1)
        self.assertIsNone(self.policy())

    def test_compaction_appended_to_projection(self):
        # A helper performed the exclusion: its internals are not on the wire.
        self.messages.extend([dict(role='assistant',tool_calls=[dict(id='x',function=dict(
            name='shell',arguments={'command':'sh save.sh'}))]),dict(role='tool',tool_call_id='x',content='ok')])
        summary = '\nYou MUST summarize the conversation above into a structured summary.\nDo not continue the task or call tools.'
        for mark in (MARK, CONTINUATION):
            last = '[OCM prev 99% 425000/430000 cache 98%]\n'+mark+'read-only example'
            self.messages.append(dict(role='user',content=last))
            self.assertTrue(self.policy().notes)
            self.messages[-1]['content'] += summary
            self.assertIsNone(self.policy())
            self.messages.extend([dict(role='assistant',tool_calls=[dict(id='y',function=dict(
                name='shell',arguments={'command':'echo ok'}))]),dict(role='tool',tool_call_id='y',content='ok')])
            self.assertIsNone(self.policy())
            self.messages.append(dict(role='user',content='What changed?'))
            self.assertTrue(self.policy().notes)
            del self.messages[-4:]

    def test_pressure(self):
        self.messages[1]['content']='[OCM prev 72%]'
        self.assertIsNone(self.policy())
        self.messages[1:1]=[dict(role='assistant',tool_calls=[dict(id='x',function=dict(name='shell',arguments='{}'))]),
                            dict(role='tool',tool_call_id='x',content='p'*10071)]
        self.assertIsNone(self.policy())
        for i in range(4):
            self.messages[3:3]=[dict(role='assistant',tool_calls=[dict(id=str(i),function=dict(name='shell',arguments='{}'))]),
                                 dict(role='tool',tool_call_id=str(i),content='ok')]
        m=self.policy()
        lane=Mock(); lane.memory.return_value=1
        m.start(lane)
        self.assertEqual(m.head,1)
        self.messages.extend([dict(role='assistant',tool_calls=[dict(id='y',function=dict(name='shell',arguments='OPENCODE_SESSION_ID'))])])
        self.messages.append(dict(role='tool',tool_call_id='y',content='ok'))
        self.assertIsNone(self.policy())

    def test_runway_only_vetoes_writes(self):
        self.messages[1:1]=[part for i in range(5) for part in (
            dict(role='assistant',tool_calls=[dict(id=str(i),function=dict(name='shell',arguments='{}'))]),
            dict(role='tool',tool_call_id=str(i),content='x'*9500))]
        for size,prev,cap,choice,head in [
                (145000,133000,430000,1,0), (245000,240000,430000,1,0),
                (245000,225000,430000,1,1), (174000,200000,430000,1,0),
                (302000,301999,500000,1,1), (180000,179999,270000,1,1),
                (390000,380000,430000,0,0), (145000,133000,430000,2,0)]:
            self.messages.append(dict(role='user',content=f'[OCM prev 99% {prev}/{cap} cache 99.9%]'))
            m=self.policy()
            self.assertTrue(m.write and m.notes)
            lane=Mock(position=size); lane.memory.return_value=choice
            m.start(lane)
            self.assertEqual((m.head,m.late),(head,choice==2))
            self.messages.pop()

    def test_repeated_bulk_write(self):
        meters = []
        def shell(i, payload, pos, *, command='cat', spacer=True):
            self.messages.extend([
                dict(role='assistant',tool_calls=[dict(id=str(i),function=dict(name='shell',arguments=command))]),
                dict(role='tool',tool_call_id=str(i),content=payload)])
            if spacer:
                self.messages.append(dict(role='assistant',content='Done.'))
            meters.append(dict(role='user',content=f'[OCM prev 70% {pos}/430000]'))
            self.messages.append(meters[-1])

        def selected(n, choice=1):
            g = self.policy()
            lane = Mock(position=n)
            lane.memory.return_value = choice
            g.start(lane)
            lane.memory.assert_called_once_with(g.flags)
            return g.head, g.late

        for i in range(5):
            shell(i,'x'*8500,258000+12000*i,spacer=bool(i%2))
        self.assertEqual(self.policy().burst,12000)
        self.assertEqual(selected(313999),(0,False))
        self.assertEqual(selected(314000),(1,False))
        self.assertEqual(selected(313999,2),(0,True))
        self.assertEqual(selected(390000,0),(0,False))
        # A previous large jump prevents delay even on a smaller final step.
        meters[2]['content']='[OCM prev 64% 273000/430000]'
        self.assertEqual(self.policy().burst,21000)
        self.assertEqual(selected(313999),(1,False))
        meters[2]['content']='[OCM prev 66% 282000/430000]'
        note = self.messages.pop(1)
        self.assertEqual(selected(313999),(1,False))  # first write
        self.messages.insert(1,note)
        self.messages[-2]['content']='short'
        self.assertEqual(selected(313999),(1,False))
        self.messages[-2]['content']='z'*8200
        self.messages[-1]['content']='[OCM prev 75% 306000/500000]'
        self.assertEqual(selected(313999),(1,False))
        self.messages[-1]['content']='[OCM prev 75% 306000/430000]'
        self.messages[-2]['tool_call_id']='other'
        self.assertIsNone(self.policy().burst)
        self.messages[-2]['tool_call_id']='4'
        self.assertEqual(self.policy().burst,12000)
        self.messages.append(dict(role='user',content='Switch tasks now.'))
        self.assertEqual(selected(313999),(1,False))
        shell(5,'ok',200000,command='rg archive/blocks')
        for i in range(5):
            shell(i+6,'x'*8500,258000+12000*i)
        self.assertFalse(self.policy().notes)  # search disarms recall only
        self.assertEqual(selected(313999),(0,False))

    def test_projection_is_not_recall(self):
        def shell(key,command):
            self.messages.extend([
                dict(role='assistant',tool_calls=[dict(id=key,function=dict(name='shell',arguments={'command':command}))]),
                dict(role='tool',tool_call_id=key,content='done')])
        note=self.messages.pop(1)
        write='OPENCODE_SESSION_ID memory.json index.jsonl exclude tmp.replace(p)'
        shell('write',write)
        self.messages.append(dict(role='assistant',content='Done.'))  # client spacer, not an ACK
        self.messages.append(dict(role='user',content='[OCM prev 1%]\n'+note['content']))
        self.assertIsNone(self.policy())  # block not yet published
        shell('ack','echo done')
        policy=self.policy()
        self.assertTrue(policy.notes)
        self.assertFalse(policy.write)
        lane=Mock(); lane.memory.return_value=0
        policy.start(lane)
        self.assertFalse(policy.late)
        shell('search','rg cost archive/blocks')
        self.assertIsNone(self.policy())
        shell('again',write)
        self.assertIsNone(self.policy())
        self.messages.append(dict(role='user',content='what cost?'))
        shell('mixed',write+'; rg cost archive/blocks')
        self.assertIsNone(self.policy())

    def test_revision_requires_unlinked_early_recall(self):
        self.messages[1]['content']=MARK+'previous measurement omitted'
        self.assertEqual(self.policy().flags,1)
        for choice in (0,1,2):
            lane=Mock(); lane.memory.side_effect=[choice,2]
            m=self.policy(); m.start(lane)
            out=SimpleNamespace(done=False,has_content=False,index=-1,tok=SimpleNamespace(special={'[/THINK]':1}))
            m.advance(lane,out,3,[])
            self.assertEqual(m.head,0)
            m.advance(lane,out,1,[])
            self.assertEqual([x.args for x in lane.memory.call_args_list],[(1,),(5,)] if choice==2 else [(1,)])
            self.assertEqual(m.head,2 if choice==2 else 0)

    def test_two_votes_and_free_query(self):
        lane=Mock(); lane.memory.side_effect=[2,2]
        m=self.policy(); m.start(lane)
        out=SimpleNamespace(done=False,has_content=False,index=-1,tok=SimpleNamespace(special={'[/THINK]':1}))
        self.assertEqual(m.head,0)
        m.advance(lane,out,1,[])
        self.assertEqual(m.head,2)
        out.index=0
        for x in ('rg -','e ',"'"):
            m.advance(lane,out,2,[dict(tool_calls=[dict(function=dict(arguments=x))])])
        self.assertEqual(m.head,0)
        self.assertEqual([x.args for x in lane.memory.call_args_list],[(3,),(4,)])
