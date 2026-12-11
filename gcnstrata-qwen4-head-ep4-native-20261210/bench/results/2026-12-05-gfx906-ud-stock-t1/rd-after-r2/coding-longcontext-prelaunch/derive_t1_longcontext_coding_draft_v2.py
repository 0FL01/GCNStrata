#!/usr/bin/env python3
"""NC-only fixture repair: preserve v1, prevent automatic root checkpoints in v2."""
from pathlib import Path
import ast,hashlib,json,shutil
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def one(s,a,b):
 assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
def main():
 old=A/'prepare_t1_longcontext_coding_matrix_draft_v1.py'
 assert sha(old)=='0fe88964805f517b40b02aa72732281bfe9de68963ab0f8e2c6a560ec4d808c5'
 assert sha(A/'t1-longcontext-coding-matrix-v1.draft/manifest.json')=='1fda5ef1ffcb2990ca90d4403f34cca77d5d63842252eea1d8b10139382488c3'
 src=A/'t1_longcontext_coding_matrix_v1_src';dst=A/'t1_longcontext_coding_matrix_v2_src'
 assert not dst.exists();dst.mkdir();changes={}
 for p in sorted(src.glob('*.py')):
  text=p.read_text().replace('t1-longcontext-coding-matrix-v1','t1-longcontext-coding-matrix-v2').replace('t1-longcontext-coding-fixture-v1','t1-longcontext-coding-fixture-v2')
  if p.name=='coding_render.py':
   text=one(text,"  request['messages'].insert(0,dict(role='user',content=context))",
    "  # A short first message keeps the automatic root boundary below 2048.\n  marker='[Begin repository source excerpts.]\\n'\n  assert context.count(marker)==1\n  introduction,body=context.split(marker,1)\n  request['messages'][0:0]=[dict(role='user',content=introduction),dict(role='user',content=marker+body)]")
   text=one(text,"del restored['messages'][0];assert restored==self.original","del restored['messages'][:2];assert restored==self.original")
   text=one(text,"assert len(turns)==3 and turns[0]==0","assert len(turns)==4 and turns[0]==0 and 0<turns[1]<2048")
   text=one(text,"task_start=turns[1];assert n-task_start==len(self.base_ids)","task_start=turns[2];assert n-task_start==len(self.base_ids)")
   text=one(text,"task_start=task_start,assistant_start=turns[-1],","first_turn=turns[1],automatic_root_checkpoint_below_threshold=True,task_start=task_start,assistant_start=turns[-1],")
  elif p.name=='fixture_checks.py':
   text=one(text,"req['messages'][0]['content'].encode()","req['messages'][1]['content'].encode()")
   text=one(text,"del req['messages'][0];assert req==original","assert hashlib.sha256(req['messages'][0]['content'].encode()).hexdigest()==case['introduction_sha256']\n  del req['messages'][:2];assert req==original")
   text=one(text,"assert turns==[0,case['task_start'],case['assistant_start']]and case['task_start']==n-241",
    "assert turns==[0,case['first_turn'],case['task_start'],case['assistant_start']]and case['task_start']==n-241\n  assert 0<case['first_turn']<2048 and case['automatic_root_checkpoint_below_threshold']")
  ast.parse(text);(dst/p.name).write_text(text);changes[p.name]=dict(old_sha256=sha(p),new_sha256=sha(dst/p.name))
 text=old.read_text().replace('t1_longcontext_coding_matrix_v1_src','t1_longcontext_coding_matrix_v2_src').replace('t1-longcontext-coding-matrix-v1','t1-longcontext-coding-matrix-v2').replace('t1-longcontext-coding-fixture-v1','t1-longcontext-coding-fixture-v2').replace('prepare_t1_longcontext_coding_matrix_draft_v1.py','prepare_t1_longcontext_coding_matrix_draft_v2.py')
 text=one(text,"context_sha256=hashlib.sha256(request['messages'][0]['content'].encode()).hexdigest(),",
  "context_sha256=hashlib.sha256(request['messages'][1]['content'].encode()).hexdigest(),introduction_sha256=hashlib.sha256(request['messages'][0]['content'].encode()).hexdigest(),")
 text=one(text,"Контекст — отдельное предшествующее user message с уникальными excerpts",
  "Контекст начинается коротким вводным user message, затем идёт отдельное user message с уникальными excerpts")
 text=one(text,"Аппаратных замеров этого workload пока нет.",
  "Аппаратных замеров этого workload пока нет.\n\nRoot source review выявил ошибку v1: ckpt=0 всё равно разрешает root snapshot, если первая граница сообщения >=2048. V1 не запускался. В v2 вводная часть вынесена в короткое отдельное сообщение; полный renderer проверяет first_turn<2048. Остальные source excerpts, исходная задача/241-token suffix, native args, budgets и EOS policy сохранены; GPU проверит фактические RESUME/REUSED0 и PP partitions.")
 ast.parse(text);new=A/'prepare_t1_longcontext_coding_matrix_draft_v2.py';assert not new.exists();new.write_text(text)
 proof=dict(status='NC_C04_DRAFT_V2_SOURCE_DERIVED_NOT_RENDERED_OR_LAUNCHED',reason='ckpt0 does not suppress automatic system/root checkpoint; first turn must be below2048',
  preserved_v1_manifest_sha256=sha(A/'t1-longcontext-coding-matrix-v1.draft/manifest.json'),
  original_preparer_sha256=sha(old),new_preparer_sha256=sha(new),template_changes=changes,
  source_evidence=dict(path='src/program/generate.cpp',commit='982eaa89ca79150e99f795ac1055e745a0afe242',
   source_sha256='029dfd7387da91c1e3e2596878ac8a60cb66964f36b648b2ed68fc2508396953',
   reviewed_lines=[[14246,14249],[16281,16294]]),
  runtime_or_cache_policy_changed=False,original_C04_task_or_budget_changed=False,GPU_experiment_launched=False)
 out=A/'t1-longcontext-coding-draft-v2-derivation.json';assert not out.exists();out.write_text(json.dumps(proof,indent=2)+'\n')
 print(json.dumps(dict(preparer=str(new),sha256=sha(new),receipt=str(out),receipt_sha256=sha(out))))
if __name__=='__main__':main()

