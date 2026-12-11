#!/usr/bin/env python3
"""NC CPU-only preparation. No SSH, Docker, GPU, HTTP, lease binding or freeze."""
from pathlib import Path
import argparse,ast,hashlib,json,shutil,sys,traceback
A=Path('/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203')
SRC=A/'t1_longcontext_coding_matrix_v2_src'
CORPUS=A/'t1-longcontext-corpus-fixture-v1.draft'
DONOR=A/'t1-longcontext-baseline-matrix-v1'
IDS=A/'t1-hc-short-pw2-abba-v2/prompt-ids.json'
TOKENIZER=A/'tokenizer-i10-verified'
COMMIT='9b506394674ac6165c06005c78295221365a50fa'
NAME='t1-longcontext-coding-matrix-v2.draft'
TASK="""Implement expand_ranges(spec). spec is a string: comma-separated nonnegative ASCII integers or inclusive ranges a-b. Whitespace may surround each token and each endpoint, not occur inside a number. Leading zeros are allowed. Return sorted unique integers. An empty/whitespace-only spec returns []. Raise ValueError for any empty comma token, non-ASCII digit, malformed token, negative number, or descending range. Examples: '3, 1-3, 7' -> [1,2,3,7]; '4-2' is invalid. Valid inputs expand to at most 10000 integers.
Return ONLY Python 3 code defining the requested function, optionally inside one Python Markdown fence. No explanation or top-level I/O. Use only Python standard-library imports from: bisect, collections, copy, dataclasses, decimal, enum, fractions, functools, heapq, itertools, math, operator, random, re, statistics, string, typing, unicodedata. Do not access files, processes, network, dynamic evaluation, or interpreter internals. Inputs satisfy the stated type promises; do not mutate caller inputs."""
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
def ids_sha(ids):return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
def copy(src,dst):
 src=Path(src);dst=Path(dst);assert src.is_file()and not src.is_symlink();dst.parent.mkdir(parents=True,exist_ok=True)
 shutil.copy2(src,dst);assert sha(src)==sha(dst)
def manifest(directory,schema):
 files={str(p.relative_to(directory)):sha(p)for p in sorted(directory.rglob('*'))if p.is_file()and p.name!='manifest.json'}
 # Nested manifests are payload, unlike this directory's own manifest.
 for p in directory.rglob('manifest.json'):
  if p!=directory/'manifest.json':files[str(p.relative_to(directory))]=sha(p)
 return dict(schema=schema,draft=True,frozen=False,files=dict(sorted(files.items())),modes={n:(directory/n).stat().st_mode&0o777 for n in sorted(files)})
def verify_manifest(directory,pin):
 assert sha(directory/'manifest.json')==pin
 for n,pin in read(directory/'manifest.json')['files'].items():
  assert not Path(n).is_absolute()and '..'not in Path(n).parts and sha(directory/n)==pin and not(directory/n).is_symlink(),n
def replace_once(text,before,after):
 assert text.count(before)==1,(before,text.count(before));return text.replace(before,after)
def measured_natural_C04_receipts():
 pins={'00-C0':'45e5c4c943571dfcafc702e8dfd4eed45120628156a6f5603276eb5962844471',
  '01-N1':'becafcc068f0928cc8e6fde38c3125064aa151413943663e7d22b61a421f7e08',
  '02-N1':'04e539e64d96e56b5415ef7a124400b55a7c7e75a8c075ed6082dfd42c5873fa',
  '03-C0':'eaf1e1621e210216a94faa205d1f80488570d866081c170a4ece9718fb4cb0ba'}
 rows=[]
 for arm,pin in pins.items():
  p=A/'t1-hc-short-pw2-abba-v2-raw/run'/arm/'00-T1/requests.jsonl';assert sha(p)==pin
  rs=[readline for line in p.read_text().splitlines()if(line and(readline:=json.loads(line))['tag']=='coding-C04-512')];assert len(rs)==1
  r=rs[0];assert r['n']==241 and r['cap']==len(r['tokens'])==512 and r['finish']=='length'
  rows.append(dict(path=str(p),sha256=pin,arm=arm,n=241,cap=512,generated=512,finish='length',tg_ms=r['tg_ms'],
   accepted=r['accepted'],offered=r['offered'],historical_short_prompt_only=True,long_context_completion_not_proven=True))
 return rows
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=A/NAME);args=parser.parse_args()
 assert not sys.flags.optimize;D=args.output.resolve();assert D.parent==A and D.name.endswith('.draft')and not D.exists()
 verify_manifest(CORPUS,'7901d823dc44cef3be316d0480059e28a847603282f188b86f3c5a4b7974eb3b')
 verify_manifest(DONOR,'d4399671f011a35f188188373ada2e57a1fa414e716963af5e7f4fc8ae5f40ba')
 assert sha(IDS)=='2c8d90ad18d245eb70f99f725cd95da6fd9d2b0762e6f90a75b36e51b14980b8'
 base=read(IDS)['C04'];assert len(base)==241 and ids_sha(base)=='5feee84519a05d899c12dbbd0d2a58b2180ab30fad9fc8d50f7b26e72ac7d198'
 assert hashlib.sha256(TASK.encode()).hexdigest()=='e1078a1adaacf601bec6d9a8e14daf5fa518be2ca7bf8ffd8a25faa7dee176b3'
 history=measured_natural_C04_receipts();D.mkdir();F=D/'fixture';F.mkdir();(F/'requests').mkdir()
 for n in('source-provenance.json','corpus-index.json','repository-corpus.txt','tokenizer-pins.json'):copy(CORPUS/n,F/n)
 source=read(F/'source-provenance.json');assert source['commit']==COMMIT and source['dirty_worktree_not_used']
 for n,e in source['files'].items():copy(CORPUS/'canonical'/n,F/'canonical'/n);assert sha(F/'canonical'/n)==e['sha256']
 (F/'original-C04-task.txt').write_text(TASK)
 put(F/'original-C04-ids.json',base);put(D/'prompt-ids.json',dict(C04=base))
 put(F/'original-request.json',dict(messages=[dict(role='user',content=TASK)],chat_template_kwargs=dict(enable_thinking=False)))
 for p in sorted(SRC.glob('*.py')):copy(p,D/p.name)
 for n in('helpers.py','owned_container.py','protocol.py','native-args.json'):copy(DONOR/n,D/n)
 for p in sorted((DONOR/'cache-ledger').rglob('*')):
  if p.is_file():copy(p,D/'cache-ledger'/p.relative_to(DONOR/'cache-ledger'))
 for n in('wire.py','checks.py','driver.py','runtime.py','manifest.json','env.json'):copy(DONOR/n,D/'donor'/n)
 copy(CORPUS/'manifest.json',D/'donor/corpus-manifest.json');copy(IDS,D/'donor/original-native-prompt-ids.json')
 env=read(DONOR/'env.json')
 for n in('STRATA_HC_BF16_N4_SHORT','STRATA_HC_BF16_N4_DIRECT_SHORT','STRATA_UD_T1_HC_N4_SHORT'):assert n not in env;env[n]='1'
 put(D/'env.json',env)
 # Reuse the observed stock transport. The local runtime stub blocks execution before any mutation.
 wire=(DONOR/'wire.py').read_text()
 for a,b in[
  ('One clean fresh R1 engine, two warmups and ten no-KV-reuse constructed requests.','Future selected R2 engine: two C04 warmups and six cold constructed coding requests; unbound draft.'),
  ("assert warm['I06']==lease['I06']and warm['C04']==lease['C04']","assert warm['C04']==lease['C04']"),
  ('HC_short=False','HC_short=True'),('requests=12,measured_requests=10','requests=8,measured_requests=6'),
  ("'STOCK_T1_LONGCONTEXT_MATRIX_NATIVE_PROTOCOL_PASS'","'STOCK_T1_C04_LONGCONTEXT_MATRIX_NATIVE_PROTOCOL_PASS'")]:wire=replace_once(wire,a,b)
 (D/'wire.py').write_text(wire)
 checks=(DONOR/'checks.py').read_text();tree=ast.parse(checks);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='fixture_metadata')
 lines=checks.splitlines(keepends=True);checks=''.join(lines[:node.lineno-1])+"from fixture_checks import fixture_metadata,hc_stats\n"+''.join(lines[node.end_lineno:])
 for a,b in[
  ('LENGTHS=(4096,16384,65536,131072,262144)','LENGTHS=(65536,131072,262144)'),
  ("('warm-I06','I06',6144,1,False)","('warm-C04','C04',241,1,False)"),
  ('len(inputs)==len(rows)==12 and len({r[\'request_uid\']for r in rows})==12','len(inputs)==len(rows)==8 and len({r[\'request_uid\']for r in rows})==8'),
  ("'strata decode GPU stages','HC_N4_','LOOP_OWNER'","'strata decode GPU stages','LOOP_OWNER'"),
  ('len(resources)==22','len(resources)==14'),('requests=12,measured_requests=10','requests=8,measured_requests=6'),
  ("'STOCK_T1_CONSTRUCTED_LONGCONTEXT_BASELINE_EVIDENCE_COMPLETE'","'STOCK_T1_C04_LONGCONTEXT_BASELINE_EVIDENCE_COMPLETE'"),
  ('warmup_requests=2,one_fresh_engine=True,owner_slots=SLOTS,cache_payload_layout=cache_layout(D),','warmup_requests=2,one_fresh_engine=True,owner_slots=SLOTS,HC_observed=hc_stats(log),cache_payload_layout=cache_layout(D),')]:checks=replace_once(checks,a,b)
 (D/'checks.py').write_text(checks)
 driver=(DONOR/'driver.py').read_text()
 for a,b in[
  ('Single fresh R1 native baseline. Draft is deliberately not admitted by runtime.frozen().','Future selected HC R2 coding baseline. runtime.require_binding rejects this unbound draft before any I/O.'),
  (" assert not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE')"," assert not sys.flags.optimize and not os.environ.get('PYTHONOPTIMIZE')\n rc.require_binding()"),
  ("root/'00-R1'","root/'00-R2'"),("'R1-LONGCONTEXT'","'R2-C04-LONGCONTEXT'"),
  ("'STOCK_T1_LONGCONTEXT_BASELINE_MATRIX_COMPLETE'","'STOCK_T1_C04_LONGCONTEXT_BASELINE_MATRIX_COMPLETE'"),
  ("packet='t1-longcontext-baseline-matrix-v1'","packet='t1-longcontext-coding-matrix-v2'"),
  ('selected_R1_recovery=True','selected_R2_recovery=True'),
  ('requests=12,warmups=2,measured_requests=10','requests=8,warmups=2,measured_requests=6'),
  ('original_AgentOps_task_and_tools_preserved=True','original_C04_task_and_241_token_suffix_preserved=True,enable_thinking=False'),
  ("dict(status='RUNNING',one_fresh_engine=True,measured_requests=10,completed=[])","dict(status='RUNNING',one_fresh_engine=True,measured_requests=6,completed=[])"),
  ("dict(status='COMPLETE',requests=12,measured_requests=10)","dict(status='COMPLETE',requests=8,measured_requests=6)")]:driver=replace_once(driver,a,b)
 (D/'driver.py').write_text(driver)
 sys.path.insert(0,str(D));from coding_render import Renderer,LENGTHS,MEASURED_LENGTHS
 renderer=Renderer(F,TOKENIZER);corpus=(F/'repository-corpus.txt').read_text();index=read(F/'corpus-index.json');cases=[];prompts={}
 for n in LENGTHS:
  row=renderer.exact(n,corpus);request=row.pop('request');ids=row.pop('ids');name=f'requests/coding-{n}.json';put(F/name,request)
  row.update(request_file=name,request_sha256=sha(F/name),context_sha256=hashlib.sha256(request['messages'][1]['content'].encode()).hexdigest(),introduction_sha256=hashlib.sha256(request['messages'][0]['content'].encode()).hexdigest(),
   CPU_sanity_only=n==4096,measured=n in MEASURED_LENGTHS,constructed_workload=True)
  used=[]
  for e in index['entries']:
   count=max(0,min(row['context_prefix_chars'],e['body_end'])-e['body_start'])
   if count:used.append(dict(path=e['path'],full_source_sha256=e['sha256'],used_chars=count,complete=count==e['body_end']-e['body_start']))
  row['used_sources']=used;row['complete_source_files']=sum(e['complete']for e in used);cases.append(row)
  prompts[str(n)]=dict(n=n,ids=ids,ids_sha256=row['ids_sha256'])
  print(json.dumps(dict(prepared_prompt=n,source_chars=row['context_prefix_chars'],source_files=len(used),complete_files=row['complete_source_files'],task_start=row['task_start'],ids_sha256=row['ids_sha256'])),flush=True)
 put(F/'prompts.json',prompts)
 put(F/'fixture-provenance.json',dict(schema='t1-longcontext-coding-fixture-v2',status='HOST_RENDERED_UNFROZEN',
  source_context_commit=COMMIT,runtime_identity_not_inferred_from_context=True,source_context_files=160,
  original_task_sha256=sha(F/'original-C04-task.txt'),original_native_IDs_source=str(IDS),original_native_IDs_source_sha256=sha(IDS),
  original_native_241_IDs_sha256=ids_sha(base),original_request_sha256=sha(F/'original-request.json'),
  enable_thinking=False,original_native_C04_reencoded_exact=True,renderer_versions=renderer.versions,
  corpus_donor_manifest_sha256=sha(CORPUS/'manifest.json'),tokenizer_source_dir=str(TOKENIZER),
  tokenizer_data_pins_sha256=sha(F/'tokenizer-pins.json'),cases=cases,HTTP_or_tool_execution=False,AgentOps_tests_pass_claim=False,
  golden_tests_and_harness_budgets_unchanged=True,source_context_constructed_not_real_AgentOps_history=True,
  full_server_encoding=True,manual_token_splice=False,repeated_filler=False,natural_EOS_must_remain_enabled=True))
 put(F/'manifest.json',manifest(F,'t1-longcontext-coding-fixture-v2'))
 put(D/'historical-short-C04-512.json',dict(status='EXISTING_SHORT_C04_512_EVIDENCE_ONLY',requests=history,long_context_sustained_output_proven=False))
 binding={n:None for n in('commit','ELF','release','deployed_sha256','qualification_sha256','config_sha256','compose_sha256',
  'canonical_build_receipt_sha256','canonical_source_manifest_sha256','lease_kit_path','lease_kit_manifest_sha256','lease_pins_sha256','operator_sha256')}
 put(D/'selection-required.json',dict(status='UNBOUND_AWAITING_ACTUAL_QUALIFIED_HC_R2',actual_binding=binding,
  candidate_only=dict(published_commit='982eaa89ca79150e99f795ac1055e745a0afe242',isolated_ELF='322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188'),
  candidate_is_not_selected_identity=True,automatic_latest_selection=False,R1_or_I15_fallback=False,
  explicit_new_version_and_root_source_review_required=True))
 put(D/'desired-policy.json',dict(selected_runtime_binding=None,selected_recovery_binding=None,
  native_48_layer_stock_T1=True,native_MTP_W2=True,PW2=True,CPU_IQ_MT_MIN='absent/default2',CPU_IQ3S_MT1='absent',
  HC_short=True,HC_shadow=False,KNOWN_PP4=False,pipe=0,owned_prefill_cap=4096,INT8_resident=32768,configured_context=393216,
  old_profile_sha256='7f2f9d765097d6e9f031f4ae013386515e073e21db7e10313c73c29857b7daf7',
  owner_slots=[4271,4026,4098,3549],reserves_mib=[1600,2300,2300,2300],adapt_every=0,
  no_new_precision_weights_clocks_or_reserves=True,DECODE_TIMING=True,heavy_hash_profile_observer=False,
  tokenizer_data_source=str(TOKENIZER),immutable_I15_paths_are_asset_donors_only=True))
 import checks
 put(D/'plan.json',dict(requests=checks.PLAN,warmups=2,measured_requests=6,one_fresh_engine=True,
  exact_prompt_lengths=[65536,131072,262144],CPU_only_sanity_length=4096,output_caps=[256,512],all_requests_ckpt=False,
  measured_KV_reuse_required=0,host_file_cache_cold_claim=False,options=checks.OPTIONS,
  natural_EOS_preserved=True,ignore_EOS=False,cap_extension=False,retry_to_fill_cap=False,
  sustained_cap_is_observed_not_required=True,cross_cap_output_or_MTP_equality_required=False,
  measurements=['full_input_and_output_IDs','PP_partitions','PP_ms','TG_ms','TTFT','wall','MTP_accepted_offered',
   'pipeline_windows','average_verify_rows','CPU_role_view_jobs','raw_cache_work','owner_slot_bytes','VRAM_boundary_ledger'],
  CPU_GPU_waits_inclusive_not_additive=True,raw_async_work_not_state_equality_gate=True,
  native_coding_benchmark_not_full_HTTP_or_AgentOps_tests=True,original_golden_tests_and_task_budgets_unchanged=True))
 (D/'README_RU.md').write_text('''# Дополнительный C04 long-context benchmark — незамороженный draft

Цель — отдельно измерить sustained coding на 64K / 128K / 256K с лимитами 256 / 512 новых токенов. Это шесть холодных по KV запросов и два коротких C04 warmup в одном новом engine. 4K служит только CPU sanity renderer. По одной точке на сочетание длины и cap; повторов и доверительного интервала нет.

Задача expand_ranges сохранена дословно и остаётся финальным user message. Полный renderer текущего pinned server воспроизводит исходные 241 ID при enable_thinking=False; они должны быть неизменным суффиксом каждого длинного prompt. Исторический короткий C04 дал 512 токенов в четырёх clean ABBA arms. Это не гарантия такой же длины при длинном контексте. Natural EOS/stop остаётся включён: результат меньше cap сохраняется как фактический и не объявляется sustained 256/512. Cap не увеличивается, ignore-EOS и добивка ответа запрещены.

Контекст начинается коротким вводным user message, затем идёт отдельное user message с уникальными excerpts из 160 исходных файлов canonical 9b506394. Это исторический исходный код как данные, а не утверждение об идентичности будущего runtime R2. Нет artifacts, документов цели, AGENTS, .git, secret-файлов, повторённого filler или выдуманных tool results. Порядок и полные hashes корпуса сохранены. Длина подбирается по префиксу текста исходников с полным server encode на каждой пробе; финальный excerpt может оборваться внутри строки. IDs не обрезаются и не конструируются вручную. Полная исходная задача и все 241 её ID проверяются отдельно. Quoted special markers не могут создавать дополнительные role/tool controls.

В будущем измерении: default CPU grouping (IQ overrides отсутствуют), role ON, PW2/spec6/W2, HC SHORT/DIRECT/T1 флаги 1, старый profile, owned PP4096, pipe0, 15944 slots, INT8 resident32768 и прежние reserves. Sampling диагностического native benchmark: seed12345, temperature0, repeat1.08, last128, spec_min_p0. Это не полный HTTP AgentOps task и не replay исходного HTTP sampler; golden tests и harness budgets не меняются. Текущие реальные HTTP tasks и recorded AgentOps15635/512 profile остаются отдельным покрытием.

`selection-required.json` имеет null во всех actual binding полях. Published commit и isolated ELF указаны только как candidate. Здесь нет lease и recovery к R1/I15; `runtime.require_binding()` прекращает выполнение до записи результатов или запуска процесса. После фактической R2 promotion нужен отдельный reviewed version с exact selected release/deployed/qualification/config/compose/build/tool/lease hashes. Не править этот draft молча и не брать latest автоматически.

`driver.py` / `wire.py` сохраняют штатные native protocol и owned cleanup донорского long matrix. Измеряются полные input/output IDs, PP partitions, TTFT, PP/TG, MTP acceptance и windows, CPU/async cache work, статическая slot-byte раскладка и VRAM ledger на границах. Граничная VRAM не является пиком; inclusive CPU/GPU waits не складываются. Различия outputs или speculative work между cap256 и cap512 не являются exactness gate.

CPU проверка без модели: `python3 -B host_check.py --reencode`. Она заново кодирует все четыре полных request, проверяет closure, literal markers, task suffix, planned policy и отказ незаполненного binding. Подготовитель находится рядом: prepare_t1_longcontext_coding_matrix_draft_v2.py. Все старые frozen inputs, FAIL и runtime source остаются неизменны. Аппаратных замеров этого workload пока нет.

Root source review выявил ошибку v1: ckpt=0 всё равно разрешает root snapshot, если первая граница сообщения >=2048. V1 не запускался. В v2 вводная часть вынесена в короткое отдельное сообщение; полный renderer проверяет first_turn<2048. Остальные source excerpts, исходная задача/241-token suffix, native args, budgets и EOS policy сохранены; GPU проверит фактические RESUME/REUSED0 и PP partitions.
''')
 put(D/'source-pins.json',dict(preparer_sha256=sha(__file__),templates={p.name:sha(p)for p in sorted(SRC.glob('*.py'))},
  corpus_manifest_sha256=sha(CORPUS/'manifest.json'),transport_donor_manifest_sha256=sha(DONOR/'manifest.json'),
  byte_identical_transport={n:sha(D/n)for n in('helpers.py','owned_container.py','protocol.py','native-args.json')},
  native_C04_source_sha256=sha(IDS),tokenizer_data_manifest_sha256=sha(TOKENIZER/'manifest.json'),
  renderer_server_sha256=sha(F/'canonical/serve/server.py'),renderer_frontend_sha256=sha(F/'canonical/serve/frontend.py'),
  renderer_tokenizer_source_sha256=sha(F/'canonical/tools/strata_tokenizer.py')))
 put(D/'manifest.json',manifest(D,NAME))
 print(json.dumps(dict(status='UNFROZEN_C04_LONGCONTEXT_DRAFT_PREPARED',directory=str(D),manifest_sha256=sha(D/'manifest.json'),
  payloads=len(read(D/'manifest.json')['files']),GPU_or_HTTP_or_model_launched=False,actual_R2_binding=None,lease_absent=True),indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  failure=A/'t1-longcontext-coding-matrix-v2-preparation-failure.json'
  if not failure.exists():put(failure,dict(error=repr(e),traceback=traceback.format_exc(),GPU_or_HTTP_or_model_launched=False,preparer_sha256=sha(__file__)))
  raise
