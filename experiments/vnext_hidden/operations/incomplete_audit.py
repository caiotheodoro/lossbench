# ruff: noqa
# Forensic operational script preserved for the D030 incomplete-pilot artifact chain.
"""Supplementary replay-only audit for a D030 incomplete artifact. No scoring/model calls."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,'/home/ubuntu/repos/lossbench/src')
from lossbench.vnext.pilot import HEALTH_PROMPTS,MODEL_SHA256,EVAL_SUITE_SHA256,cache_key,read_jsonl,sha256_file
OUT=Path('/home/ubuntu/repos/lossbench/experiments/vnext_hidden/results/model_pilot_v0_phi4mini')
MAN=OUT
checks={}
def check(name,ok,detail=None): checks[name]={'pass':bool(ok),'detail':detail}
def jload(name): return json.loads((OUT/name).read_text()) if (OUT/name).exists() else None
summary=jload('summary.json'); status=jload('run_status.json'); manifest=json.loads((MAN/'run_manifest.json').read_text())
eval_rows=read_jsonl(OUT/'completions_eval.jsonl') if (OUT/'completions_eval.jsonl').exists() else []
health_rows=read_jsonl(OUT/'completions_health.jsonl') if (OUT/'completions_health.jsonl').exists() else []
server_rows=read_jsonl(OUT/'server_calls.jsonl') if (OUT/'server_calls.jsonl').exists() else []
cache_rows=read_jsonl(OUT/'phi.cache.jsonl') if (OUT/'phi.cache.jsonl').exists() else []
tasks=read_jsonl(MAN/'pilot_tasks.jsonl')
check('registered_incomplete_summary',summary and summary.get('outcome_label')=='INCOMPLETE_NO_MODEL_EVIDENCE' and summary.get('accuracy_scored') is False, summary and summary.get('outcome_label'))
check('run_status_no_resume',status and status.get('outcome_label')=='INCOMPLETE_NO_MODEL_EVIDENCE' and status.get('no_resume') is True,status)
check('accuracy_artifacts_absent',not (OUT/'task_outcomes.jsonl').exists() and not (OUT/'control_vectors.json').exists() and not (OUT/'repeat_audit.json').exists(),None)
check('partial_eval_contiguous_order',0<=len(eval_rows)<600 and [r.get('suite_position') for r in eval_rows]==list(range(len(eval_rows))),len(eval_rows))
check('health_rows_exactly_three',len(health_rows)==3 and [r.get('health_index') for r in health_rows]==[0,1,2],len(health_rows))
expected_eval=[cache_key(MODEL_SHA256,tasks[i]['prompt']) for i in range(len(eval_rows))]
expected_health=[cache_key(MODEL_SHA256,p) for p in HEALTH_PROMPTS]
check('cache_key_binding',all(r.get('cache_key')==r.get('expected_cache_key') for r in health_rows+eval_rows) and [r.get('cache_key') for r in eval_rows]==expected_eval and [r.get('cache_key') for r in health_rows]==expected_health,None)
check('server_log_exact_order_and_count',len(server_rows)==len(health_rows)+len(eval_rows) and [r.get('key') for r in server_rows]==expected_health+expected_eval,{'server_rows':len(server_rows),'completion_rows':len(health_rows)+len(eval_rows)})
check('cache_first_rows_exact',len(cache_rows)==len(server_rows) and len({r.get('key') for r in cache_rows})==len(cache_rows) and all(r.get('session')==server_rows[0].get('session') for r in cache_rows),{'cache_rows':len(cache_rows)})
cache_by_key={r['key']:r for r in cache_rows}
check('first_completion_text_matches_cache',all(cache_by_key.get(r['cache_key'],{}).get('response',{}).get('choices',[{}])[0].get('message',{}).get('content')==r.get('text') for r in health_rows+eval_rows),None)
check('all_generations_first_cache_misses',all(r.get('cache')=='miss' for r in server_rows) and all(r.get('cache')=='miss' for r in health_rows+eval_rows),None)
check('single_eval_session',len({r.get('session') for r in server_rows})==1 and {r.get('session') for r in server_rows}=={r.get('session') for r in health_rows+eval_rows},sorted({str(r.get('session')) for r in server_rows}))
check('repeat_not_started',not (OUT/'completions_repeat.jsonl').exists() or (OUT/'completions_repeat.jsonl').stat().st_size==0,None)
check('driver_cpu_matches_server_log',status and abs(float(status.get('server_cpu_seconds_observed',-1))-sum(float(r.get('cpu_s',0)) for r in server_rows))<0.01,{'status':status.get('server_cpu_seconds_observed') if status else None,'server_sum':sum(float(r.get('cpu_s',0)) for r in server_rows)})
check('max_tokens_never_exceeded',all(r.get('token_usage',{}).get('completion_tokens',0)<=96 for r in health_rows+eval_rows),None)
check('progress_output_blinded',(OUT/'prefetch.stderr').exists() and (OUT/'prefetch.stderr').stat().st_size==0 and all(set(json.loads(line))<= {'completed_eval','requests','wall_seconds','server_cpu_seconds'} for line in (OUT/'prefetch.stdout').read_text().splitlines() if line.strip()),None)
check('protocol_hash_matches',manifest.get('protocol',{}).get('sha256')==sha256_file(Path('/home/ubuntu/repos/lossbench/docs/VNEXT-HIDDEN-PILOT.md')),manifest.get('protocol',{}).get('sha256'))
check('suite_hash_registered',manifest.get('generator',{}).get('eval_suite_sha256')==EVAL_SUITE_SHA256,manifest.get('generator',{}).get('eval_suite_sha256'))
result={'schema_version':'vnext-hidden-incomplete-operational-audit-v1','pass':all(c['pass'] for c in checks.values()),'checks':checks,'counts':{'health_rows':len(health_rows),'eval_rows':len(eval_rows),'server_rows':len(server_rows),'cache_rows':len(cache_rows)},'model_calls':0}
(OUT/'operational_audit.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps({'pass':result['pass'],'eval_rows':len(eval_rows)},sort_keys=True))
raise SystemExit(0 if result['pass'] else 1)
