# ruff: noqa
# Forensic operational script preserved for the D030 incomplete-pilot artifact chain.
"""Compute D030 operational effort from artifacts only; no scoring/model calls."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from lossbench.vnext.pilot import read_jsonl
OUT=ROOT/'experiments/vnext_hidden/results/model_pilot_v0_phi4mini'
START_WALL=time.perf_counter()
START_TIMES=os.times()

def j(path):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return None

def rows(name):
    p=OUT/name
    return read_jsonl(p) if p.exists() else []

def totals(rs):
    def wall(r):
        return float(r.get('wall_seconds') if r.get('wall_seconds') is not None else r.get('wall_s') or 0)
    def cpu(r):
        return float(r.get('cpu_seconds') if r.get('cpu_seconds') is not None else r.get('cpu_s') or 0)
    def usage(r):
        return r.get('token_usage') or r.get('usage') or {}
    return {
      'calls':len(rs),
      'wall_seconds_sum_calls':sum(wall(r) for r in rs),
      'cpu_seconds_sum_calls':sum(cpu(r) for r in rs),
      'prompt_tokens':sum(int(usage(r).get('prompt_tokens') or 0) for r in rs),
      'completion_tokens':sum(int(usage(r).get('completion_tokens') or 0) for r in rs),
      'cache_hits':sum(1 for r in rs if r.get('cache')=='hit'),
    }

def iso_commit(rev):
    return subprocess.check_output(['git','show','-s','--format=%cI',rev],cwd=ROOT,text=True).strip()

health=rows('completions_health.jsonl'); ev=rows('completions_eval.jsonl'); rep=rows('completions_repeat.jsonl')
server=rows('server_calls.jsonl'); repeat_server=rows('repeat_server_calls.jsonl')
status=j(OUT/'run_status.json') or {}
task_rows=rows('pilot_tasks.jsonl')
def registered_key(prompt):
    import hashlib
    asked={'weights_sha256':'01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2','messages':[{'role':'user','content':prompt}],'max_tokens':96,'temperature':0.0,'serving_fingerprint':'5f85957c24827b101506ad92d2da790e2825374add589207cefeb9e858e104cf'}
    return hashlib.sha256(json.dumps(asked,sort_keys=True).encode()).hexdigest()
key_to_position={registered_key(t['prompt']):t['suite_position'] for t in task_rows if 'prompt' in t}
download=j(OUT/'download_phi.json') or {}
preflight=j(OUT/'preflight.json') or {}
launch=j(OUT/'eval_server_launch.json') or {}
validation=j(OUT/'validation.json') or {}
final_checks=j(OUT/'final_checks.json') or {}
summary=j(OUT/'summary.json') or {}
watcher=j(OUT/'orchestrator_result.json') or j('/tmp/d030_orchestrator_result.json') or {}
artifact_files=[]
for p in OUT.iterdir():
    if p.is_file(): artifact_files.append({'file':p.name,'bytes':p.stat().st_size})
ops={
 'schema_version':'vnext-hidden-operations-effort-v1',
 'method':'computed replay-only from committed raw logs/artifacts; call wall sums exclude inter-request gaps and are reported beside driver elapsed wall where present',
 'generation':{
   'health':totals(health),
   'eval_partial_or_complete':totals(ev),
   'repeat':totals(rep),
   'all_server_rows':totals(server),
   'repeat_server_rows':totals(repeat_server),
   'driver_status':status,
   'requests_completed':status.get('requests_completed'),
   'hard_caps':{'requests':663,'wall_seconds':21600,'cpu_seconds':41400},
   'cpu_seconds_over_registered_cap':max(0.0,float(status.get('server_cpu_seconds_observed') or 0)-41400),
   'server_rows_not_mirrored_to_completion_logs':len([r for r in server if r.get('key') not in {x.get('cache_key') for x in health+ev+rep}]),
   'terminal_unmirrored_server_row_keys':[r.get('key') for r in server if r.get('key') not in {x.get('cache_key') for x in health+ev+rep}][-3:],
   'terminal_unmirrored_suite_positions':[key_to_position.get(r.get('key')) for r in server if r.get('key') not in {x.get('cache_key') for x in health+ev+rep}][-3:],
   'unmirrored_row_interpretation':'the frozen driver checks the CPU cap after an indivisible response returns and before appending it; the cap-crossing terminal response is therefore preserved in server/cache logs but excluded from scored completion rows',
 },
 'download':{k:download.get(k) for k in ('bytes_written_or_read','wall_seconds','cpu_seconds','sha256','sha256_matches','status','paid_api_usd')},
 'preflight':preflight.get('cost'),
 'eval_model_load':{k:launch.get(k) for k in ('model_load_wall_seconds','model_load_cpu_seconds')},
 'recording_or_scoring':summary.get('cost'),
 'validation':validation.get('cost'),
 'final_checks':{'pass':final_checks.get('pass'),'wall_seconds':final_checks.get('total_wall_seconds'),'cpu_seconds_children':final_checks.get('total_cpu_seconds_children'),'check_count':len(final_checks.get('checks') or [])},
 'orchestrator':{k:watcher.get(k) for k in ('watcher_wall_seconds','watcher_cpu_seconds')},
 'implementation_phase_timestamps_utc':{
   'branch_created':'2026-12-07T10:40:05+00:00 (git reflog, second resolution)',
   'moved_to_origin_main':'2026-12-07T10:42:17+00:00 (git reflog, second resolution)',
   'protocol_freeze_commit_9c01f0f':iso_commit('9c01f0f'),
   'harness_freeze_commit_c4e0d9f':iso_commit('c4e0d9f'),
   'manifest_written':'2026-12-07T11:04:39.110503926+00:00 (file mtime)',
   'download_artifact_written':'2026-12-07T11:05:05.573042726+00:00 (file mtime)',
   'preflight_artifact_written':'2026-12-07T11:05:55.842166614+00:00 (file mtime)',
   'eval_server_ready':'2026-12-07T11:06:44.330321541+00:00 (launch-manifest mtime)',
 },
 'external_costs':{'gpu_seconds':0.0,'paid_api_usd':0.0,'human_labels':0},
 'operations_effort_computation':{
   'wall_seconds':time.perf_counter()-START_WALL,
   'process_cpu_seconds':(os.times().user+os.times().system)-(START_TIMES.user+START_TIMES.system),
   'child_cpu_seconds':(os.times().children_user+os.times().children_system)-(START_TIMES.children_user+START_TIMES.children_system),
 },
 'artifact_file_bytes_excluding_weights_and_python_environment':sorted(artifact_files,key=lambda x:x['file']),
 'artifact_bytes_excluding_weights_and_python_environment':sum(x['bytes'] for x in artifact_files),
 'unmeasured_or_not_exactly_instrumented':[
   'agent thinking/orchestration CPU outside measurable child processes',
   'implementation-session wall before branch creation',
   'final documentation/commit/push effort unless separately recorded in the implementation report',
   'validation cost is absent until validation.json exists; final-check cost is absent until final_checks.json exists',
 ],
}
# The operations file is itself part of the byte inventory.  Iterate to a
# fixed point so the recorded self-size is exact rather than off by a digit.
for _ in range(5):
    artifact_files=[]
    for p in OUT.iterdir():
        if p.is_file(): artifact_files.append({'file':p.name,'bytes':p.stat().st_size})
    artifact_files=sorted(artifact_files,key=lambda x:x['file'])
    ops['artifact_file_bytes_excluding_weights_and_python_environment']=artifact_files
    ops['artifact_bytes_excluding_weights_and_python_environment']=sum(x['bytes'] for x in artifact_files)
    (OUT/'operations_effort.json').write_text(json.dumps(ops,indent=2,sort_keys=True)+'\n')
    recorded=next((x['bytes'] for x in artifact_files if x['file']=='operations_effort.json'),None)
    if recorded==(OUT/'operations_effort.json').stat().st_size:
        break
print(json.dumps({'written':str(OUT/'operations_effort.json'),'eval_rows':len(ev),'artifact_bytes':ops['artifact_bytes_excluding_weights_and_python_environment']},sort_keys=True))
