# ruff: noqa
# Forensic operational script preserved for the D030 incomplete-pilot artifact chain.
"""Operational watcher for the frozen D030 run. Branches only on registered run status."""
import json, os, signal, subprocess, sys, time
from pathlib import Path

REPO=Path('/home/ubuntu/repos/lossbench')
OUT=REPO/'experiments/vnext_hidden/results/model_pilot_v0_phi4mini'
MANIFEST=Path('/tmp/vnext-pilot-manifest-d030')
WEIGHTS=REPO/'experiments/vnext_hidden/weights/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf'
PREFETCH_PID=4098931
EVAL_SERVER_PID=4098670
started_wall=time.perf_counter(); started_cpu=time.process_time()
events=[]

def alive(pid):
    try: os.kill(pid,0); return True
    except ProcessLookupError: return False
    except PermissionError: return True

def note(name, **kw):
    events.append({'event':name,'time':time.time(),**kw})

def runstep(name, argv, stdout_name):
    note(name+'_start', argv=argv)
    with open(OUT/stdout_name,'w') as so, open(OUT/(stdout_name+'.stderr'),'w') as se:
        p=subprocess.run(argv,cwd=REPO,stdout=so,stderr=se)
    note(name+'_exit', returncode=p.returncode)
    return p.returncode

while alive(PREFETCH_PID):
    time.sleep(15)
time.sleep(2)
note('prefetch_process_exited')

# Stop the eval server whether generation finished or hit a registered stop.
if alive(EVAL_SERVER_PID):
    try:
        os.kill(EVAL_SERVER_PID, signal.SIGTERM)
        note('eval_server_sigterm')
        for _ in range(200):
            if not alive(EVAL_SERVER_PID): break
            time.sleep(0.1)
        if alive(EVAL_SERVER_PID):
            os.kill(EVAL_SERVER_PID, signal.SIGKILL)
            note('eval_server_sigkill')
    except ProcessLookupError:
        pass
note('eval_server_stopped', alive=alive(EVAL_SERVER_PID))

status_path=OUT/'run_status.json'
status=json.loads(status_path.read_text()) if status_path.exists() else {}
label=status.get('outcome_label')
note('status_after_eval', outcome_label=label)
result={'status_after_eval':label}

if label == 'EVAL_GENERATION_COMPLETE_BLINDED':
    rc=runstep('repeat', [sys.executable,'experiments/vnext_hidden/repeat_hidden.py','--manifest',str(MANIFEST),'--weights',str(WEIGHTS),'--out-dir',str(OUT),'--port','18751','--fresh-server-no-cache'], 'repeat_driver.stdout')
    result['repeat_returncode']=rc
    status=json.loads(status_path.read_text()) if status_path.exists() else {}
    label=status.get('outcome_label')

if label == 'ALL_GENERATIONS_COMPLETE_BLINDED':
    result['score_returncode']=runstep('score',[sys.executable,'experiments/vnext_hidden/score_pilot.py','--manifest',str(MANIFEST),'--out',str(OUT)],'score.stdout')
elif label == 'INCOMPLETE_NO_MODEL_EVIDENCE':
    reason=str(status.get('reason','registered incomplete generation outcome'))
    # Record exactly once; do not overwrite if the step fails after writing.
    if not (OUT/'summary.json').exists():
        result['record_returncode']=runstep('record_incomplete',[sys.executable,'experiments/vnext_hidden/record_incomplete.py','--manifest',str(MANIFEST),'--out',str(OUT),'--label','INCOMPLETE_NO_MODEL_EVIDENCE','--reason',reason],'record_incomplete.stdout')

if (OUT/'summary.json').exists() and not (OUT/'validation.json').exists():
    result['validate_returncode']=runstep('validate',[sys.executable,'experiments/vnext_hidden/validate_pilot.py',str(OUT),'--require-zero-model-calls'],'validate.stdout')
if (OUT/'validation.json').exists() and not (OUT/'pilot_card.md').exists():
    result['render_returncode']=runstep('render_card',[sys.executable,'experiments/vnext_hidden/render_pilot_card.py',str(OUT)],'render_card.stdout')

result.update({
  'final_status': json.loads(status_path.read_text()).get('outcome_label') if status_path.exists() else None,
  'summary_label': json.loads((OUT/'summary.json').read_text()).get('outcome_label') if (OUT/'summary.json').exists() else None,
  'validation_exists': (OUT/'validation.json').exists(),
  'card_exists': (OUT/'pilot_card.md').exists(),
  'watcher_wall_seconds': time.perf_counter()-started_wall,
  'watcher_cpu_seconds': time.process_time()-started_cpu,
  'events': events,
})
Path('/tmp/d030_orchestrator_result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps({k:result[k] for k in ('final_status','summary_label','validation_exists','card_exists')},sort_keys=True),flush=True)
