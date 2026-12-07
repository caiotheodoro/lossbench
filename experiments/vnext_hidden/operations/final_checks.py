# ruff: noqa
# Forensic operational script preserved for the D030 incomplete-pilot artifact chain.
"""Run final feasible checks with child wall/CPU accounting."""
import json,os,re,subprocess,time
from pathlib import Path
ROOT=Path('/home/ubuntu/repos/lossbench')
OUT=ROOT/'experiments/vnext_hidden/results/model_pilot_v0_phi4mini'

def child_cpu():
    t=os.times(); return t.children_user+t.children_system

def run(name,argv):
    w=time.perf_counter(); c=child_cpu()
    p=subprocess.run(argv,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return {'name':name,'argv':argv,'returncode':p.returncode,'wall_seconds':time.perf_counter()-w,'cpu_seconds_children':child_cpu()-c,'stdout_tail':p.stdout[-1000:],'stderr_tail':p.stderr[-1000:]}

checks=[]
checks.append(run('ruff_strict_superset',['uv','run','ruff','check','src','tests','scripts','packaging','experiments/vnext_hidden']))
checks.append(run('pytest_full',['uv','run','pytest','-q']))
checks.append(run('git_diff_check',['git','diff','--check']))
checks.append(run('make_determinism',['make','determinism']))
checks.append(run('make_artifact_check',['make','artifact-check']))
checks.append(run('validate_pilot_replay',['uv','run','python','experiments/vnext_hidden/validate_pilot.py',str(OUT),'--require-zero-model-calls']))
checks.append(run('operational_incomplete_audit',['uv','run','python','experiments/vnext_hidden/operations/incomplete_audit.py']))
# Privacy scan over tracked+staged content, excluding the binary ignored weights which are not committed.
patterns=[
 ('aws_access_key',re.compile(r'AKIA[0-9A-Z]{16}')),
 ('openai_style_key',re.compile(r'\bsk-[A-Za-z0-9_-]{20,}\b')),
 ('huggingface_token',re.compile(r'\bhf_[A-Za-z0-9]{20,}\b')),
 ('github_token',re.compile(r'\b(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}\b')),
 ('slack_token',re.compile(r'\bxox[baprs]-[A-Za-z0-9-]{20,}\b')),
 ('private_key_block',re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----')),
]
w=time.perf_counter(); c=child_cpu()
scan_hits=[]
scan_files=0
for p in sorted(set(subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard'],cwd=ROOT,text=True).splitlines())):
    path=ROOT/p
    if not path.is_file() or '.git' in path.parts: continue
    try: data=path.read_text(errors='ignore')
    except (UnicodeDecodeError,OSError): continue
    scan_files+=1
    for name,pat in patterns:
        for m in pat.finditer(data): scan_hits.append({'file':p,'pattern':name,'line':data.count('\n',0,m.start())+1})
privacy={'name':'privacy_secret_pattern_scan','returncode':1 if scan_hits else 0,'wall_seconds':time.perf_counter()-w,'cpu_seconds_children':child_cpu()-c,'files_scanned':scan_files,'hits':scan_hits,'patterns':[x[0] for x in patterns]}
checks.append(privacy)
result={'schema_version':'d030-final-checks-v1','pass':all(x['returncode']==0 for x in checks),'checks':checks,'total_wall_seconds':sum(x['wall_seconds'] for x in checks),'total_cpu_seconds_children':sum(x['cpu_seconds_children'] for x in checks)}
(OUT/'final_checks.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps({'pass':result['pass'],'wall':result['total_wall_seconds'],'cpu':result['total_cpu_seconds_children']},sort_keys=True))
raise SystemExit(0 if result['pass'] else 1)
