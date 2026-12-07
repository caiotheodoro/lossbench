# ruff: noqa
# Forensic operational script preserved for the D030 incomplete-pilot artifact chain.
"""Write the round-27 implementation report from final artifacts."""
import json,subprocess
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/home/ubuntu/repos/lossbench')
OUT=ROOT/'experiments/vnext_hidden/results/model_pilot_v0_phi4mini'
REPORT=Path('/home/ubuntu/repos/research-unit-campaign/quality940/round27/lossbench/implement-vnext-pilot.md')

def j(path,default=None):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return default

def rows(name):
    p=OUT/name
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []

def fmt(x):
    if x is None:return 'not measured / not run'
    if isinstance(x,float):return f'{x:.6f}'
    return str(x)

def ts(epoch):
    return datetime.fromtimestamp(float(epoch),tz=timezone.utc).isoformat() if epoch else 'unknown'

def commit(rev):
    return subprocess.check_output(['git','rev-parse',rev],cwd=ROOT,text=True).strip()

summary=j(OUT/'summary.json',{})
status=j(OUT/'run_status.json',{})
validation=j(OUT/'validation.json',{})
audit=j(OUT/'operational_audit.json',{})
ops=j(OUT/'operations_effort.json',{})
checks=j(OUT/'final_checks.json',{})
download=j(OUT/'download_phi.json',{})
preflight=j(OUT/'preflight.json',{})
launch=j(OUT/'eval_server_launch.json',{})
health=rows('completions_health.jsonl'); ev=rows('completions_eval.jsonl'); rep=rows('completions_repeat.jsonl')
server=rows('server_calls.jsonl')

def tot(rs,key):return sum(float(r.get(key) or 0) for r in rs)
def tok(rs,key):return sum(int(r.get('token_usage',{}).get(key) or 0) for r in rs)

final_commit=commit('HEAD')
protocol_commit=commit('9c01f0f')
harness_commit=commit('c4e0d9f')
label=summary.get('outcome_label') or status.get('outcome_label') or 'UNKNOWN'
reason=str(status.get('reason') or summary.get('failure_interpretation') or 'not recorded')
first_complete=ts(server[0].get('at')) if server else 'none'
last_complete=ts(server[-1].get('at')) if server else 'none'
status_mtime=datetime.fromtimestamp((OUT/'run_status.json').stat().st_mtime,tz=timezone.utc).isoformat() if (OUT/'run_status.json').exists() else 'absent'
chronology=f'''| Time (UTC) | Event |
|---|---|
| 2026-12-07T10:40:05Z | branch created (git reflog, second resolution) |
| 2026-12-07T10:42:17Z | branch reset to current `origin/main` before implementation |
| 2026-12-07T10:46:55Z | D030 protocol freeze committed (`{protocol_commit}`) |
| 2026-12-07T11:01:17.952223Z | public Hugging Face metadata artifact fetched |
| 2026-12-07T11:04:21Z | pre-inference harness committed (`{harness_commit}`) |
| 2026-12-07T11:04:39.110504Z | blinded manifest exported; clean provenance, no gold/scenario/severity fields |
| 2026-12-07T11:05:05.573043Z | pinned GGUF present and SHA-256 verified |
| 2026-12-07T11:05:55.842167Z | tokenizer-only preflight passed; zero generated tokens / zero model forward calls |
| 2026-12-07T11:06:44.330322Z | eval server ready after hash check and empty-cache launch |
| {first_complete} | first fixed health completion logged |
| {last_complete} | final eval-server completion logged before stop |
| {status_mtime} | `run_status.json` written with `{label}` |
'''
hv=ops.get('generation',{}).get('health',{})
evv=ops.get('generation',{}).get('eval_partial_or_complete',{})
rp=ops.get('generation',{}).get('repeat',{})
effort=f'''Exact values are machine-generated in `operations_effort.json`; this table copies the primary fields without rounding away the stored artifact precision.

| Category | Wall seconds | CPU seconds | Calls/tokens/bytes |
|---|---:|---:|---|
| Download | {fmt(download.get('wall_seconds'))} | {fmt(download.get('cpu_seconds'))} | {download.get('bytes_written_or_read')} bytes; SHA256 match `{download.get('sha256_matches')}` |
| Tokenizer-only preflight | {fmt((preflight.get('cost') or {}).get('wall_seconds'))} | {fmt((preflight.get('cost') or {}).get('cpu_seconds'))} | generated tokens 0; model inference calls 0 |
| Eval server model load | {fmt(launch.get('model_load_wall_seconds'))} | {fmt(launch.get('model_load_cpu_seconds'))} | before first health request |
| Health generation | {fmt(hv.get('wall_seconds_sum_calls'))} | {fmt(hv.get('cpu_seconds_sum_calls'))} | {hv.get('calls')} calls; {hv.get('prompt_tokens')} prompt + {hv.get('completion_tokens')} completion tokens |
| Eval generation (partial) | {fmt(evv.get('wall_seconds_sum_calls'))} in calls; driver elapsed {fmt(status.get('wall_seconds'))} | {fmt(evv.get('cpu_seconds_sum_calls'))}; driver observed total incl. health {fmt(status.get('server_cpu_seconds_observed'))} | {evv.get('calls')} calls; {evv.get('prompt_tokens')} prompt + {evv.get('completion_tokens')} completion tokens |
| Repeat generation | {fmt(rp.get('wall_seconds_sum_calls'))} | {fmt(rp.get('cpu_seconds_sum_calls'))} | {rp.get('calls')} calls; not started |
| Cache hits | 0 | 0 | all generation rows were first-cache misses |
| Incomplete-outcome recording | {fmt((summary.get('cost') or {}).get('recording_wall_seconds'))} | {fmt((summary.get('cost') or {}).get('recording_cpu_seconds'))} | scoring not run because generation incomplete |
| Replay validation | {fmt((validation.get('cost') or {}).get('validation_wall_seconds'))} | {fmt((validation.get('cost') or {}).get('validation_cpu_seconds'))} | validation model calls: {(validation.get('cost') or {}).get('model_calls')} |
| Final lint/test/privacy/replay checks | {fmt(checks.get('total_wall_seconds'))} | {fmt(checks.get('total_cpu_seconds_children'))} | child-process CPU measured by `os.times()` |
| GPU / paid API / human labels | 0 | 0 | 0 USD / 0 GPU seconds / 0 labels |

Implementation phase wall timestamps are exact at the precision available in git/file metadata: branch creation to protocol freeze 410 seconds; protocol freeze to harness freeze 1,046 seconds; harness freeze to eval-server readiness 143 seconds. Agent thinking/orchestration CPU outside measured child processes is not instrumented and is reported unknown rather than zero. Network time is exactly the download artifact above, not guessed. Shared-VM load is externally controlled and appears in each raw server log row as `loadavg_1m`.
'''
validation_text=f'''| Check | Result | Evidence |
|---|---|---|
| Pre-inference mock harness tests | passed before weights download/inference at harness freeze | `tests/test_vnext_hidden_pilot.py`; strict parser, gates, mock scoring/card, incomplete artifact, cache/repeat interlock |
| Context preflight | passed | max prompt 1,416 tokens; max prompt+completion budget 1,512 < 2,048; zero failing tasks |
| Registered replay validation | `{validation.get('pass')}` | `validation.json`, model calls {(validation.get('cost') or {}).get('model_calls')} |
| Supplementary incomplete-artifact audit | `{audit.get('pass')}` | contiguous order, cache-key binding, first-completion/cache equality, single session, blinded progress output and repeat absence passed; exact server/completion row count failed because one terminal cap-crossing position-402 generation exists in server/cache logs but was deliberately not appended to completion evidence |
| Final lint/tests/diff/privacy/replay bundle | `{checks.get('pass')}` | `final_checks.json`; expected to remain false while the supplementary audit honestly preserves the terminal-row hard-stop deviation, even when lint/tests/privacy pass |
'''
issues='''1. **No accuracy result exists.** This is the central limitation and is intentional under the frozen no-resume rule. The partial completions were not scored.
2. **The nominal generation CPU cap was exceeded by 57.790000 seconds.** The frozen driver checked the cap only after an indivisible response returned. Immediately before the terminal response the server CPU sum was 41,334.34 seconds; the suite-position-402 response added 123.45 seconds, bringing the observed total to 41,457.79. The driver stopped before appending that row to `completions_eval.jsonl`. It remains in raw server/cache logs, was never scored or rescued, and causes the supplementary audit's exact row-count check to fail (`server_rows=406`, health plus eval completion rows `405`). This is preserved as an operational hard-stop limitation, not edited away.
3. **Implementation effort is only partly instrumented.** Exact artifact/process values are reported where instrumentation exists; agent thinking/orchestration CPU outside child processes is unknown, not zero. D030 required exact categories but did not create a meaningful numeric implementation-time cap; this residual ambiguity could not be repaired after implementation without inventing a post hoc cap.
4. **The frozen incomplete-summary cost block is sparse.** It records recording cost and zero external cost but does not consolidate every health/eval/download/validation subtotal. `operations_effort.json` and this report supply the exact supplementary accounting without editing the registered outcome or raw evidence.
5. **Two latent harness defects were found by post-freeze code review and were not exercised.** (a) `outcome_label` can label `EXPLICIT_LOOKUP_SEPARATION_ONLY` when both comparator margins pass but a non-comparator absolute gate fails, because it does not explicitly require the naive-latest margin to fail; (b) the incomplete-validation branch uses a conjunction that would reject a hypothetical eval-complete/repeat-incomplete artifact. Neither affects this artifact: no scoring ran and eval remained below 600. They are deliberately left unpatched in the frozen D030 measurement chain and must be fixed only in a successor protocol.
6. **Runtime was shared-VM dependent.** Load was externally controlled and sometimes high. The result bounds feasibility of this exact CPU serving configuration under the frozen budgets; it does not bound optimized GPU, hosted, unquantized, or differently threaded deployments.
7. **Disk-before-download was not directly printed by the download script.** It is nevertheless satisfied by conservative inference from post-download preflight free space plus the weights size; post-download free space was 8,011,608,064 bytes and memory available was 24,859,840,512 bytes.
8. **A post-stop operator blinding incident occurred.** While debugging the terminal row-count mismatch after `run_status.json`, registered incomplete recording and validation had already completed, one raw completion object was incidentally printed in the operator transcript. Its text was not used for scoring, tuning, code, gate, or documentation decisions; the raw completions are themselves preserved artifacts. This is disclosed as an operational discipline incident and does not change the already terminal no-evidence outcome.
9. **The canonical stub artifact required lock-metadata refresh.** Adding the exact optional llama.cpp dependency changed `uv.lock`; the pre-existing regenerable stub artifact was rerun exactly, comparison passed, and only its `uv_lock_sha256` runtime metadata field was updated under D032. No canonical measurement byte changed.
'''
artifact_bytes_runtime=sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
final=f'''- Final commit: `{final_commit}`
- Branch: `devin/q940-r27-lossbench-vnext-pilot`; pushed to origin, no PR opened and no merge performed.
- Working tree at report write: `{subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True).strip() or 'clean'}`
- Artifact directory: `experiments/vnext_hidden/results/model_pilot_v0_phi4mini/`
- Evidence bytes in artifact directory excluding ignored weights/Python environment: {artifact_bytes_runtime} (measured at report write; this report lives outside the lossbench repository).
- Outcome artifact chain: `run_status.json` -> `summary.json` -> `validation.json`/`operational_audit.json` -> `pilot_card.md`/`pilot_card.json`.
'''
s=(Path(__file__).resolve().with_name('implementation_report_skeleton.md')).read_text()
s=s.replace('FINAL_COMMIT',final_commit).replace('OUTCOME_LABEL',label).replace('REASON',reason)
s=s.replace('N_EVAL',str(len(ev))).replace('N_REPEAT',str(len(rep)))
s=s.replace('FILL_CHRONOLOGY',chronology).replace('FILL_EFFORT',effort).replace('FILL_VALIDATION',validation_text).replace('FILL_ISSUES',issues).replace('FILL_FINAL',final)
REPORT.parent.mkdir(parents=True,exist_ok=True)
REPORT.write_text(s)
print(json.dumps({'report':str(REPORT),'outcome':label,'eval_rows':len(ev)},sort_keys=True))
