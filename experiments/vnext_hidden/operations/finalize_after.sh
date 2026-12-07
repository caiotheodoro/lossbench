#!/bin/bash
# Operational post-processing after the frozen run branches to incomplete.
ROOT=/home/ubuntu/repos/lossbench
OUT=$ROOT/experiments/vnext_hidden/results/model_pilot_v0_phi4mini
while [ ! -s /tmp/d030_orchestrator_result.json ]; do sleep 60; done
python3 - <<'PY' > /tmp/d030_finalize_state.json
import json
from pathlib import Path
out=Path('/home/ubuntu/repos/lossbench/experiments/vnext_hidden/results/model_pilot_v0_phi4mini')
s=json.loads((out/'summary.json').read_text()) if (out/'summary.json').exists() else {}
print(json.dumps({'label':s.get('outcome_label')}))
PY
LABEL=$(python3 -c "import json; print(json.load(open('/tmp/d030_finalize_state.json')).get('label'))")
if [ "$LABEL" != "INCOMPLETE_NO_MODEL_EVIDENCE" ]; then
  echo "not incomplete: $LABEL" > /tmp/d030_finalize_done.json
  exit 0
fi
{
  echo finalize-start
  cp /tmp/vnext-pilot-manifest-d030/tasks.jsonl "$OUT/pilot_tasks.jsonl"
  echo copied-pilot-tasks
  cd "$ROOT" || exit 1
  uv run python /tmp/d030_incomplete_audit.py; echo audit-rc-$?
  uv run python /tmp/d030_operations_effort.py; echo effort1-rc-$?
  uv run python /tmp/d030_update_docs.py; echo docs-rc-$?
  uv run python /tmp/d030_final_checks.py; echo final-checks-rc-$?
  uv run python /tmp/d030_operations_effort.py; echo effort2-rc-$?
  echo finalize-end
} > /tmp/d030_finalize.log 2>&1
python3 - <<'PY'
import json,time
from pathlib import Path
log=Path('/tmp/d030_finalize.log').read_text(errors='replace') if Path('/tmp/d030_finalize.log').exists() else ''
out=Path('/home/ubuntu/repos/lossbench/experiments/vnext_hidden/results/model_pilot_v0_phi4mini')
state={'done':True,'time':time.time(),'log_tail':log[-2000:],'final_checks_exists':(out/'final_checks.json').exists(),'operations_effort_exists':(out/'operations_effort.json').exists()}
Path('/tmp/d030_finalize_done.json').write_text(json.dumps(state,indent=2,sort_keys=True)+'\n')
PY
