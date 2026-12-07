# ruff: noqa
# Forensic operational script preserved for the D030 incomplete-pilot artifact chain.
"""Update public docs from final D030 artifacts. No scientific values are hand-entered."""
import json
from pathlib import Path
ROOT=Path('/home/ubuntu/repos/lossbench')
OUT=ROOT/'experiments/vnext_hidden/results/model_pilot_v0_phi4mini'
status=json.loads((OUT/'run_status.json').read_text())
summary=json.loads((OUT/'summary.json').read_text())
health=[json.loads(x) for x in (OUT/'completions_health.jsonl').read_text().splitlines() if x.strip()]
ev=[json.loads(x) for x in (OUT/'completions_eval.jsonl').read_text().splitlines() if x.strip()]
n=len(ev); reason=str(status.get('reason','registered incomplete generation outcome'))
cpu=float(status.get('server_cpu_seconds_observed',sum(float(r.get('cpu_seconds') or 0) for r in health+ev)))
wall=float(status.get('wall_seconds',sum(float(r.get('wall_seconds') or 0) for r in health+ev)))
hwall=sum(float(r.get('wall_seconds') or 0) for r in health)
hcpu=sum(float(r.get('cpu_seconds') or 0) for r in health)
ecpu=sum(float(r.get('cpu_seconds') or 0) for r in ev)
cpu_stop='CPU' in reason.upper()
stop_desc='CPU-generation' if cpu_stop else 'generation'
d031_title='D030 Phi pilot incomplete under the frozen CPU hard stop; no accuracy evidence' if cpu_stop else 'D030 Phi pilot incomplete under the frozen generation hard stop; no accuracy evidence'
ewall=sum(float(r.get('wall_seconds') or 0) for r in ev)

# README outcome paragraph.
p=ROOT/'README.md'; s=p.read_text()
marker='See `experiments/vnext_hidden/README.md` and C18 in\n`docs/CLAIMS.md`.\n'
insert=marker+f'''

The first model pilot of that extension has also been run under the frozen
D030 fixed-artifact protocol. It ended as **`INCOMPLETE_NO_MODEL_EVIDENCE`**:
the exact {stop_desc} stop fired after {n} of 600 ordered first evaluation
completions, before any repeat generation, so no accuracy scorer ran and the
partial completions are preserved only as raw incomplete-run evidence. This is
an operational feasibility outcome for the exact quantized CPU serving
configuration and hard budgets. It is not evidence that Phi or language models
cannot reconstruct hidden state, not a comparator result, not H1 evidence, and
not external validity. See C19 in `docs/CLAIMS.md` and
`experiments/vnext_hidden/results/model_pilot_v0_phi4mini/pilot_card.md`.
'''
if 'C19 in `docs/CLAIMS.md`' not in s:
    assert marker in s
    s=s.replace(marker,insert)
    p.write_text(s)

# Claims table and known-gap bound.
p=ROOT/'docs/CLAIMS.md'; s=p.read_text()
row=(f'| C19 | The first D030 fixed-artifact Phi pilot is an incomplete no-model-evidence operational result: weights and context preflight were hash/token validated, the three fixed health calls completed in {hwall:.4f} wall seconds, {n} of 600 ordered first evaluation completions were preserved, cumulative generation CPU reached {cpu:.4f} seconds and the frozen hard stop fired before all 660 required generations. No repeat audit or accuracy scoring ran. This is not capability, comparator, H1 or external-validity evidence. | measured | `experiments/vnext_hidden/results/model_pilot_v0_phi4mini/summary.json`, `experiments/vnext_hidden/results/model_pilot_v0_phi4mini/validation.json`, `experiments/vnext_hidden/results/model_pilot_v0_phi4mini/pilot_card.md` |\n')
if '| C19 |' not in s:
    anchor='| C18 |'
    lines=s.splitlines(keepends=True)
    idx=next(i for i,line in enumerate(lines) if line.startswith(anchor))
    lines.insert(idx+1,row)
    s=''.join(lines)
    gap='''\n- C19's pilot artifact is an incomplete operational measurement only. Its\n  partial first completions are preserved, but no strict-parse, correctness,\n  comparator, repeat-stability or capability claim is made from them. The CPU\n  hard-stop result does not generalize to GPU-hosted, unquantized,\n  multi-turn, larger-context or otherwise configured models.\n'''
    s=s.replace('\n- C18\'s hidden-state extension is still synthetic and self-oracled:',gap+'\n- C18\'s hidden-state extension is still synthetic and self-oracled:')
    p.write_text(s)

# vnext README section.
p=ROOT/'experiments/vnext_hidden/README.md'; s=p.read_text()
section=f'''## D030 Phi pilot outcome

The first model pilot under `docs/VNEXT-HIDDEN-PILOT.md` is committed in
`results/model_pilot_v0_phi4mini/`. Its registered outcome is
`INCOMPLETE_NO_MODEL_EVIDENCE`. The exact driver reason is: `{reason}`.

Operational facts from the artifacts: the pinned GGUF SHA-256 matched;
tokenizer-only preflight passed with maximum prompt plus completion budget
1,512 tokens against `n_ctx=2048`; the three fixed health calls used
{hwall:.4f} wall seconds and {hcpu:.4f} CPU seconds; {n} ordered first
evaluation completions exist. Their in-call wall/CPU sums are {ewall:.4f} and
{ecpu:.4f} seconds; driver elapsed generation wall was {wall:.6f} seconds and
observed server generation CPU including health was {cpu:.4f} seconds. The
repeat audit never started, no accuracy scorer ran, and no positive or
negative capability claim is made.

The partial completions, first-response cache, server logs, launch manifests,
preflight/environment fingerprint, replay validation and generated card are
preserved in that directory. They are raw evidence of an incomplete run, not a
measurement of hidden-state reasoning ability. D030's no-resume rule means the
missing generations cannot be completed later as confirmatory evidence; any
future attempt requires a new frozen protocol.

'''
if '## D030 Phi pilot outcome' not in s:
    s=s.replace('## Bound on interpretation\n',section+'## Bound on interpretation\n')
    p.write_text(s)

# Decision entry.
p=ROOT/'docs/DECISIONS.md'; s=p.read_text()
entry=f'''
## D031 (2026-12-07): {d031_title}

Written after the registered D030 generation driver stopped. This entry records the outcome and operational limitations only. It changes no protocol text, seed, task, comparator, parser, endpoint, gate, stopping rule, cache identity, serving configuration, generation order, repeat audit or outcome-label program.

**What ran.** The pinned public GGUF was downloaded from the frozen revision and its SHA-256 matched. Tokenizer-only preflight passed with zero generated tokens and zero failing context rows. The eval server launched with an empty configuration-bound cache. The three fixed health calls completed in {hwall:.4f} wall seconds, below the frozen 180-second early-abort threshold. Ordered eval generation then preserved {n} of 600 first completions before the driver wrote `{reason}`. Driver elapsed generation wall was {wall:.6f} seconds; observed server generation CPU including health was {cpu:.4f} seconds against the 41,400 CPU-second hard stop. The repeat audit did not begin.

**Outcome.** The permanent registered outcome is `INCOMPLETE_NO_MODEL_EVIDENCE`. The partial first completions, cache rows, server logs and launch manifests are preserved exactly as raw incomplete-run evidence. No accuracy scorer ran; no strict-parse rate, correctness rate, comparator difference or repeat-stability claim exists. Missing generations may not be resumed or completed under D030.

**Interpretation boundary.** This is an operational feasibility outcome for the exact quantized CPU/llama.cpp serving fingerprint and frozen hard budgets on the shared VM. It is not evidence that Phi or language models cannot perform hidden-state reconstruction, not a comparator result, not H1 evidence, not external financial validity, and not a reversal of D016 or C18.

**Operational limitations recorded.** The frozen incomplete-summary cost block is sparse, so exact consolidated effort is supplied by `operations_effort.json`, `final_checks.json` and the implementation report rather than by editing the registered outcome. Post-freeze code review also found two latent harness defects that were not exercised here: the explicit-only outcome-label branch does not explicitly require the naive-latest margin to fail when a non-comparator absolute gate already failed, and the incomplete-validation conjunction would reject a hypothetical eval-complete/repeat-incomplete artifact. Because no scoring ran and this run stopped before 600 eval completions, neither defect affects the preserved outcome; they are left unpatched in the frozen D030 chain and must be repaired only in a successor protocol.

**Reversal.** None for this artifact. A future measurement can supersede the operational picture only through a newly frozen protocol and fresh first-completion evidence.
'''
if '## D031 (2026-12-07)' not in s:
    p.write_text(s.rstrip()+'\n\n'+entry)
print(json.dumps({'docs_updated':True,'eval_rows':n,'reason':reason},sort_keys=True))
