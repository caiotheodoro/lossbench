"""Run certificates and repository provenance."""

import hashlib
import subprocess
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from lossbench.contamination.minhash import (
    MINHASH_METHOD,
    MINHASH_PERMUTATIONS,
    MINHASH_SEED,
    MINHASH_SHINGLE_WIDTH,
    MINHASH_THRESHOLD,
    audit_summary_only,
    audit_task_inputs,
)
from lossbench.contamination.monitor import monitor_report
from lossbench.generate import DOMAINS, generate_suite
from lossbench.run.common import (
    CERT_TRAIN_TASKS_PER_DOMAIN,
    RUNNER_REAL,
    RUNNER_STUB,
    TRAIN_SEED,
)


def _certificate(
    args,
    use_stub: bool,
    runner_label: str | None = None,
    regime_metadata: dict | None = None,
) -> dict:
    """Train/eval certificate for the suite THIS run scored.

    Train is the seed the floor arms are fitted on (and the seed
    experiments/finetune exports); eval is exactly generate_suite(args.seed,
    args.n_tasks // domains) -- the scored tasks. An earlier revision
    certified seed 101 against seed 777 regardless of what was evaluated.
    ``valid`` requires zero exact AND zero content overlap, so evaluating on
    the train seed fails the certificate, as it must.
    """
    per_domain = args.n_tasks // len(DOMAINS)
    train = []
    eval_set = []
    for domain in DOMAINS:
        train += generate_suite(domain, seed=TRAIN_SEED, n_tasks=CERT_TRAIN_TASKS_PER_DOMAIN)
        eval_set += generate_suite(domain, seed=args.seed, n_tasks=per_domain)
    check = monitor_report(train, eval_set)
    minhash = audit_summary_only(audit_task_inputs(train, eval_set))
    return {
        # Same stub/real distinction the leaderboard and model cards carry --
        # without this, a stub run's certificate is byte-for-byte the same
        # shape a real run produces, silently undermining the "every artifact
        # carries an unmissable stub marker" guarantee.
        "runner": runner_label or (RUNNER_STUB if use_stub else RUNNER_REAL),
        **(regime_metadata or {}),
        "train_seed": TRAIN_SEED,
        "eval_seed": args.seed,
        "train_tasks_per_domain": CERT_TRAIN_TASKS_PER_DOMAIN,
        "eval_tasks_per_domain": per_domain,
        "train_tasks": len(train),
        "eval_tasks": len(eval_set),
        "method": {
            "exact_signatures": (
                "SHA-256 exact task, answer-inclusive content, and gold-independent "
                "input overlap checks as defined in lossbench.contamination.monitor"
            ),
            "near_duplicate": MINHASH_METHOD,
        },
        "minhash_parameters": {
            "shingle_width": MINHASH_SHINGLE_WIDTH,
            "permutations": MINHASH_PERMUTATIONS,
            "threshold": MINHASH_THRESHOLD,
            "seed": MINHASH_SEED,
            "document": minhash["parameters"]["document"],
        },
        "signature_overlap": check["overlap"],
        "content_overlap": check["content_overlap"],
        "input_overlap": check["input_overlap"],
        "template_twin_rate": check["template_twin_rate"],
        "template_twin_note": (
            "share of scored tasks whose digit-masked content also occurs in "
            "train; descriptive, a lower bound on template reuse, not a "
            "pass/fail criterion"
        ),
        "minhash_near_duplicate": minhash,
        "minhash_note": (
            "bounded input-state near-duplicate measurement for this exact finite "
            "train/eval pair; high similarity is not itself proof of copying, and "
            "a low count is not semantic decontamination"
        ),
        "clean": check["clean"],
        "input_clean": check["input_clean"],
        "valid": check["overlap"] == 0.0 and check["content_overlap"] == 0.0,
    }

def _public_url(url: str | None) -> str | None:
    """The endpoint URL without userinfo, query or fragment (no credentials)."""
    if not url:
        return None
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))

def _provenance() -> dict:
    """Full SHA, dirty flag and lockfile hash of this repo's state.

    Pinned to this file's own repo via -C -- otherwise a caller with a
    different cwd would record some *other* repository's SHA. The full SHA
    is recorded (a short one is ambiguous and the previous artifact's did not
    resolve); ``git_dirty`` says whether the tree matched it.
    """
    repo_root = Path(__file__).resolve().parents[3]

    def _git(*argv: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo_root), *argv], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    revision = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    lock = repo_root / "uv.lock"
    return {
        "git_revision": revision or "unknown",
        "git_dirty": None if status is None else bool(status),
        "uv_lock_sha256": (
            hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None
        ),
    }
