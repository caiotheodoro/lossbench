"""Write or check the finance-v2 contamination prefreeze design artifact.

Zero inference, zero network, zero outcome inspection. The artifact is a
machine-checkable design input surface, not a registered suite or measurement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lossbench.contamination.finance_v2_prefreeze_design import (
    DESIGN_ARTIFACT_RELATIVE_PATH,
    render_design_artifact,
    repo_root_from_module,
    validate_design_artifact,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    root = repo_root_from_module()
    output = args.output or root / DESIGN_ARTIFACT_RELATIVE_PATH
    if not output.is_absolute():
        output = root / output
    expected = render_design_artifact(root)
    if args.write:
        if output.exists() and not args.overwrite:
            print(f"refusing to overwrite existing design artifact {output}", file=sys.stderr)
            return 2
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(expected, encoding="utf-8")
        print(f"wrote {output}")
        return 0

    if not output.exists():
        print(f"missing design artifact {output}", file=sys.stderr)
        return 2
    actual = output.read_text(encoding="utf-8")
    if actual != expected:
        print(f"{output}: DIFFER from pinned design inputs")
        return 1
    errors = validate_design_artifact(json.loads(actual), repo_root=root)
    if errors:
        for error in errors:
            print(f"design artifact violation: {error}", file=sys.stderr)
        return 1
    print(f"{output}: reproduced; disjointness and blank-input gates hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
