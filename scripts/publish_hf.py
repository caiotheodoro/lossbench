"""Module invocation for the HF dataset publisher.

`python -m packaging.hf.publish` cannot work — the PyPI `packaging` package
shadows the repo's `packaging/` directory on module resolution, and giving
that directory an `__init__.py` would shadow the real `packaging` back for
every tool run from the repo root. The publisher itself lives in
`packaging/hf/publish.py` (runnable by path); this shim exists so there is
also a working `-m` form:

    uv run python -m scripts.publish_hf --dry-run
    uv run python -m scripts.publish_hf --repo caiotheodoro/lossbench-finance-v1
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_publisher():
    path = Path(__file__).resolve().parent.parent / "packaging" / "hf" / "publish.py"
    spec = importlib.util.spec_from_file_location("lossbench_hf_publish", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    _load_publisher().main()


if __name__ == "__main__":
    main()
