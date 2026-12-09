"""Thin compatibility entry point for :mod:`lossbench.publish.hf`."""

import sys
import types

from lossbench.publish import hf as _implementation

_IMPL = _implementation


def __getattr__(name: str):
    """Compatibility access to the implementation's historical script names."""
    try:
        return getattr(_IMPL, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


class _PublishModule(types.ModuleType):
    def __setattr__(self, name, value):
        # Tests and downstream users historically patched dependency seams on
        # this script object. Forward those patches to the implementation so
        # the module move does not create a second, ignored copy of the seam.
        if name in {"_load_exporter", "_load_artifact_governance"}:
            setattr(_IMPL, name, value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _PublishModule
main = _implementation.main

if __name__ == "__main__":
    main()
