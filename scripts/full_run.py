"""Full benchmark run. See :mod:`lossbench.run.cli` for the implementation."""

from lossbench.run.cli import main

_IMPLEMENTATION_MODULES = (
    "lossbench.run.arms",
    "lossbench.run.cli",
    "lossbench.run.common",
    "lossbench.run.inference",
    "lossbench.run.pricing",
    "lossbench.run.provenance",
    "lossbench.run.report",
    "lossbench.run.scoring",
)


def __getattr__(name: str):
    """Compatibility access to the implementation's historical script names."""
    import importlib

    for module_name in _IMPLEMENTATION_MODULES:
        module = importlib.import_module(module_name)
        if name in module.__dict__:
            return module.__dict__[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    main()
