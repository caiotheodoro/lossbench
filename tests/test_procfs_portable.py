from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from _platform import LINUX_PROCFS_TESTS  # noqa: E402

from experiments.hsr_micro_v1 import generate_hsr  # noqa: E402
from experiments.vnext_hidden_v1 import generate_v1  # noqa: E402

MODULES = [generate_hsr, generate_v1]


def _write_stat(root: Path, pid: int, comm: str, state: str, ppid: int, ut: int, st: int):
    d = root / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    fields = [state, str(ppid)] + ["0"] * 9 + [str(ut), str(st)] + ["0"] * 5
    (d / "stat").write_text(f"{pid} ({comm}) " + " ".join(fields) + "\n")


@pytest.fixture(params=MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def fake_proc(request, tmp_path, monkeypatch):
    module = request.param
    real = module.Path

    def remap(p, *rest):
        s = str(p)
        if s == "/proc" or s.startswith("/proc/"):
            return real(str(tmp_path) + s[len("/proc"):])
        return real(p, *rest)

    monkeypatch.setattr(module, "Path", remap)
    return module, tmp_path


def test_proc_stat_parses_comm_with_spaces_and_parens(fake_proc):
    module, root = fake_proc
    _write_stat(root, 100, "llama (server) x", "S", 1, 250, 50)
    state, ppid, cpu = module._proc_stat(100)
    assert (state, ppid) == ("S", 1)
    assert cpu == pytest.approx(300 / module.CLOCK_TICKS)


def test_proc_stat_missing_pid_is_none(fake_proc):
    module, _ = fake_proc
    assert module._proc_stat(424242) is None


def test_tree_cpu_sums_descendants_only(fake_proc):
    module, root = fake_proc
    _write_stat(root, 100, "server", "S", 1, 100, 0)
    _write_stat(root, 101, "worker", "S", 100, 40, 10)
    _write_stat(root, 102, "grandchild", "Z", 101, 5, 5)  # zombie still counted
    _write_stat(root, 200, "unrelated", "R", 1, 999, 999)
    expected = (100 + 50 + 10) / module.CLOCK_TICKS
    assert module.process_tree_cpu_seconds(100) == pytest.approx(expected)


def test_skip_list_names_real_tests():
    for nodeid in LINUX_PROCFS_TESTS:
        path, name = nodeid.split("::")
        tree = ast.parse((REPO / path).read_text())
        assert any(isinstance(n, ast.FunctionDef) and n.name == name for n in tree.body), nodeid
