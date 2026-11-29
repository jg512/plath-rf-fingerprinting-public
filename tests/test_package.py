"""The package imports and its command line answers without any data on disk."""
import importlib
import pkgutil
import subprocess
import sys

import pytest

import plathfp


def test_every_module_imports_without_data():
    names = [m.name for m in pkgutil.iter_modules(plathfp.__path__)]
    assert {"run", "io", "features", "tables", "rules", "score", "clusters", "submission"} <= set(names)
    for name in names:
        importlib.import_module(f"plathfp.{name}")


def test_command_line_help():
    out = subprocess.run([sys.executable, "-m", "plathfp.run", "--help"], capture_output=True, text=True, check=True)
    assert "--data" in out.stdout and "--workers" in out.stdout and "--clusters" in out.stdout


def test_unknown_stage_is_refused(tmp_path):
    from plathfp import run
    with pytest.raises(SystemExit):
        run.main(["--stages", "nonsense", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "s.csv")])
