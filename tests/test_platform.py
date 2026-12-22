"""Portability of the memory helper (the training module must import on Windows)."""

import builtins
import importlib
import sys

import pytest

import src.platform_utils as pu


def test_peak_memory_is_positive_or_none():
    v = pu.peak_memory_mb()
    assert v is None or v > 0


def test_unavailable_when_no_backend(monkeypatch):
    monkeypatch.setattr(pu, "resource", None)
    monkeypatch.setattr(pu, "psutil", None)
    assert pu.peak_memory_mb() is None


def test_psutil_fallback(monkeypatch):
    class Info:
        rss = 64 * 1024 * 1024

    class Proc:
        def memory_info(self):
            return Info()

    class FakePsutil:
        Process = Proc

    monkeypatch.setattr(pu, "resource", None)
    monkeypatch.setattr(pu, "psutil", FakePsutil)
    assert pu.peak_memory_mb() == pytest.approx(64.0)


def test_training_imports_without_resource_module(monkeypatch):
    """Simulate Windows: ``import resource`` fails, ``src.training`` must still import."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "resource":
            raise ImportError("no resource module on Windows")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    for mod in ["src.platform_utils", "src.training"]:
        monkeypatch.delitem(sys.modules, mod, raising=False)
    training = importlib.import_module("src.training")
    assert training.peak_memory_mb() is None or training.peak_memory_mb() > 0
    # restore the real modules for other tests
    monkeypatch.undo()
    for mod in ["src.platform_utils", "src.training"]:
        sys.modules.pop(mod, None)
    importlib.import_module("src.training")
