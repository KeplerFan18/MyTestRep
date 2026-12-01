"""Folder-based navigation-system plugins.

A navigation system is a folder under simulator/navigation/<name>/ containing
nav.py with a create(sim, config) factory. The simulator only imports the
selected folder, so heavy navigation stacks are loaded on demand.
"""
#from __future__ import annotations

import importlib.util
from pathlib import Path

NAV_ROOT = Path(__file__).resolve().parent


def available_navigation_systems() -> list[str]:
    names = []
    if not NAV_ROOT.exists():
        return names
    for p in NAV_ROOT.iterdir():
        if p.is_dir() and (p / "nav.py").exists():
            names.append(p.name)
    return sorted(names)


def load_navigation_system(name: str, sim, config: dict | None = None):
    path = NAV_ROOT / name / "nav.py"
    if not path.exists():
        raise FileNotFoundError(f"navigation system {name!r} not found at {path}")
    spec = importlib.util.spec_from_file_location(f"simulator.navigation.{name}.nav", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load navigation system {name!r}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "create"):
        raise AttributeError(f"navigation system {name!r} has no create(sim, config)")
    return mod.create(sim, config or {})
