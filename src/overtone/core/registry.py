"""Discovery of model folders under ``overtone.models``."""
from __future__ import annotations

import importlib
import pkgutil
import sys
from pathlib import Path

import overtone.models as _models

from .component import Component, Stage

_cache: tuple[dict[str, type[Component]], dict[str, str]] | None = None
_folders: dict[str, str] = {}      # component name -> package name


def _scan() -> tuple[dict[str, type[Component]], dict[str, str]]:
    found: dict[str, type[Component]] = {}
    errs: dict[str, str] = {}
    _folders.clear()
    for info in pkgutil.iter_modules(_models.__path__):
        if info.name.startswith("_"):
            continue
        try:
            mod = importlib.import_module(f"{_models.__name__}.{info.name}")
            comp = getattr(mod, "COMPONENT", None)
            if comp is None:
                raise AttributeError("package defines no COMPONENT")
            if not (isinstance(comp, type) and issubclass(comp, Component)):
                raise TypeError("COMPONENT is not a Component subclass")
            if comp.name in found:
                raise ValueError(f"component name {comp.name!r} is already used by model folder "
                                 f"{_folders[comp.name]!r}; keeping that one, ignoring {info.name!r}")
            found[comp.name] = comp
            _folders[comp.name] = info.name
        except Exception as exc:  # a broken contribution must not hide the others
            errs[info.name] = f"{type(exc).__name__}: {exc}"
    return found, errs


def discover(refresh: bool = False) -> dict[str, type[Component]]:
    global _cache
    if _cache is None or refresh:
        _cache = _scan()
    return dict(_cache[0])


def available() -> list[str]:
    return sorted(discover())


def get(name: str) -> type[Component]:
    models = discover()
    if name not in models:
        raise KeyError(f"unknown model {name!r}; available: {sorted(models)}")
    return models[name]


def errors() -> dict[str, str]:
    discover()
    return dict(_cache[1])


def _front_matter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip()
    return meta


def stage(name: str) -> Stage:
    get(name)
    mod = sys.modules[f"{_models.__name__}.{_folders[name]}"]
    path = Path(mod.__file__).parent / "MODEL.md"
    value = _front_matter(path.read_text()).get("stage")
    if value is None:
        raise ValueError(f"{path}: no 'stage:' in front matter")
    return Stage(value)
