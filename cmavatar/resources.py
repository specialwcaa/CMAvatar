"""Resolve third-party code without modifying the user's import path."""

import importlib.util
import os
import sys
from functools import cache
from pathlib import Path


def hravatar_root():
    root = os.environ.get("HRAVATAR_ROOT")
    if not root:
        raise RuntimeError("Set HRAVATAR_ROOT to your local HRAvatar checkout. See README.md.")
    return Path(root).expanduser().resolve()


@cache
def hravatar_module(name, relative_path):
    path = hravatar_root() / relative_path / "__init__.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing HRAvatar dependency at {path}")
    spec = importlib.util.spec_from_file_location("_cmavatar_external_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
