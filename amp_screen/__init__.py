"""Backwards-compatibility shim aliasing legacy ``amp_screen`` imports to ``pepgroove``."""

import importlib
import pkgutil
import sys

import pepgroove as _pg

__version__ = _pg.__version__
__author__ = _pg.__author__
__all__ = list(_pg.__all__)

for _importer, _modname, _ispkg in pkgutil.walk_packages(_pg.__path__, prefix="pepgroove."):
    _sub = _modname.replace("pepgroove.", "amp_screen.", 1)
    _mod = importlib.import_module(_modname)
    sys.modules[_sub] = _mod
    setattr(sys.modules[__name__], _modname.split(".")[-1], _mod)

from pepgroove import *  # noqa: F401,F403,E402
