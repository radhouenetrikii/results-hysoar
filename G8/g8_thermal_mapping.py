#!/usr/bin/env python3
from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path


def _stub_matplotlib() -> None:
    mpl = types.ModuleType("matplotlib")
    mpl.use = lambda *a, **k: None
    pyplot = types.ModuleType("matplotlib.pyplot")
    numpy_mod = types.ModuleType("numpy")

    def _noop(*_a, **_k):
        return None

    class _Fig:
        def savefig(self, *_a, **_k):
            return None

        def add_subplot(self, *_a, **_k):
            return types.SimpleNamespace(
                scatter=_noop, plot=_noop, set_xlabel=_noop, set_ylabel=_noop,
                set_title=_noop, legend=_noop, cla=_noop
            )

    pyplot.figure = lambda *a, **k: _Fig()
    for name in ("subplot", "plot", "scatter", "title", "xlabel", "ylabel", "legend",
                 "grid", "tight_layout", "show", "savefig", "close", "pause", "ion", "ioff"):
        setattr(pyplot, name, _noop)
    sys.modules["matplotlib"] = mpl
    sys.modules["matplotlib.pyplot"] = pyplot
    try:
        import numpy
    except Exception:
        sys.modules["numpy"] = numpy_mod


_stub_matplotlib()
NODE = Path("/home/radhouene/autosoaring_app/src/autosoaring_pkg/autosoaring_pkg/thermal_mapping_node.py")
sys.path.insert(0, str(NODE.parent))
runpy.run_path(str(NODE), run_name="__main__")
