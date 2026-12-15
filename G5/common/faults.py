
from __future__ import annotations

FAULTS = ("F0", "F1", "F2", "F3")


def make_fault(name: str):
    name = name.upper()
    if name == "F0":
        from f0.fault import F0

        return F0()
    if name == "F1":
        from f1.fault import F1

        return F1()
    if name == "F2":
        from f2.fault import F2

        return F2()
    if name == "F3":
        from f3.fault import F3

        return F3()
    raise ValueError(f"unknown fault {name!r}; expected one of {FAULTS}")
