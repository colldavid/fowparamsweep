"""Loader for the compiled belief core (fowfast.c). Builds it on first use if
a C compiler is on PATH; otherwise `expand` is None and belief.py uses its
pure-Python reference path (identical results, ~50x slower)."""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "fowfast.c"
_LIB = _HERE / ("_fowfast.dll" if sys.platform == "win32" else "_fowfast.so")
REC = 66


def _build() -> bool:
    for cc in ("gcc", "cc", "clang"):
        exe = shutil.which(cc)
        if not exe:
            continue
        cmd = [exe, "-O2", "-shared", "-o", str(_LIB), str(_SRC)]
        if sys.platform != "win32":
            cmd.insert(1, "-fPIC")
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=120)
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
            print(f"fowfast build with {cc} failed: {e}", file=sys.stderr)
    return False


def _load():
    if os.environ.get("FOW_NO_FAST"):
        return None
    if not _LIB.exists() or _LIB.stat().st_mtime < _SRC.stat().st_mtime:
        if not _build():
            return None
    lib = ctypes.CDLL(str(_LIB))
    lib.fow_expand.restype = ctypes.c_int
    lib.fow_expand.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                               ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64,
                               ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                               ctypes.POINTER(ctypes.c_int)]
    lib.fow_free.restype = None
    lib.fow_free.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    return lib


_lib = _load()


def expand(parents: bytes, n: int, mover_white: bool, obs: bytes | None,
           limit: int = 0, seed: int = 0) -> tuple[bytes, int]:
    """(packed children, total unique children) of n packed parent records.
    With limit > 0 the children are a uniform sample of at most `limit`."""
    out = ctypes.POINTER(ctypes.c_uint8)()
    total = ctypes.c_int(0)
    m = _lib.fow_expand(parents, n, int(mover_white), obs, int(limit), int(seed) & (2**64 - 1),
                        ctypes.byref(out), ctypes.byref(total))
    if m < 0:
        raise MemoryError("fow_expand failed")
    try:
        return ctypes.string_at(out, m * REC), total.value
    finally:
        _lib.fow_free(out)


available = _lib is not None
if not available:
    expand = None  # type: ignore[assignment]
