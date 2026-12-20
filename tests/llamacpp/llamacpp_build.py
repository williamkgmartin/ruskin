"""Locate a llama.cpp build (``RUSKIN_LLAMA_CPP``) and compile ``dump_logits.cpp`` against it. Shared by the llama.cpp
interop tests; skips when no checkout is configured, fails loudly when one is configured but unusable."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def llama_cpp(require: tuple[str, ...] = ("libllama.so",)) -> tuple[Path, Path]:
    """``(checkout, bin dir)`` of the llama.cpp build named by ``RUSKIN_LLAMA_CPP``, holding every file in ``require``."""
    root = os.environ.get("RUSKIN_LLAMA_CPP", "")
    if not root:
        pytest.skip("set RUSKIN_LLAMA_CPP to a llama.cpp checkout built with -DLLAMA_BUILD_TESTS=ON")
    root_p = Path(root).expanduser()
    for build in ("build-cpu", "build"):
        bindir = root_p / build / "bin"
        if all((bindir / f).exists() for f in require):
            return root_p, bindir
    pytest.fail(f"no build*/bin with {', '.join(require)} under {root_p}")


def build_dump_logits(root: Path, bindir: Path, out_dir: Path) -> Path:
    exe = out_dir / "dump_logits"
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.fail("a C++ compiler is needed to build tests/llamacpp/dump_logits.cpp")
    cc = subprocess.run(
        [cxx, "-O2", "-std=c++17", "-Wno-deprecated-declarations", str(HERE / "dump_logits.cpp"),
         f"-I{root / 'include'}", f"-I{root / 'ggml' / 'include'}", f"-L{bindir}", "-lllama", "-lggml-base", "-lggml",
         f"-Wl,-rpath,{bindir}", "-o", str(exe)],
        capture_output=True, text=True,
    )
    if cc.returncode != 0:
        pytest.fail(f"building dump_logits against {root} failed (llama.h API change?):\n{cc.stderr[-3000:]}")
    return exe
